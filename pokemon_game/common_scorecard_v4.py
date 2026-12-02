"""Independent common-policy evaluation; does not alter any training configuration."""
import argparse
from collections import Counter, deque
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO

from pokemon_game.adaptive_curriculum import state_info
from pokemon_game.battle_env import ENEMY, mon
from pokemon_game.controlled_scorecard import evaluate as evaluate_v3, validate_inputs
from pokemon_game.curriculum_experiment import ROOT, digest, make_env
from pokemon_game.state_encoder import BADGES, PARTY_COUNT, PARTY_SPECIES, PARTY_STRIDE, encode_state, load_lookups

VERSION = 'common-scorecard-v4.1'


def classify_handoff(outcome, after_mode, enemy, xp_events):
    """Require corroborated evidence, otherwise return unknown, never equate ended with win."""
    if after_mode == 'lost_battle':
        return {'classification':'verified_defeat', 'evidence':['post_handoff_lost_battle_mode']}
    if outcome in ('timeout', 'unsupported_battle') or str(outcome).startswith('controller_error'):
        return {'classification':str(outcome), 'evidence':['handoff_outcome']}
    xp = sum(x.get('experience_gained', 0) for x in xp_events if isinstance(x.get('experience_gained'), int) and x['experience_gained'] > 0)
    if (outcome == 'ended' and after_mode == 'overworld' and enemy.get('species_id', 0) > 0
        and enemy.get('max_hp', 0) > 0 and enemy.get('hp') == 0 and xp > 0):
        return {'classification':'verified_wild_victory',
                'evidence':['handoff_ended_overworld', 'enemy_hp_zero_with_valid_identity', 'positive_identity_checked_experience'],
                'experience_gained':xp}
    return {'classification':'unknown', 'evidence':[]}


class PolicyProbe:
    def __init__(self, model, deterministic):
        self.model, self.deterministic, self.entropies = model, deterministic, []

    def predict(self, obs, deterministic=True):
        self.model.policy.set_training_mode(False)
        with torch.no_grad():
            tensor, _ = self.model.policy.obs_to_tensor(obs)
            entropy = self.model.policy.get_distribution(tensor).entropy()
            if entropy is None: raise ValueError('Policy distribution does not expose entropy')
            value = float(entropy.detach().mean().cpu())
            if not math.isfinite(value): raise ValueError('Nonfinite policy entropy')
            self.entropies.append(value)
        return self.model.predict(obs, deterministic=self.deterministic)


class ObjectiveTracker:
    def __init__(self, initial, save_id, lookups):
        self.initial, self.lookups = initial, lookups
        m, events = initial['map_id'], initial['completed_events']
        gym_id = lookups['maps']['PEWTER_GYM']['id']
        self.spec = {
          'T1_leave_house': (m in (37,38), lambda s: s['map_id'] not in (37,38)),
          'T2_starter': (not initial['has_starter'], lambda s: s['has_starter']),
          'T3_exit_oaks_lab': (m == 40, lambda s: s['map_id'] != 40),
          'T4_pallet_to_viridian': (m == 0, lambda s: s['map_id'] == 1),
          'T5_get_parcel': (m == 1 and not initial['has_oaks_parcel'] and not initial['delivered_oaks_parcel'], lambda s: s['has_oaks_parcel']),
          'T6_deliver_parcel': (m == 1 and initial['has_oaks_parcel'] and not initial['delivered_oaks_parcel'], lambda s: s['delivered_oaks_parcel']),
          'T7_viridian_to_route2': (m == 1 and initial['delivered_oaks_parcel'], lambda s: s['map_id'] == 13),
          'T8_route2_to_forest': (m == 13, lambda s: s['map_id'] == 51),
          'T9_forest_to_pewter': (m == 51, lambda s: s['map_id'] == 2),
          'T10_pewter_to_gym': (m == 2, lambda s: s['map_id'] == gym_id),
          'T11_defeat_brock': (m == gym_id and 'EVENT_BEAT_BROCK' not in events, lambda s: 'EVENT_BEAT_BROCK' in s['completed_events']),
          'T12_original_to_badge': (save_id == 'original' and not initial['boulder_badge'], lambda s: s['boulder_badge']),
        }
        self.first = {}

    def observe(self, state, step, mode):
        if mode != 'overworld': return
        for name, (applicable, predicate) in self.spec.items():
            if applicable and name not in self.first and predicate(state): self.first[name] = step

    def results(self):
        rows = {name:{'applicable':bool(applicable),'completed': (name in self.first) if applicable else None,
                      'first_transition':self.first.get(name)} for name,(applicable,_) in self.spec.items()}
        rows['T13_digletts_cave'] = {'applicable':None,'completed':None,'first_transition':None,
                                    'reason':'No validated cave start and corridor objective'}
        return rows


class EvaluationProbe(gym.Wrapper):
    def __init__(self, env, lookups, save_id, seed):
        super().__init__(env)
        self.lookups, self.save_id, self.seed = lookups, save_id, seed

    def reset(self, **kwargs):
        kwargs['seed'] = self.seed
        obs, info = self.env.reset(**kwargs)
        initial = encode_state(self.unwrapped.pyboy.memory, self.lookups)
        self.last_complete_party_count = initial['party_size']
        self.incomplete_party_steps = []
        initial['boulder_badge'] = bool(self.unwrapped.pyboy.memory[BADGES] & 1)
        self.objectives = ObjectiveTracker(initial, self.save_id, self.lookups)
        p = (initial['map_id'],initial['x'],initial['y'])
        self.positions = {p}; self.last = p; self.edges = set(); self.repeated_tiles = self.repeated_edges = 0
        self.recent = deque([p], maxlen=33); self.cycle_closures = Counter(); self.cross_map_cycles = Counter()
        self.step_no = 0; self.verified_battles = []
        return obs, info

    def read_state(self, memory, lookups):
        """Read a newly listed, not-yet-written party slot without inventing its stats."""
        try:
            state = encode_state(memory, lookups)
        except ValueError as exc:
            count = memory[PARTY_COUNT]
            slot = self.last_complete_party_count
            start = 0xD16B + slot * PARTY_STRIDE
            if (str(exc) != 'Invalid party HP; snapshot may be inconsistent'
                or count != slot + 1 or count > 6 or memory[PARTY_SPECIES + slot] in (0, 255)
                or any(memory[start + i] != 0 for i in range(PARTY_STRIDE))):
                raise
            class PreviousPartyView:
                def __getitem__(self, address):
                    return slot if address == PARTY_COUNT else memory[address]
            state = encode_state(PreviousPartyView(), lookups)
            species_id = memory[PARTY_SPECIES + slot]
            names = {record['id']: name for name, record in lookups['species'].items()}
            state['party'].append({'species_id':species_id,'species':names.get(species_id, f'UNKNOWN_{species_id:02X}'),
                                   'level':None,'hp':None,'max_hp':None})
            state.update({'party_size':count,'party_levels':state['party_levels']+[None],
                          'hp_fraction':None,'party_data_incomplete':True})
            return state
        self.last_complete_party_count = state['party_size']
        return state

    def step(self, action):
        before = state_info(self.unwrapped.pyboy.memory)
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.step_no += 1
        after = state_info(self.unwrapped.pyboy.memory)
        state = self.read_state(self.unwrapped.pyboy.memory, self.lookups)
        if state.get('party_data_incomplete'): self.incomplete_party_steps.append(self.step_no)
        state['boulder_badge'] = bool(self.unwrapped.pyboy.memory[BADGES] & 1)
        self.objectives.observe(state, self.step_no, after['mode'])
        p = (after['map_id'], after['x'], after['y'])
        if before['mode'] == 'overworld' and after['mode'] == 'overworld' and p != self.last and not info.get('battle_handoff'):
            edge = tuple(sorted((self.last,p)))
            self.repeated_tiles += p in self.positions; self.repeated_edges += edge in self.edges
            self.positions.add(p); self.edges.add(edge); self.recent.append(p)
            sequence = list(self.recent)
            for length in range(2, 17):
                if len(sequence) >= 2*length and sequence[-2*length:-length] == sequence[-length:]:
                    self.cycle_closures[length] += 1
                    if len({pos[0] for pos in sequence[-length:]}) > 1: self.cross_map_cycles[length] += 1
                    break
        elif before['mode'] != 'overworld' or after['mode'] != 'overworld' or info.get('battle_handoff'):
            self.recent.clear(); self.recent.append(p)
        self.last = p
        battle = info.get('battle_handoff')
        if battle is not None:
            enemy = mon(self.unwrapped.pyboy.memory, ENEMY)
            evidence = classify_handoff(battle.get('outcome'), after['mode'], enemy, battle.get('experience_events',[]))
            self.verified_battles.append({'world_transition':self.step_no,'handoff_outcome':battle.get('outcome'),
                                          'enemy_at_handoff_end':{'species_id':enemy['species_id'],'hp':enemy['hp'],'max_hp':enemy['max_hp']},**evidence})
        return obs, reward, terminated, truncated, info

    def diagnostics(self):
        return {'local_objectives':self.objectives.results(), 'qualified_unique_positions':len(self.positions),
            'incomplete_party_data_steps':self.incomplete_party_steps,
            'observed_undirected_edges':len(self.edges), 'repeated_tile_entries':self.repeated_tiles,
            'repeated_edge_traversals':self.repeated_edges,
            'cycle_closures_by_length':dict(self.cycle_closures), 'cross_map_cycle_closures_by_length':dict(self.cross_map_cycles),
            'cycle_semantics':'Overlapping repetitions in movement-only observed positions; scripted movement may be included.',
            'verified_battle_records':self.verified_battles,
            'verified_battle_counts':dict(Counter(x['classification'] for x in self.verified_battles))}


def evaluate_one(model, env, *, seed, deterministic, horizon, lookups, save_id):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    probe = PolicyProbe(model, deterministic)
    wrapped = EvaluationProbe(env, lookups, save_id, seed)
    result = evaluate_v3(probe, wrapped, horizon, lookups, state_reader=wrapped.read_state)
    count = sum(result['actions'].values())
    result.update(wrapped.diagnostics())
    result.update({'policy_mode':'deterministic' if deterministic else 'stochastic','evaluation_seed':seed,
        'horizon':horizon,'action_frequencies':{str(k):result['actions'].get(k,0)/count for k in range(model.action_space.n)} if count else {},
        'policy_entropy_nats':{'mean':sum(probe.entropies)/len(probe.entropies), 'min':min(probe.entropies),
                               'max':max(probe.entropies), 'samples':len(probe.entropies)} if probe.entropies else None})
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, default=ROOT/'research/controlled_experiments/states-v1.json')
    parser.add_argument('--rom', type=Path, default=ROOT/'PokemonRed.gb')
    parser.add_argument('--horizons', type=int, nargs='+', default=[300,1000])
    parser.add_argument('--stochastic-seeds', type=int, nargs='+', default=[0,1,2,3,4])
    parser.add_argument('--save-ids', nargs='+', help='Optional subset of validated save IDs')
    parser.add_argument('--deterministic-seed', type=int, default=0)
    parser.add_argument('--training-seed', type=int)
    parser.add_argument('--training-transitions', type=int)
    parser.add_argument('--condition')
    args=parser.parse_args()
    if not args.horizons or any(x < 1 for x in args.horizons) or len(set(args.horizons)) != len(args.horizons): parser.error('Horizons must be distinct positive integers')
    if len(args.stochastic_seeds) < 5 or len(set(args.stochastic_seeds)) != len(args.stochastic_seeds) or any(x < 0 for x in args.stochastic_seeds) or args.deterministic_seed < 0: parser.error('Use at least five distinct nonnegative stochastic seeds and a nonnegative deterministic seed')
    checkpoint=args.checkpoint.resolve(strict=True); rom=args.rom.resolve(strict=True); manifest_path=args.manifest.resolve(strict=True)
    manifest=json.loads(manifest_path.read_text()); validate_inputs(manifest,rom)
    if args.save_ids:
        available={state['id'] for state in manifest['states']}
        if len(args.save_ids) != len(set(args.save_ids)) or not set(args.save_ids) <= available:
            parser.error('save IDs must be distinct entries in the validated manifest')
        states=[state for state in manifest['states'] if state['id'] in set(args.save_ids)]
    else:
        states=manifest['states']
    output=args.output.resolve(); output.mkdir(parents=True,exist_ok=False)
    sessions=output/'sessions'; sessions.mkdir()
    lookups=load_lookups(ROOT/'pokemon_rag/data/pret-pokered/processed/lookups.json')
    model=PPO.load(str(checkpoint),device='cpu'); torch.set_num_threads(1)
    sys.path.insert(0,str(ROOT/'v2')); os.chdir(ROOT/'v2')
    results=[]
    for state in states:
        for horizon in args.horizons:
            modes=[(True,args.deterministic_seed)]+[(False,s) for s in args.stochastic_seeds]
            for deterministic,seed in modes:
                config={'headless':True,'save_final_state':False,'early_stop':False,'action_freq':24,
                    'init_state':str(ROOT/state['path']),'max_steps':horizon,'print_rewards':False,
                    'save_video':False,'fast_video':True,'session_path':sessions,'gb_path':str(rom),'debug':False,
                    'reward_scale':.5,'explore_weight':0,'rewards':{'level':True,'opponent_level':True,'death_penalty':True}}
                env=make_env(config,output/'archive','initial',battle_handoff=True,reward_features=True)()
                try:
                    row=evaluate_one(model,env,seed=seed,deterministic=deterministic,horizon=horizon,lookups=lookups,save_id=state['id'])
                    if row['initial_state']['map_id'] != state['expected_map_id'] or row['initial_mode'] != state['expected_mode']:
                        raise ValueError(f"Unexpected start: {state['id']}")
                    row.update({'save_id':state['id'],'save_sha256':state['sha256']})
                    results.append(row)
                    with (output/'episodes.jsonl').open('a') as out: out.write(json.dumps(row,allow_nan=False)+'\n')
                    if row['error']: raise RuntimeError(f"Evaluation error: {row['error']}")
                finally: env.close()
    import importlib.metadata
    data={'version':VERSION,'checkpoint_sha256':digest(checkpoint),'checkpoint':str(checkpoint),
          'condition':args.condition,'training_seed':args.training_seed,'training_transitions':args.training_transitions,
          'state_manifest_sha256':digest(manifest_path),'rom_sha256':digest(rom),
          'source_sha256':{str(path.relative_to(ROOT)):digest(path) for path in [Path(__file__).resolve(), ROOT/'pokemon_game/controlled_scorecard.py',ROOT/'pokemon_game/controlled_milestones.py',ROOT/'pokemon_game/battle_handoff.py',ROOT/'pokemon_game/battle_env.py',ROOT/'pokemon_game/curriculum_experiment.py',ROOT/'pokemon_game/adaptive_curriculum.py',ROOT/'pokemon_game/reward_features.py',ROOT/'pokemon_game/state_encoder.py',ROOT/'v2/red_gym_env_v2.py',ROOT/'v2/global_map.py',ROOT/'v2/map_data.json',ROOT/'v2/events.json',ROOT/'pokemon_rag/data/pret-pokered/processed/lookups.json']},
          'dependencies':{n:importlib.metadata.version(n) for n in ('stable-baselines3','gymnasium','torch','pyboy','numpy')},
          'common_environment':'wild battle handoff and existing reward features',
          'reset_seed_scope':'Seeds Python, NumPy, torch and env reset; emulator RNG is loaded from each save and is not independently reseeded.',
          'battle_verification':'For supported single-opponent wild handoffs: ended in overworld plus valid enemy identity, zero enemy HP and positive identity-checked XP. Other cases unknown unless defeat or explicit failure is observed.',
          'limitations':['Deterministic and stochastic evaluations are separate; five evaluation seeds do not replace independent training seeds.',
             'A newly listed, entirely unwritten party slot is reported with unknown stats until the game fills it in.',
             'Local objectives apply only to explicitly stated starting contexts; unvalidated saves and T13 are unavailable.',
             'Recorded movements are sampled endpoint changes, not a full emulator-frame path.',
             'Battle verification is conservative and does not cover trainer battles or unobserved handoffs.',
             'Reset loads the same save RNG state; action sampling seeds are not independent emulator RNG seeds.'],
          'results':results}
    (output/'scorecard.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    print(f'Wrote {len(results)} episodes to {output}',flush=True)


if __name__=='__main__': main()
