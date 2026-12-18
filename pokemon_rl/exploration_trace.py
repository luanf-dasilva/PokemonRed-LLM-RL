"""Bounded, read-only checkpoint evaluation with per-transition exploration traces."""
import argparse
import gzip
import hashlib
import json
import os
import random
import signal
import sys
import time
from collections import Counter
from pathlib import Path

os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'

import numpy as np
import torch
from stable_baselines3 import PPO

from pokemon_game.controlled_milestones import MilestoneTracker
from pokemon_game.controlled_scorecard import temperature_c, validate_inputs
from pokemon_game.curriculum_experiment import ROOT, digest, make_env
from pokemon_game.reward_features import novelty_key
from pokemon_game.state_encoder import MAP_ID, X_COORD, Y_COORD, load_lookups
from pokemon_game.emulator_simulator import BATTLE_FLAG

HORIZONS = (300, 1000, 5000)
ACTIONS = ('down', 'left', 'right', 'up', 'A', 'B', 'start')


def global_position(position, map_data):
    map_id, x, y = position
    entry = map_data.get(map_id)
    if entry is None:
        return None
    map_x, map_y = entry['coordinates']
    gx, gy = x + map_x + 20, y + map_y + 20
    if not 0 <= gy < 484 or not 0 <= gx < 476:
        return None
    return {'x': gx, 'y': gy}


def screen_hash(screen):
    return hashlib.blake2b(np.ascontiguousarray(screen).tobytes(), digest_size=16).hexdigest()


def position(memory):
    return (int(memory[MAP_ID]), int(memory[X_COORD]), int(memory[Y_COORD]))


def mode(memory):
    value = int(memory[BATTLE_FLAG])
    return {0: 'overworld', 1: 'wild_battle', 2: 'trainer_battle', 255: 'lost_battle'}.get(value, f'unknown_{value}')


def append(stream, row):
    stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')


def reconstruct(records):
    """Independently recompute the three retrospective rewards from stored rows."""
    tiles, seen, variants = Counter(), set(), Counter()
    totals = Counter()
    for row in records:
        if row['event'] == 'episode_start':
            pos = (row['map_id'], row['x'], row['y'])
            tiles, seen, variants = Counter({pos: 1}), set(), Counter()
            if row.get('novelty_key'):
                seen.add(row['novelty_key'])
                variants[pos] = 1
        elif row['event'] == 'step':
            before, after = row['before'], row['after']
            pos = (after['map_id'], after['x'], after['y'])
            previous = (before['map_id'], before['x'], before['y'])
            moved = pos != previous
            if after['battle_mode'] == 'overworld' and moved:
                if not tiles[pos]:
                    totals['tile_only'] += 0.025
                key = row['novelty_key']
                if key not in seen and variants[pos] < 4:
                    totals['current_novelty'] += 0.025
                    seen.add(key)
                    variants[pos] += 1
            tiles[pos] += 1
            totals['original_coordinate'] += 0.0125 * len(row['original_new_coordinate_keys'])
    return dict(totals)


class Trajectory:
    def __init__(self, name, save, deterministic, model, env, stream, lookups, map_data, seed):
        self.name, self.save, self.deterministic = name, save, deterministic
        self.model, self.env, self.stream, self.lookups, self.map_data = model, env, stream, lookups, map_data
        self.seed, self.episode, self.steps, self.error = seed, 0, 0, None
        self.all_positions, self.all_screens, self.all_maps = set(), set(), set()
        self.map_entries, self.map_time, self.actions, self.outcomes = Counter(), Counter(), Counter(), Counter()
        self.reward_sums = Counter()
        self.stationary, self.stationary_interact, self.stationary_directional = 0, 0, 0
        self.reversals, self.longest_alternating, self.alt_length = 0, 0, 1
        self.battle_frames, self.xp, self.revisited_novelty, self.revisited_novelty_steps = 0, 0, 0.0, 0
        self.discoveries, self.revisits = 0, 0
        self.completed_episodes, self.verified_new, self.summaries = 0, set(), {}
        torch.manual_seed(seed)
        self.rng = torch.get_rng_state()
        self.reset('initial')

    def reset(self, reason):
        self.episode += 1
        self.obs, info = self.env.reset(seed=self.seed if self.episode == 1 else None)
        memory = self.env.unwrapped.pyboy.memory
        self.tracker = MilestoneTracker(memory, self.lookups)
        pos = position(memory)
        self.ep_positions, self.ep_maps = Counter({pos: 1}), Counter({pos[0]: 1})
        self.ep_map_entries = Counter({pos[0]: 1})
        self.ep_novelty_seen, self.ep_novelty_count, self.ep_base_seen = set(), Counter(), set()
        self.history, self.alt_length = [pos], 1
        if mode(memory) == 'overworld':
            key = novelty_key(*pos, self.env.unwrapped.pyboy.screen.ndarray)
            self.ep_novelty_seen.add(key)
            self.ep_novelty_count[pos] = 1
        self.all_positions.add(pos)
        self.all_maps.add(pos[0])
        self.map_entries[pos[0]] += 1
        first_hash = screen_hash(self.env.unwrapped.pyboy.screen.ndarray)
        self.all_screens.add(first_hash)
        append(self.stream, {'event': 'episode_start', 'episode': self.episode, 'world_step': self.steps,
            'reason': reason, 'map_id': pos[0], 'x': pos[1], 'y': pos[2],
            'global': global_position(pos, self.map_data), 'battle_mode': mode(memory),
            'screen_hash': first_hash, 'novelty_key': key.hex() if mode(memory) == 'overworld' else None,
            'start_source': info.get('curriculum_start'), 'inherited_milestones': self.tracker.results()})

    def advance(self):
        memory, base = self.env.unwrapped.pyboy.memory, self.env.unwrapped
        before, before_mode = position(memory), mode(memory)
        previous_scores = dict(base.progress_reward)
        try:
            torch.set_rng_state(self.rng)
            action, _ = self.model.predict(self.obs, deterministic=self.deterministic)
            self.rng = torch.get_rng_state()
            action = int(action)
            self.obs, reward, terminated, truncated, info = self.env.step(action)
        except Exception as exc:
            self.error = f'{type(exc).__name__}: {exc}'
            append(self.stream, {'event': 'evaluation_error', 'world_step': self.steps, 'episode': self.episode,
                                 'error': self.error})
            return
        self.steps += 1
        after, after_mode = position(memory), mode(memory)
        moved = after != before
        self.tracker.observe(memory, self.steps)
        self.verified_new.update(item['id'] for item in self.tracker.results() if item['newly_achieved'] is True)
        self.actions[ACTIONS[action]] += 1
        self.map_time[str(before[0])] += 1
        prior_tile = self.ep_positions[after]
        prior_map_steps = self.ep_maps[after[0]]
        previous_maps = set(self.ep_map_entries)
        new_map = after[0] != before[0] and after[0] not in previous_maps
        revisit_map = after[0] != before[0] and after[0] in previous_maps
        self.discoveries += new_map
        self.revisits += revisit_map
        if after[0] != before[0]:
            self.ep_map_entries[after[0]] += 1
            self.map_entries[after[0]] += 1
        self.ep_positions[after] += 1
        self.ep_maps[after[0]] += 1
        self.all_positions.add(after)
        self.all_maps.add(after[0])
        stationary = not moved
        self.stationary += stationary
        self.stationary_interact += stationary and action in (4, 5, 6)
        self.stationary_directional += stationary and action in (0, 1, 2, 3)
        reversed_move = (moved and before_mode == 'overworld' and after_mode == 'overworld'
                         and len(self.history) >= 2 and after == self.history[-2]
                         and before[0] == after[0] and action in (0, 1, 2, 3))
        self.reversals += reversed_move
        self.alt_length = self.alt_length + 1 if reversed_move else (2 if moved else 1)
        self.longest_alternating = max(self.longest_alternating, self.alt_length if reversed_move else 0)
        self.history.append(after)
        if len(self.history) > 3:
            self.history.pop(0)
        pixels = base.pyboy.screen.ndarray
        full_hash, key = screen_hash(pixels), novelty_key(*after, pixels)
        self.all_screens.add(full_hash)
        novelty_counterfactual = 0.0
        if after_mode == 'overworld' and moved and key not in self.ep_novelty_seen and self.ep_novelty_count[after] < 4:
            novelty_counterfactual = 0.025
            self.ep_novelty_seen.add(key)
            self.ep_novelty_count[after] += 1
        actual = info.get('reward_features', {})
        actual_novelty = float(actual.get('novelty', 0))
        if abs(actual_novelty - novelty_counterfactual) > 1e-8:
            raise ValueError('Independent novelty reconstruction differs from the live reward wrapper')
        if prior_tile and actual_novelty:
            self.revisited_novelty += actual_novelty
            self.revisited_novelty_steps += 1
        seen = set(base.seen_coords)
        newly_seen = sorted(seen - self.ep_base_seen)
        self.ep_base_seen = seen
        original_coordinate = 0.5 * 0.25 * 0.1 * len(newly_seen)
        tile_only = 0.025 if after_mode == 'overworld' and moved and not prior_tile else 0.0
        delta = {key: float(base.progress_reward.get(key, 0) - previous_scores.get(key, 0))
                 for key in set(base.progress_reward) | set(previous_scores)}
        battle = info.get('battle_handoff') or {}
        if battle:
            self.outcomes[battle.get('outcome', 'unknown')] += 1
        battle_frames = int(battle.get('frames', 0))
        xp = sum(int(item['experience_gained']) for item in battle.get('experience_events', []))
        self.battle_frames += battle_frames
        self.xp += xp
        reward_fields = {'environment_total': float(reward), 'base_components_delta': delta,
            'base_reward': float(actual.get('base_reward', reward)), 'actual_novelty': actual_novelty,
            'battle_xp_reward': float(actual.get('experience', 0)),
            'retrospective_original_coordinate': original_coordinate,
            'retrospective_current_novelty': novelty_counterfactual, 'retrospective_tile_only': tile_only}
        for key_name in ('environment_total', 'base_reward', 'actual_novelty', 'battle_xp_reward',
                         'retrospective_original_coordinate', 'retrospective_current_novelty', 'retrospective_tile_only'):
            self.reward_sums[key_name] += reward_fields[key_name]
        end_reason = None
        if terminated or truncated:
            end_reason = ('terminated' if terminated else
                f"battle_handoff:{battle['outcome']}" if battle.get('outcome') not in (None, 'ended') else 'episode_limit')
            self.completed_episodes += 1
        row = {'event': 'step', 'episode': self.episode, 'world_step': self.steps,
            'action': action, 'action_name': ACTIONS[action], 'before': {'map_id': before[0], 'x': before[1], 'y': before[2],
                'global': global_position(before, self.map_data), 'battle_mode': before_mode},
            'after': {'map_id': after[0], 'x': after[1], 'y': after[2], 'global': global_position(after, self.map_data),
                      'battle_mode': after_mode},
            'screen_hash': full_hash, 'novelty_key': key.hex(), 'coordinate_visits_before': prior_tile,
            'coordinate_visits_after': self.ep_positions[after], 'map_action_visits_before': prior_map_steps,
            'map_entry_count': self.ep_map_entries[after[0]], 'map_discovery': new_map, 'map_revisit': revisit_map,
            'stationary': stationary, 'movement_reversal': reversed_move, 'alternating_observations': self.alt_length,
            'original_new_coordinate_keys': newly_seen, 'reward_components': reward_fields,
            'battle_handoff': battle or None, 'battle_frames': battle_frames, 'battle_xp_gained': xp,
            'terminated': bool(terminated), 'truncated': bool(truncated), 'episode_end_reason': end_reason}
        append(self.stream, row)
        if self.steps in HORIZONS:
            self.summaries[str(self.steps)] = self.summary()
            append(self.stream, {'event': 'horizon', 'world_step': self.steps, 'summary': self.summaries[str(self.steps)]})
        if (terminated or truncated) and self.steps < HORIZONS[-1]:
            self.reset(end_reason)

    def summary(self):
        return {'steps': self.steps, 'episodes_started': self.episode, 'episodes_completed': self.completed_episodes,
            'unique_map_local_coordinates': len(self.all_positions), 'unique_full_screen_hashes': len(self.all_screens),
            'unique_maps': sorted(self.all_maps), 'map_entries': dict(self.map_entries), 'steps_by_start_map': dict(self.map_time),
            'map_discoveries_per_episode': self.discoveries, 'map_revisits_per_episode': self.revisits,
            'actions': dict(self.actions), 'stationary_transitions': self.stationary,
            'stationary_interaction_actions': self.stationary_interact,
            'stationary_directional_actions': self.stationary_directional,
            'movement_reversals': self.reversals, 'longest_alternating_position_observations': self.longest_alternating,
            'novelty_reward_on_revisited_coordinates': self.revisited_novelty,
            'novelty_steps_on_revisited_coordinates': self.revisited_novelty_steps,
            'reward_totals': dict(self.reward_sums), 'battle_handoff_outcomes': dict(self.outcomes),
            'battle_controller_frames': self.battle_frames, 'reported_battle_xp_gained': self.xp,
            'verified_new_milestones': sorted(self.verified_new), 'current_episode_milestones': self.tracker.results(),
            'error': self.error}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--checkpoint', action='append', required=True, help='name=checkpoint path')
    parser.add_argument('--manifest', type=Path, default=ROOT / 'research/controlled_experiments/states-v1.json')
    parser.add_argument('--rom', type=Path, default=ROOT / 'PokemonRed.gb')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--max-wall-seconds', type=int, default=180)
    parser.add_argument('--max-transitions', type=int, default=5000)
    parser.add_argument('--saves', nargs='+', help='Optional save IDs for a short instrumentation check')
    parser.add_argument('--modes', nargs='+', choices=('deterministic', 'stochastic'),
                        default=('deterministic', 'stochastic'))
    args = parser.parse_args()
    if not 1 <= args.max_wall_seconds <= 300 or not 1 <= args.max_transitions <= 5000:
        parser.error('Use a bounded wall time (1–300 s) and at most 5,000 transitions per trajectory')
    output, manifest_path, rom = args.output.resolve(), args.manifest.resolve(strict=True), args.rom.resolve(strict=True)
    if output.exists():
        raise FileExistsError(output)
    manifest = json.loads(manifest_path.read_text())
    validate_inputs(manifest, rom)
    states = [x for x in manifest['states'] if args.saves is None or x['id'] in args.saves]
    if not states or (args.saves and len(states) != len(set(args.saves))):
        raise ValueError('Unknown or empty save selection')
    checkpoints = {}
    for item in args.checkpoint:
        name, sep, path = item.partition('=')
        if not sep or not name or name in checkpoints or not name.replace('_', '').isalnum():
            raise ValueError('Checkpoints must use distinct simple name=path arguments')
        checkpoints[name] = Path(path).resolve(strict=True)
    output.mkdir(parents=True)
    torch.set_num_threads(1)
    random.seed(args.seed)
    np.random.seed(args.seed)
    started = time.monotonic()
    meta = {'version': 'exploration-trace-v1', 'seed': args.seed, 'max_wall_seconds': args.max_wall_seconds,
        'max_transitions_per_trajectory': args.max_transitions, 'horizons': HORIZONS,
        'horizon_semantics': 'prefixes of one 5,000-action budget per checkpoint/save/mode, with explicit resets after truncation',
        'environment': 'common wild-battle handoff plus existing reward features; coordinate exploration disabled',
        'no_training': True, 'rom_sha256': digest(rom), 'state_manifest_sha256': digest(manifest_path),
        'states': states, 'checkpoints': {name: {'path': str(path), 'sha256': digest(path)}
                                          for name, path in checkpoints.items()},
        'sources_sha256': {str(path.relative_to(ROOT)): digest(path) for path in (
            Path(__file__), ROOT / 'pokemon_game/exploration_reward.py', ROOT / 'pokemon_game/reward_features.py',
            ROOT / 'pokemon_game/adaptive_curriculum.py', ROOT / 'pokemon_game/battle_handoff.py',
            ROOT / 'pokemon_game/battle_env.py', ROOT / 'pokemon_game/controlled_milestones.py',
            ROOT / 'pokemon_game/curriculum_experiment.py', ROOT / 'v2/red_gym_env_v2.py',
            ROOT / 'v2/global_map.py', ROOT / 'v2/map_data.json',
            ROOT / 'pokemon_rag/data/pret-pokered/processed/lookups.json')},
        'counterfactuals': {'original': '0.0125 per new base seen_coords key; original stuck term reported separately',
            'current': '0.025 per new map/coordinate/quantized-screen key, only on movement, at most four per coordinate per episode',
            'tile': '0.025 per first map/local-coordinate visited per episode, movement only; start tile seeded'},
        'limitations': ['Retrospective reward sums do not predict policy behavior after retraining.',
            'Observed coordinates and screens are per world transition, not every emulator frame.',
            'Wall-clock limit can leave later horizons incomplete.',
            'One stochastic seed is illustrative, not an independent success-rate estimate.']}
    (output / 'protocol.json').write_text(json.dumps(meta, indent=2) + '\n')
    sys.path.insert(0, str(ROOT / 'v2'))
    os.chdir(ROOT / 'v2')
    maps = {int(x['id']): x for x in json.loads((ROOT / 'v2/map_data.json').read_text())['regions']}
    lookups = load_lookups(ROOT / 'pokemon_rag/data/pret-pokered/processed/lookups.json')
    models = {name: PPO.load(str(path), device='cpu') for name, path in checkpoints.items()}
    contexts, streams = [], []
    stop_requested = False

    def request_stop(signum, frame):
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGTERM, request_stop)

    def save_summary(reason):
        report = {'status': reason, 'elapsed_wall_seconds': time.monotonic() - started,
            'sampled_cpu_package_c': temperature_c(), 'trajectories': [{'checkpoint': c.name, 'save': c.save,
                'mode': 'deterministic' if c.deterministic else 'stochastic', 'seed': c.seed,
                'completed_steps': c.steps, 'horizons': c.summaries, 'partial': c.summary()} for c in contexts]}
        temporary = output / 'summary.tmp'
        temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
        os.replace(temporary, output / 'summary.json')
        for _, stream in streams:
            stream.flush()

    try:
        for name, model in models.items():
            for state in states:
                for eval_mode in args.modes:
                    config = {'headless': True, 'save_final_state': False, 'early_stop': False, 'action_freq': 24,
                        'init_state': str(ROOT / state['path']), 'max_steps': 5000, 'print_rewards': False,
                        'save_video': False, 'fast_video': True, 'session_path': output / 'sessions',
                        'gb_path': str(rom), 'debug': False, 'reward_scale': 0.5, 'explore_weight': 0,
                        'rewards': {'level': True, 'opponent_level': True, 'death_penalty': True}}
                    config['session_path'].mkdir(exist_ok=True)
                    env = make_env(config, output / 'archive', 'initial', battle_handoff=True, reward_features=True)()
                    path = output / f'{name}--{state["id"]}--{eval_mode}.jsonl.gz'
                    stream = gzip.open(path, 'xt', encoding='utf-8')
                    streams.append((env, stream))
                    contexts.append(Trajectory(name, state['id'], eval_mode == 'deterministic', model, env, stream,
                                               lookups, maps, args.seed))
        last_save = time.monotonic()
        while not stop_requested and time.monotonic() - started < args.max_wall_seconds:
            active = [item for item in contexts if item.steps < args.max_transitions and not item.error]
            if not active:
                break
            for item in active:
                if stop_requested or time.monotonic() - started >= args.max_wall_seconds:
                    break
                try:
                    item.advance()
                except Exception as exc:
                    item.error = f'{type(exc).__name__}: {exc}'
                    append(item.stream, {'event': 'evaluation_error', 'world_step': item.steps,
                                         'episode': item.episode, 'error': item.error})
            if time.monotonic() - last_save >= 15:
                save_summary('running')
                last_save = time.monotonic()
            if min(item.steps for item in contexts) in HORIZONS:
                print('[Trace] completed at least', min(item.steps for item in contexts),
                      'transitions per trajectory.', flush=True)
        reason = ('stopped' if stop_requested else 'errors' if any(c.error for c in contexts)
                  else 'complete' if all(c.steps >= args.max_transitions for c in contexts) else 'wall_time_limit')
        save_summary(reason)
        print('[Trace] Completed steps:', [(c.name, c.save, c.deterministic, c.steps) for c in contexts], flush=True)
    finally:
        for env, stream in streams:
            stream.close()
            env.close()


if __name__ == '__main__':
    main()
