"""Versioned, fixed-save evaluation with explicit evidence and failure outcomes."""
import argparse
import hashlib
import json
import os
import resource
import sys
import time
from collections import Counter
from pathlib import Path

os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'

from pokemon_game.adaptive_curriculum import progress_info, state_info
from pokemon_game.battle_handoff import party_experience
from pokemon_game.controlled_milestones import MilestoneTracker, VERSION as MILESTONE_VERSION
from pokemon_game.curriculum_experiment import ROOT, digest, make_env
from pokemon_game.state_encoder import BADGES, encode_state, load_lookups

VERSION = 'controlled-scorecard-v3'


def event_changes(before, after):
    """List raw rising/falling bit indexes without assigning story meaning."""
    if len(before) != len(after):
        raise ValueError('Event flag blocks have different lengths')
    rising, falling = [], []
    for offset, (a, b) in enumerate(zip(before, after)):
        for bit in range(8):
            index = offset * 8 + bit
            if not (a & (1 << bit)) and b & (1 << bit):
                rising.append(index)
            if a & (1 << bit) and not (b & (1 << bit)):
                falling.append(index)
    return {'rising_bit_indices': rising, 'falling_bit_indices': falling}


def temperature_c():
    for label in Path('/sys/class/hwmon').glob('hwmon*/temp*_label'):
        try:
            if label.read_text().strip() == 'Package id 0':
                return int(label.with_name(label.name.replace('_label', '_input')).read_text()) / 1000
        except (OSError, ValueError):
            continue
    return None


def evaluate(model, env, max_steps, lookups, state_reader=None):
    """Measure one deterministic episode; never convert battle 'ended' into a win."""
    state_reader = state_reader or encode_state
    start_wall, start_cpu = time.perf_counter(), time.process_time()
    obs, _ = env.reset()
    memory = env.unwrapped.pyboy.memory
    start, start_progress = state_reader(memory, lookups), progress_info(memory)
    initial_badge_bits = int(memory[BADGES])
    milestones = MilestoneTracker(memory, lookups)
    initial_party_xp = party_experience(memory)
    initial_mode = state_info(memory)['mode']
    visited, battle_records, samples = [start['map_id']], [], []
    positions = [(start['map_id'], start['x'], start['y'])]
    position_counts = Counter(positions)
    alternating_run, longest_alternating_run, stationary_transitions = 1, 0, 0
    actions, total_reward, frames, battle_frames = Counter(), 0.0, 0, 0
    battle_mode_policy_transitions = 0
    terminated = truncated = False
    error = None
    last_info = {}
    t = temperature_c()
    if t is not None:
        samples.append(t)
    for step in range(1, max_steps + 1):
        try:
            before = state_info(memory)
            action, _ = model.predict(obs, deterministic=True)
            action = int(action)
            obs, reward, terminated, truncated, info = env.step(action)
            last_info = info
        except Exception as exc:
            error = f'{type(exc).__name__}: {exc}'
            break
        actions[action] += 1
        battle_mode_policy_transitions += before['mode'] != 'overworld'
        total_reward += float(reward)
        frames += int(env.unwrapped.act_freq)
        try:
            after = state_info(memory)
        except ValueError as exc:
            error = f'{type(exc).__name__}: {exc}'
            break
        milestones.observe(memory, step)
        if after['map_id'] not in visited:
            visited.append(after['map_id'])
        position = (after['map_id'], after['x'], after['y'])
        stationary_transitions += position == positions[-1]
        positions.append(position)
        position_counts[position] += 1
        if len(positions) >= 3 and positions[-1] == positions[-3] and positions[-1] != positions[-2]:
            alternating_run = max(3, alternating_run + 1)
            longest_alternating_run = max(longest_alternating_run, alternating_run)
        else:
            alternating_run = 2 if positions[-1] != positions[-2] else 1
        battle = info.get('battle_handoff')
        if battle is not None:
            battle_frames += int(battle.get('frames', 0))
            battle_records.append({'world_transition': step, 'before_mode': before['mode'],
                'after_mode': after['mode'], 'handoff_outcome': battle.get('outcome'),
                'experience_events': battle.get('experience_events', []),
                'battle_frames': battle.get('frames', 0), 'verified_victory': None,
                'verified_defeat': True if after['mode'] == 'lost_battle' else None})
        elif before['mode'] != after['mode'] and (before['mode'] != 'overworld' or after['mode'] != 'overworld'):
            battle_records.append({'world_transition': step, 'before_mode': before['mode'],
                'after_mode': after['mode'], 'handoff_outcome': None, 'battle_frames': 0,
                'verified_victory': None, 'verified_defeat': True if after['mode'] == 'lost_battle' else None})
        if step % 25 == 0:
            t = temperature_c()
            if t is not None:
                samples.append(t)
        if terminated or truncated:
            break
    try:
        final = state_reader(memory, lookups)
        final_mode = state_info(memory)['mode']
        final_progress = progress_info(memory)
        final_party_xp = None if final.get('party_data_incomplete') else party_experience(memory)
    except ValueError as exc:
        error = error or f'{type(exc).__name__}: {exc}'
        final, final_mode, final_progress, final_party_xp = None, 'unknown', None, None
    start_badges = int(start['badges'])
    final_badges = int(final['badges']) if final else None
    final_badge_bits = int(memory[BADGES]) if final else None
    milestone_results = milestones.results()
    verified_milestones = [item for item in milestone_results if item['newly_achieved'] is True]
    comparable_party = (final_party_xp is not None and len(initial_party_xp) == len(final_party_xp)
                        and all(a['identity'] == b['identity'] for a, b in zip(initial_party_xp, final_party_xp)))
    truncation_reason = None
    if truncated:
        outcome = last_info.get('battle_handoff', {}).get('outcome')
        if outcome and outcome != 'ended':
            truncation_reason = f'battle_handoff:{outcome}'
        elif getattr(env.unwrapped, 'step_count', 0) >= getattr(env.unwrapped, 'max_steps', float('inf')):
            truncation_reason = 'environment_episode_limit'
        else:
            truncation_reason = 'environment_unspecified'
    return {'initial_state': start, 'initial_mode': initial_mode, 'final_state': final,
        'final_mode': final_mode, 'world_policy_transitions': sum(actions.values()),
        'policy_transitions_started_in_battle_mode': battle_mode_policy_transitions,
        'world_action_frames': frames, 'battle_controller_frames': battle_frames,
        'accounted_emulator_frames': frames + battle_frames, 'reset_frames_included': False,
        'actions': dict(actions), 'visited_map_ids': visited, 'total_reward': total_reward,
        'unique_map_positions': len(position_counts),
        'most_visited_positions': [{'map_id': key[0], 'x': key[1], 'y': key[2], 'observations': count}
                                   for key, count in position_counts.most_common(10)],
        'stationary_world_transitions': stationary_transitions,
        'longest_alternating_two_position_observations': longest_alternating_run,
        'raw_event_flag_base_address': '0xD747',
        'raw_event_bit_changes': event_changes(start_progress['event_flags'], final_progress['event_flags']) if final_progress else None,
        'named_event_flags_initial': start['completed_events'], 'named_event_flags_final': final['completed_events'] if final else None,
        'verified_story_milestones': verified_milestones, 'badge_count_initial': start_badges, 'badge_count_final': final_badges,
        'milestone_predicate_version': MILESTONE_VERSION, 'milestones': milestone_results,
        'badge_count_delta': final_badges - start_badges if final_badges is not None else None,
        'badge_bits_initial': initial_badge_bits, 'badge_bits_final': final_badge_bits,
        'badge_bits_gained': (final_badge_bits & ~initial_badge_bits) if final_badge_bits is not None else None,
        'badge_bits_lost': (initial_badge_bits & ~final_badge_bits) if final_badge_bits is not None else None,
        'battle_records': battle_records, 'battle_outcome_counts': dict(Counter(
            str(row['handoff_outcome'] or f"mode:{row['after_mode']}") for row in battle_records)),
        'party_experience_initial': initial_party_xp, 'party_experience_final': final_party_xp,
        'party_experience_deltas': [b['experience'] - a['experience'] for a, b in zip(initial_party_xp, final_party_xp)]
                                  if comparable_party else None,
        'experience_gained_in_reported_battle_events': sum(event.get('experience_gained', 0)
            for row in battle_records for event in row.get('experience_events', [])),
        'terminated': bool(terminated), 'truncated': bool(truncated), 'truncation_reason': truncation_reason,
        'error': error, 'frame_accounting_complete': error is None,
        'external_step_limit_reached': not error and not terminated and not truncated and sum(actions.values()) == max_steps,
        'wall_seconds': time.perf_counter() - start_wall, 'cpu_seconds': time.process_time() - start_cpu,
        'process_max_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        'sampled_cpu_package_temperature_c': samples,
        'limitations': ['Named event flags are decoded RAM indicators; story milestones require independent verification.',
                        'Battle ended alone does not prove victory.',
                        'Repeated coordinates may include menus or dialogue; they do not prove behavioral stagnation.',
                        'Package temperatures are intermittent samples and cannot exclude higher peaks.',
                        'Per-process peak RSS is cumulative across evaluations in this process.']}


def validate_inputs(manifest, rom, root=ROOT):
    if digest(rom) != manifest['rom_sha256']:
        raise ValueError('ROM SHA-256 does not match state manifest')
    for state in manifest['states']:
        path = root / state['path']
        if digest(path) != state['sha256']:
            raise ValueError(f"State SHA-256 mismatch: {state['id']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, default=ROOT / 'research/controlled_experiments/states-v1.json')
    parser.add_argument('--rom', type=Path, default=ROOT / 'PokemonRed.gb')
    parser.add_argument('--max-steps', type=int, default=300)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--battle-handoff', action='store_true')
    parser.add_argument('--reward-features', action='store_true')
    args = parser.parse_args()
    if args.max_steps < 1 or (args.reward_features and not args.battle_handoff):
        parser.error('Positive max-steps required; reward features require battle handoff')
    out, rom, checkpoint = args.output.resolve(), args.rom.resolve(strict=True), args.checkpoint.resolve(strict=True)
    manifest_path = args.manifest.resolve(strict=True)
    manifest = json.loads(manifest_path.read_text())
    validate_inputs(manifest, rom)
    if out.exists():
        raise FileExistsError(out)
    import torch
    import importlib.metadata
    from stable_baselines3 import PPO
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    out.mkdir(parents=True)
    sessions = out / 'sessions'
    sessions.mkdir()
    lookups = load_lookups(ROOT / 'pokemon_rag/data/pret-pokered/processed/lookups.json')
    config = {'headless': True, 'save_final_state': False, 'early_stop': False, 'action_freq': 24,
        'max_steps': args.max_steps, 'print_rewards': False, 'save_video': False, 'fast_video': True,
        'session_path': sessions, 'gb_path': str(rom), 'debug': False, 'reward_scale': 0.5,
        'explore_weight': 0 if args.reward_features else 0.25,
        'rewards': {'level': True, 'opponent_level': True, 'death_penalty': True}}
    model = PPO.load(str(checkpoint), device='cpu')
    sys.path.insert(0, str(ROOT / 'v2'))
    os.chdir(ROOT / 'v2')
    results = []
    for state in manifest['states']:
        env = make_env({**config, 'init_state': str(ROOT / state['path'])}, out / 'archive', 'initial',
                       battle_handoff=args.battle_handoff, reward_features=args.reward_features)()
        try:
            row = evaluate(model, env, args.max_steps, lookups)
            if row['initial_state']['map_id'] != state['expected_map_id'] or row['initial_mode'] != state['expected_mode']:
                raise ValueError(f"Unexpected initial location/mode: {state['id']}")
            results.append({'save_id': state['id'], 'save_sha256': state['sha256'], **row})
        finally:
            env.close()
    sources = [Path(__file__), ROOT / 'pokemon_game/curriculum_experiment.py',
               ROOT / 'pokemon_game/adaptive_curriculum.py', ROOT / 'pokemon_game/state_encoder.py',
               ROOT / 'pokemon_game/battle_handoff.py', ROOT / 'pokemon_game/battle_env.py',
               ROOT / 'pokemon_game/reward_features.py', ROOT / 'pokemon_game/controlled_milestones.py',
               ROOT / 'v2/red_gym_env_v2.py',
               ROOT / 'pokemon_rag/data/pret-pokered/processed/lookups.json']
    result = {'version': VERSION, 'checkpoint_sha256': digest(checkpoint),
        'state_manifest_sha256': digest(manifest_path), 'rom_sha256': digest(rom),
        'scorecard_source_sha256': digest(Path(__file__)), 'deterministic': True, 'seed': args.seed,
        'source_sha256': {str(path.relative_to(ROOT)): digest(path) for path in sources},
        'dependencies': {name: importlib.metadata.version(name)
                         for name in ('stable-baselines3', 'gymnasium', 'pyboy', 'torch')},
        'max_world_steps': args.max_steps, 'battle_handoff': args.battle_handoff,
        'reward_features': args.reward_features, 'results': results}
    (out / 'scorecard.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(f'Wrote {len(results)} fixed-save episodes to {out / "scorecard.json"}', flush=True)


if __name__ == '__main__':
    main()
