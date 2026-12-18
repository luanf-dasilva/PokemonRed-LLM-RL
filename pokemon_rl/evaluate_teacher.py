"""Evaluate an SB3 checkpoint on fixed saves with the curriculum wrappers."""
import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'

import torch
from stable_baselines3 import PPO

from pokemon_game.adaptive_curriculum import progress_info, state_info
from pokemon_game.curriculum_experiment import ROOT, digest, make_env


def evaluate(model, env, max_steps, names, milestones, teacher=None):
    observation, _ = env.reset()
    memory = env.unwrapped.pyboy.memory
    start = progress_info(memory)
    start_position = state_info(memory)
    visited = []
    actions, battles = Counter(), Counter()
    battle_frames = experience = 0
    agreeing_actions = 0
    total_reward = base_reward = 0.0
    started = time.perf_counter()
    info, terminated, truncated = {}, False, False
    for _ in range(max_steps):
        map_id = int(memory[0xD35E])
        if map_id not in visited:
            visited.append(map_id)
        action, _ = model.predict(observation, deterministic=True)
        action = int(action)
        if teacher is not None:
            teacher_action, _ = teacher.predict(observation, deterministic=True)
            agreeing_actions += int(action == int(teacher_action))
        actions[action] += 1
        observation, reward, terminated, truncated, info = env.step(action)
        total_reward += float(reward)
        base_reward += float(info.get('reward_features', {}).get('base_reward', reward))
        battle = info.get('battle_handoff')
        if battle:
            battles[battle['outcome']] += 1
            battle_frames += battle['frames']
            experience += sum(event['experience_gained'] for event in battle['experience_events'])
        if terminated or truncated:
            break
    final = progress_info(memory)
    end_position = state_info(memory)
    if end_position['map_id'] not in visited:
        visited.append(end_position['map_id'])
    reached = [name for name in milestones if name in {names.get(m) for m in visited}]
    steps = sum(actions.values())
    return {'steps': steps, 'start': start_position, 'final': end_position,
            'visited_maps': [{'id': m, 'name': names.get(m, 'UNKNOWN')} for m in visited],
            'furthest_listed_early_milestone': reached[-1] if reached else None,
            'raw_event_flags_gained': sum((b & ~a).bit_count() for a, b in zip(start['event_flags'], final['event_flags'])),
            'raw_event_flags_lost': sum((a & ~b).bit_count() for a, b in zip(start['event_flags'], final['event_flags'])),
            'badges_before': start['badges'], 'badges_after': final['badges'],
            'party_levels_before': start['party_levels'], 'party_levels_after': final['party_levels'],
            'battle_experience_gained': experience, 'battle_outcomes': dict(battles),
            'agent_action_counts': dict(actions), 'agent_frames': steps * env.unwrapped.act_freq,
            'teacher_action_agreement': agreeing_actions / steps if teacher is not None else None,
            'battle_controller_frames': battle_frames, 'accounted_emulator_frames': steps * env.unwrapped.act_freq + battle_frames,
            'return_including_optional_features': total_reward, 'base_reward': base_reward,
            'terminated': terminated, 'truncated': truncated, 'wall_seconds': time.perf_counter() - started}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--teacher-checkpoint', type=Path, help='Measure agreement on each evaluated state')
    parser.add_argument('--start-state', type=Path, action='append', required=True)
    parser.add_argument('--rom', type=Path, default=ROOT / 'PokemonRed.gb')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--max-steps', type=int, default=300)
    parser.add_argument('--battle-handoff', action='store_true')
    parser.add_argument('--reward-features', action='store_true')
    args = parser.parse_args()
    if args.max_steps < 1 or (args.reward_features and not args.battle_handoff):
        parser.error('max-steps must be positive; reward features require battle handoff')
    checkpoint, rom = args.checkpoint.resolve(strict=True), args.rom.resolve(strict=True)
    states = [p.resolve(strict=True) for p in args.start_state]
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    sessions = output / 'sessions'
    sessions.mkdir()
    maps = json.loads((ROOT / 'pokemon_rag/data/pret-pokered/processed/lookups.json').read_text())['maps']
    names = {item['id']: name for name, item in maps.items()}
    milestones = ['PALLET_TOWN', 'ROUTE_1', 'VIRIDIAN_CITY', 'ROUTE_2', 'VIRIDIAN_FOREST', 'PEWTER_CITY']
    config = {'headless': True, 'save_final_state': False, 'early_stop': False, 'action_freq': 24,
              'max_steps': args.max_steps, 'print_rewards': False, 'save_video': False, 'fast_video': True,
              'session_path': sessions, 'gb_path': str(rom), 'debug': False, 'reward_scale': 0.5,
              'explore_weight': 0 if args.reward_features else 0.25,
              'rewards': {'level': True, 'opponent_level': True, 'death_penalty': True}}
    torch.set_num_threads(1)
    model = PPO.load(str(checkpoint), device='cpu')
    teacher_path = args.teacher_checkpoint.resolve(strict=True) if args.teacher_checkpoint else None
    teacher = PPO.load(str(teacher_path), device='cpu') if teacher_path else None
    if teacher is not None:
        from pokemon_game.demonstrations.teacher_training import validate_policy_spaces
        validate_policy_spaces(teacher, model)
    sys.path.insert(0, str(ROOT / 'v2'))
    os.chdir(ROOT / 'v2')
    results = []
    for state in states:
        env = make_env({**config, 'init_state': str(state)}, output / 'archive', 'initial',
                       battle_handoff=args.battle_handoff, reward_features=args.reward_features)()
        try:
            result = evaluate(model, env, args.max_steps, names, milestones, teacher)
            results.append({'save': state.name, 'save_sha256': digest(state), **result})
        finally:
            env.close()
    report = {'checkpoint': checkpoint.name, 'checkpoint_sha256': digest(checkpoint),
              'teacher_checkpoint': teacher_path.name if teacher_path else None,
              'teacher_checkpoint_sha256': digest(teacher_path) if teacher_path else None,
              'rom_sha256': digest(rom), 'deterministic': True, 'max_steps': args.max_steps,
              'battle_handoff': args.battle_handoff, 'reward_features': args.reward_features,
              'limitations': ['Raw event flag changes are not verified story events.',
                              'Milestones cover only the listed early route and are not a general map ordering.',
                              'Frame counts exclude reset and evaluation setup.',
                              'A single deterministic rollout per save is not a success-rate estimate.'],
              'results': results}
    (output / 'evaluation.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
