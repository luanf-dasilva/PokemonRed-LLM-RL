"""Approximate continuation of an adaptive PPO run from a saved checkpoint."""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv

from pokemon_game.adaptive_curriculum import SnapshotArchive, role_for_worker
from pokemon_game.curriculum_experiment import ROOT, Recorder, digest, make_env


def restore_archive(original, destination, checkpoint_rollout):
    """Copy the last published archive at or before the checkpoint, verifying hashes."""
    original, destination = Path(original), Path(destination)
    selected = None
    for line in (original / 'training.jsonl').read_text().splitlines():
        row = json.loads(line)
        if row['rollout'] <= checkpoint_rollout and row.get('published'):
            selected = row['published']
    if selected is None:
        raise ValueError('No published curriculum archive at the checkpoint')
    destination.mkdir(parents=True, exist_ok=False)
    for role in ('best', 'worst'):
        entry = selected['states'][role]
        name = entry['filename']
        if Path(name).name != name:
            raise ValueError('Invalid snapshot filename')
        data = (original / 'archive' / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != entry['sha256']:
            raise ValueError(f'Archive checksum mismatch for {role}')
        (destination / name).write_bytes(data)
    (destination / 'current.json').write_text(json.dumps(selected, indent=2) + '\n')
    return selected


def run(args):
    original, checkpoint, output = args.original.resolve(strict=True), args.checkpoint.resolve(strict=True), args.output.resolve()
    start, rom = args.start_state.resolve(strict=True), args.rom.resolve(strict=True)
    eval_states = [('initial', start)] + [(f'heldout_{i}', p.resolve(strict=True)) for i, p in enumerate(args.eval_state, 1)]
    if output.exists():
        raise FileExistsError(f'Choose a new output directory: {output}')
    if args.workers < 4 or args.workers % 4 or args.checkpoint_every < 1 or args.eval_every < 1:
        raise ValueError('Workers must be a positive multiple of four and intervals must be positive')
    original_protocol = json.loads((original / 'protocol.json').read_text())
    if (original_protocol['condition'] != 'adaptive' or original_protocol['goal_map_id'] is not None
            or not original_protocol['battle_handoff'] or original_protocol['rom_sha256'] != digest(rom)
            or original_protocol['initial_sha256'] != digest(start)):
        raise ValueError('Original protocol is incompatible with this continuation')
    if checkpoint.parent != original or not checkpoint.name.startswith('ppo-rollout-') or checkpoint.suffix != '.zip':
        raise ValueError('Expected an original-run PPO rollout checkpoint')
    checkpoint_rollout = int(checkpoint.stem.removeprefix('ppo-rollout-'))
    expected_steps = checkpoint_rollout * original_protocol['workers'] * original_protocol['rollout_steps']
    torch.set_num_threads(1)
    model = PPO.load(str(checkpoint), device='cpu')
    if model.num_timesteps != expected_steps or model.n_steps != original_protocol['rollout_steps']:
        raise ValueError('Checkpoint counters do not match the original protocol')
    remaining = args.target_timesteps - model.num_timesteps
    rollout_size = args.workers * model.n_steps
    if remaining <= 0 or remaining % rollout_size or rollout_size % model.batch_size:
        raise ValueError('Remaining target must be a positive whole number of compatible rollouts')
    output.mkdir(parents=True)
    restored = restore_archive(original, output / 'archive', checkpoint_rollout)
    archive = SnapshotArchive(output / 'archive', overworld_only=True)
    started = time.perf_counter()
    config = {'headless': True, 'save_final_state': False, 'early_stop': False, 'action_freq': 24,
              'init_state': str(start), 'max_steps': original_protocol['episode_limit'], 'print_rewards': False,
              'save_video': False, 'fast_video': True, 'session_path': output / 'sessions', 'gb_path': str(rom),
              'debug': False, 'reward_scale': 0.5, 'explore_weight': 0.25, 'rewards': original_protocol['base_rewards']}
    config['session_path'].mkdir()
    roles = [role_for_worker(i, args.workers) for i in range(args.workers)]
    protocol = {'kind': 'approximate_continuation', 'original_output': str(original),
                'checkpoint': str(checkpoint), 'checkpoint_sha256': digest(checkpoint),
                'checkpoint_timesteps': model.num_timesteps, 'checkpoint_rollout': checkpoint_rollout,
                'restored_archive_rollout': restored['rollout'], 'target_timesteps': args.target_timesteps,
                'remaining_timesteps': remaining, 'workers': args.workers, 'roles': roles,
                'rollout_steps': model.n_steps, 'batch_size': model.batch_size,
                'limitations': ['worker count changed', 'emulators and partial episodes reset',
                                'RNG state and unsaved rollouts are not restored',
                                'monitor counters and wall time restart', 'battle controller code has changed'],
                'rom_sha256': digest(rom), 'initial_sha256': digest(start)}
    (output / 'protocol.json').write_text(json.dumps(protocol, indent=2) + '\n')
    sys.path.insert(0, str(ROOT / 'v2'))
    os.chdir(ROOT / 'v2')
    env = None
    eval_envs = []
    try:
        env = SubprocVecEnv([make_env(config, archive.directory, role, battle_handoff=True) for role in roles],
                            start_method='forkserver')
        # Loading with the new VecEnv recreates the rollout buffer for its worker
        # count; set_env() alone requires the original number of environments.
        model = PPO.load(str(checkpoint), env=env, device='cpu', force_reset=True)
        if model.num_timesteps != expected_steps:
            raise ValueError('Checkpoint timestep changed during environment attachment')
        for label, path in eval_states:
            eval_config = {**config, 'init_state': str(path)}
            eval_envs.append((label, make_env(eval_config, archive.directory, 'initial', battle_handoff=True)()))
        recorder = Recorder(output, archive, 'adaptive', eval_envs, config['max_steps'], args.eval_every,
                            started, checkpoint_every=args.checkpoint_every)
        print(f'[Resume] Loaded {model.num_timesteps:,} transitions; target {args.target_timesteps:,}; '
              f'{args.workers} workers. Approximate continuation.', flush=True)
        model.learn(total_timesteps=remaining, callback=recorder, reset_num_timesteps=False)
        model.save(str(output / 'final_model'))
        (output / 'complete.json').write_text(json.dumps({'timesteps': model.num_timesteps,
            'wall_seconds': time.perf_counter() - started}, indent=2) + '\n')
    finally:
        for _, eval_env in eval_envs:
            eval_env.close()
        if env is not None:
            env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--original', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--start-state', type=Path, required=True)
    parser.add_argument('--rom', type=Path, default=ROOT / 'PokemonRed.gb')
    parser.add_argument('--eval-state', type=Path, action='append', default=[])
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--target-timesteps', type=int, default=50003968)
    parser.add_argument('--checkpoint-every', type=int, default=25)
    parser.add_argument('--eval-every', type=int, default=25)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
