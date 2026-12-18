"""Independent opt-in spatial PPO experiment; does not alter other runners."""
import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import sys
import time

import torch
import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import SubprocVecEnv

from pokemon_game.adaptive_curriculum import SnapshotArchive, role_for_worker
from pokemon_game.spatial_exploration_v4 import PersistentSpatialReward, SnapshotBoundSpatialStarts, SpatialConfig

ROOT = Path(__file__).resolve().parent.parent
IDENTITY_KEYS = ('workers', 'n_steps', 'batch_size', 'seed', 'max_steps', 'device', 'rom_sha256', 'initial_sha256', 'spatial_config', 'source_sha256', 'dependencies')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def append(path, row):
    with Path(path).open('a', encoding='utf-8') as out:
        out.write(json.dumps(row, allow_nan=False) + '\n')


def make_env(config, archive_dir, role, spatial_config, worker):
    def create():
        from red_gym_env_v2 import RedGymEnv
        from pokemon_game.battle_handoff import WildBattleHandoff
        env = RedGymEnv(config)
        env.pyboy.set_emulation_speed(0)
        env = WildBattleHandoff(env)
        env = PersistentSpatialReward(env, spatial_config, worker_id=worker)
        return SnapshotBoundSpatialStarts(env, config['init_state'], archive_dir, role)
    return create


def archive_files(archive):
    current = archive.directory / 'current.json'
    if not current.exists(): return []
    manifest = json.loads(current.read_text())
    names = []
    for role in ('best', 'worst'):
        entry = manifest['states'][role]
        name = entry['filename']
        if not isinstance(name, str) or Path(name).name != name or sha(archive.directory / name) != entry['sha256']:
            raise ValueError('Invalid adaptive snapshot archive')
        names.append(name)
    return ['current.json', *sorted(set(names))]


def write_checkpoint(model, env, archive, output, rollout, protocol):
    dest = output / f'checkpoint-{rollout:06d}'
    temp = output / f'.checkpoint-{rollout:06d}.tmp'
    if dest.exists() or temp.exists(): raise FileExistsError('Checkpoint path already exists')
    temp.mkdir()
    model.save(str(temp / 'model.zip'))
    workers = env.env_method('export_worker_memory')
    if len(workers) != protocol['workers']: raise ValueError('Worker count mismatch')
    for i, memory in enumerate(workers):
        if memory['memory']['worker_id'] != i: raise ValueError('Worker identity mismatch')
        (temp / f'worker-{i:03}.json').write_text(json.dumps(memory, sort_keys=True, allow_nan=False) + '\n')
    names = archive_files(archive)
    (temp / 'archive').mkdir()
    for name in names: shutil.copyfile(archive.directory / name, temp / 'archive' / name)
    paths = [temp / 'model.zip', *(temp / f'worker-{i:03}.json' for i in range(len(workers))),
             *(temp / 'archive' / name for name in names)]
    manifest = {'version': 1, 'rollout': rollout, 'timesteps': model.num_timesteps,
        'identity': {k: protocol[k] for k in IDENTITY_KEYS},
        'files': {str(p.relative_to(temp)): sha(p) for p in paths},
        'limitations': 'Policy and worker counts saved together after PPO update. Emulator and RNG state are not checkpointed; restore starts new episodes.'}
    (temp / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    os.replace(temp, dest)
    return dest


def read_checkpoint(path, protocol):
    path = Path(path).resolve(strict=True)
    manifest = json.loads((path / 'manifest.json').read_text())
    identity = {k: protocol[k] for k in IDENTITY_KEYS}
    if manifest.get('version') != 1 or manifest.get('identity') != identity:
        raise ValueError('Checkpoint and requested run are incompatible')
    files = manifest.get('files', {})
    required = {'model.zip', *(f'worker-{i:03}.json' for i in range(protocol['workers']))}
    if not required.issubset(files): raise ValueError('Checkpoint misses policy or worker memory')
    for name, digest in files.items():
        p = Path(name)
        if p.is_absolute() or '..' in p.parts or sha(path / p) != digest:
            raise ValueError('Checkpoint path or hash mismatch')
    if any(name.startswith('archive/') for name in files) and 'archive/current.json' not in files:
        raise ValueError('Incomplete checkpoint archive')
    return path, manifest


class SpatialRecorder(BaseCallback):
    def __init__(self, output, archive, protocol, rollout=0):
        super().__init__()
        self.output, self.archive, self.protocol, self.rollouts = output, archive, protocol, rollout
        self.candidates, self.cycles = [], Counter()
        self.observed_positions = set()
        self.start = time.monotonic()

    def _on_rollout_start(self):
        if self.rollouts and self.rollouts % self.protocol['checkpoint_every'] == 0:
            write_checkpoint(self.model, self.training_env, self.archive, self.output, self.rollouts, self.protocol)

    def _on_step(self):
        for worker, info in enumerate(self.locals['infos']):
            candidate = info.get('curriculum_episode')
            if candidate is not None: self.candidates.append(candidate)
            d = info['persistent_spatial']
            if d['position'] is not None:
                key = (worker, *d['position'])
                if key not in self.observed_positions:
                    self.observed_positions.add(key)
                    append(self.output / 'locations.jsonl', {'timesteps': self.num_timesteps, 'worker': worker,
                        'position': d['position'], 'projected_world_position': d['projected_world_position']})
            if d['cycle']:
                cycle = d['cycle']
                self.cycles[(cycle['length'], len(cycle['maps']) > 1)] += 1
                append(self.output / 'cycles.jsonl', {'timesteps': self.num_timesteps, 'worker': worker, **cycle})
        return True

    def _on_rollout_end(self):
        self.rollouts += 1
        published = self.archive.publish(self.candidates, self.rollouts)
        self.candidates = []
        memories = self.training_env.env_method('export_worker_memory')
        tiles, maps, edges = set(), set(), set()
        for item in memories:
            m = item['memory']
            tiles.update(tuple(p) for p in m['run_tiles']); maps.update(m['run_maps'])
            edges.update(tuple(sorted((tuple(e[0]), tuple(e[1])))) for e in m['run_edges'])
        append(self.output / 'spatial_metrics.jsonl', {'rollout': self.rollouts, 'timesteps': self.num_timesteps,
            'elapsed_wall_seconds': time.monotonic() - self.start,
            'unique_tiles_all_workers': len(tiles), 'unique_maps_all_workers': len(maps), 'unique_edges_all_workers': len(edges),
            'worker_cumulative': [{'worker': x['memory']['worker_id'], **x['memory']['cumulative']} for x in memories],
            'cycle_closures_since_start': [{'length': n, 'cross_map': cross, 'count': count} for (n, cross), count in sorted(self.cycles.items())],
            'archive_rollout': published['rollout'] if published else None})
        print(f'Spatial rollout {self.rollouts}: {self.num_timesteps} transitions, {len(tiles)} tiles, {len(maps)} maps, {len(edges)} observed edges', flush=True)

    def _on_training_end(self):
        write_checkpoint(self.model, self.training_env, self.archive, self.output, self.rollouts, self.protocol)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--start-state', type=Path, default=ROOT / 'init.state')
    p.add_argument('--rom', type=Path, default=ROOT / 'PokemonRed.gb')
    p.add_argument('--initialize', type=Path, help='Optional pretrained PPO checkpoint (weights only)')
    p.add_argument('--resume', type=Path, help='A complete spatial checkpoint directory')
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--n-steps', type=int, default=512)
    p.add_argument('--batch-size', type=int, default=512)
    p.add_argument('--rollouts', type=int, default=245, help='Total rollout target, including restored rollouts')
    p.add_argument('--max-steps', type=int, default=300)
    p.add_argument('--checkpoint-every', type=int, default=25)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    p.add_argument('--config', type=Path, default=ROOT/'configs/persistent_spatial_v1.yaml')
    p.add_argument('--decay-exponent', type=float, choices=(.5, .75, 1.), help='Override config exponent')
    args = p.parse_args()
    if args.workers < 4 or args.workers % 4 or args.n_steps < 2 or args.batch_size < 2 or (args.workers * args.n_steps) % args.batch_size or min(args.rollouts, args.max_steps, args.checkpoint_every) < 1:
        p.error('Use a positive rollout configuration, workers divisible by four, and a divisible batch size')
    if args.resume and args.initialize: p.error('Choose initialization or resume, not both')
    if args.device == 'cuda' and not torch.cuda.is_available(): p.error('CUDA requested but unavailable')
    start, rom = args.start_state.resolve(strict=True), args.rom.resolve(strict=True)
    doc = yaml.safe_load(args.config.read_text())
    if not isinstance(doc, dict) or set(doc) != {'spatial'} or not isinstance(doc['spatial'], dict):
        p.error('Config must contain exactly one spatial mapping')
    values = dict(doc['spatial'])
    if args.decay_exponent is not None: values['decay_exponent'] = args.decay_exponent
    try:
        config = SpatialConfig(**values)
    except (TypeError, ValueError) as error:
        p.error(str(error))
    source_files = [Path(__file__).resolve(), ROOT/'pokemon_game/spatial_exploration_v4.py', ROOT/'pokemon_game/spatial_exploration_v3.py', ROOT/'pokemon_game/exploration_reward_v2.py', ROOT/'pokemon_game/exploration_curriculum_v2.py', ROOT/'pokemon_game/adaptive_curriculum.py', ROOT/'pokemon_game/battle_handoff.py', ROOT/'pokemon_game/battle_env.py', ROOT/'pokemon_game/emulator_simulator.py', ROOT/'pokemon_game/state_encoder.py', ROOT/'v2/red_gym_env_v2.py', ROOT/'v2/global_map.py', ROOT/'v2/map_data.json']
    protocol = {'version': 1, 'workers': args.workers, 'n_steps': args.n_steps, 'batch_size': args.batch_size,
        'seed': args.seed, 'rom_sha256': sha(rom), 'initial_sha256': sha(start),
        'spatial_config': asdict(config), 'source_sha256': {str(q.relative_to(ROOT)): sha(q) for q in source_files},
        'dependencies': {name: importlib.metadata.version(name) for name in ('stable-baselines3', 'gymnasium', 'torch', 'pyboy', 'numpy')},
        'initialization_sha256': sha(args.initialize.resolve(strict=True)) if args.initialize else None,
        'checkpoint_every': args.checkpoint_every, 'target_rollouts': args.rollouts, 'max_steps': args.max_steps,
        'device': args.device, 'visual_novelty': False,
        'restore_limit': 'Worker counts and policy restored; emulator episodes and RNG streams restart.'}
    resumed = read_checkpoint(args.resume, protocol) if args.resume else None
    previous_rollouts = resumed[1]['rollout'] if resumed else 0
    if previous_rollouts >= args.rollouts: p.error('Target rollouts must exceed restored rollouts')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / 'protocol.json').write_text(json.dumps(protocol, indent=2) + '\n')
    archive = SnapshotArchive(output / 'archive', overworld_only=True)
    if resumed:
        for name in resumed[1]['files']:
            if name.startswith('archive/'): shutil.copyfile(resumed[0] / name, archive.directory / Path(name).name)
        archive_files(archive)
    sessions = output / 'sessions'; sessions.mkdir()
    envconfig = {'headless': True, 'save_final_state': False, 'early_stop': False, 'action_freq': 24,
        'init_state': str(start), 'max_steps': args.max_steps, 'print_rewards': False, 'save_video': False,
        'fast_video': True, 'session_path': sessions, 'gb_path': str(rom), 'debug': False,
        'reward_scale': .5, 'explore_weight': 0,
        'rewards': {'level': True, 'opponent_level': True, 'death_penalty': True}}
    torch.set_num_threads(1)
    sys.path.insert(0, str(ROOT / 'v2')); os.chdir(ROOT / 'v2')
    env = SubprocVecEnv([make_env(envconfig, archive.directory, role_for_worker(i, args.workers), config, i)
                         for i in range(args.workers)], start_method='forkserver')
    try:
        if resumed:
            for i in range(args.workers):
                memory = json.loads((resumed[0] / f'worker-{i:03}.json').read_text())
                env.env_method('import_worker_memory', memory, indices=i)
            model = PPO.load(str(resumed[0] / 'model.zip'), env=env, device=args.device)
            if model.num_timesteps != resumed[1]['timesteps']: raise ValueError('PPO and manifest timesteps differ')
        else:
            model = PPO('MultiInputPolicy', env, n_steps=args.n_steps, batch_size=args.batch_size, n_epochs=1,
                        gamma=.997, learning_rate=.0003, ent_coef=.01, seed=args.seed, device=args.device, verbose=1)
            if args.initialize:
                initial = PPO.load(str(args.initialize.resolve(strict=True)), device=args.device)
                if initial.observation_space != model.observation_space or initial.action_space != model.action_space:
                    raise ValueError('Pretrained policy observation or action space mismatch')
                model.policy.load_state_dict(initial.policy.state_dict(), strict=True)
        recorder = SpatialRecorder(output, archive, protocol, previous_rollouts)
        model.learn(total_timesteps=(args.rollouts - previous_rollouts) * args.workers * args.n_steps,
                    callback=recorder, reset_num_timesteps=not bool(resumed))
    finally:
        env.close()


if __name__ == '__main__':
    main()
