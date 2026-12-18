"""Bounded, offline launcher for a frozen upstream Pokemon Red v2 environment."""
import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

UPSTREAM = '5fa47ef0575f35a22b1b50367b7f317bcf815747'
SOURCE_FILES = ('red_gym_env_v2.py', 'global_map.py', 'map_data.json', 'events.json', 'baseline_fast_v2.py')
ROOT = Path(__file__).resolve().parents[2]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2) + '\n')
    os.replace(temp, path)


def prepare(bundle, transitions=1000000, workers=8, device='cpu'):
    if workers < 1 or device not in ('cpu', 'cuda'):
        raise ValueError('Workers must be positive and device must be cpu or cuda')
    if transitions < 1:
        raise ValueError('Transition budget must be positive')
    bundle = bundle.resolve()
    bundle.mkdir(parents=True, exist_ok=False)
    source = bundle / 'upstream-v2'
    source.mkdir()
    hashes = {}
    for name in SOURCE_FILES:
        content = subprocess.run(['git', 'show', f'{UPSTREAM}:v2/{name}'], cwd=ROOT,
                                 check=True, capture_output=True).stdout
        (source / name).write_bytes(content)
        hashes[name] = sha(source / name)
    # Freeze the launcher too: edits in the shared tree must not change a queued run.
    (bundle / 'launcher.py').write_bytes(Path(__file__).read_bytes())
    packages = {}
    for package in ('stable-baselines3', 'gymnasium', 'pyboy', 'torch', 'numpy'):
        packages[package] = importlib.metadata.version(package)
    spec = {'upstream_commit': UPSTREAM, 'source_sha256': hashes,
            'launcher_sha256': sha(bundle / 'launcher.py'),
            'rom': str(ROOT / 'PokemonRed.gb'), 'rom_sha256': sha(ROOT / 'PokemonRed.gb'),
            'start_state': str(ROOT / 'init.state'), 'start_state_sha256': sha(ROOT / 'init.state'),
            'python': sys.version, 'packages': packages, 'seed': 0,
            'workers': workers, 'n_steps': 2560, 'requested_transitions': transitions,
            'actual_transitions': workers * 2560 * math.ceil(transitions / (workers * 2560)), 'device': device,
            'episode_limit': 163840, 'batch_size': 512, 'n_epochs': 1,
            'gamma': 0.997, 'ent_coef': 0.01, 'learning_rate': 0.0003,
            'differences_from_upstream_launcher': [
                f'{workers} workers instead of 64; PPO rollout size therefore changes.',
                'Run is bounded to the requested transition budget, rounded to full rollouts; upstream requests a much longer run.',
                f'{device} is selected explicitly; upstream uses the SB3 automatic device.',
                'Streaming wrapper and its external broadcast are omitted.',
                'Seed, checkpointing, final model saving, run metadata, and reward reporting are explicit.',
                'Runtime dependencies are the local installed versions, not verified upstream versions.']}
    write_json(bundle / 'protocol.json', spec)
    return spec


def validate(bundle):
    spec = json.loads((bundle / 'protocol.json').read_text())
    if spec['upstream_commit'] != UPSTREAM or sha(bundle / 'launcher.py') != spec['launcher_sha256']:
        raise ValueError('Frozen launcher or upstream revision mismatch')
    for name, expected in spec['source_sha256'].items():
        if sha(bundle / 'upstream-v2' / name) != expected:
            raise ValueError(f'Upstream source mismatch: {name}')
    for name in ('rom', 'start_state'):
        if sha(spec[name]) != spec[name + '_sha256']:
            raise ValueError(f'Input mismatch: {name}')
    for name, version in spec['packages'].items():
        if importlib.metadata.version(name) != version:
            raise ValueError(f'Dependency changed since preparation: {name}')
    return spec


def remaining_budget(target, checkpoint_steps, workers, rollout_steps):
    quantum = workers * rollout_steps
    if quantum <= 0 or checkpoint_steps < 0 or checkpoint_steps % quantum:
        raise ValueError('Checkpoint does not fall on a complete rollout boundary')
    if target <= checkpoint_steps or target % quantum:
        raise ValueError('Invalid target or checkpoint already at the target')
    return target - checkpoint_steps


def run(bundle, smoke=False, checkpoint=None):
    bundle = bundle.resolve()
    spec = validate(bundle)
    output = bundle / ('smoke' if smoke else 'run')
    output.mkdir(exist_ok=False)
    os.chdir(bundle / 'upstream-v2')
    sys.path.insert(0, str(bundle / 'upstream-v2'))
    import torch
    import gymnasium as gym
    import numpy as np
    from red_gym_env_v2 import RedGymEnv
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.vec_env import SubprocVecEnv
    from stable_baselines3.common.utils import set_random_seed
    torch.set_num_threads(1)
    if spec['device'] == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA was requested but is unavailable; refusing CPU fallback')
    workers, n_steps = (2, 64) if smoke else (spec['workers'], spec['n_steps'])
    total = workers * n_steps if smoke else spec['actual_transitions']
    if not smoke and total != workers * n_steps * math.ceil(spec['requested_transitions'] / (workers * n_steps)):
        raise ValueError('Transition schedule mismatch')
    config = {'headless': True, 'save_final_state': False, 'early_stop': False,
              'action_freq': 24, 'init_state': spec['start_state'], 'max_steps': spec['episode_limit'],
              'print_rewards': False, 'save_video': False, 'fast_video': True,
              'session_path': output, 'gb_path': spec['rom'], 'debug': False,
              'reward_scale': 0.5, 'explore_weight': 0.25}
    def native(value):
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, dict):
            return {key: native(item) for key, item in value.items()}
        if isinstance(value, (tuple, list)):
            return [native(item) for item in value]
        return value
    class ReportWrapper(gym.Wrapper):
        """Expose small snapshots; attach final statistics before VecEnv resets."""
        def report_snapshot(self):
            base = self.unwrapped
            return native({'agent_stats': base.agent_stats[-1] if base.agent_stats else None,
                           'reward_components': dict(base.progress_reward),
                           'step_count': base.step_count})
        def step(self, action):
            obs, reward, terminated, truncated, info = self.env.step(action)
            if terminated or truncated:
                info = dict(info)
                info['upstream_final_stats'] = self.report_snapshot()
            return obs, reward, terminated, truncated, info
    def make_env(rank):
        def initialize():
            env = Monitor(ReportWrapper(RedGymEnv(config)))
            env.reset(seed=spec['seed'] + rank)
            return env
        return initialize
    class Progress(BaseCallback):
        def __init__(self, initial_rollouts=0):
            super().__init__()
            self.rollouts = initial_rollouts
            self.rollout_returns = np.zeros(workers, dtype=np.float64)
            self.current_returns = np.zeros(workers, dtype=np.float64)
            self.completed_since_rollout = []
        def _on_step(self):
            rewards = np.asarray(self.locals['rewards'], dtype=np.float64)
            self.rollout_returns += rewards
            self.current_returns += rewards
            for rank, done in enumerate(self.locals['dones']):
                if done:
                    info = self.locals['infos'][rank]
                    episode = {'transitions': self.num_timesteps, 'worker': rank,
                               'return': float(self.current_returns[rank]),
                               'episode': info.get('episode'),
                               'final_stats': info.get('upstream_final_stats')}
                    with (output / 'episodes.jsonl').open('a') as stream:
                        stream.write(json.dumps(native(episode)) + '\n')
                    self.completed_since_rollout.append(float(self.current_returns[rank]))
                    self.current_returns[rank] = 0.0
            if not smoke and self.num_timesteps % 1024 == 0:
                write_json(output / 'heartbeat.json', {'transitions': self.num_timesteps,
                           'elapsed_wall_seconds': time.monotonic() - started})
            return True
        def _on_rollout_end(self):
            self.rollouts += 1
            snapshots = self.training_env.env_method('report_snapshot')
            record = {'rollout': self.rollouts, 'transitions': self.num_timesteps,
                      'elapsed_wall_seconds': time.monotonic() - started,
                      'rollout_return_mean_per_worker': float(np.mean(self.rollout_returns)),
                      'rollout_reward_mean_per_transition': float(np.mean(self.rollout_returns) / n_steps),
                      'current_episode_return_mean': float(np.mean(self.current_returns)),
                      'completed_episodes': len(self.completed_since_rollout),
                      'completed_episode_return_mean': float(np.mean(self.completed_since_rollout)) if self.completed_since_rollout else None,
                      'workers': snapshots}
            with (output / 'progress.jsonl').open('a') as stream:
                stream.write(json.dumps(native(record)) + '\n')
            self.logger.record('pokemon/rollout_return_mean_per_worker', record['rollout_return_mean_per_worker'])
            self.logger.record('pokemon/current_episode_return_mean', record['current_episode_return_mean'])
            self.logger.record('pokemon/completed_episodes', record['completed_episodes'])
            if record['completed_episode_return_mean'] is not None:
                self.logger.record('pokemon/completed_episode_return_mean', record['completed_episode_return_mean'])
            components = [item['reward_components'] for item in snapshots]
            for key in sorted(set().union(*(component.keys() for component in components))):
                self.logger.record('pokemon/reward_component_' + key,
                                   float(np.mean([component.get(key, 0.0) for component in components])))
            print(json.dumps(native({key: value for key, value in record.items() if key != 'workers'})), flush=True)
            self.rollout_returns.fill(0)
            self.completed_since_rollout.clear()
            if not smoke and self.rollouts % 10 == 0:
                self.model.save(output / f'ppo-rollout-{self.rollouts:04d}')
    set_random_seed(spec['seed'])
    started = time.monotonic()
    env = SubprocVecEnv([make_env(i) for i in range(workers)])
    try:
        if checkpoint is not None:
            if smoke:
                raise ValueError('Smoke and resume cannot be combined')
            checkpoint = Path(checkpoint).resolve(strict=True)
            checkpoint_digest = sha(checkpoint)
            model = PPO.load(str(checkpoint), env=env, device=spec['device'],
                             tensorboard_log=str(output / 'tensorboard'), force_reset=True)
            if model.n_steps != n_steps or model.n_envs != workers:
                raise ValueError('Checkpoint PPO rollout settings do not match the protocol')
            prior_steps = int(model.num_timesteps)
            remaining = remaining_budget(total, prior_steps, workers, n_steps)
            write_json(output / 'resume.json', {'checkpoint': str(checkpoint), 'sha256': checkpoint_digest,
                       'saved_transitions': prior_steps, 'target_transitions': total,
                       'limitations': ['Environment and RNG states are reset; this is not exact continuation.',
                         'The source checkpoint was saved after collecting a rollout and before its PPO update; that rollout buffer is not restored.']})
        else:
            model = PPO('MultiInputPolicy', env, verbose=1, n_steps=n_steps,
                        batch_size=64 if smoke else spec['batch_size'], n_epochs=spec['n_epochs'],
                        gamma=spec['gamma'], ent_coef=spec['ent_coef'], learning_rate=spec['learning_rate'],
                        seed=spec['seed'], device=spec['device'], tensorboard_log=str(output / 'tensorboard'))
            prior_steps, remaining = 0, total
        if spec['device'] == 'cuda' and model.device.type != 'cuda':
            raise RuntimeError('PPO did not use CUDA; refusing CPU fallback')
        write_json(bundle / 'status.json', {'stage': 'running_smoke' if smoke else 'running',
                   'started_unix': time.time(), 'requested_transitions': total, 'device': str(model.device),
                   'saved_transitions': prior_steps,
                   'gpu': torch.cuda.get_device_name(model.device) if model.device.type == 'cuda' else None})
        model.learn(total_timesteps=remaining, callback=Progress(prior_steps // (workers * n_steps)),
                    reset_num_timesteps=checkpoint is None)
        model.save(output / 'final_model')
        write_json(output / 'complete.json', {'timesteps': model.num_timesteps,
                   'wall_seconds': time.monotonic() - started,
                   'final_model_sha256': sha(output / 'final_model.zip')})
    finally:
        env.close()


def queue(bundle, prerequisite, supervisor, allow_intentional_stop=False):
    bundle = bundle.resolve()
    spec = validate(bundle)
    status = bundle / 'status.json'
    def update(stage, **kwargs):
        write_json(status, {'stage': stage, 'updated_unix': time.time(), **kwargs})
    update('waiting_for_existing_smoke', prerequisite=str(prerequisite))
    while True:
        try:
            state = json.loads(prerequisite.read_text())
        except (OSError, json.JSONDecodeError):
            time.sleep(15)
            continue
        if state.get('stage') in ('teacher_stopped_without_completion', 'teacher_completion_mismatch', 'smoke_failed'):
            update('blocked_by_existing_job', prerequisite_status=state)
            return 1
        if state.get('stage') == 'smoke_complete':
            break
        if allow_intentional_stop and state.get('stage') == 'teacher_intentionally_stopped':
            break
        time.sleep(15)
    # Supervisor provides the thermal gate and fails closed on sensor errors.
    for stage, extra in [('smoke', ['--smoke']), ('run', [])]:
        validate(bundle)
        update('waiting_for_thermal_gate_' + stage)
        command = [sys.executable, str(supervisor), '--log', str(bundle / f'{stage}-thermal.jsonl'),
                   '--cpus', '1', '--hot', '85', '--cool', '80', '--stable-seconds', '60',
                   '--on-seconds', '1', '--off-seconds', '4', '--temperature-only', '--',
                   sys.executable, '-u', str(bundle / 'launcher.py'), 'run', '--bundle', str(bundle), *extra]
        with (bundle / f'{stage}.log').open('w') as log:
            code = subprocess.call(command, stdout=log, stderr=subprocess.STDOUT)
        if code or not (bundle / stage / 'complete.json').exists():
            update(stage + '_failed', exit_code=code)
            return 1
    result = json.loads((bundle / 'run' / 'complete.json').read_text())
    if result.get('timesteps') != spec['actual_transitions']:
        update('run_failed', error='Unexpected final transition count')
        return 1
    update('complete', result=result)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'run', 'queue'))
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--transitions', type=int, default=1000000, help='Requested budget when preparing')
    parser.add_argument('--workers', type=int, default=8, help='Number of emulator workers when preparing')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu', help='PPO device when preparing')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--checkpoint', type=Path, help='Resume the run from this PPO checkpoint')
    parser.add_argument('--prerequisite', type=Path)
    parser.add_argument('--supervisor', type=Path)
    parser.add_argument('--allow-intentional-stop', action='store_true',
                        help='Allow the explicitly recorded teacher stop to unblock this independent upstream run')
    args = parser.parse_args()
    if args.action == 'prepare':
        print(json.dumps(prepare(args.bundle, args.transitions, args.workers, args.device), indent=2))
    elif args.action == 'run':
        run(args.bundle, args.smoke, args.checkpoint)
    else:
        if not args.prerequisite or not args.supervisor:
            parser.error('queue requires --prerequisite and --supervisor')
        return queue(args.bundle, args.prerequisite.resolve(), args.supervisor.resolve(), args.allow_intentional_stop)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
