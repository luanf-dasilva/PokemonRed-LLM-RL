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


def prepare(bundle):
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
            'workers': 8, 'n_steps': 2560, 'requested_transitions': 1000000,
            'actual_transitions': 1003520, 'device': 'cpu',
            'episode_limit': 163840, 'batch_size': 512, 'n_epochs': 1,
            'gamma': 0.997, 'ent_coef': 0.01, 'learning_rate': 0.0003,
            'differences_from_upstream_launcher': [
                'Eight workers instead of 64; PPO rollout size therefore changes.',
                'Run is bounded at 1,003,520 transitions; upstream requests a much longer run.',
                'CPU is selected explicitly; upstream uses the SB3 automatic device.',
                'Streaming wrapper and its external broadcast are omitted.',
                'Seed, checkpointing, final model saving, and run metadata are explicit.',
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


def run(bundle, smoke=False):
    bundle = bundle.resolve()
    spec = validate(bundle)
    output = bundle / ('smoke' if smoke else 'run')
    output.mkdir(exist_ok=False)
    os.chdir(bundle / 'upstream-v2')
    sys.path.insert(0, str(bundle / 'upstream-v2'))
    import torch
    from red_gym_env_v2 import RedGymEnv
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import SubprocVecEnv
    from stable_baselines3.common.utils import set_random_seed
    torch.set_num_threads(1)
    workers, n_steps = (2, 64) if smoke else (spec['workers'], spec['n_steps'])
    total = workers * n_steps if smoke else spec['actual_transitions']
    if not smoke and total != workers * n_steps * math.ceil(spec['requested_transitions'] / (workers * n_steps)):
        raise ValueError('Transition schedule mismatch')
    config = {'headless': True, 'save_final_state': False, 'early_stop': False,
              'action_freq': 24, 'init_state': spec['start_state'], 'max_steps': spec['episode_limit'],
              'print_rewards': False, 'save_video': False, 'fast_video': True,
              'session_path': output, 'gb_path': spec['rom'], 'debug': False,
              'reward_scale': 0.5, 'explore_weight': 0.25}
    def make_env(rank):
        def initialize():
            env = RedGymEnv(config)
            env.reset(seed=spec['seed'] + rank)
            return env
        return initialize
    class Progress(BaseCallback):
        def __init__(self):
            super().__init__()
            self.rollouts = 0
        def _on_step(self):
            return True
        def _on_rollout_end(self):
            self.rollouts += 1
            record = {'rollout': self.rollouts, 'transitions': self.num_timesteps,
                      'elapsed_wall_seconds': time.monotonic() - started}
            with (output / 'progress.jsonl').open('a') as stream:
                stream.write(json.dumps(record) + '\n')
            print(json.dumps(record), flush=True)
            if not smoke and self.rollouts % 10 == 0:
                self.model.save(output / f'ppo-rollout-{self.rollouts:04d}')
    set_random_seed(spec['seed'])
    started = time.monotonic()
    env = SubprocVecEnv([make_env(i) for i in range(workers)])
    try:
        model = PPO('MultiInputPolicy', env, verbose=1, n_steps=n_steps,
                    batch_size=64 if smoke else spec['batch_size'], n_epochs=spec['n_epochs'],
                    gamma=spec['gamma'], ent_coef=spec['ent_coef'], learning_rate=spec['learning_rate'],
                    seed=spec['seed'], device=spec['device'])
        model.learn(total_timesteps=total, callback=Progress())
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
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--prerequisite', type=Path)
    parser.add_argument('--supervisor', type=Path)
    parser.add_argument('--allow-intentional-stop', action='store_true',
                        help='Allow the explicitly recorded teacher stop to unblock this independent upstream run')
    args = parser.parse_args()
    if args.action == 'prepare':
        print(json.dumps(prepare(args.bundle), indent=2))
    elif args.action == 'run':
        run(args.bundle, args.smoke)
    else:
        if not args.prerequisite or not args.supervisor:
            parser.error('queue requires --prerequisite and --supervisor')
        return queue(args.bundle, args.prerequisite.resolve(), args.supervisor.resolve(), args.allow_intentional_stop)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
