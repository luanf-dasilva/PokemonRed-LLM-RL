"""Resume L2 as an explicitly changed 32-worker, 50M exploratory run."""
import argparse
import fcntl
import json
import multiprocessing as mp
import os
from pathlib import Path
import queue
import random
import shutil
import sys
import time

os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
import numpy as np
import requests
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv

from pokemon_game import l_guidance_runner_v2 as base_runner
from pokemon_game.oracle_navigation_v2 import OracleDataset, digest
from pokemon_game.train_oracle_investigation_v2 import hash_obj, validate_checkpoint as validate_parent

ROOT = Path(__file__).resolve().parents[1]
SUITE = ROOT / 'pokemon_game/data/l-guidance-smoke-v2-20261202'
SOURCE = SUITE / 'L2-seed0'
WORKERS, N_STEPS, TARGET, INTERVAL = 32, 512, 50003968, 163840


def atomic(path, obj):
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')
    os.replace(tmp, path)


def frozen_inputs():
    suite = json.loads((SUITE / 'suite.json').read_text())
    if digest(SUITE / 'suite.json') != (SUITE / 'suite.sha256').read_text().strip():
        raise ValueError('Original suite protocol checksum mismatch')
    for name, expected in suite['source_sha256'].items():
        if digest(ROOT / name) != expected:
            raise ValueError(f'Original suite source changed: {name}')
    data = Path(suite['dataset'])
    if digest(data / 'manifest.json') != suite['dataset_sha256']:
        raise ValueError('Dataset manifest mismatch')
    original = json.loads((SOURCE / 'protocol.json').read_text())
    if original['spec']['condition'] != 'L2' or original['spec']['seed'] != 0:
        raise ValueError('Unexpected source condition')
    checkpoint = SOURCE / 'checkpoints/step-000016384'
    saved = validate_parent(checkpoint, original['identity'])
    if saved['timesteps'] != 16384:
        raise ValueError('Unexpected source checkpoint')
    return suite, original, checkpoint


def prepare(output):
    suite, original, checkpoint = frozen_inputs()
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    for name in ('checkpoints', 'sessions', 'source'):
        (output / name).mkdir()
    for name in suite['source_sha256']:
        dst = output / 'source' / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, dst)
    this = Path(__file__).resolve()
    dst = output / 'source/pokemon_game/l2_full_capacity_v1.py'
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(this, dst)
    spec = {'version': 'l2-full-capacity-v1', 'condition': 'L2', 'training_seed': 0,
            'target_transitions': TARGET, 'workers': WORKERS, 'n_steps': N_STEPS,
            'checkpoint_interval': INTERVAL, 'device': 'cuda', 'goal_timeout': 256,
            'broker_timeout_seconds': 1800, 'source_suite_sha256': digest(SUITE / 'suite.json'),
            'source_protocol_sha256': digest(SOURCE / 'protocol.json'),
            'source_checkpoint': str(checkpoint), 'source_checkpoint_manifest_sha256': digest(checkpoint / 'manifest.json'),
            'source_identity': original['identity'], 'dataset': suite['dataset'],
            'dataset_sha256': suite['dataset_sha256'], 'model_name': suite['executive_name'],
            'model_digest': suite['executive_digest'], 'source_sha256': suite['source_sha256'],
            'launcher_sha256': digest(this), 'null_episode_probability': 0.2,
            'foundation': '5,001,216-transition B2, followed by 16,384 L2 transitions',
            'change': '32 workers instead of 8; 16,384 transitions per PPO rollout instead of 4,096',
            'restart': 'policy, optimizer and learner RNG restored; first 8 sampler RNGs restored; 24 samplers seeded; emulator episodes restart',
            'limitations': ['Exploratory; goal-responsive behavior has not been demonstrated.',
                            'Wild battle controller can truncate encounters; ended is not verified victory.',
                            'Concurrent L4 and oracle jobs and shared Ollama service affect throughput.']}
    atomic(output / 'protocol.json', {'identity': hash_obj(spec), 'spec': spec})
    (output / 'protocol.sha256').write_text(digest(output / 'protocol.json') + '\n')
    atomic(output / 'status.json', {'state': 'prepared', 'checkpoint_step': 16384, 'target': TARGET})
    print(f'Prepared {output}', flush=True)


def save_checkpoint(model, env, output, identity):
    step = int(model.num_timesteps)
    dest = output / 'checkpoints' / f'step-{step:09d}'
    if dest.exists():
        validate_checkpoint(dest, identity)
        return
    temp = output / 'checkpoints' / f'.step-{step:09d}.tmp'
    temp.mkdir()
    model.save(str(temp / 'model.zip'))
    torch.save({'python': random.getstate(), 'numpy': np.random.get_state(), 'torch': torch.get_rng_state(),
                'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}, temp / 'rng.pt')
    samplers = env.env_method('export_sampler')
    if len(samplers) != WORKERS:
        raise ValueError('Worker sampler count mismatch')
    (temp / 'samplers.json').write_text(json.dumps(samplers, allow_nan=False) + '\n')
    atomic(temp / 'manifest.json', {'version': 'l2-32w-checkpoint-v1', 'identity': identity, 'timesteps': step,
        'files': {name: digest(temp / name) for name in ('model.zip', 'rng.pt', 'samplers.json')},
        'restart_limit': 'PPO, optimizer and sampler RNG restored; emulator episodes restart.'})
    os.replace(temp, dest)


def validate_checkpoint(path, identity):
    manifest = json.loads((path / 'manifest.json').read_text())
    if manifest.get('version') != 'l2-32w-checkpoint-v1' or manifest.get('identity') != identity:
        raise ValueError('Checkpoint identity mismatch')
    if set(manifest.get('files', {})) != {'model.zip', 'rng.pt', 'samplers.json'}:
        raise ValueError('Checkpoint files incomplete')
    if any(digest(path / n) != h for n, h in manifest['files'].items()):
        raise ValueError('Checkpoint file checksum mismatch')
    if manifest['timesteps'] % (WORKERS * N_STEPS):
        raise ValueError('Invalid checkpoint timestep')
    return manifest


def broker(*args):
    # forkserver imports this module afresh; set the shared broker worker count there too.
    base_runner.WORKERS = WORKERS
    base_runner.run_broker(*args)


class Recorder(base_runner.Recorder):
    def _on_rollout_start(self):
        if self.num_timesteps and self.num_timesteps % INTERVAL == 0:
            save_checkpoint(self.model, self.training_env, self.output, self.identity)
    def _on_training_end(self):
        save_checkpoint(self.model, self.training_env, self.output, self.identity)


def run(output):
    output = output.resolve(strict=True)
    if digest(output / 'protocol.json') != (output / 'protocol.sha256').read_text().strip():
        raise ValueError('Continuation protocol changed')
    protocol = json.loads((output / 'protocol.json').read_text())
    identity, spec = protocol['identity'], protocol['spec']
    if hash_obj(spec) != identity or digest(Path(__file__).resolve()) != spec['launcher_sha256']:
        raise ValueError('Continuation identity or source changed')
    suite, original, parent = frozen_inputs()
    if digest(SUITE / 'suite.json') != spec['source_suite_sha256'] or digest(parent / 'manifest.json') != spec['source_checkpoint_manifest_sha256']:
        raise ValueError('Parent provenance changed')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable')
    r = requests.get('http://127.0.0.1:11434/api/tags', timeout=10)
    r.raise_for_status()
    model_info = next((m for m in r.json().get('models', []) if m.get('name') == spec['model_name']), None)
    if not model_info or model_info.get('digest') != spec['model_digest']:
        raise ValueError('Executive model digest mismatch')
    with (output / '.run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        checkpoints = sorted((output / 'checkpoints').glob('step-*'))
        checkpoint = checkpoints[-1] if checkpoints else parent
        manifest = validate_checkpoint(checkpoint, identity) if checkpoints else validate_parent(parent, original['identity'])
        start = manifest['timesteps']
        if start >= TARGET:
            raise ValueError('Target already reached')
        atomic(output / 'status.json', {'state': 'starting', 'pid': os.getpid(), 'checkpoint_step': start, 'target': TARGET})
        data = OracleDataset(Path(spec['dataset']), ROOT / 'PokemonRed.gb')
        config = {'headless': True, 'save_final_state': False, 'early_stop': False, 'action_freq': 24,
            'init_state': str(data.root / next(x['file'] for x in data.states.values() if x['split'] == 'train')),
            'max_steps': 5000, 'print_rewards': False, 'save_video': False, 'fast_video': True,
            'session_path': output / 'sessions', 'gb_path': str(ROOT / 'PokemonRed.gb'), 'debug': False,
            'reward_scale': .5, 'explore_weight': .25,
            'rewards': {'level': True, 'opponent_level': True, 'death_penalty': True}}
        torch.set_num_threads(1)
        ctx = mp.get_context('forkserver')
        manager = ctx.Manager()
        requests_queue, ready = manager.Queue(), manager.Queue()
        responses = [manager.Queue() for _ in range(WORKERS)]
        process = ctx.Process(target=broker, args=('L2', requests_queue, responses, ready, output,
            Path(suite['index']), Path(suite['memory']), spec['model_digest']))
        process.start()
        env = None
        try:
            try:
                response = ready.get(timeout=spec['broker_timeout_seconds'])
            except queue.Empty:
                raise TimeoutError('Executive broker startup timed out')
            if not response['ok']:
                raise RuntimeError('Executive broker failed: ' + response['error'])
            sys.path.insert(0, str(ROOT / 'v2'))
            os.chdir(ROOT / 'v2')
            env = SubprocVecEnv([base_runner.factory(config, Path(spec['dataset']), i, 'L2', requests_queue,
                responses[i], spec['broker_timeout_seconds'], output) for i in range(WORKERS)], start_method='forkserver')
            env.seed(0)
            model = PPO.load(str(checkpoint / 'model.zip'), env=env, device='cuda')
            if model.num_timesteps != start or model.n_envs != WORKERS:
                raise ValueError('Model checkpoint or worker count mismatch')
            samplers = json.loads((checkpoint / 'samplers.json').read_text())
            if len(samplers) != (WORKERS if checkpoints else 8):
                raise ValueError('Unexpected source sampler count')
            for i, sampler in enumerate(samplers):
                env.env_method('restore_sampler', sampler, indices=i)
            rng = torch.load(checkpoint / 'rng.pt', map_location='cpu', weights_only=False)
            random.setstate(rng['python']); np.random.set_state(rng['numpy']); torch.set_rng_state(rng['torch'])
            if rng['cuda'] is not None:
                torch.cuda.set_rng_state_all(rng['cuda'])
            atomic(output / 'status.json', {'state': 'running', 'pid': os.getpid(), 'checkpoint_step': start,
                                           'target': TARGET, 'device': 'cuda', 'workers': WORKERS})
            print(f'Resuming L2 at {start:,}; target {TARGET:,}; {WORKERS} workers; device={model.device}', flush=True)
            model.learn(total_timesteps=TARGET-start, callback=Recorder(output, identity), reset_num_timesteps=False)
            atomic(output / 'status.json', {'state': 'complete', 'pid': None, 'checkpoint_step': model.num_timesteps,
                                           'target': TARGET})
        except BaseException as exc:
            atomic(output / 'status.json', {'state': 'failed', 'pid': None, 'checkpoint_step': start,
                                           'target': TARGET, 'error': f'{type(exc).__name__}: {exc}'})
            raise
        finally:
            if env is not None:
                env.close()
            requests_queue.put(None)
            process.join(timeout=10)
            if process.is_alive():
                process.terminate(); process.join()
            manager.shutdown()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=('prepare', 'run'))
    p.add_argument('--output', required=True, type=Path)
    args = p.parse_args()
    {'prepare': prepare, 'run': run}[args.command](args.output)


if __name__ == '__main__':
    main()
