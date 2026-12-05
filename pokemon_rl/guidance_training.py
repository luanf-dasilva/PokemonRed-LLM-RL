"""Configurable, resumable training for the L0-L5 guidance conditions.

The shared runner supplies executive, battle and checkpoint primitives; this
module configures the environment and policy without rewriting source files.
"""
import fcntl
from dataclasses import dataclass
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import sys


DEFAULT_WORKERS = 8
DEFAULT_ROLLOUT_STEPS = 512
DEFAULT_CHECKPOINT_ROLLOUTS = 4
PROJECT = Path(__file__).resolve().parents[1]
PRIOR = PROJECT / 'pokemon_game/data/l-guidance-smoke-v2-20261202'
B_SUITE = PROJECT / 'pokemon_game/data/controlled-5m-20261130'
G0_START = 'pokemon_game/data/cache-benchmark-20261127/pallet-post-starter.state'


@dataclass(frozen=True)
class GuidanceMode:
    """Executive and knowledge sources used by a guidance condition."""
    executive: str
    retrieval: bool = False
    memory: bool = False

    @property
    def requires_llm(self):
        return self.executive == 'llm'


GUIDANCE_MODES = {
    'L0': GuidanceMode('none'),
    'L1': GuidanceMode('heuristic'),
    'L2': GuidanceMode('llm'),
    'L3': GuidanceMode('llm', retrieval=True),
    'L4': GuidanceMode('llm', memory=True),
    'L5': GuidanceMode('llm', retrieval=True, memory=True),
}


def guidance_mode(condition):
    try:
        return GUIDANCE_MODES[condition]
    except KeyError as exc:
        raise ValueError(f'Unknown guidance condition: {condition}') from exc


def validate_knowledge_hashes(mode, index_hashes, embedding_hashes, memory_hashes):
    """Reject missing provenance for knowledge sources used by a condition."""
    if mode.retrieval:
        if set(index_hashes) != {'chunks.json', 'pokemon.index', 'index_metadata.json'}:
            raise ValueError('RAG index manifest is incomplete')
        if not embedding_hashes or not any(
                name.endswith(('.safetensors', '.bin')) for name in embedding_hashes):
            raise ValueError('Embedding model manifest is incomplete')
    if mode.memory:
        if ('memo_manifest.json' not in memory_hashes or not any(
                name.endswith(('.safetensors', '.bin')) for name in memory_hashes)):
            raise ValueError('Memory model manifest is incomplete')


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def rollout_quantum(workers, rollout_steps):
    if type(workers) is not int or workers < 1 or type(rollout_steps) is not int or rollout_steps < 1:
        raise ValueError('Workers and rollout steps must be positive integers')
    quantum = workers * rollout_steps
    if quantum < 2:
        raise ValueError('A PPO rollout must contain at least two transitions')
    return quantum


def choose_batch_size(quantum, requested=None):
    """Choose an exact minibatch divisor, unless the caller specifies one."""
    if requested is not None:
        if type(requested) is not int or requested < 2 or requested > quantum or quantum % requested:
            raise ValueError('Batch size must divide the rollout and be between 2 and its size')
        return requested
    return next((size for size in range(min(512, quantum), 1, -1) if quantum % size == 0), quantum)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')


def validate_checkpoint(path, identity, workers, rollout_steps):
    """Validate a configurable guidance checkpoint and its worker samplers."""
    path = Path(path)
    quantum = rollout_quantum(workers, rollout_steps)
    manifest = json.loads((path / 'manifest.json').read_text())
    if (manifest.get('version') != 'guidance-checkpoint-v2' or manifest.get('identity') != identity
            or manifest.get('workers') != workers or manifest.get('rollout_steps') != rollout_steps):
        raise ValueError('Checkpoint identity or rollout configuration mismatch')
    step = manifest.get('timesteps')
    if (type(step) is not int or step < 0 or step % quantum
            or path.name != f'step-{step:09d}'):
        raise ValueError('Invalid checkpoint transition count')
    files = manifest.get('files')
    if not isinstance(files, dict) or set(files) != {'model.zip', 'rng.pt', 'samplers.json'}:
        raise ValueError('Incomplete checkpoint')
    for name, expected in files.items():
        if digest(path / name) != expected:
            raise ValueError(f'Checkpoint checksum mismatch: {name}')
    samplers = json.loads((path / 'samplers.json').read_text())
    if not isinstance(samplers, list) or len(samplers) != workers or any(
            not isinstance(sampler, dict) or sampler.get('worker_id') != index
            for index, sampler in enumerate(samplers)):
        raise ValueError('Checkpoint worker samplers do not match')
    return manifest


def save_checkpoint(model, env, output, identity, workers, rollout_steps):
    """Atomically publish model, optimizer, learner RNG and worker sampler state."""
    import random
    import numpy as np
    import torch

    step = int(model.num_timesteps)
    if step < 0 or step % rollout_quantum(workers, rollout_steps):
        raise ValueError('Invalid checkpoint transition count')
    dest = Path(output) / 'checkpoints' / f'step-{step:09d}'
    if dest.exists():
        validate_checkpoint(dest, identity, workers, rollout_steps)
        return dest
    temp = dest.with_name(f'.{dest.name}.tmp')
    if temp.exists():
        raise FileExistsError(f'Incomplete checkpoint needs inspection: {temp}')
    temp.mkdir(parents=True)
    model.save(str(temp / 'model.zip'))
    torch.save({'python': random.getstate(), 'numpy': np.random.get_state(),
                'torch': torch.get_rng_state(),
                'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}, temp / 'rng.pt')
    samplers = env.env_method('export_sampler')
    if len(samplers) != workers or any(
            not isinstance(sampler, dict) or sampler.get('worker_id') != index
            for index, sampler in enumerate(samplers)):
        raise ValueError('Worker samplers do not match the configured workers')
    write_json(temp / 'samplers.json', samplers)
    manifest = {'version': 'guidance-checkpoint-v2', 'identity': identity, 'timesteps': step,
                'workers': workers, 'rollout_steps': rollout_steps,
                'files': {name: digest(temp / name) for name in ('model.zip', 'rng.pt', 'samplers.json')},
                'restart_limit': 'Policy, optimizer and sampler RNGs restored; emulator episodes restart.'}
    write_json(temp / 'manifest.json', manifest)
    os.replace(temp, dest)
    return dest


def run_broker(workers, *args):
    """Size the frozen broker inside its own spawned process."""
    from pokemon_game import l_guidance_runner_v2 as runner
    runner.WORKERS = workers
    runner.run_broker(*args)


def prepare(output, *, condition, target, seed=0, device='cuda',
            reward='native', initialization='native',
            workers=DEFAULT_WORKERS, rollout_steps=DEFAULT_ROLLOUT_STEPS, batch_size=None,
            checkpoint_interval=None, guidance_suite=PRIOR, baseline_suite=B_SUITE):
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(f'Experiment already exists: {output}')
    mode = guidance_mode(condition)
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError('Guidance seed must be between 0 and 2^32-1')
    quantum = rollout_quantum(workers, rollout_steps)
    batch_size = choose_batch_size(quantum, batch_size)
    if checkpoint_interval is None:
        checkpoint_interval = DEFAULT_CHECKPOINT_ROLLOUTS * quantum
    if type(target) is not int or target <= 0 or target % quantum:
        raise ValueError(f'Target must be a positive multiple of {quantum:,}')
    if type(checkpoint_interval) is not int or checkpoint_interval <= 0 or checkpoint_interval % quantum:
        raise ValueError(f'Checkpoint interval must be a positive multiple of {quantum:,}')
    if device not in ('cpu', 'cuda'):
        raise ValueError('Invalid training device')
    if reward not in ('native', 'g0') or initialization not in ('native', 'scratch'):
        raise ValueError('Invalid reward or initialization')
    guidance_suite = Path(guidance_suite).resolve(strict=True)
    if reward == 'g0':
        baseline_suite = Path(baseline_suite).resolve(strict=True)
    prior = json.loads((guidance_suite / 'suite.json').read_text())
    if digest(guidance_suite / 'suite.json') != (guidance_suite / 'suite.sha256').read_text().strip():
        raise ValueError('Prior suite checksum mismatch')
    validate_knowledge_hashes(mode, prior['index_sha256'], prior['embedding_sha256'], prior['memory_sha256'])
    for name, expected in prior['source_sha256'].items():
        path = guidance_suite / 'source' / name
        if not path.is_file() or digest(path) != expected:
            raise ValueError(f'Prior frozen source missing or changed: {name}')
    required = []
    if mode.retrieval:
        required += [('index', 'index_sha256'), ('embedding_snapshot', 'embedding_sha256')]
    if mode.memory:
        required.append(('memory', 'memory_sha256'))
    for key, hashes in required:
        for name, expected in prior[hashes].items():
            if digest(Path(prior[key]) / name) != expected:
                raise ValueError(f'Prior {key} input changed: {name}')
    if digest(Path(prior['dataset']) / 'manifest.json') != prior['dataset_sha256']:
        raise ValueError('Prior dataset changed')

    foundation_path = PROJECT / 'research/controlled_experiments/llm-b2-foundation-v1.json'
    foundation, b2 = None, None
    if initialization != 'scratch':
        foundation = json.loads(foundation_path.read_text())
        b2 = next((row for row in foundation['historical_checkpoints'] if row['seed'] == seed), None)
        if b2 is None:
            raise ValueError(f'No pretrained B2 checkpoint for seed {seed}; use scratch initialization or another seed')
        if digest(Path(b2['checkpoint']) / 'model.zip') != b2['model_sha256']:
            raise ValueError('B2 checkpoint changed')

    # Stage all files in a temporary directory, then publish the experiment.
    temp = output.with_name('.' + output.name + '.preparing')
    if temp.exists():
        raise FileExistsError(f'Incomplete preparation needs inspection: {temp}')
    temp.mkdir(parents=True)
    source = temp / 'source'
    try:
        ignore = shutil.ignore_patterns('data', '__pycache__', '*.pyc')
        shutil.copytree((PROJECT / 'pokemon_game').resolve(), source / 'pokemon_game', ignore=ignore)
        shutil.copytree(PROJECT / 'pokemon_rag', source / 'pokemon_rag', ignore=ignore)
        (source / 'pokemon_game' / 'data').symlink_to((PROJECT / 'pokemon_game/data').resolve(), target_is_directory=True)
        (source / 'pokemon_rag' / 'data').symlink_to((PROJECT / 'pokemon_rag/data').resolve(), target_is_directory=True)
        (source / 'PokemonRed.gb').symlink_to((PROJECT / 'PokemonRed.gb').resolve())
        for name in prior['source_sha256']:
            dest = source / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(guidance_suite / 'source' / name, dest)
        if foundation is not None:
            dest = source / 'research/controlled_experiments/llm-b2-foundation-v1.json'
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(foundation_path, dest)
            for name, expected in foundation['source_sha256'].items():
                if digest(source / name) != expected:
                    raise ValueError(f'B2 foundation source changed: {name}')
        g0_sources = {}
        if reward == 'g0':
            registry = json.loads((baseline_suite / 'registry.json').read_text())
            for name in ('red_gym_env_v2.py', 'global_map.py', 'events.json', 'map_data.json'):
                relative = f'upstream-v2/{name}'
                original = baseline_suite / 'source' / relative
                if digest(original) != registry['source_sha256'][relative]:
                    raise ValueError(f'G0 environment changed: {name}')
                shutil.copy2(original, source / 'v2' / name)
                g0_sources[name] = digest(original)
            expected_start = registry['source_sha256'][G0_START]
            if digest(source / G0_START) != expected_start:
                raise ValueError('G0 starting snapshot changed')
        # Record every copied file, excluding linked data directories.
        files = {str(p.relative_to(source)): digest(p) for p in sorted(source.rglob('*'))
                 if p.is_file() and not p.is_symlink()}
        spec = {'version': 'guidance-experiment-v3', 'condition': condition, 'seed': seed,
                'target': target, 'device': device, 'checkpoint_interval': checkpoint_interval,
                'workers': workers, 'rollout_steps': rollout_steps, 'batch_size': batch_size,
                'prior_suite_sha256': digest(guidance_suite / 'suite.json'),
                'dataset': prior['dataset'], 'dataset_sha256': prior['dataset_sha256'],
                'index': prior['index'], 'index_sha256': prior['index_sha256'] if mode.retrieval else {},
                'memory': prior['memory'], 'memory_sha256': prior['memory_sha256'] if mode.memory else {},
                'embedding_snapshot': prior['embedding_snapshot'],
                'embedding_sha256': prior['embedding_sha256'] if mode.retrieval else {},
                'executive_name': prior['executive_name'], 'executive_digest': prior['executive_digest'],
                'runtime': prior['runtime'],
                'b2_checkpoint': str(Path(b2['checkpoint']) / 'model.zip') if initialization != 'scratch' else None,
                'b2_sha256': b2['model_sha256'] if initialization != 'scratch' else None,
                'reward_configuration': reward, 'initialization': initialization,
                'g0_environment_sha256': g0_sources,
                'g0_start_sha256': expected_start if reward == 'g0' else None,
                'source_sha256': files,
                'limitations': ['Single training seed; guidance policies have an additional goal observation.',
                    'Goal-responsive behavior has not been established.',
                    'The guidance runner uses wild battle handoff; unsupported trainer battles may truncate.',
                    'Generated memory answers are unverified; rejected plans use a logged null goal.',
                    'Checkpoint restart restores policy, optimizer and sampler RNGs, but restarts emulator episodes.']}
        write_json(temp / 'experiment.json', spec)
        (temp / 'experiment.sha256').write_text(digest(temp / 'experiment.json') + '\n')
        os.replace(temp, output)
    except BaseException:
        shutil.rmtree(temp)
        raise
    print(f'Prepared {output}; no training started.', flush=True)


def verify(output):
    path = output / 'experiment.json'
    if digest(path) != (output / 'experiment.sha256').read_text().strip():
        raise ValueError('Experiment manifest changed')
    spec = json.loads(path.read_text())
    if spec.get('version') in ('guidance-experiment-v2', 'guidance-experiment-v3'):
        validate_knowledge_hashes(guidance_mode(spec['condition']), spec['index_sha256'],
                                  spec['embedding_sha256'], spec['memory_sha256'])
    if spec.get('version') == 'guidance-experiment-v3':
        quantum = rollout_quantum(spec['workers'], spec['rollout_steps'])
        choose_batch_size(quantum, spec['batch_size'])
        if (type(spec['target']) is not int or spec['target'] <= 0 or spec['target'] % quantum
                or type(spec['checkpoint_interval']) is not int or spec['checkpoint_interval'] <= 0
                or spec['checkpoint_interval'] % quantum):
            raise ValueError('Experiment target or checkpoint interval does not match the rollout size')
    if 'runtime' in spec:
        runtime = spec['runtime']
        versions = {name: importlib.metadata.version(name) for name in runtime['packages']}
        if sys.version != runtime['python'] or versions != runtime['packages']:
            raise ValueError('Python or dependency versions changed')
    for name, expected in spec['source_sha256'].items():
        if digest(output / 'source' / name) != expected:
            raise ValueError(f'Frozen source changed: {name}')
    for key, hashes in (('index', 'index_sha256'), ('memory', 'memory_sha256'),
                        ('embedding_snapshot', 'embedding_sha256')):
        for name, expected in spec[hashes].items():
            if digest(Path(spec[key]) / name) != expected:
                raise ValueError(f'Experiment input changed: {name}')
    if digest(Path(spec['dataset']) / 'manifest.json') != spec['dataset_sha256']:
        raise ValueError('Dataset changed')
    if spec.get('b2_checkpoint') is not None and digest(spec['b2_checkpoint']) != spec['b2_sha256']:
        raise ValueError('B2 checkpoint changed')
    if spec.get('g0_start_sha256') and digest(output / 'source' / G0_START) != spec['g0_start_sha256']:
        raise ValueError('G0 starting snapshot changed')
    return spec


def fixed_start_factory(config, dataset_path, worker, condition, requests, responses, timeout, output):
    """Build the G0-reward environment with the existing guidance and battle wrappers."""
    def create():
        from red_gym_env_v2 import RedGymEnv
        from pokemon_game.battle_handoff import WildBattleHandoff
        from pokemon_game.l_guidance_runner_v2 import (
            BrokerSelector, SafeExecutive, SampledStarts, heuristic_selector,
        )
        from pokemon_game.oracle_navigation_v2 import OracleDataset
        from pokemon_game.state_encoder import load_lookups
        import numpy as np

        class FixedStarts(SampledStarts):
            def reset(self, *, seed=None, options=None):
                if seed is not None and not self.restored:
                    self.rng = np.random.default_rng(seed)
                self.restored = False
                self.null_episode = ((self.worker_id == 0 and self.episodes == 0)
                                     or self.rng.random() < 0.2)
                self.unwrapped.init_state = str(config['init_state'])
                observation, info = self.env.reset(seed=seed)
                self.episodes += 1
                return observation, {**info, 'guidance_start': 'g0_fixed',
                                     'sampled_null_episode': self.null_episode}

        dataset = OracleDataset(dataset_path, config['gb_path'])
        base = RedGymEnv(config)
        base.pyboy.set_emulation_speed(0)
        starts = FixedStarts(WildBattleHandoff(base), dataset, worker)
        source = Path(__file__).resolve().parents[1]
        lookups = load_lookups(source / 'pokemon_rag/data/pret-pokered/processed/lookups.json')
        mode = guidance_mode(condition)
        selector = None if mode.executive == 'none' else (
            heuristic_selector(lookups) if mode.executive == 'heuristic'
            else BrokerSelector(requests, responses, worker, timeout))
        return SafeExecutive(starts, lookups, selector, timeout_steps=256,
                             trace_path=Path(output) / 'selection' / f'worker-{worker}.jsonl')
    return create


def run(output, validate_only=False):
    """Validate the frozen experiment and train or resume its selected condition."""
    output = Path(output).resolve(strict=True)
    spec = verify(output)
    llm = guidance_mode(spec['condition']).requires_llm
    if llm:
        import requests
        response = requests.get('http://127.0.0.1:11434/api/tags', timeout=10)
        response.raise_for_status()
        model_info = next((m for m in response.json().get('models', [])
                           if m.get('name') == spec['executive_name']), None)
        if not model_info or model_info.get('digest') != spec['executive_digest']:
            raise ValueError('Executive model missing or digest changed')
    if validate_only:
        print('Experiment sources, model and input hashes verified.', flush=True)
        return
    source = output / 'source'
    sys.path.insert(0, str(source))
    from pokemon_game import l_guidance_runner_v2 as runner
    from pokemon_game.oracle_navigation_v2 import OracleDataset
    import random

    if llm and spec['executive_name'] != runner.MODEL:
        raise ValueError('The selected frozen runner does not support the specified executive model')
    if spec['device'] == 'cuda' and not runner.torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    workers = spec.get('workers', DEFAULT_WORKERS)
    rollout_steps = spec.get('rollout_steps', DEFAULT_ROLLOUT_STEPS)
    quantum = rollout_quantum(workers, rollout_steps)
    batch_size = choose_batch_size(quantum, spec.get('batch_size'))
    data = OracleDataset(Path(spec['dataset']), source / 'PokemonRed.gb')
    protocol_spec = {'version': 'guidance-training-v3', 'experiment_sha256': digest(output / 'experiment.json'),
                     'condition': spec['condition'], 'seed': spec['seed'], 'device': spec['device'],
                     'reward_configuration': spec['reward_configuration'], 'initialization': spec['initialization'],
                     'workers': workers, 'n_steps': rollout_steps, 'batch_size': batch_size, 'epochs': 1,
                     'gamma': .997, 'learning_rate': .0003, 'entropy_coefficient': .01,
                     'max_episode_steps': 5000, 'goal_timeout': 256, 'null_episode_probability': .2,
                     'battle': 'wild-battle handoff; unsupported encounters truncate'}
    identity = runner.hash_obj(protocol_spec)
    with (output / '.run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        training = output / 'training'
        checkpoint, start = None, 0
        if training.exists():
            old = json.loads((training / 'protocol.json').read_text())
            if old['identity'] != identity or old['spec'] != protocol_spec:
                raise ValueError('Run protocol changed')
            checkpoints = sorted((training / 'checkpoints').glob('step-*'))
            if not checkpoints:
                raise RuntimeError('No complete checkpoint; inspect the existing training directory')
            checkpoint = checkpoints[-1]
            start = validate_checkpoint(checkpoint, identity, workers, rollout_steps)['timesteps']
            if start >= spec['target']:
                print('Target already reached.', flush=True)
                return
            print(f'Resuming from {start:,} transitions; emulator episodes restart.', flush=True)
        else:
            training.mkdir(parents=True)
            (training / 'checkpoints').mkdir()
            (training / 'sessions').mkdir()
            write_json(training / 'protocol.json', {'identity': identity, 'spec': protocol_spec,
                                                    'limitations': spec['limitations']})
        initial = (source / G0_START if spec['reward_configuration'] == 'g0' else
                   data.root / next(x['file'] for x in data.states.values() if x['split'] == 'train'))
        config = {'headless': True, 'save_final_state': False, 'early_stop': False, 'action_freq': 24,
                  'init_state': str(initial), 'max_steps': 5000, 'print_rewards': False,
                  'save_video': False, 'fast_video': True, 'session_path': training / 'sessions',
                  'gb_path': str(source / 'PokemonRed.gb'), 'debug': False,
                  'reward_scale': .5, 'explore_weight': .25,
                  'rewards': {'level': True, 'opponent_level': True, 'death_penalty': True}}
        runner.torch.set_num_threads(1)
        ctx = runner.mp.get_context('forkserver')
        broker, manager, requests_queue = None, None, None
        responses = [None] * workers
        if llm:
            manager = ctx.Manager()
            requests_queue, ready = manager.Queue(), manager.Queue()
            responses = [manager.Queue() for _ in range(workers)]
            broker = ctx.Process(target=run_broker,
                args=(workers, spec['condition'], requests_queue, responses, ready, training,
                      Path(spec['index']), Path(spec['memory']), spec['executive_digest']))
            broker.start()
            try:
                result = ready.get(timeout=360)
            except runner.queue.Empty:
                broker.terminate(); broker.join(); manager.shutdown()
                raise TimeoutError('Executive broker startup timed out')
            if not result['ok']:
                broker.join(); manager.shutdown()
                raise RuntimeError('Executive broker failed: ' + result['error'])
        sys.path.insert(0, str(source / 'v2'))
        os.chdir(source / 'v2')
        env = None
        try:
            factory = fixed_start_factory if spec['reward_configuration'] == 'g0' else runner.factory
            env = runner.SubprocVecEnv([
                factory(config, spec['dataset'], i, spec['condition'], requests_queue, responses[i], 360, training)
                for i in range(workers)], start_method='forkserver')
            if checkpoint:
                model = runner.PPO.load(str(checkpoint / 'model.zip'), env=env, device=spec['device'])
                if model.num_timesteps != start or model.n_steps != rollout_steps or model.n_envs != workers:
                    raise ValueError('PPO state does not match checkpoint rollout configuration')
                samplers = json.loads((checkpoint / 'samplers.json').read_text())
                for i, sampler in enumerate(samplers):
                    env.env_method('restore_sampler', sampler, indices=i)
                rng = runner.torch.load(checkpoint / 'rng.pt', map_location='cpu', weights_only=False)
                random.setstate(rng['python']); runner.np.random.set_state(rng['numpy'])
                runner.torch.set_rng_state(rng['torch'])
                if rng['cuda'] is not None and runner.torch.cuda.is_available():
                    runner.torch.cuda.set_rng_state_all(rng['cuda'])
            else:
                model = runner.PPO('MultiInputPolicy', env, n_steps=rollout_steps, batch_size=batch_size, n_epochs=1,
                    gamma=.997, learning_rate=.0003, ent_coef=.01, seed=spec['seed'], device=spec['device'], verbose=1)
                if spec['initialization'] != 'scratch':
                    runner.initialize_from_b2(runner.PPO.load(spec['b2_checkpoint'], device='cpu'), model)
                model.save(str(training / 'initial_model.zip'))
                write_json(training / 'initial_model.json', {'sha256': digest(training / 'initial_model.zip'),
                                                              'identity': identity})

            class CheckpointRecorder(runner.Recorder):
                def _on_training_start(self):
                    if self.num_timesteps == 0:
                        save_checkpoint(self.model, self.training_env, self.output, self.identity, workers, rollout_steps)

                def _on_rollout_start(self):
                    if self.num_timesteps and self.num_timesteps % spec['checkpoint_interval'] == 0:
                        save_checkpoint(self.model, self.training_env, self.output, self.identity, workers, rollout_steps)

                def _on_training_end(self):
                    save_checkpoint(self.model, self.training_env, self.output, self.identity, workers, rollout_steps)

            recorder = CheckpointRecorder(training, identity)
            print(f"Starting {spec['condition']} training toward {spec['target']:,} transitions.", flush=True)
            model.learn(total_timesteps=spec['target'] - start, callback=recorder, reset_num_timesteps=checkpoint is None)
            result = {'status': 'completed', 'timesteps': model.num_timesteps, 'target': spec['target'],
                      'counts_segment': dict(recorder.counts)}
            write_json(training / 'status.json', result)
            print(json.dumps(result), flush=True)
        finally:
            if env is not None:
                env.close()
            if broker is not None:
                requests_queue.put(None); broker.join(timeout=10)
                if broker.is_alive():
                    broker.terminate(); broker.join()
            if manager is not None:
                manager.shutdown()
