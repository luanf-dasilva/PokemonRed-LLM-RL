"""One command-line interface for G0, B1-B7 and L0-L5 experiments.

Each prepared experiment owns an isolated, checksummed source snapshot. The
underlying runners and their existing protocols remain unchanged.
"""
import argparse
import fcntl
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
B_SUITE = ROOT / 'pokemon_game/data/controlled-5m-20261130'
THERMAL = Path('/home/lderahdo/sys-adm/monitors/amonitor/thermal_supervisor.py')
CONDITIONS = ('G0',) + tuple(f'B{i}' for i in range(1, 8)) + tuple(f'L{i}' for i in range(6))
QUANTUM = 4096


def rounded_target(value, quantum=QUANTUM):
    if type(value) is not int or value <= 0 or type(quantum) is not int or quantum <= 0:
        raise ValueError('Transitions and rollout size must be positive integers')
    return ((value + quantum - 1) // quantum) * quantum


def _hash(path):
    import hashlib
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def _write_json(path, value):
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    os.replace(temp, path)


def _verify_b(root):
    path = root / 'experiment.json'
    if _hash(path) != (root / 'experiment.sha256').read_text().strip():
        raise ValueError('Experiment manifest changed')
    experiment = json.loads(path.read_text())
    if 'runtime' in experiment:
        runtime = experiment['runtime']
        versions = {name: importlib.metadata.version(name) for name in runtime['packages']}
        if sys.version != runtime['python'] or versions != runtime['packages']:
            raise ValueError('Python or dependency versions changed')
    for name, expected in experiment['source_sha256'].items():
        if _hash(root / 'source' / name) != expected:
            raise ValueError(f'Frozen source changed: {name}')
    if _hash(root / 'specs' / experiment['spec_file']) != experiment['spec_sha256']:
        raise ValueError('Condition specification changed')
    if _hash(root / 'launcher.py') != experiment['launcher_sha256']:
        raise ValueError('Frozen launcher changed')
    return experiment


def prepare_b(output, condition, seed, target, device, baseline_suite=B_SUITE):
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(f'Choose a new experiment directory: {output}')
    baseline_suite = Path(baseline_suite).resolve(strict=True)
    prior = json.loads((baseline_suite / 'registry.json').read_text())
    run_id = f'{condition}-seed-{seed}'
    item = prior['runs'].get(run_id)
    if item is None:
        raise ValueError(f'No frozen {condition} configuration for seed {seed} in {baseline_suite}')
    source_spec = baseline_suite / 'specs' / f'{run_id}.json'
    if _hash(source_spec) != item['spec_sha256']:
        raise ValueError('Original B condition specification changed')
    for name, expected in prior['source_sha256'].items():
        if _hash(baseline_suite / 'source' / name) != expected:
            raise ValueError(f'Original B source changed: {name}')
    temp = output.with_name('.' + output.name + '.preparing')
    if temp.exists():
        raise FileExistsError(f'Incomplete preparation needs inspection: {temp}')
    temp.mkdir(parents=True)
    try:
        shutil.copytree(baseline_suite / 'source', temp / 'source', ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
        shutil.copy2(Path(__file__).resolve(), temp / 'launcher.py')
        (temp / 'specs').mkdir()
        shutil.copy2(source_spec, temp / 'specs' / source_spec.name)
        (temp / 'runs').mkdir()
        spec = json.loads(source_spec.read_text())
        if spec['condition'] != condition or spec['seed'] != seed:
            raise ValueError('Condition specification does not match selection')
        experiment = {'version': 'general-b-experiment-v1', 'condition': condition, 'seed': seed,
                      'target': target, 'device': device, 'run_id': run_id,
                      'spec_file': source_spec.name, 'spec_sha256': _hash(source_spec),
                      'launcher_sha256': _hash(temp / 'launcher.py'),
                      'runtime': {'python': prior['inputs']['python'], 'packages': prior['inputs']['packages']},
                      'source_sha256': prior['source_sha256'],
                      'limitations': ['Single run is not a matched comparison.',
                          'Checkpoint continuation restarts emulator workers and episodes.']}
        _write_json(temp / 'experiment.json', experiment)
        (temp / 'experiment.sha256').write_text(_hash(temp / 'experiment.json') + '\n')
        _write_json(temp / 'registry.json', {'version': 1, 'runs': {run_id: {
            'state': 'prepared', 'phase': 'not_started', 'timesteps': 0, 'target': target}}})
        os.replace(temp, output)
    except BaseException:
        shutil.rmtree(temp)
        raise
    print(f'Prepared {condition}, seed {seed}, for {target:,} transitions at {output}.')


def prepare(args):
    if not args.condition.startswith('L'):
        if (args.guidance_suite is not None or args.checkpoint_every is not None
                or args.workers is not None or args.rollout_steps is not None or args.batch_size is not None):
            raise ValueError('B/G runs use their frozen worker, rollout, batch and checkpoint settings')
        target = rounded_target(args.transitions)
        if target != args.transitions:
            print(f'Rounded {args.transitions:,} to {target:,} for complete PPO rollouts.')
        if ((args.initialization != 'native' and not (args.condition == 'G0' and args.initialization == 'scratch'))
                or (args.reward != 'native' and not (args.condition == 'G0' and args.reward == 'g0'))):
            raise ValueError('Custom reward and initialization options are supported for guidance conditions')
        prepare_b(args.output, args.condition, args.seed, target, args.device,
                  baseline_suite=args.baseline_suite or B_SUITE)
    else:
        from pokemon_game import guidance_training as guidance
        workers = guidance.DEFAULT_WORKERS if args.workers is None else args.workers
        rollout_steps = guidance.DEFAULT_ROLLOUT_STEPS if args.rollout_steps is None else args.rollout_steps
        quantum = guidance.rollout_quantum(workers, rollout_steps)
        target = rounded_target(args.transitions, quantum)
        if target != args.transitions:
            print(f'Rounded {args.transitions:,} to {target:,} for complete PPO rollouts of {quantum:,}.')
        options = {}
        if args.guidance_suite is not None:
            options['guidance_suite'] = args.guidance_suite
        if args.baseline_suite is not None:
            options['baseline_suite'] = args.baseline_suite
        guidance.prepare(args.output, condition=args.condition, seed=args.seed, target=target,
                         device=args.device, reward=args.reward, initialization=args.initialization,
                         workers=workers, rollout_steps=rollout_steps, batch_size=args.batch_size,
                         checkpoint_interval=args.checkpoint_every, **options)


def start(args):
    prepare(args)
    run(args)


def _kind(root):
    return json.loads((root / 'experiment.json').read_text())


def _execute_b(root):
    spec = _verify_b(root)
    run_dir = root / 'runs' / spec['run_id']
    checkpoints = sorted((run_dir / 'checkpoints').glob('step-*'))
    command = [sys.executable, '-u', '-m', 'pokemon_game.resumable_ppo_5m',
               '--suite', str(root), '--spec', str(root / 'specs' / spec['spec_file']),
               '--target', str(spec['target']), '--device', spec['device']]
    if checkpoints:
        command.extend(('--resume', str(checkpoints[-1])))
    return command


def _worker(args):
    root = args.output.resolve(strict=True)
    spec = _kind(root)
    if spec['condition'].startswith('L'):
        from pokemon_game import guidance_training as guidance
        guidance.run(root)
    else:
        with (root / '.run.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            result = subprocess.run(_execute_b(root))
            if result.returncode:
                raise SystemExit(result.returncode)


def run(args):
    root = args.output.resolve(strict=True)
    spec = _kind(root)
    if spec['condition'] not in CONDITIONS:
        raise ValueError('Unsupported condition')
    if not spec['condition'].startswith('L'):
        _verify_b(root)
    # Legacy L5 snapshots do not contain this CLI; use their original launcher.
    cli = root / 'source/pokemon_game/experiments.py'
    legacy = spec.get('version') == 'l5-exploratory-5m-v1'
    if spec['condition'].startswith('L') and not cli.is_file() and not legacy:
        raise ValueError('Frozen general launcher missing from experiment snapshot')
    if not spec['condition'].startswith('L'):
        worker = [sys.executable, '-u', str(root / 'launcher.py'), '_worker', '--output', str(root)]
    elif legacy:
        worker = [sys.executable, '-u', str(root / 'source/pokemon_game/l5_experiment_5m_v1.py'),
                  'run', '--output', str(root)]
    else:
        worker = [sys.executable, '-u', '-m', 'pokemon_game.experiments', '_worker', '--output', str(root)]
    command = worker
    if not args.no_thermal:
        if not THERMAL.is_file():
            raise FileNotFoundError('Thermal supervisor not found; install it or explicitly use --no-thermal')
        command = [sys.executable, '-u', str(THERMAL), '--log', str(root / 'thermal.jsonl'),
                   '--cpus', str(args.cpus), '--hot', str(args.hot), '--cool', str(args.cool),
                   '--stable-seconds', '3', '--on-seconds', '3600', '--off-seconds', '1',
                   '--temperature-only', '--', *worker]
    env = os.environ.copy()
    env.update({'PYTHONPATH': str(root / 'source'), 'PYTHONUNBUFFERED': '1',
                'PYTHONDONTWRITEBYTECODE': '1', 'MPLCONFIGDIR': '/tmp/pokemon-experiments-mpl',
                'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'})
    with (root / 'run-history.jsonl').open('a') as history:
        history.write(json.dumps({'started_unix': time.time(), 'command': command, 'device': spec.get('device', 'cuda')}) + '\n')
    print('Training output is also saved to', root / 'run.log', flush=True)
    with (root / 'run.log').open('a', buffering=1) as log:
        process = subprocess.Popen(command, cwd=root / 'source', env=env, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, errors='replace', bufsize=1)
        try:
            for line in process.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                log.write(line)
            code = process.wait()
        except KeyboardInterrupt:
            process.terminate()
            process.wait()
            raise
    if code:
        raise SystemExit(code)


def status(args):
    root = args.output.resolve(strict=True)
    spec = _kind(root)
    if not spec['condition'].startswith('L'):
        run_dir = root / 'runs' / spec['run_id']
        item = json.loads((root / 'registry.json').read_text())['runs'][spec['run_id']]
    else:
        run_dir = root / 'training'
        item = None
    settings = {'workers': spec.get('workers'), 'rollout_steps': spec.get('rollout_steps'),
                'batch_size': spec.get('batch_size')}
    if any(value is None for value in settings.values()):
        settings_path = (root / 'specs' / spec['spec_file'] if 'spec_file' in spec
                         else run_dir / 'protocol.json')
        try:
            saved = json.loads(settings_path.read_text())
            if not isinstance(saved, dict):
                raise ValueError('Invalid protocol')
            saved = saved.get('spec', saved)
            if not isinstance(saved, dict):
                raise ValueError('Invalid protocol settings')
            for key, saved_key in (('workers', 'workers'), ('rollout_steps', 'n_steps'),
                                   ('batch_size', 'batch_size')):
                if settings[key] is None:
                    settings[key] = saved.get(saved_key)
        except (OSError, ValueError, TypeError):
            pass  # A not-yet-written or partially written protocol is not live state.
    progress = None
    path = run_dir / 'progress.jsonl'
    if path.exists():
        from pokemon_game.experiment_status import last_complete_json_line
        progress = last_complete_json_line(path)
    checkpoints = sorted((run_dir / 'checkpoints').glob('step-*')) if run_dir.exists() else []
    latest = int(checkpoints[-1].name.split('-')[1]) if checkpoints else None
    live = False
    with (root / '.run.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(lock, fcntl.LOCK_UN)
        except BlockingIOError:
            live = True
    print(json.dumps({'condition': spec['condition'], 'seed': spec['seed'], 'target': spec['target'],
                      **settings,
                      'runner_lock_held': live, 'latest_complete_rollout': progress,
                      'latest_checkpoint': latest, 'recorded_registry_state': item,
                      'log': str(root / 'run.log'),
                      'note': 'A held lock indicates an owner, not necessarily active compute; check thermal events.'},
                     indent=2, allow_nan=False))


def describe_conditions(args):
    """Display condition definitions without preparing or running anything."""
    from pokemon_game.guidance_training import GUIDANCE_MODES

    suite = (args.baseline_suite or B_SUITE).resolve()
    rows = []
    for condition in CONDITIONS:
        if condition in GUIDANCE_MODES:
            mode = GUIDANCE_MODES[condition]
            rows.append({'condition': condition, 'executive': mode.executive,
                         'retrieval': mode.retrieval, 'memory': mode.memory})
        else:
            path = suite / 'specs' / f'{condition}-seed-0.json'
            if path.is_file():
                spec = json.loads(path.read_text())
                rows.append({'condition': condition, 'curriculum': spec['curriculum'],
                             'battle_handoff': spec['battle_handoff'], 'reward_package': spec['reward_package'],
                             'teacher_initialization': spec['teacher_initialization'],
                             'teacher_distillation': spec['teacher_distillation']})
            else:
                rows.append({'condition': condition, 'specification': 'unavailable'})
    if args.json:
        print(json.dumps(rows, indent=2))
        return
    for row in rows:
        details = ', '.join(f'{key}={value}' for key, value in row.items() if key != 'condition')
        print(f"{row['condition']}: {details}")


def evaluate(args):
    root = args.output.resolve(strict=True)
    spec = _kind(root)
    if not spec['condition'].startswith('L'):
        raise ValueError('B runs already evaluate initial and final checkpoints; inspect their evaluations directory')
    from pokemon_game import guidance_training as guidance
    guidance.verify(root)
    training = root / 'training'
    protocol = json.loads((training / 'protocol.json').read_text())
    identity = protocol['identity']
    if args.checkpoint == 'initial':
        model = training / 'initial_model.zip'
        label = 'initial'
        meta = json.loads((training / 'initial_model.json').read_text())
        if meta.get('identity') != identity or _hash(model) != meta.get('sha256'):
            raise ValueError('Initial model integrity check failed')
    else:
        checkpoints = sorted((training / 'checkpoints').glob('step-*'))
        if not checkpoints:
            raise ValueError('No complete checkpoints')
        checkpoint = checkpoints[-1]
        manifest = json.loads((checkpoint / 'manifest.json').read_text())
        if manifest.get('version') == 'guidance-checkpoint-v2':
            guidance.validate_checkpoint(checkpoint, identity, protocol['spec']['workers'], protocol['spec']['n_steps'])
        else:
            files = manifest.get('files', {})
            if (manifest.get('version') != 'oracle-checkpoint-v1'
                    or manifest.get('identity') != identity
                    or set(files) != {'model.zip', 'rng.pt', 'samplers.json'}):
                raise ValueError('Checkpoint manifest is invalid')
            if any(_hash(checkpoint / name) != expected for name, expected in files.items()):
                raise ValueError('Checkpoint integrity check failed')
        if manifest.get('timesteps') != int(checkpoint.name.split('-')[1]):
            raise ValueError('Checkpoint directory and transition count differ')
        model, label = checkpoint / 'model.zip', checkpoint.name
    if not model.is_file():
        raise FileNotFoundError(model)
    states = getattr(args, 'states', None)
    seeds = getattr(args, 'stochastic_seeds', None)
    states = ['heldout-08', 'heldout-12'] if states is None else states
    seeds = [0, 1, 2, 3, 4] if seeds is None else seeds
    if (args.horizon < 1 or not states or len(states) != len(set(states))
            or any(seed < 0 for seed in seeds) or len(seeds) != len(set(seeds))):
        raise ValueError('Horizon must be positive; states and stochastic seeds must be unique')
    custom_output = getattr(args, 'evaluation_output', None)
    dest = (Path(custom_output).resolve() if custom_output is not None
            else root / 'evaluations' / f'{label}-h{args.horizon}')
    if dest.exists():
        raise FileExistsError(f'Evaluation already exists: {dest}')
    dest.parent.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, '-u', '-m', 'pokemon_game.evaluate_oracle_causality',
               '--checkpoint', str(model), '--dataset', spec['dataset'], '--output', str(dest),
               '--horizon', str(args.horizon), '--states', *states,
               '--stochastic-seeds', *map(str, seeds), '--device', getattr(args, 'device', 'cpu')]
    env = os.environ.copy()
    env.update({'PYTHONPATH': str(root / 'source'), 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'})
    print('Evaluating supplied goals and matching null-goal trajectories; not the executive itself.', flush=True)
    subprocess.run(command, cwd=root / 'source', env=env, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True,
                                metavar='{conditions,start,prepare,run,status,evaluate}')
    def selection(p):
        p.add_argument('--condition', choices=CONDITIONS, required=True)
        p.add_argument('--seed', type=int, default=0, help='Nonnegative training seed; pretrained runs need a matching checkpoint')
        p.add_argument('--transitions', type=int, default=100_000)
        p.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
        p.add_argument('--reward', choices=('native', 'g0'), default='native',
                       help='Use the original G0 reward and environment for a guidance condition')
        p.add_argument('--initialization', choices=('native', 'scratch'), default='native',
                       help='Initialize a guidance policy randomly instead of from B2')
        p.add_argument('--workers', type=int, help='Guidance emulator workers (default 8)')
        p.add_argument('--rollout-steps', type=int, help='PPO steps per worker per rollout (default 512)')
        p.add_argument('--batch-size', type=int, help='PPO minibatch size; must divide the rollout')
        p.add_argument('--checkpoint-every', type=int,
                       help='Guidance checkpoint interval in transitions (default four rollouts)')
        p.add_argument('--guidance-suite', type=Path, help='Frozen guidance source suite')
        p.add_argument('--baseline-suite', type=Path, help='Frozen G0/B source suite')
        p.add_argument('--output', type=Path, required=True)
    def scheduling(p):
        p.add_argument('--cpus', type=int, default=8)
        p.add_argument('--hot', type=float, default=98)
        p.add_argument('--cool', type=float, default=90)
        p.add_argument('--no-thermal', action='store_true', help='Explicitly run without the thermal supervisor')
    p = sub.add_parser('start', help='Prepare and start a new experiment')
    selection(p); scheduling(p); p.set_defaults(func=start)
    p = sub.add_parser('prepare', help='Freeze inputs for one condition and seed')
    selection(p); p.set_defaults(func=prepare)
    p = sub.add_parser('run', help='Start or resume one prepared experiment')
    p.add_argument('--output', type=Path, required=True)
    scheduling(p); p.set_defaults(func=run)
    p = sub.add_parser('status', help='Inspect rollout, checkpoint and lock state')
    p.add_argument('--output', type=Path, required=True)
    p.set_defaults(func=status)
    p = sub.add_parser('evaluate', help='Run a fixed-start goal/null policy evaluation for an L condition')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--checkpoint', choices=('initial', 'latest'), default='latest')
    p.add_argument('--horizon', type=int, default=120)
    p.add_argument('--states', nargs='+', help='Held-out state IDs (defaults to heldout-08 and heldout-12)')
    p.add_argument('--stochastic-seeds', type=int, nargs='*', help='Action-sampling seeds; no values means deterministic only')
    p.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    p.add_argument('--evaluation-output', type=Path, help='New directory for this evaluation')
    p.set_defaults(func=evaluate)
    p = sub.add_parser('conditions', help='List executive, knowledge and baseline settings')
    p.add_argument('--baseline-suite', type=Path, help='Frozen G0/B source suite')
    p.add_argument('--json', action='store_true', help='Output structured JSON')
    p.set_defaults(func=describe_conditions)
    p = sub.add_parser('_worker')
    p.add_argument('--output', type=Path, required=True)
    p.set_defaults(func=_worker)
    args = parser.parse_args()
    if args.command in ('start', 'prepare') and not 0 <= args.seed < 2**32:
        parser.error('Training seed must be between 0 and 2^32-1')
    if args.command in ('start', 'run') and (args.cpus < 1 or args.cool >= args.hot):
        parser.error('CPU count must be positive and cool must be below hot')
    args.func(args)


if __name__ == '__main__':
    main()
