"""Prepare, run, inspect, and later extend the controlled PPO experiment suite."""
import argparse
import fcntl
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from pokemon_game.experiment_registry_5m import locked, update, write

ROOT=Path(__file__).resolve().parent.parent
UPSTREAM='5fa47ef0575f35a22b1b50367b7f317bcf815747'
MATRIX=ROOT/'research/controlled_experiments/ppo-matrix-20m-5k-v2.json'
STATES=ROOT/'research/controlled_experiments/states-v1.json'
QUANTUM=8*512
TARGET_5M=QUANTUM*((5_000_000+QUANTUM-1)//QUANTUM)
TARGET_50M=QUANTUM*((50_000_000+QUANTUM-1)//QUANTUM)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for c in iter(lambda:f.read(1<<20),b''):h.update(c)
    return h.hexdigest()


def digest_obj(obj):return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def source_copy(dest):
    dest.mkdir(parents=True)
    for folder in ('pokemon_game','v2'):
        root=ROOT/folder
        for p in root.rglob('*.py'):
            if any(part in ('data','__pycache__','runs','sessions') or part.startswith('session_') for part in p.relative_to(root).parts):continue
            target=dest/p.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,target)
    files=['v2/events.json','v2/map_data.json','research/controlled_experiments/states-v1.json',
           'pokemon_rag/data/pret-pokered/processed/lookups.json','PokemonRed.gb','init.state','has_pokedex.state',
           'pokemon_game/data/cache-benchmark-20261127/pallet-post-starter.state','v2/runs/poke_125829120_steps.zip']
    for item in files:
        src=ROOT/item;target=dest/item;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,target)
    upstream=dest/'upstream-v2';upstream.mkdir()
    for name in ('red_gym_env_v2.py','global_map.py','map_data.json','events.json','baseline_fast_v2.py'):
        r=subprocess.run(['git','show',f'{UPSTREAM}:v2/{name}'],cwd=ROOT,capture_output=True,check=True)
        (upstream/name).write_bytes(r.stdout)
    return {str(p.relative_to(dest)):sha(p) for p in sorted(dest.rglob('*')) if p.is_file()}


def prepare(args):
    root=args.root.resolve()
    if root.exists():raise FileExistsError(f'Choose a new suite directory: {root}')
    matrix=json.loads(MATRIX.read_text());state_manifest=json.loads(STATES.read_text())
    for name,expected in matrix['candidate_environment_sha256'].items():
        if sha(ROOT/name)!=expected:raise ValueError(f'B-matrix source hash changed: {name}')
    if sha(ROOT/'PokemonRed.gb')!=state_manifest['rom_sha256']:raise ValueError('ROM hash mismatch')
    for state in state_manifest['states']:
        if sha(ROOT/state['path'])!=state['sha256']:raise ValueError(f"Save mismatch: {state['id']}")
    teacher=matrix['training']['teacher_checkpoint']
    if sha(ROOT/teacher)!=matrix['training']['teacher_sha256']:raise ValueError('Teacher checkpoint hash mismatch')
    root.mkdir(parents=True)
    source=root/'source';hashes=source_copy(source)
    (root/'specs').mkdir();(root/'runs').mkdir();(root/'logs').mkdir()
    conditions=[{'id':'G0','curriculum':'control','wild_battle_handoff':False,'reward_package':False,
                 'teacher_initialization':False,'teacher_distillation':False}]+matrix['conditions']
    if args.include_spatial:
        conditions.append({'id':'S','curriculum':'adaptive','wild_battle_handoff':True,'reward_package':True,
            'teacher_initialization':True,'teacher_distillation':False,'spatial_condition':True})
    versions={n:importlib.metadata.version(n) for n in ('stable-baselines3','gymnasium','torch','pyboy','numpy')}
    data={'version':1,'created_unix':time.time(),'requested_transitions':5_000_000,'target_transitions':TARGET_5M,
          'future_50m_target':TARGET_50M,'episode_limit':args.episode_steps,'training_seeds':[0,1,2],
          'queue':{'state':'prepared','pid':None},'runs':{},'source_sha256':hashes,
          'inputs':{'matrix_sha256':sha(MATRIX),'state_manifest_sha256':sha(STATES),'upstream_commit':UPSTREAM,
                    'teacher_sha256':matrix['training']['teacher_sha256'],'python':sys.version,'packages':versions},
          'scheduling':{'cpu_affinity':[24,25,26,27],'supervisor_hot_c':95,'supervisor_cool_c':85,
             'stable_seconds':3,'on_seconds':30,'off_seconds':1,'temperature_only':True,'device':'cpu'},
          'evaluation':{'horizons':[300,1000],'deterministic':True,'stochastic_seeds':[0,1,2,3,4],
                        'scheduled_points':[0,102400]+list(range(1024000,TARGET_50M,1024000))+[TARGET_5M],
                        'note':'Initial, around 100K, around each 1M, and stage final; external scorecard episodes are additional work.'},
          'capabilities':{'G10 LLM-only':'blocked: matched executive integration pending',
              'G4 RAG guidance':'blocked: matched executive integration pending',
              'G7 MeMo guidance':'blocked: knowledge and matched executive validation pending',
              'G11 integrated':'blocked: component comparisons pending',
              'trainer battles':'blocked: battle controller incomplete',
              'visual novelty':'blocked: representation and synchronization unresolved'},
          'limitations':['One condition runs at a time; 5M targets round up to 5,001,216 transitions.',
              'Policy, PPO optimizer, learner RNG, teacher optimizer when applicable, and adaptive archive are checkpointed.',
              'Continuation restarts emulator workers and episode histories; it is not bitwise-equivalent to an uninterrupted trajectory.',
              'S replaces B5 hash novelty with persistent spatial novelty but retains XP; scripted movement remains incompletely detected.',
              'A G0 uses a pinned upstream environment and is not a single-factor local control.']}
    for seed in (0,1,2):
        for condition in conditions:
            name=condition['id'];run_id=f'{name}-seed-{seed}'
            spec={'run_id':run_id,'condition':name,'seed':seed,'workers':8,'n_steps':512,'batch_size':512,'epochs':1,
                  'gamma':.997,'learning_rate':.0003,'ent_coef':.01,'max_episode_steps':args.episode_steps,
                  'curriculum':condition['curriculum'],'battle_handoff':condition['wild_battle_handoff'],
                  'reward_package':condition['reward_package'],'teacher_initialization':condition['teacher_initialization'],
                  'teacher_distillation':condition['teacher_distillation'],'spatial_condition':condition.get('spatial_condition',False),
                  'teacher_checkpoint':teacher,'teacher_sha256':matrix['training']['teacher_sha256'],
                  'teacher_interval':5,'teacher_samples':2048,'teacher_batch_size':512,'teacher_learning_rate':.00003,
                  'start_state':'pokemon_game/data/cache-benchmark-20261127/pallet-post-starter.state',
                  'device':'cpu','checkpoint_interval':102400,'evaluation_points':data['evaluation']['scheduled_points']}
            spec['identity_sha256']=digest_obj(spec)
            (root/'specs'/f'{run_id}.json').write_text(json.dumps(spec,indent=2)+'\n')
            data['runs'][run_id]={'condition':name,'seed':seed,'state':'queued','phase':'not_started',
                'timesteps':0,'target':TARGET_5M,'checkpoint':None,'pid':None,'spec_sha256':sha(root/'specs'/f'{run_id}.json')}
    write(root,data)
    print(f'Prepared {len(data["runs"])} runs at {root}; no job started.')


def verify_source(root,data):
    source=root/'source'
    for name,digest in data['source_sha256'].items():
        if sha(source/name)!=digest:raise ValueError(f'Frozen source/input changed: {name}')
    versions={n:importlib.metadata.version(n) for n in data['inputs']['packages']}
    if versions!=data['inputs']['packages'] or sys.version!=data['inputs']['python']:
        raise ValueError('Python or dependency version changed')


def verify_spec(path, item):
    if sha(path) != item['spec_sha256']:
        raise ValueError(f'Frozen experiment specification changed: {path.name}')
    spec = json.loads(path.read_text())
    identity = spec.pop('identity_sha256')
    if digest_obj(spec) != identity:
        raise ValueError(f'Experiment identity mismatch: {path.name}')


def latest(run_dir):
    paths=sorted((run_dir/'checkpoints').glob('step-*')) if (run_dir/'checkpoints').exists() else []
    return paths[-1] if paths else None


def power_snapshot(cpus):
    paths=[Path('/sys/devices/system/cpu/intel_pstate/no_turbo'),Path('/sys/firmware/acpi/platform_profile')]
    for i in cpus:
        paths.extend([Path(f'/sys/devices/system/cpu/cpu{i}/cpufreq/scaling_governor'),Path(f'/sys/devices/system/cpu/cpu{i}/cpufreq/energy_performance_preference')])
    out={}
    for path in paths:
        try:out[str(path)]=path.read_text().strip()
        except OSError:out[str(path)]=None
    return out


def validate_supervisor(cpus, scheduling):
    if os.sched_getaffinity(0)!=set(cpus):raise RuntimeError('Queue must use the specified CPU affinity')
    argv=Path(f'/proc/{os.getppid()}/cmdline').read_bytes().split(b'\0')
    if not any(b'thermal_supervisor.py' in x for x in argv):raise RuntimeError('Queue must run under the thermal supervisor')
    def get(key):
        k=key.encode();return argv[argv.index(k)+1].decode() if k in argv else None
    expected={'--cpus':float(len(cpus)), '--hot':float(scheduling['supervisor_hot_c']),
              '--cool':float(scheduling['supervisor_cool_c']), '--stable-seconds':float(scheduling['stable_seconds']),
              '--on-seconds':float(scheduling['on_seconds']), '--off-seconds':float(scheduling['off_seconds'])}
    if ((b'--temperature-only' in argv) != bool(scheduling['temperature_only']) or
        any(get(k) is None or float(get(k))!=v for k,v in expected.items())):
        raise RuntimeError('Thermal supervisor settings mismatch')


def run(args):
    root=args.root.resolve(strict=True);data=json.loads((root/'registry.json').read_text())
    validate_supervisor(data['scheduling']['cpu_affinity'],data['scheduling']);verify_source(root,data)
    with (root/'.queue.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('Another queue already owns this suite')
        baseline=power_snapshot(data['scheduling']['cpu_affinity'])
        previous=data['queue'].get('power_settings')
        if previous is not None and baseline!=previous:raise RuntimeError('Power settings differ from the original suite')
        update(root,state='running',pid=os.getpid(),power_settings=baseline,started_unix=time.time(),error=None)
        env=os.environ.copy();env.update({'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1',
                                           'MPLCONFIGDIR':'/tmp/pokemon-5m-mpl','PYTHONPATH':str(root/'source')})
        active={}
        try:
            pending=[run_id for run_id,item in data['runs'].items()
                     if item['state']!='completed' or item['timesteps']<item['target']]
            limit=data['scheduling'].get('concurrency',1)
            if not isinstance(limit,int) or not 1<=limit<=6:raise ValueError('Invalid concurrency limit')
            while pending or active:
                while pending and len(active)<limit:
                    run_id=pending.pop(0)
                    data=json.loads((root/'registry.json').read_text());item=data['runs'][run_id]
                    if power_snapshot(data['scheduling']['cpu_affinity'])!=baseline:raise RuntimeError('Power settings changed')
                    verify_source(root,data)
                    spec=root/'specs'/f'{run_id}.json';run_dir=root/'runs'/run_id
                    verify_spec(spec,item)
                    resume=latest(run_dir)
                    cmd=[sys.executable,'-u','-m','pokemon_game.resumable_ppo_5m','--suite',str(root),'--spec',str(spec),'--target',str(item['target'])]
                    if data['scheduling'].get('device','cpu') != 'cpu':
                        cmd+=['--device',data['scheduling']['device']]
                    if resume:cmd+=['--resume',str(resume)]
                    update(root,run_id,state='queued',phase='starting',error=None)
                    print(f'[suite] {run_id} starting'+(f' from {resume.name}' if resume else ''),flush=True)
                    log=(root/'logs'/f'{run_id}.log').open('a',buffering=1)
                    try: proc=subprocess.Popen(cmd,cwd=root/'source',env=env,stdout=log,stderr=subprocess.STDOUT)
                    except BaseException: log.close();raise
                    active[run_id]=(proc,log)
                    update(root,state='running',current=list(active))
                for run_id,(proc,log) in list(active.items()):
                    code=proc.poll()
                    if code is None:continue
                    log.close();del active[run_id]
                    update(root,current=list(active))
                    if code:
                        update(root,run_id,state='failed',phase='failed',exit_code=code,pid=None)
                        raise RuntimeError(f'{run_id} exited {code}; see logs/{run_id}.log')
                    finished=json.loads((root/'registry.json').read_text())['runs'][run_id]
                    if finished['state']!='completed' or finished.get('timesteps',0)<finished['target']:
                        raise RuntimeError(f'{run_id} exited without recording a completed target')
                    print(f'[suite] {run_id} completed',flush=True)
                if active:time.sleep(1)
            update(root,state='complete',current=None,pid=None,finished_unix=time.time())
        except Exception as exc:
            for run_id,(proc,log) in active.items():
                if proc.poll() is None:proc.terminate()
            for run_id,(proc,log) in active.items():
                try:proc.wait(timeout=10)
                except subprocess.TimeoutExpired:proc.kill();proc.wait()
                log.close()
                item=json.loads((root/'registry.json').read_text())['runs'][run_id]
                if proc.returncode!=0 or item['state']!='completed':
                    update(root,run_id,state='interrupted',phase='interrupted',pid=None,
                           error='Stopped after another run or queue operation failed; resume from last checkpoint.')
            update(root,state='failed',pid=None,error=f'{type(exc).__name__}: {exc}',finished_unix=time.time())
            raise


def status(args):
    root=args.root.resolve(strict=True)
    while True:
        data=json.loads((root/'registry.json').read_text())
        current=data['queue'].get('current') or '-'
        if isinstance(current,list):current=', '.join(current)
        print(f"Queue: {data['queue']['state']} | Current: {current}")
        print(f"{'Run':<16} {'State':<11} {'Phase':<13} {'Transitions':>13} {'Target':>13} {'Progress':>9}")
        for key,r in data['runs'].items():
            n=r.get('timesteps',0);target=r['target']
            print(f"{key:<16} {r['state']:<11} {r.get('phase','-'):<13} {n:>13,} {target:>13,} {100*n/target:>8.2f}%")
        print('\nBlocked tracks:')
        for key,value in data['capabilities'].items():print(f'  {key}: {value}')
        if not args.watch:break
        print(f'\nRefreshing in {args.watch:g}s; Ctrl+C to stop.\n',flush=True);time.sleep(args.watch)


def extend(args):
    root=args.root.resolve(strict=True)
    if args.target!=50_000_000:raise ValueError('Only the planned 50M continuation is supported')
    with locked(root):
        data=json.loads((root/'registry.json').read_text())
        if data['queue']['state']=='running':raise RuntimeError('Stop or complete the queue before extending')
        selected=args.runs or list(data['runs'])
        for name in selected:
            if name not in data['runs']:raise ValueError(f'Unknown run: {name}')
            r=data['runs'][name]
            if r['state']!='completed' or r['timesteps']<TARGET_5M or not r.get('checkpoint'):
                raise ValueError(f'{name} has not completed its 5M stage with a checkpoint')
        for name in selected:
            r=data['runs'][name];r['target']=TARGET_50M;r['state']='queued';r['phase']='awaiting_50m_continuation'
        data.setdefault('extensions',[]).append({'time':time.time(),'target':TARGET_50M,'runs':selected})
        data['queue'].update({'state':'prepared','current':None,'pid':None});write(root,data)
    print(f'Prepared {len(selected)} runs for {TARGET_50M:,} total transitions; queue not started.')


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    a=sub.add_parser('prepare');a.add_argument('--root',type=Path,required=True);a.add_argument('--episode-steps',type=int,choices=(300,5000),default=5000);a.add_argument('--include-spatial',action='store_true');a.set_defaults(func=prepare)
    a=sub.add_parser('run');a.add_argument('--root',type=Path,required=True);a.set_defaults(func=run)
    a=sub.add_parser('status');a.add_argument('--root',type=Path,required=True);a.add_argument('--watch',type=float,help='Refresh interval in seconds');a.set_defaults(func=status)
    a=sub.add_parser('extend');a.add_argument('--root',type=Path,required=True);a.add_argument('--target',type=int,required=True);a.add_argument('--runs',nargs='+');a.set_defaults(func=extend)
    args=p.parse_args();args.func(args)


if __name__=='__main__':main()
