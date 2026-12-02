"""Execute a prepared v4 B screen sequentially under the documented thermal supervisor."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from pokemon_game.common_scorecard_v4 import validate_inputs
from pokemon_game.curriculum_experiment import ROOT


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    temp=path.with_suffix('.tmp'); temp.write_text(json.dumps(value,indent=2)+'\n'); os.replace(temp,path)


def power_snapshot(cpus):
    paths=[Path('/sys/devices/system/cpu/intel_pstate/no_turbo'),Path('/sys/firmware/acpi/platform_profile')]
    for i in cpus:
        paths.extend([Path(f'/sys/devices/system/cpu/cpu{i}/cpufreq/scaling_governor'),
                      Path(f'/sys/devices/system/cpu/cpu{i}/cpufreq/energy_performance_preference')])
    result={}
    for p in paths:
        try: result[str(p)]=p.read_text().strip()
        except OSError: result[str(p)]=None
    return result


def validate_plan(plan):
    matrix=ROOT/'research/controlled_experiments/ppo-matrix-20m-5k-v2.json'
    states=ROOT/'research/controlled_experiments/states-v1.json'
    if sha(matrix)!=plan['frozen_matrix_sha256'] or sha(states)!=plan['state_manifest_sha256']:
        raise ValueError('Frozen matrix or state manifest changed')
    manifest=json.loads(matrix.read_text())
    versions={'python':sys.version,'packages':{name:importlib.metadata.version(name) for name in ('stable-baselines3','gymnasium','torch','pyboy','numpy')}}
    if versions != plan['software_versions']: raise ValueError('Python or dependency version changed')
    for name,digest in {**manifest['candidate_environment_sha256'],**plan['source_sha256']}.items():
        if sha(ROOT/name)!=digest: raise ValueError(f'Source changed: {name}')
    if sha(ROOT/manifest['training']['teacher_checkpoint'])!=manifest['training']['teacher_sha256']:
        raise ValueError('Teacher checkpoint changed')
    validate_inputs(json.loads(states.read_text()),ROOT/'PokemonRed.gb')


def validate_schedule(plan, plan_path):
    """Reject modified commands, budgets, seeds or evaluation settings."""
    from pokemon_game.screening_plan_v4 import build
    first=plan['runs'][0]['train']
    output_root=Path(first[first.index('--output')+1]).parents[1]
    expected=build(output_root,plan_path)
    for item in expected['supplementary_upstream']['runs']:
        item.pop('manifest_payload')
    if plan != expected:
        raise ValueError('Screening schedule differs from its frozen generator')


def execute(command, log, env):
    with log.open('w',buffering=1) as stream:
        result=subprocess.run(command,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT)
    if result.returncode: raise RuntimeError(f'Command failed with {result.returncode}; see {log}')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True)
    parser.add_argument('--include-g0',action='store_true',help='Also run three supplementary upstream G0 seeds')
    args=parser.parse_args()
    plan_path=args.plan.resolve(strict=True); plan=json.loads(plan_path.read_text())
    cpus=set(plan['scheduling']['cpu_affinity'])
    if os.sched_getaffinity(0)!=cpus: raise RuntimeError('Use the documented CPU affinity')
    parent=Path(f'/proc/{os.getppid()}/cmdline').read_bytes().replace(b'\0',b' ')
    if b'thermal_supervisor.py' not in parent: raise RuntimeError('Launch through the documented thermal supervisor')
    args_list=Path(f'/proc/{os.getppid()}/cmdline').read_bytes().split(b'\0')
    def arg_value(flag):
        key=flag.encode()
        return args_list[args_list.index(key)+1].decode() if key in args_list else None
    required={'--cpus':4.,'--hot':95.,'--cool':85.,'--stable-seconds':3.,'--on-seconds':30.,'--off-seconds':1.}
    if b'--temperature-only' not in args_list or any(arg_value(k) is None or float(arg_value(k))!=v for k,v in required.items()):
        raise RuntimeError('Thermal supervisor settings differ from the documented protocol')
    validate_plan(plan); validate_schedule(plan,plan_path)
    first=plan['runs'][0]['train']; output_root=Path(first[first.index('--output')+1]).parents[1]
    output_root.mkdir(parents=True,exist_ok=False)
    initial_power=power_snapshot(cpus)
    status={'stage':'running','plan_sha256':sha(plan_path),'cpu_affinity':sorted(cpus),
            'power_settings_at_start':initial_power,'completed':[],'started_unix':time.time()}
    write(output_root/'status.json',status)
    env=os.environ.copy(); env.update({'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1',
                                        'MPLCONFIGDIR':'/tmp/pokemon-screen-mpl','PYTHONPATH':str(ROOT)})
    try:
        runs=plan['runs'] + (plan['supplementary_upstream']['runs'] if args.include_g0 else [])
        for run in runs:
            validate_plan(plan); validate_schedule(plan,plan_path)
            if power_snapshot(cpus)!=initial_power: raise RuntimeError('Power settings changed; stop before next condition')
            run_dir=output_root/f"seed-{run['seed']}"; run_dir.mkdir(exist_ok=True)
            name=run['condition']; status['current']={'seed':run['seed'],'condition':name,'phase':'train'}
            write(output_root/'status.json',status)
            if 'prepare' in run:
                if sha(run['manifest_path']) != run['manifest_sha256']: raise ValueError('Upstream seed manifest changed')
                print(f"[screen] seed {run['seed']} {name}: prepare frozen upstream",flush=True)
                execute(run['prepare'],run_dir/f'{name}-prepare.log',env)
            print(f"[screen] seed {run['seed']} {name}: training",flush=True)
            execute(run['train'],run_dir/f'{name}-train.log',env)
            for index,command in enumerate(run['evaluate']):
                phase=('initial','final')[index]
                if power_snapshot(cpus)!=initial_power: raise RuntimeError('Power settings changed; stop before evaluation')
                status['current']['phase']=phase; write(output_root/'status.json',status)
                print(f"[screen] seed {run['seed']} {name}: {phase} common evaluation",flush=True)
                execute(command,run_dir/f'{name}-{phase}-eval.log',env)
            status['completed'].append({'seed':run['seed'],'condition':name})
            write(output_root/'status.json',status)
        status.update({'stage':'complete','current':None,'finished_unix':time.time()})
        write(output_root/'status.json',status)
    except Exception as exc:
        status.update({'stage':'failed','error':f'{type(exc).__name__}: {exc}','finished_unix':time.time()})
        write(output_root/'status.json',status)
        raise


if __name__=='__main__': main()
