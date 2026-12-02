"""Separate sequential matched goal-completion bonus investigation."""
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

from pokemon_game.oracle_navigation import digest
from pokemon_game.train_oracle_bonus_v1 import FILES, STAGES, validate_checkpoint

ROOT=Path(__file__).resolve().parents[1]
CONDITIONS={'R0':('b2',0.0,0.0),'R1':('b2',0.0,1.0)}
EXTRA=('pokemon_game/evaluate_oracle_causality.py','pokemon_game/oracle_bonus_suite_v1.py',
       'pokemon_game/value_function.py')


def runtime():
    return {'python':sys.version,'packages':{name:importlib.metadata.version(name) for name in
        ('stable-baselines3','gymnasium','torch','pyboy','numpy')}}


def atomic(path,data):
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n');os.replace(temp,path)


def read(root):return json.loads((root/'suite.json').read_text())


def pin_sources(root):
    root=Path(root).resolve(strict=True);protocol=read(root)
    if protocol.get('source_sha256'):raise ValueError('Suite sources are already pinned')
    if json.loads((root/'queue-status.json').read_text())['state']!='prepared':
        raise ValueError('Only a prepared, inactive suite may be pinned')
    backup=root/'suite-before-source-pinning.json'
    if backup.exists():raise FileExistsError(backup)
    shutil.copyfile(root/'suite.json',backup)
    names=(*FILES,*EXTRA)
    for name in names:
        dest=root/'source'/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,dest)
    protocol['source_sha256']={name:digest(ROOT/name) for name in names}
    protocol['runtime']=runtime()
    protocol['evaluation'].setdefault('final_extra_horizons',[300,1000])
    atomic(root/'suite.json',protocol)
    (root/'suite.sha256').write_text(digest(root/'suite.json')+'\n')


def prepare(args):
    root=args.root.resolve();root.mkdir(parents=True,exist_ok=True);dataset=args.dataset.resolve(strict=True)
    path=root/'suite.json'
    if path.exists():raise FileExistsError(path)
    names=(*FILES,*EXTRA)
    sources={name:digest(ROOT/name) for name in names}
    for name in names:
        dest=root/'source'/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,dest)
    protocol={'version':'oracle-bonus-suite-v1','dataset':str(dataset),'dataset_sha256':digest(dataset/'manifest.json'),
        'conditions':CONDITIONS,'seeds':[0,1,2],'stages':STAGES,'device':'cuda',
        'evaluation':{'states':['heldout-08','heldout-12'],'horizon':120,'final_extra_horizons':[300,1000],
                      'stochastic_seeds':[0,1,2,3,4]},
        'source_sha256':sources,'runtime':runtime(),'concurrency':1,
        'note':'Separate matched goal-bonus investigation; not L0–L5. Existing suite remains untouched.'}
    with path.open('x') as f:json.dump(protocol,f,indent=2);f.write('\n')
    (root/'suite.sha256').write_text(digest(path)+'\n')
    (root/'logs').mkdir(exist_ok=True)
    atomic(root/'queue-status.json',{'state':'prepared','current':None,'updated_unix':time.time()})
    print(f'Prepared {path}; no jobs launched.')


def validate_eval(path,checkpoint_file,dataset,protocol,horizon=None):
    report=json.loads((path/'summary.json').read_text())
    ev=protocol['evaluation'];horizon=ev['horizon'] if horizon is None else horizon
    goals=json.loads((dataset/'manifest.json').read_text())['goals']
    expected={(state,mode,seed,goal) for state in ev['states']
        for mode,seed in [('deterministic',0)]+[('stochastic',s) for s in ev['stochastic_seeds']]
        for goal in (None,*goals)}
    observed=[(x['state_id'],x['mode'],x['seed'],x['goal']) for x in report.get('episodes',[])]
    if (report.get('checkpoint_sha256')!=digest(checkpoint_file) or
        report.get('dataset_manifest_sha256')!=digest(dataset/'manifest.json') or
        report.get('horizon')!=horizon or len(observed)!=len(expected) or set(observed)!=expected or
        not report.get('initial_observations_identical_across_goals')):
        raise ValueError(f'Incompatible or incomplete evaluation: {path}')


def run(args):
    root=args.root.resolve(strict=True);protocol=read(root);dataset=Path(protocol['dataset'])
    if digest(root/'suite.json')!=(root/'suite.sha256').read_text().strip():raise ValueError('Oracle suite protocol changed')
    if digest(dataset/'manifest.json')!=protocol['dataset_sha256']:raise ValueError('Oracle dataset changed')
    if runtime()!=protocol['runtime']:raise ValueError('Oracle suite runtime or dependencies changed')
    if any(digest(ROOT/name)!=expected for name,expected in protocol['source_sha256'].items()):
        raise ValueError('Oracle suite source changed; use a new suite or restore the frozen source')
    if args.through not in protocol['stages']:raise ValueError('Unknown stage')
    with (root/'.suite.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('Another oracle queue is running')
        status={'state':'running','pid':os.getpid(),'current':None,'through':args.through,'updated_unix':time.time()}
        atomic(root/'queue-status.json',status)
        try:
            for target in protocol['stages']:
                if target>args.through:break
                for seed in protocol['seeds']:
                    for condition,(initialization,coefficient,bonus) in protocol['conditions'].items():
                        if digest(root/'suite.json')!=(root/'suite.sha256').read_text().strip():
                            raise ValueError('Oracle suite protocol changed during the queue')
                        if any(digest(ROOT/name)!=expected for name,expected in protocol['source_sha256'].items()):
                            raise ValueError('Oracle suite source changed during the queue')
                        name=f'{condition}-seed{seed}';run_dir=root/name;checkpoint=run_dir/'checkpoints'/f'step-{target:09d}'
                        status.update(current=name,phase='training',target=target,updated_unix=time.time());atomic(root/'queue-status.json',status)
                        if not checkpoint.exists():
                            cmd=[sys.executable,'-u','-m','pokemon_game.train_oracle_bonus_v1','--output',str(run_dir),
                                '--dataset',str(dataset),'--initialization',initialization,'--coefficient',str(coefficient),
                                '--bonus',str(bonus),
                                '--seed',str(seed),'--target',str(target),'--device',protocol['device']]
                            if run_dir.exists():
                                existing=sorted((run_dir/'checkpoints').glob('step-*'))
                                if not existing:raise RuntimeError(f'{name} has no complete checkpoint; inspect before restart')
                                cmd+=['--resume',str(existing[-1])]
                            print(f'[oracle] {name} training to {target:,}',flush=True)
                            with (root/'logs'/f'{name}.log').open('a',buffering=1) as log:
                                result=subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
                            if result.returncode:raise RuntimeError(f'{name} training failed ({result.returncode}); inspect its log')
                        run_protocol=json.loads((run_dir/'protocol.json').read_text())
                        actual=run_protocol['spec']
                        if (actual['initialization']!=initialization or actual['coefficient']!=coefficient or actual['bonus']!=bonus or
                            actual['seed']!=seed or actual['dataset_manifest_sha256']!=protocol['dataset_sha256'] or
                            actual['device']!=protocol['device']):
                            raise ValueError(f'{name} does not match suite protocol')
                        saved=validate_checkpoint(checkpoint,run_protocol['identity'])
                        if saved['timesteps']!=target:raise ValueError('Unexpected checkpoint target')
                        initial=run_dir/'initial_model.zip';initial_meta=json.loads((run_dir/'initial_model.json').read_text())
                        if initial_meta['identity']!=run_protocol['identity'] or initial_meta['sha256']!=digest(initial):
                            raise ValueError('Initial model hash or identity mismatch')
                        initial_eval=run_dir/'evaluation-initial'
                        status.update(phase='evaluating_initial',updated_unix=time.time());atomic(root/'queue-status.json',status)
                        if not (initial_eval/'summary.json').exists():
                            if initial_eval.exists():raise RuntimeError(f'Incomplete evaluation needs inspection: {initial_eval}')
                            ev=protocol['evaluation']
                            cmd=[sys.executable,'-u','-m','pokemon_game.evaluate_oracle_causality','--checkpoint',str(initial),
                                '--dataset',str(dataset),'--output',str(initial_eval),'--horizon',str(ev['horizon']),
                                '--states',*ev['states'],'--stochastic-seeds',*[str(x) for x in ev['stochastic_seeds']]]
                            print(f'[oracle] {name} evaluating initial policy',flush=True)
                            with (root/'logs'/f'{name}.log').open('a',buffering=1) as log:
                                result=subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
                            if result.returncode:raise RuntimeError(f'{name} initial evaluation failed ({result.returncode}); inspect its log')
                        validate_eval(initial_eval,initial,dataset,protocol)
                        ev=protocol['evaluation'];horizons=[ev['horizon']]
                        if target==protocol['stages'][-1]:horizons+=ev.get('final_extra_horizons',[])
                        for horizon in horizons:
                            suffix='' if horizon==ev['horizon'] else f'-h{horizon}'
                            evaluation=run_dir/f'evaluation-{target:09d}{suffix}'
                            status.update(phase=f'evaluating_{horizon}',updated_unix=time.time());atomic(root/'queue-status.json',status)
                            if not (evaluation/'summary.json').exists():
                                if evaluation.exists():raise RuntimeError(f'Incomplete evaluation needs inspection: {evaluation}')
                                cmd=[sys.executable,'-u','-m','pokemon_game.evaluate_oracle_causality','--checkpoint',str(checkpoint/'model.zip'),
                                    '--dataset',str(dataset),'--output',str(evaluation),'--horizon',str(horizon),
                                    '--states',*ev['states'],'--stochastic-seeds',*[str(x) for x in ev['stochastic_seeds']]]
                                print(f'[oracle] {name} evaluating at {target:,}, horizon {horizon}',flush=True)
                                with (root/'logs'/f'{name}.log').open('a',buffering=1) as log:
                                    result=subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
                                if result.returncode:raise RuntimeError(f'{name} evaluation failed ({result.returncode}); inspect its log')
                            validate_eval(evaluation,checkpoint/'model.zip',dataset,protocol,horizon)
            status.update(state='complete',phase='complete',current=None,pid=None,updated_unix=time.time())
        except Exception as exc:
            status.update(state='failed',error=f'{type(exc).__name__}: {exc}',pid=None,updated_unix=time.time())
            raise
        finally:atomic(root/'queue-status.json',status)


def status(args):
    root=args.root.resolve(strict=True);protocol=read(root);queue=json.loads((root/'queue-status.json').read_text())
    print(f"Queue: {queue['state']} | current: {queue.get('current')} | phase: {queue.get('phase')} | target: {queue.get('target')}")
    if queue.get('error'):print('Error:',queue['error'])
    print(f"{'Run':<12} {'Checkpoint':>12} {'Latest logged':>14} {'Evaluated stages':>22}")
    for seed in protocol['seeds']:
        for condition in protocol['conditions']:
            name=f'{condition}-seed{seed}';folder=root/name;paths=sorted((folder/'checkpoints').glob('step-*')) if folder.exists() else []
            step=int(paths[-1].name.split('-')[1]) if paths else 0
            progress=folder/'progress.jsonl';latest=step
            if progress.exists():
                try:
                    with progress.open() as stream:
                        for line in stream:latest=max(step,json.loads(line)['timesteps'])
                except (OSError,ValueError,KeyError):pass
            evals=(['initial'] if (folder/'evaluation-initial'/'summary.json').exists() else [])
            evals += [str(s) for s in protocol['stages'] if (folder/f'evaluation-{s:09d}'/'summary.json').exists()]
            print(f"{name:<12} {step:>12,} {latest:>14,} {','.join(evals) or '-':>22}")


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    a=sub.add_parser('prepare');a.add_argument('--root',type=Path,required=True);a.add_argument('--dataset',type=Path,required=True)
    b=sub.add_parser('run');b.add_argument('--root',type=Path,required=True);b.add_argument('--through',type=int,choices=STAGES,default=16384)
    c=sub.add_parser('status');c.add_argument('--root',type=Path,required=True)
    d=sub.add_parser('pin-sources');d.add_argument('--root',type=Path,required=True)
    args=p.parse_args()
    if args.command=='pin-sources':pin_sources(args.root)
    else:{'prepare':prepare,'run':run,'status':status}[args.command](args)


if __name__=='__main__':main()
