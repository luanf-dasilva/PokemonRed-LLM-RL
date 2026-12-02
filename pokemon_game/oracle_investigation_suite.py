"""Sequential staged oracle investigation with a central progress registry."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from pokemon_game.oracle_navigation import digest
from pokemon_game.train_oracle_investigation import STAGES, validate_checkpoint

ROOT=Path(__file__).resolve().parents[1]
CONDITIONS={'O0':('scratch',0.0),'O1':('scratch',0.25),'O2':('b2',0.0),'O3':('b2',0.25)}


def atomic(path,data):
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n');os.replace(temp,path)


def read(root):return json.loads((root/'suite.json').read_text())


def prepare(args):
    root=args.root.resolve();root.mkdir(parents=True,exist_ok=True);dataset=args.dataset.resolve(strict=True)
    path=root/'suite.json'
    if path.exists():raise FileExistsError(path)
    protocol={'version':'oracle-suite-v1','dataset':str(dataset),'dataset_sha256':digest(dataset/'manifest.json'),
        'conditions':CONDITIONS,'seeds':[0,1,2],'stages':STAGES,'device':'cuda',
        'evaluation':{'states':['heldout-08','heldout-12'],'horizon':120,'stochastic_seeds':[0,1,2,3,4]},
        'concurrency':1,'note':'Separate oracle and shaping investigation; not L0–L5. Existing suite remains untouched.'}
    with path.open('x') as f:json.dump(protocol,f,indent=2);f.write('\n')
    (root/'logs').mkdir(exist_ok=True)
    atomic(root/'queue-status.json',{'state':'prepared','current':None,'updated_unix':time.time()})
    print(f'Prepared {path}; no jobs launched.')


def validate_eval(path,checkpoint,dataset,protocol):
    report=json.loads((path/'summary.json').read_text())
    expected=len(protocol['evaluation']['states'])*4*(1+len(protocol['evaluation']['stochastic_seeds']))
    if (report.get('checkpoint_sha256')!=digest(checkpoint/'model.zip') or
        report.get('dataset_manifest_sha256')!=digest(dataset/'manifest.json') or
        report.get('horizon')!=protocol['evaluation']['horizon'] or len(report.get('episodes',[]))!=expected or
        not report.get('initial_observations_identical_across_goals')):
        raise ValueError(f'Incompatible or incomplete evaluation: {path}')


def run(args):
    root=args.root.resolve(strict=True);protocol=read(root);dataset=Path(protocol['dataset'])
    if digest(dataset/'manifest.json')!=protocol['dataset_sha256']:raise ValueError('Oracle dataset changed')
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
                    for condition,(initialization,coefficient) in protocol['conditions'].items():
                        name=f'{condition}-seed{seed}';run_dir=root/name;checkpoint=run_dir/'checkpoints'/f'step-{target:09d}'
                        status.update(current=name,phase='training',target=target,updated_unix=time.time());atomic(root/'queue-status.json',status)
                        if not checkpoint.exists():
                            cmd=[sys.executable,'-u','-m','pokemon_game.train_oracle_investigation','--output',str(run_dir),
                                '--dataset',str(dataset),'--initialization',initialization,'--coefficient',str(coefficient),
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
                        saved=validate_checkpoint(checkpoint,run_protocol['identity'])
                        if saved['timesteps']!=target:raise ValueError('Unexpected checkpoint target')
                        evaluation=run_dir/f'evaluation-{target:09d}'
                        status.update(phase='evaluating',updated_unix=time.time());atomic(root/'queue-status.json',status)
                        if not (evaluation/'summary.json').exists():
                            if evaluation.exists():raise RuntimeError(f'Incomplete evaluation needs inspection: {evaluation}')
                            ev=protocol['evaluation']
                            cmd=[sys.executable,'-u','-m','pokemon_game.evaluate_oracle_causality','--checkpoint',str(checkpoint/'model.zip'),
                                '--dataset',str(dataset),'--output',str(evaluation),'--horizon',str(ev['horizon']),
                                '--states',*ev['states'],'--stochastic-seeds',*[str(x) for x in ev['stochastic_seeds']]]
                            print(f'[oracle] {name} evaluating at {target:,}',flush=True)
                            with (root/'logs'/f'{name}.log').open('a',buffering=1) as log:
                                result=subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
                            if result.returncode:raise RuntimeError(f'{name} evaluation failed ({result.returncode}); inspect its log')
                        validate_eval(evaluation,checkpoint,dataset,protocol)
            status.update(state='complete',phase='complete',current=None,pid=None,updated_unix=time.time())
        except Exception as exc:
            status.update(state='failed',error=f'{type(exc).__name__}: {exc}',pid=None,updated_unix=time.time())
            raise
        finally:atomic(root/'queue-status.json',status)


def status(args):
    root=args.root.resolve(strict=True);protocol=read(root);queue=json.loads((root/'queue-status.json').read_text())
    print(f"Queue: {queue['state']} | current: {queue.get('current')} | phase: {queue.get('phase')} | target: {queue.get('target')}")
    if queue.get('error'):print('Error:',queue['error'])
    print(f"{'Run':<12} {'Checkpoint':>12} {'Evaluated stages':>22}")
    for seed in protocol['seeds']:
        for condition in protocol['conditions']:
            name=f'{condition}-seed{seed}';folder=root/name;paths=sorted((folder/'checkpoints').glob('step-*')) if folder.exists() else []
            step=int(paths[-1].name.split('-')[1]) if paths else 0
            evals=[str(s) for s in protocol['stages'] if (folder/f'evaluation-{s:09d}'/'summary.json').exists()]
            print(f"{name:<12} {step:>12,} {','.join(evals) or '-':>22}")


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    a=sub.add_parser('prepare');a.add_argument('--root',type=Path,required=True);a.add_argument('--dataset',type=Path,required=True)
    b=sub.add_parser('run');b.add_argument('--root',type=Path,required=True);b.add_argument('--through',type=int,choices=STAGES,default=16384)
    c=sub.add_parser('status');c.add_argument('--root',type=Path,required=True)
    args=p.parse_args();{'prepare':prepare,'run':run,'status':status}[args.command](args)


if __name__=='__main__':main()
