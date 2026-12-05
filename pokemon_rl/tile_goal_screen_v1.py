"""Frozen, staged and resumable GC0–GC3 tile-goal screening queue."""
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

from pokemon_game.oracle_navigation_v2 import digest
from pokemon_game.train_oracle_investigation_v2 import validate_checkpoint
from pokemon_game.train_tile_goal_v1 import FILES,STAGES

ROOT=Path(__file__).resolve().parents[1]
CONDITIONS=('GC0','GC1','GC2','GC3')


def atomic(path,data):
    tmp=path.with_name(path.name+'.tmp');tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n');os.replace(tmp,path)


def runtime():
    return {'python':sys.version,'packages':{n:importlib.metadata.version(n) for n in ('stable-baselines3','gymnasium','torch','pyboy','numpy')}}


def prepare(a):
    dataset=a.dataset.resolve(strict=True);demos=a.demos.resolve(strict=True);bc=a.bc_dir.resolve(strict=True)
    report=json.loads((bc/'report.json').read_text())
    if report['dataset_manifest_sha256']!=digest(dataset/'manifest.json') or report['demos_manifest_sha256']!=digest(demos/'manifest.json'):
        raise ValueError('BC inputs differ')
    files=tuple(dict.fromkeys((*FILES,'pokemon_game/tile_goal_eval_v1.py','pokemon_game/tile_goal_screen_v1.py')))
    for name,expected in report.get('source_sha256',{}).items():
        if digest(ROOT/name)!=expected:raise ValueError(f'BC source changed: {name}')
    out=a.root.resolve();out.mkdir(parents=True,exist_ok=False);(out/'source').mkdir();(out/'logs').mkdir()
    for name in files:
        dst=out/'source'/name;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/name,dst)
    protocol={'version':'tile-goal-screen-v1','dataset':str(dataset),'dataset_sha256':digest(dataset/'manifest.json'),
        'demos':str(demos),'demos_sha256':digest(demos/'manifest.json'),'bc_dir':str(bc),'bc_report_sha256':digest(bc/'report.json'),
        'bc_policy_sha256':report['bc_policy_sha256'],'initial_policy_sha256':report['initial_policy_sha256'],
        'seed':report['seed'],'conditions':CONDITIONS,'stages':STAGES,'device':a.device,'runtime':runtime(),
        'source_sha256':{name:digest(ROOT/name) for name in files},
        'evaluation':{'horizon':64,'stochastic_seeds':[0,1,2,3,4],'split':'heldout'},
        'limitations':['One training seed; 16K smoke is not proof of comparative performance.',
            'Held-out starts share game lineage and geography with training.',
            'Direct distance reward is not potential based; original battle handoff is held constant.',
            'GC3 has additional supervised demonstration training and compute.']}
    atomic(out/'suite.json',protocol);(out/'suite.sha256').write_text(digest(out/'suite.json')+'\n')
    atomic(out/'queue-status.json',{'state':'prepared','current':None,'updated_unix':time.time()})
    print(f'Prepared {out}; no jobs launched.',flush=True)


def verify(root,protocol):
    if digest(root/'suite.json')!=(root/'suite.sha256').read_text().strip():raise ValueError('Suite protocol changed')
    if runtime()!=protocol['runtime']:raise ValueError('Runtime changed')
    if digest(Path(protocol['dataset'])/'manifest.json')!=protocol['dataset_sha256']:raise ValueError('Dataset changed')
    if digest(Path(protocol['demos'])/'manifest.json')!=protocol['demos_sha256']:raise ValueError('Demos changed')
    bc=Path(protocol['bc_dir'])
    if digest(bc/'report.json')!=protocol['bc_report_sha256'] or digest(bc/'initial.zip')!=protocol['initial_policy_sha256'] or digest(bc/'bc.zip')!=protocol['bc_policy_sha256']:
        raise ValueError('BC artifacts changed')
    if any(digest(ROOT/name)!=value for name,value in protocol['source_sha256'].items()):raise ValueError('Suite source changed')


def run(a):
    root=a.root.resolve(strict=True);protocol=json.loads((root/'suite.json').read_text());verify(root,protocol)
    with (root/'.suite.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        status={'state':'running','pid':os.getpid(),'current':None,'through':a.through,'updated_unix':time.time()}
        atomic(root/'queue-status.json',status)
        try:
            for target in protocol['stages']:
                if target>a.through:break
                for condition in protocol['conditions']:
                    verify(root,protocol);folder=root/condition;checkpoint=folder/'checkpoints'/f'step-{target:09d}'
                    status.update(current=condition,phase='training',target=target,updated_unix=time.time());atomic(root/'queue-status.json',status)
                    if not checkpoint.exists():
                        cmd=[sys.executable,'-u','-m','pokemon_game.train_tile_goal_v1','--condition',condition,
                            '--dataset',protocol['dataset'],'--demos',protocol['demos'],'--bc-dir',protocol['bc_dir'],
                            '--output',str(folder),'--target',str(target),'--seed',str(protocol['seed']),'--device',protocol['device']]
                        if folder.exists():
                            paths=sorted((folder/'checkpoints').glob('step-*'))
                            if not paths:raise RuntimeError(f'{condition} has no complete checkpoint')
                            cmd+=['--resume',str(paths[-1])]
                        print(f'[tile-goal] {condition} training to {target:,}',flush=True)
                        with (root/'logs'/f'{condition}.log').open('a',buffering=1) as log:
                            code=subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT).returncode
                        if code:raise RuntimeError(f'{condition} failed ({code}); see log')
                    run=json.loads((folder/'protocol.json').read_text())
                    if run['spec']['condition']!=condition or run['spec']['seed']!=protocol['seed'] or run['spec']['device']!=protocol['device']:
                        raise ValueError('Run condition mismatch')
                    if any(protocol['source_sha256'].get(k)!=v for k,v in run['spec']['source_sha256'].items()):
                        raise ValueError('Run source mismatch')
                    if validate_checkpoint(checkpoint,run['identity'])['timesteps']!=target:raise ValueError('Checkpoint target mismatch')
                dest=root/f'evaluation-{target:09d}'
                status.update(current=None,phase='evaluating',target=target,updated_unix=time.time());atomic(root/'queue-status.json',status)
                if not (dest/'summary.json').exists():
                    if dest.exists():raise RuntimeError(f'Incomplete evaluation requires inspection: {dest}')
                    cmd=[sys.executable,'-u','-m','pokemon_game.tile_goal_eval_v1','--dataset',protocol['dataset'],
                         '--demos',protocol['demos'],'--output',str(dest),'--horizon',str(protocol['evaluation']['horizon']),
                         '--stochastic-seeds',*[str(x) for x in protocol['evaluation']['stochastic_seeds']]]
                    for condition in protocol['conditions']:
                        cmd+=['--model',condition,str(root/condition/'checkpoints'/f'step-{target:09d}'/'model.zip')]
                    print(f'[tile-goal] evaluating {target:,}',flush=True)
                    with (root/'logs'/f'evaluation-{target:09d}.log').open('a',buffering=1) as log:
                        code=subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT).returncode
                    if code:raise RuntimeError(f'Evaluation failed ({code})')
                evaluation=json.loads((dest/'summary.json').read_text())
                if set(evaluation['summary'])!=set(protocol['conditions']):raise ValueError('Incomplete evaluation')
                for condition in protocol['conditions']:
                    if evaluation['protocol']['models'][condition]!=digest(root/condition/'checkpoints'/f'step-{target:09d}'/'model.zip'):
                        raise ValueError('Evaluation checkpoint mismatch')
            status.update(state='complete',phase='complete',current=None,pid=None,updated_unix=time.time())
        except BaseException as exc:
            status.update(state='failed',error=f'{type(exc).__name__}: {exc}',pid=None,updated_unix=time.time());raise
        finally:atomic(root/'queue-status.json',status)


def status(a):
    root=a.root.resolve(strict=True);q=json.loads((root/'queue-status.json').read_text())
    print(f"Queue: {q['state']} | current: {q.get('current')} | phase: {q.get('phase')} | target: {q.get('target')}")
    if q.get('error'):print('Error:',q['error'])
    for condition in CONDITIONS:
        folder=root/condition;paths=sorted((folder/'checkpoints').glob('step-*')) if folder.exists() else []
        last=int(paths[-1].name.split('-')[1]) if paths else 0;latest=last;p=folder/'progress.jsonl'
        if p.exists():
            for line in p.read_text().splitlines():latest=max(latest,json.loads(line)['timesteps'])
        print(f'{condition}: checkpoint={last:,} latest={latest:,}')


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    prep=sub.add_parser('prepare');prep.add_argument('--root',type=Path,required=True);prep.add_argument('--dataset',type=Path,required=True)
    prep.add_argument('--demos',type=Path,required=True);prep.add_argument('--bc-dir',type=Path,required=True);prep.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    runp=sub.add_parser('run');runp.add_argument('--root',type=Path,required=True);runp.add_argument('--through',type=int,choices=STAGES,default=16384)
    stat=sub.add_parser('status');stat.add_argument('--root',type=Path,required=True)
    a=p.parse_args();{'prepare':prepare,'run':run,'status':status}[a.command](a)


if __name__=='__main__':main()
