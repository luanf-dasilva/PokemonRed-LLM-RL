"""Central staged L0–L5 integration smoke queue, separate from frozen suites."""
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

from pokemon_game.l_guidance_runner_v2 import FILES, MODEL, STAGES
from pokemon_game.oracle_investigation_suite_v2 import validate_eval
from pokemon_game.oracle_navigation_v2 import digest
from pokemon_game.train_oracle_investigation_v2 import validate_checkpoint

ROOT=Path(__file__).resolve().parents[1]
CONDITIONS=('L0','L1','L2','L3','L4','L5')


def runtime():
    return {'python':sys.version,'packages':{name:importlib.metadata.version(name) for name in
        ('stable-baselines3','gymnasium','torch','pyboy','numpy','transformers','sentence-transformers')}}


def atomic(path,data):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n');os.replace(tmp,path)


def prepare(args):
    root=args.root.resolve();root.mkdir(parents=True,exist_ok=True)
    if (root/'suite.json').exists():raise FileExistsError('Suite already prepared')
    data=args.dataset.resolve(strict=True);index=args.index.resolve(strict=True);memory=args.memory.resolve(strict=True)
    pilot=json.loads(args.pilot_protocol.resolve(strict=True).read_text());model=pilot['executive_model']
    if model.get('name')!=MODEL or not model.get('digest'):raise ValueError('Pilot executive identity unavailable')
    from huggingface_hub import snapshot_download
    embedding=Path(snapshot_download('sentence-transformers/all-MiniLM-L6-v2',local_files_only=True)).resolve()
    files=(*FILES,'pokemon_game/l_guidance_suite_v2.py','pokemon_game/evaluate_oracle_causality.py')
    for name in files:
        dest=root/'source'/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,dest)
    protocol={'version':'l-guidance-suite-v2','dataset':str(data),'dataset_sha256':digest(data/'manifest.json'),
        'index':str(index),'index_sha256':{x:digest(index/x) for x in ('chunks.json','pokemon.index','index_metadata.json')},
        'memory':str(memory),'memory_sha256':{f.name:digest(f) for f in sorted(memory.iterdir()) if f.is_file()},
        'embedding_snapshot':str(embedding),
        'embedding_sha256':{str(f.relative_to(embedding)):digest(f) for f in sorted(embedding.rglob('*')) if f.is_file()},
        'executive_name':MODEL,'executive_digest':model['digest'],'conditions':CONDITIONS,'seeds':[0,1,2],
        'stages':STAGES,'device':'cuda','runtime':runtime(),'source_sha256':{name:digest(ROOT/name) for name in files},
        'evaluation':{'states':['heldout-08','heldout-12'],'horizon':120,'final_extra_horizons':[300,1000],
                      'stochastic_seeds':[0,1,2,3,4]},'concurrency':1,
        'limitations':['Integration and goal-conditioning screening, not a 5M effectiveness claim.',
            'The same B2 initialization, reward, start sampler and battle handoff are used in all conditions.',
            'LLM failures are recorded with explicit null-goal fallback; memory outputs remain unverified.']}
    atomic(root/'suite.json',protocol);(root/'suite.sha256').write_text(digest(root/'suite.json')+'\n')
    (root/'logs').mkdir(exist_ok=True)
    atomic(root/'queue-status.json',{'state':'prepared','current':None,'updated_unix':time.time()})
    print(f'Prepared {root}; no jobs launched.')


def run(args):
    root=args.root.resolve(strict=True);protocol=json.loads((root/'suite.json').read_text());data=Path(protocol['dataset'])
    if digest(root/'suite.json')!=(root/'suite.sha256').read_text().strip():raise ValueError('Suite protocol changed')
    if digest(data/'manifest.json')!=protocol['dataset_sha256'] or runtime()!=protocol['runtime']:raise ValueError('Dataset or runtime changed')
    if any(digest(ROOT/n)!=h for n,h in protocol['source_sha256'].items()):raise ValueError('Suite source changed')
    if any(digest(Path(protocol['index'])/n)!=h for n,h in protocol['index_sha256'].items()):raise ValueError('RAG index changed')
    if any(digest(Path(protocol['memory'])/n)!=h for n,h in protocol['memory_sha256'].items()):raise ValueError('Memory checkpoint changed')
    if any(digest(Path(protocol['embedding_snapshot'])/n)!=h for n,h in protocol['embedding_sha256'].items()):raise ValueError('Embedding snapshot changed')
    if any(s not in protocol['seeds'] for s in args.seeds):raise ValueError('Unknown seed')
    with (root/'.suite.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('Another guidance queue is active')
        status={'state':'running','pid':os.getpid(),'current':None,'through':args.through,'seeds':args.seeds,'updated_unix':time.time()}
        atomic(root/'queue-status.json',status)
        try:
            for target in protocol['stages']:
                if target>args.through:break
                for seed in args.seeds:
                    for condition in protocol['conditions']:
                        if digest(root/'suite.json')!=(root/'suite.sha256').read_text().strip() or any(digest(ROOT/n)!=h for n,h in protocol['source_sha256'].items()):
                            raise ValueError('Frozen suite inputs changed during queue')
                        name=f'{condition}-seed{seed}';folder=root/name;checkpoint=folder/'checkpoints'/f'step-{target:09d}'
                        status.update(current=name,phase='training',target=target,updated_unix=time.time());atomic(root/'queue-status.json',status)
                        if not checkpoint.exists():
                            cmd=[sys.executable,'-u','-m','pokemon_game.l_guidance_runner_v2','--condition',condition,
                                '--dataset',str(data),'--output',str(folder),'--seed',str(seed),'--target',str(target),
                                '--device',protocol['device'],'--index',protocol['index'],'--memory',protocol['memory']]
                            if folder.exists():
                                paths=sorted((folder/'checkpoints').glob('step-*'))
                                if not paths:raise RuntimeError(f'{name} has no complete checkpoint; inspect before restarting')
                                cmd+=['--resume',str(paths[-1])]
                            print(f'[guidance] {name} training to {target:,}',flush=True)
                            with (root/'logs'/f'{name}.log').open('a',buffering=1) as log:
                                result=subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
                            if result.returncode:raise RuntimeError(f'{name} training failed ({result.returncode}); inspect log')
                        run_protocol=json.loads((folder/'protocol.json').read_text());spec=run_protocol['spec']
                        if spec['condition']!=condition or spec['seed']!=seed or spec['dataset_sha256']!=protocol['dataset_sha256']:
                            raise ValueError(f'{name} differs from suite identity')
                        if any(protocol['source_sha256'].get(n)!=h for n,h in spec['source_sha256'].items()):
                            raise ValueError(f'{name} was trained with different source')
                        if condition in ('L2','L3','L4','L5') and spec['model_info']['digest']!=protocol['executive_digest']:
                            raise ValueError('Executive digest differs across conditions')
                        if condition in ('L3','L5') and spec['index_files']!=protocol['index_sha256']:
                            raise ValueError('RAG index differs across conditions')
                        if condition in ('L3','L5') and (spec['embedding_files']!=protocol['embedding_sha256']
                                                           or spec['embedding_snapshot']!=protocol['embedding_snapshot']):
                            raise ValueError('Embedding snapshot differs across conditions')
                        if condition in ('L4','L5') and spec['memory_files']!=protocol['memory_sha256']:
                            raise ValueError('Memory checkpoint differs across conditions')
                        saved=validate_checkpoint(checkpoint,run_protocol['identity'])
                        if saved['timesteps']!=target:raise ValueError('Unexpected checkpoint target')
                        initial=folder/'initial_model.zip';initial_meta=json.loads((folder/'initial_model.json').read_text())
                        if initial_meta['identity']!=run_protocol['identity'] or initial_meta['sha256']!=digest(initial):raise ValueError('Initial model mismatch')
                        ev=protocol['evaluation'];jobs=[(folder/'evaluation-initial',initial,ev['horizon']),
                                                      (folder/f'evaluation-{target:09d}',checkpoint/'model.zip',ev['horizon'])]
                        if target==protocol['stages'][-1]:
                            jobs.extend((folder/f'evaluation-{target:09d}-h{h}',checkpoint/'model.zip',h) for h in ev['final_extra_horizons'])
                        for dest,model,horizon in jobs:
                            status.update(phase=f'evaluating_{dest.name}',updated_unix=time.time());atomic(root/'queue-status.json',status)
                            if not (dest/'summary.json').exists():
                                if dest.exists():raise RuntimeError(f'Incomplete evaluation needs inspection: {dest}')
                                cmd=[sys.executable,'-u','-m','pokemon_game.evaluate_oracle_causality','--checkpoint',str(model),
                                    '--dataset',str(data),'--output',str(dest),'--horizon',str(horizon),'--states',*ev['states'],
                                    '--stochastic-seeds',*[str(x) for x in ev['stochastic_seeds']]]
                                print(f'[guidance] {name} evaluating {dest.name}',flush=True)
                                with (root/'logs'/f'{name}.log').open('a',buffering=1) as log:
                                    result=subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
                                if result.returncode:raise RuntimeError(f'{name} evaluation failed ({result.returncode})')
                            validate_eval(dest,model,data,protocol,horizon)
            status.update(state='complete',phase='complete',current=None,pid=None,updated_unix=time.time())
        except Exception as exc:
            status.update(state='failed',error=f'{type(exc).__name__}: {exc}',pid=None,updated_unix=time.time());raise
        finally:atomic(root/'queue-status.json',status)


def status(args):
    root=args.root.resolve(strict=True);p=json.loads((root/'suite.json').read_text());q=json.loads((root/'queue-status.json').read_text())
    print(f"Queue: {q['state']} | current: {q.get('current')} | phase: {q.get('phase')} | target: {q.get('target')}")
    if q.get('error'):print('Error:',q['error'])
    print(f"{'Run':<12} {'Checkpoint':>12} {'Latest logged':>14} {'Evaluations':>24}")
    for seed in p['seeds']:
        for cond in p['conditions']:
            name=f'{cond}-seed{seed}';folder=root/name;paths=sorted((folder/'checkpoints').glob('step-*')) if folder.exists() else []
            step=int(paths[-1].name.split('-')[1]) if paths else 0;latest=step;progress=folder/'progress.jsonl'
            if progress.exists():
                for line in progress.read_text().splitlines():latest=max(latest,json.loads(line)['timesteps'])
            evaluations=(['initial'] if (folder/'evaluation-initial'/'summary.json').exists() else [])
            evaluations += [str(s) for s in p['stages'] if (folder/f'evaluation-{s:09d}'/'summary.json').exists()]
            print(f"{name:<12} {step:>12,} {latest:>14,} {','.join(evaluations) or '-':>24}")


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    a=sub.add_parser('prepare');a.add_argument('--root',type=Path,required=True);a.add_argument('--dataset',type=Path,required=True)
    a.add_argument('--index',type=Path,default=ROOT/'pokemon_rag/data/canonical-red-v1')
    a.add_argument('--memory',type=Path,default=ROOT/'pokemon_rag/data/memo/full-preparation-20261128/memory')
    a.add_argument('--pilot-protocol',type=Path,default=ROOT/'pokemon_rag/data/l-guidance-executive-pilot-20261202/protocol.json')
    b=sub.add_parser('run');b.add_argument('--root',type=Path,required=True);b.add_argument('--through',type=int,choices=STAGES,default=16384)
    b.add_argument('--seeds',type=int,nargs='+',default=[0])
    c=sub.add_parser('status');c.add_argument('--root',type=Path,required=True)
    args=p.parse_args();{'prepare':prepare,'run':run,'status':status}[args.command](args)


if __name__=='__main__':main()
