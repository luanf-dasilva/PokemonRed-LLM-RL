"""32-worker L2 continuation with battle recovery and exact-state LLM cache."""
import argparse
from collections import OrderedDict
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

from pokemon_game import l2_full_capacity_v1 as prior
from pokemon_game import l_guidance_runner_v2 as base_runner
from pokemon_game.l_guidance_battle_recovery_v1 import factory
from pokemon_game.oracle_navigation_v2 import OracleDataset, digest
from pokemon_game.train_oracle_investigation_v2 import hash_obj

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT/'pokemon_game/data/l2-50m-32w-cuda-20261202'
SUITE = ROOT/'pokemon_game/data/l-guidance-smoke-v2-20261202'
WORKERS, TARGET, INTERVAL = 32, 50003968, 163840
NEW_FILES = ('pokemon_game/l2_recovery_50m_v1.py', 'pokemon_game/l2_full_capacity_v1.py',
             'pokemon_game/l_guidance_battle_recovery_v1.py', 'pokemon_game/battle_recovery_handoff_v1.py',
             'pokemon_game/persistent_world_v1.py', 'pokemon_game/strategic_battle_v1.py',
             'pokemon_game/experimental_trainer_battle.py',
             'pokemon_rag/data/pret-pokered/processed/lookups.json', 'PokemonRed.gb',
             'pokemon_rag/data/pret-pokered-full-1982c0c7/data/moves/moves.asm',
             'pokemon_rag/data/pret-pokered-full-1982c0c7/constants/move_constants.asm',
             'pokemon_rag/data/pret-pokered-full-1982c0c7/constants/type_constants.asm',
             'pokemon_rag/data/pret-pokered-full-1982c0c7/data/types/type_matchups.asm')


def atomic(path, value):
    tmp=path.with_name(path.name+'.tmp');tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');os.replace(tmp,path)


class CachedSelector:
    """Cache only accepted plans for identical state and trigger, in this broker."""
    def __init__(self, selector, cache, capacity=4096):
        self.selector,self.cache,self.capacity=selector,cache,capacity
    def __call__(self,state,reason):
        key=json.dumps([state,reason],sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False)
        if key in self.cache:
            goal=self.cache.pop(key);self.cache[key]=goal
            if self.selector.trace_path is not None:
                self.selector.trace_path.parent.mkdir(parents=True,exist_ok=True)
                with self.selector.trace_path.open('a') as f:
                    f.write(json.dumps({'state':state,'trigger':reason,'objective':self.selector.objective,
                        'accepted':True,'goal':goal,'cache_hit':True,'model_call':False},ensure_ascii=False)+'\n')
            return dict(goal)
        goal=self.selector(state,reason)
        self.cache[key]=dict(goal)
        if len(self.cache)>self.capacity:self.cache.popitem(last=False)
        return goal


def broker(requests_queue,responses,ready,output,model_name,model_digest):
    """Single shared Qwen broker; no heuristic fallback or failure caching."""
    try:
        from pokemon_game.strict_goal_executive_v1 import StrictGoalSelector
        tags=requests.get('http://127.0.0.1:11434/api/tags',timeout=10);tags.raise_for_status()
        found=next((m for m in tags.json().get('models',[]) if m.get('name')==model_name),None)
        if not found or found.get('digest')!=model_digest:raise ValueError('Executive model digest mismatch')
        cache=OrderedDict()
        selectors=[CachedSelector(StrictGoalSelector('Obtain the Boulder Badge',model=model_name,
            trace_path=Path(output)/'traces'/f'worker-{i}.jsonl'),cache) for i in range(WORKERS)]
        ready.put({'ok':True})
    except BaseException as exc:
        ready.put({'ok':False,'error':f'{type(exc).__name__}: {exc}'});return
    while True:
        request=requests_queue.get()
        if request is None:return
        worker=request['worker']
        try:response={'goal':selectors[worker](request['state'],request['reason'])}
        except Exception as exc:response={'error':f'{type(exc).__name__}: {exc}'}
        response['request_id']=request['request_id'];responses[worker].put(response)


def parent_inputs(checkpoint):
    checkpoint=checkpoint.resolve(strict=True)
    if checkpoint.parent!=(OLD/'checkpoints').resolve():raise ValueError('Checkpoint must belong to the original L2 run')
    if digest(OLD/'protocol.json')!=(OLD/'protocol.sha256').read_text().strip():raise ValueError('Parent protocol checksum mismatch')
    original=json.loads((OLD/'protocol.json').read_text());spec=original['spec']
    if hash_obj(spec)!=original['identity'] or spec['condition']!='L2' or spec['workers']!=WORKERS:
        raise ValueError('Unexpected parent protocol')
    manifest=prior.validate_checkpoint(checkpoint,original['identity'])
    suite=json.loads((SUITE/'suite.json').read_text())
    if digest(SUITE/'suite.json')!=(SUITE/'suite.sha256').read_text().strip():raise ValueError('Suite checksum mismatch')
    if digest(Path(suite['dataset'])/'manifest.json')!=suite['dataset_sha256']:raise ValueError('Dataset mismatch')
    for name,expected in suite['source_sha256'].items():
        if digest(ROOT/name)!=expected:raise ValueError(f'Frozen source changed: {name}')
    return suite,original,manifest


def prepare(output,checkpoint):
    suite,old,manifest=parent_inputs(checkpoint);checkpoint=checkpoint.resolve();output=output.resolve()
    output.mkdir(parents=True,exist_ok=False)
    for name in ('checkpoints','sessions','source'):(output/name).mkdir()
    hashes={name:digest(ROOT/name) for name in set(suite['source_sha256'])|set(NEW_FILES)}
    for name in hashes:
        dest=output/'source'/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/name,dest)
    spec={'version':'l2-recovery-50m-v1','condition':'L2','training_seed':0,'device':'cuda',
          'workers':WORKERS,'n_steps':512,'target':TARGET,'checkpoint_interval':INTERVAL,
          'parent_checkpoint':str(checkpoint),'parent_manifest_sha256':digest(checkpoint/'manifest.json'),
          'parent_protocol_sha256':digest(OLD/'protocol.json'),'parent_identity':old['identity'],
          'parent_step':manifest['timesteps'],'suite_sha256':digest(SUITE/'suite.json'),
          'dataset':suite['dataset'],'dataset_sha256':suite['dataset_sha256'],
          'executive_name':suite['executive_name'],'executive_digest':suite['executive_digest'],
          'source_sha256':hashes,'broker_timeout_seconds':1800,'exact_state_cache_capacity':4096,
          'world_persistence':'per-worker hashed overworld snapshots at safe time limits and checkpoints',
          'battle':'C1 wild and trainer controller, natural blackout recovery; unsupported menus truncate',
          'restart':'Parent PPO, optimizer and 32 sampler RNGs restored; emulator episodes start afresh. Later checkpoints preserve qualifying per-worker game snapshots.',
          'logging':'PPO metrics and compact battle outcomes; turn-by-turn battle records disabled for worker throughput.',
          'limitations':['Exploratory; goal-responsive behavior has not been demonstrated.',
             'One-player-Pokemon normal menus only; verified trainer wins limited to supported events.',
             'World persistence resets observation, episode reward and exploration history.',
             'Same exact state and trigger can reuse a prior accepted deterministic Qwen output.']}
    atomic(output/'protocol.json',{'identity':hash_obj(spec),'spec':spec})
    (output/'protocol.sha256').write_text(digest(output/'protocol.json')+'\n')
    atomic(output/'status.json',{'state':'prepared','checkpoint_step':manifest['timesteps'],'target':TARGET})
    print(f"Prepared {output} from {manifest['timesteps']:,}",flush=True)


class Recorder(prior.Recorder):
    def _on_step(self):
        result=super()._on_step()
        events=[{'timesteps':self.num_timesteps,**info['battle_handoff']} for info in self.locals['infos']
                if info.get('battle_handoff')]
        if events:
            with (self.output/'battles.jsonl').open('a') as f:
                for event in events:f.write(json.dumps(event,allow_nan=False)+'\n')
        return result


def run(output):
    output=output.resolve(strict=True)
    if digest(output/'protocol.json')!=(output/'protocol.sha256').read_text().strip():raise ValueError('Protocol changed')
    protocol=json.loads((output/'protocol.json').read_text());spec=protocol['spec'];identity=protocol['identity']
    if hash_obj(spec)!=identity or any(digest(ROOT/n)!=h for n,h in spec['source_sha256'].items()):
        raise ValueError('Protocol or source changed')
    parent=Path(spec['parent_checkpoint']);suite,original,parent_manifest=parent_inputs(parent)
    if (digest(parent/'manifest.json')!=spec['parent_manifest_sha256'] or digest(OLD/'protocol.json')!=spec['parent_protocol_sha256']
            or digest(SUITE/'suite.json')!=spec['suite_sha256']):raise ValueError('Parent provenance changed')
    if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    with (output/'.run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        checkpoints=sorted((output/'checkpoints').glob('step-*'));checkpoint=checkpoints[-1] if checkpoints else parent
        manifest=prior.validate_checkpoint(checkpoint,identity) if checkpoints else parent_manifest
        start=manifest['timesteps']
        if start>=TARGET:raise ValueError('Target already reached')
        atomic(output/'status.json',{'state':'starting','pid':os.getpid(),'checkpoint_step':start,'target':TARGET})
        data=OracleDataset(Path(spec['dataset']),ROOT/'PokemonRed.gb')
        config={'headless':True,'save_final_state':False,'early_stop':False,'action_freq':24,
            'init_state':str(data.root/next(x['file'] for x in data.states.values() if x['split']=='train')),
            'max_steps':5000,'print_rewards':False,'save_video':False,'fast_video':True,
            'session_path':output/'sessions','gb_path':str(ROOT/'PokemonRed.gb'),'debug':False,
            'reward_scale':.5,'explore_weight':.25,'rewards':{'level':True,'opponent_level':True,'death_penalty':True}}
        torch.set_num_threads(1);ctx=mp.get_context('forkserver');manager=ctx.Manager()
        requests_queue,ready=manager.Queue(),manager.Queue();responses=[manager.Queue() for _ in range(WORKERS)]
        process=ctx.Process(target=broker,args=(requests_queue,responses,ready,output,spec['executive_name'],spec['executive_digest']))
        process.start();env=None
        try:
            try:response=ready.get(timeout=spec['broker_timeout_seconds'])
            except queue.Empty:raise TimeoutError('Executive broker startup timed out')
            if not response['ok']:raise RuntimeError('Executive broker failed: '+response['error'])
            sys.path.insert(0,str(ROOT/'v2'));os.chdir(ROOT/'v2')
            env=SubprocVecEnv([factory(config,Path(spec['dataset']),i,'L2',requests_queue,responses[i],
                                       spec['broker_timeout_seconds'],output) for i in range(WORKERS)],start_method='forkserver')
            env.seed(0);model=PPO.load(str(checkpoint/'model.zip'),env=env,device='cuda')
            if model.num_timesteps!=start or model.n_envs!=WORKERS:raise ValueError('Checkpoint or worker count mismatch')
            samplers=json.loads((checkpoint/'samplers.json').read_text())
            if len(samplers)!=WORKERS:raise ValueError('Unexpected worker sampler count')
            for i,sampler in enumerate(samplers):env.env_method('restore_sampler',sampler,indices=i)
            rng=torch.load(checkpoint/'rng.pt',map_location='cpu',weights_only=False)
            random.setstate(rng['python']);np.random.set_state(rng['numpy']);torch.set_rng_state(rng['torch'])
            if rng['cuda'] is not None:torch.cuda.set_rng_state_all(rng['cuda'])
            atomic(output/'status.json',{'state':'running','pid':os.getpid(),'checkpoint_step':start,
                                         'target':TARGET,'device':'cuda','workers':WORKERS})
            print(f'Resuming L2 at {start:,}; target {TARGET:,}; {WORKERS} workers; CUDA; trainer and recovery enabled',flush=True)
            model.learn(total_timesteps=TARGET-start,callback=Recorder(output,identity),reset_num_timesteps=False)
            atomic(output/'status.json',{'state':'complete','pid':None,'checkpoint_step':model.num_timesteps,'target':TARGET})
        except BaseException as exc:
            atomic(output/'status.json',{'state':'failed','pid':None,'checkpoint_step':start,
                                         'target':TARGET,'error':f'{type(exc).__name__}: {exc}'})
            raise
        finally:
            if env is not None:env.close()
            requests_queue.put(None);process.join(timeout=10)
            if process.is_alive():process.terminate();process.join()
            manager.shutdown()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=('prepare','run'))
    p.add_argument('--output',required=True,type=Path);p.add_argument('--checkpoint',type=Path)
    args=p.parse_args()
    if args.command=='prepare':
        if args.checkpoint is None:p.error('prepare requires --checkpoint')
        prepare(args.output,args.checkpoint)
    else:run(args.output)


if __name__=='__main__':main()
