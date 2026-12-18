"""Prepare a clean matched null/L2 pair initialized from the original B2 model.

Both arms use the current resilient environment from their first transition.
They are a new prospective pair, not a retroactive control for the historical
L2 run that changed its battle environment and worker count partway through.
"""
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

os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from pokemon_game import l2_full_capacity_v1 as checkpoints
from pokemon_game import l2_recovery_50m_v1 as runner
from pokemon_game import l2_resilient_continuation_v1 as resilient
from pokemon_game.bootstrap_b2_goal_policy import initialize_from_b2
from pokemon_game.matched_b2_resilient_v1 import make_factory
from pokemon_game.oracle_navigation_v2 import OracleDataset,digest
from pokemon_game.train_oracle_investigation_v2 import hash_obj

ROOT=Path(__file__).resolve().parents[1]
PARENT=ROOT/'pokemon_game/data/l2-resilient-50m-32w-cuda-20261203'
FOUNDATION=ROOT/'research/controlled_experiments/llm-b2-foundation-v1.json'
EXTRA=('pokemon_game/clean_b2_resilient_v1.py','pokemon_game/matched_b2_resilient_v1.py')


def environment_config(dataset,output):
    first=next(x['file'] for x in dataset.states.values() if x['split']=='train')
    return {'headless':True,'save_final_state':False,'early_stop':False,'action_freq':24,
        'init_state':str(dataset.root/first),'max_steps':5000,'print_rewards':False,
        'save_video':False,'fast_video':True,'session_path':Path(output)/'sessions',
        'gb_path':str(ROOT/'PokemonRed.gb'),'debug':False,'reward_scale':.5,'explore_weight':.25,
        'rewards':{'level':True,'opponent_level':True,'death_penalty':True}}


def prepare(root):
    root=Path(root).resolve();root.mkdir(parents=True,exist_ok=False)
    if digest(PARENT/'protocol.json')!=(PARENT/'protocol.sha256').read_text().strip():raise ValueError('Parent protocol changed')
    parent=json.loads((PARENT/'protocol.json').read_text());foundation=json.loads(FOUNDATION.read_text())
    b2=next(x for x in foundation['historical_checkpoints'] if x['seed']==0)
    b2_path=Path(b2['checkpoint'])/'model.zip'
    if digest(b2_path)!=b2['model_sha256']:raise ValueError('B2 checkpoint checksum mismatch')
    dataset=OracleDataset(Path(parent['spec']['dataset']),ROOT/'PokemonRed.gb')
    if digest(dataset.root/'manifest.json')!=parent['spec']['dataset_sha256']:raise ValueError('Dataset mismatch')
    (root/'bootstrap-sessions').mkdir();sys.path.insert(0,str(ROOT/'v2'));old=os.getcwd();os.chdir(ROOT/'v2')
    torch.set_num_threads(1);env=None
    try:
        config=environment_config(dataset,root/'bootstrap')
        (root/'bootstrap'/'sessions').mkdir(parents=True)
        env=DummyVecEnv([make_factory(True)(config,dataset.root,0,'L2',None,None,1800,root/'bootstrap')])
        model=PPO('MultiInputPolicy',env,n_steps=512,batch_size=512,n_epochs=1,gamma=.997,
                  learning_rate=.0003,ent_coef=.01,seed=0,device='cpu',verbose=0)
        initialization=initialize_from_b2(PPO.load(str(b2_path),device='cpu'),model)
        model.save(str(root/'initial_model.zip'))
        if model.num_timesteps!=0 or model.policy.optimizer.state:raise ValueError('Initial optimizer is not fresh')
    finally:
        if env is not None:env.close()
        os.chdir(old);sys.path.remove(str(ROOT/'v2'))
    initial_hash=digest(root/'initial_model.zip')
    source_hashes=dict(parent['spec']['source_sha256'])
    source_hashes.update({name:digest(ROOT/name) for name in EXTRA})
    arms=[]
    for arm in ('null','l2_guided'):
        out=root/arm;out.mkdir()
        for folder in ('checkpoints','sessions','source'):(out/folder).mkdir()
        for name,sha in source_hashes.items():
            dst=out/'source'/name;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/name,dst)
            if digest(dst)!=sha:raise ValueError(f'Source changed: {name}')
        spec={'version':'clean-b2-resilient-v1','arm':arm,'seed':0,'device':'cuda','workers':32,
              'n_steps':512,'batch_size':512,'epochs':1,'gamma':.997,'learning_rate':.0003,
              'ent_coef':.01,'max_episode_steps':5000,'action_freq':24,'target':runner.TARGET,
              'checkpoint_interval':runner.INTERVAL,'dataset':str(dataset.root),
              'dataset_sha256':parent['spec']['dataset_sha256'],'initial_model':str(root/'initial_model.zip'),
              'initial_model_sha256':initial_hash,'b2_checkpoint':str(b2_path),
              'b2_checkpoint_sha256':b2['model_sha256'],'foundation_sha256':digest(FOUNDATION),
              'initialization':initialization,'source_sha256':source_hashes,
              'executive_name':parent['spec']['executive_name'],'executive_digest':parent['spec']['executive_digest'],
              'broker_timeout_seconds':1800,'goal_policy':'always null' if arm=='null' else 'existing L2 plus 20% null episodes',
              'environment':'32 workers, C1 battle recovery, persistent worker worlds, HP quarantine',
              'limitations':['Prospective pair; not a retroactive control for historical L2 environment changes.',
                             'B2 foundation is pretrained; L2 adaptation begins with a fresh optimizer.',
                             'The starting game snapshots share lineage; compare fixed starts separately.']}
        runner.atomic(out/'protocol.json',{'identity':hash_obj(spec),'spec':spec})
        (out/'protocol.sha256').write_text(digest(out/'protocol.json')+'\n')
        runner.atomic(out/'status.json',{'state':'prepared','checkpoint_step':0,'target':runner.TARGET})
        arms.append({'arm':arm,'path':str(out)})
    (root/'pair.json').write_text(json.dumps({'version':'clean-b2-resilient-pair-v1',
        'initial_model_sha256':initial_hash,'b2_checkpoint_sha256':b2['model_sha256'],
        'initialization':initialization,'arms':arms},indent=2)+'\n')
    print(json.dumps({'prepared':str(root),'initial_model_sha256':initial_hash,'arms':arms}),flush=True)


def run(output):
    output=Path(output).resolve(strict=True)
    if digest(output/'protocol.json')!=(output/'protocol.sha256').read_text().strip():raise ValueError('Protocol checksum mismatch')
    protocol=json.loads((output/'protocol.json').read_text());spec=protocol['spec'];identity=protocol['identity']
    if hash_obj(spec)!=identity:raise ValueError('Protocol identity mismatch')
    if digest(Path(spec['initial_model']))!=spec['initial_model_sha256']:raise ValueError('Initial model changed')
    for n,h in spec['source_sha256'].items():
        if digest(ROOT/n)!=h or digest(output/'source'/n)!=h:raise ValueError(f'Source changed: {n}')
    if digest(FOUNDATION)!=spec['foundation_sha256'] or digest(Path(spec['b2_checkpoint']))!=spec['b2_checkpoint_sha256']:
        raise ValueError('B2 foundation changed')
    if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    with (output/'.run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        saved=sorted((output/'checkpoints').glob('step-*'))
        if saved:
            checkpoint=saved[-1];manifest=checkpoints.validate_checkpoint(checkpoint,identity);start=manifest['timesteps']
        else:checkpoint=None;start=0
        if start>=spec['target']:raise ValueError('Target already reached')
        runner.atomic(output/'status.json',{'state':'starting','checkpoint_step':start,'pid':os.getpid()})
        dataset=OracleDataset(Path(spec['dataset']),ROOT/'PokemonRed.gb');config=environment_config(dataset,output)
        torch.set_num_threads(1);ctx=mp.get_context('forkserver');manager=ctx.Manager()
        requests_queue,ready=manager.Queue(),manager.Queue();responses=[manager.Queue() for _ in range(spec['workers'])]
        process=ctx.Process(target=runner.broker,args=(requests_queue,responses,ready,output,spec['executive_name'],spec['executive_digest']))
        process.start();env=None
        try:
            try:status=ready.get(timeout=spec['broker_timeout_seconds'])
            except queue.Empty:raise TimeoutError('Executive broker startup timed out')
            if not status['ok']:raise RuntimeError('Executive broker failed: '+status['error'])
            sys.path.insert(0,str(ROOT/'v2'));os.chdir(ROOT/'v2')
            f=make_factory(spec['arm']=='null')
            env=resilient.BoundedSubprocVecEnv([f(config,dataset.root,i,'L2',requests_queue,responses[i],
                spec['broker_timeout_seconds'],output) for i in range(spec['workers'])],start_method='forkserver')
            env.seed(spec['seed']);model=PPO.load(str(checkpoint/'model.zip' if checkpoint else spec['initial_model']),env=env,device='cuda')
            if model.num_timesteps!=start or model.n_envs!=spec['workers']:raise ValueError('Model or worker mismatch')
            if checkpoint:
                samplers=json.loads((checkpoint/'samplers.json').read_text())
                if len(samplers)!=spec['workers']:raise ValueError('Worker sampler count mismatch')
                for i,s in enumerate(samplers):env.env_method('restore_sampler',s,indices=i)
                rng=torch.load(checkpoint/'rng.pt',map_location='cpu',weights_only=False)
                random.setstate(rng['python']);np.random.set_state(rng['numpy']);torch.set_rng_state(rng['torch'])
                if rng['cuda'] is not None:torch.cuda.set_rng_state_all(rng['cuda'])
            else:
                random.seed(spec['seed']);np.random.seed(spec['seed']);torch.manual_seed(spec['seed'])
                torch.cuda.manual_seed_all(spec['seed'])
            runner.atomic(output/'status.json',{'state':'running','pid':os.getpid(),'checkpoint_step':start,
                'target':spec['target'],'device':'cuda','workers':spec['workers']})
            model.learn(total_timesteps=spec['target']-start,callback=resilient.Recorder(output,identity),
                        reset_num_timesteps=False)
            runner.atomic(output/'status.json',{'state':'complete','pid':None,'checkpoint_step':model.num_timesteps})
        except BaseException as exc:
            runner.atomic(output/'status.json',{'state':'failed','pid':None,'checkpoint_step':start,
                'error':f'{type(exc).__name__}: {exc}'})
            raise
        finally:
            if env is not None:env.close()
            requests_queue.put(None);process.join(timeout=10)
            if process.is_alive():process.terminate();process.join()
            manager.shutdown()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=('prepare','run'))
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.command=='prepare':prepare(a.output)
    else:run(a.output)


if __name__=='__main__':main()
