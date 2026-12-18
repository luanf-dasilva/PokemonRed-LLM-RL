"""Separate resumable oracle experiment for matched goal-completion bonuses."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import sys
import time

os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import SubprocVecEnv

from pokemon_game.adaptive_curriculum import AdaptiveStarts
from pokemon_game.battle_handoff import WildBattleHandoff
from pokemon_game.bootstrap_b2_goal_policy import initialize_from_b2
from pokemon_game.goal_completion_bonus_v1 import GoalCompletionBonus
from pokemon_game.oracle_navigation_v2 import GraphPotential, OracleDataset, SampledOracle, digest

ROOT=Path(__file__).resolve().parents[1]
STAGES=(16384,102400,1003520)
WORKERS,N_STEPS=8,512
FILES=('pokemon_game/train_oracle_bonus_v1.py','pokemon_game/goal_completion_bonus_v1.py','pokemon_game/oracle_navigation_v2.py',
       'pokemon_game/build_oracle_states.py','pokemon_game/bootstrap_b2_goal_policy.py',
       'pokemon_game/executive_goals.py','pokemon_game/goal_resolver.py','pokemon_game/state_encoder.py',
       'pokemon_game/emulator_simulator.py','pokemon_game/adaptive_curriculum.py','pokemon_game/battle_handoff.py',
       'pokemon_game/battle_env.py','v2/red_gym_env_v2.py','v2/global_map.py','v2/events.json','v2/map_data.json')


def hash_obj(obj):return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':')).encode()).hexdigest()


class CheckpointableBonus(GoalCompletionBonus):
    def export_sampler(self):return self.env.export_sampler()
    def restore_sampler(self,state):return self.env.restore_sampler(state)


def factory(config,archive,dataset_dir,coefficient,bonus,null_probability,worker_id):
    def create():
        from red_gym_env_v2 import RedGymEnv
        data=OracleDataset(dataset_dir,config['gb_path'])
        base=RedGymEnv(config);base.pyboy.set_emulation_speed(0)
        wrapped=AdaptiveStarts(WildBattleHandoff(base),config['init_state'],archive,'initial')
        goal_env=GraphPotential(SampledOracle(wrapped,data,split='train',null_probability=null_probability,worker_id=worker_id),coefficient,gamma=.997)
        return CheckpointableBonus(goal_env,bonus)
    return create


def save_checkpoint(model,env,output,identity):
    step=int(model.num_timesteps);dest=output/'checkpoints'/f'step-{step:09d}'
    if dest.exists():
        validate_checkpoint(dest,identity);return dest
    temp=output/'checkpoints'/f'.step-{step:09d}.tmp'
    if temp.exists():raise FileExistsError(f'Incomplete checkpoint needs inspection: {temp}')
    temp.mkdir(parents=True)
    model.save(str(temp/'model.zip'))
    torch.save({'python':random.getstate(),'numpy':np.random.get_state(),'torch':torch.get_rng_state(),
        'cuda':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None},temp/'rng.pt')
    samplers=env.env_method('export_sampler')
    if len(samplers)!=WORKERS:raise ValueError('Worker sampler count mismatch')
    (temp/'samplers.json').write_text(json.dumps(samplers,allow_nan=False)+'\n')
    manifest={'version':'oracle-checkpoint-v1','identity':identity,'timesteps':step,
        'files':{name:digest(temp/name) for name in ('model.zip','rng.pt','samplers.json')},
        'restart_limit':'PPO and learner RNG and worker sampler RNG restored; emulator workers and ongoing episodes restart.'}
    (temp/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');os.replace(temp,dest)
    return dest


def validate_checkpoint(path,identity):
    path=Path(path);manifest=json.loads((path/'manifest.json').read_text())
    if manifest.get('version')!='oracle-checkpoint-v1' or manifest.get('identity')!=identity:
        raise ValueError('Checkpoint identity mismatch')
    if set(manifest.get('files',{}))!={'model.zip','rng.pt','samplers.json'}:
        raise ValueError('Incomplete checkpoint')
    for name,expected in manifest['files'].items():
        if digest(path/name)!=expected:raise ValueError(f'Checkpoint checksum mismatch: {name}')
    if type(manifest.get('timesteps')) is not int or manifest['timesteps']<0 or manifest['timesteps']%(WORKERS*N_STEPS):
        raise ValueError('Checkpoint transition count invalid')
    return manifest


class Recorder(BaseCallback):
    def __init__(self,output,identity):
        super().__init__();self.output=output;self.identity=identity;self.counts=Counter();self.started=time.monotonic()
    def _on_rollout_start(self):
        if self.num_timesteps and self.num_timesteps%102400==0:
            save_checkpoint(self.model,self.training_env,self.output,self.identity)
    def _on_step(self):
        for info in self.locals['infos']:
            oracle=info.get('oracle',{});potential=info.get('potential',{})
            self.counts['goal_steps_'+str(oracle.get('goal') or 'null')]+=1
            self.counts['goal_completions']+=int(oracle.get('completed',False))
            self.counts['goal_bonus_events']+=int(info.get('goal_completion_bonus',0)>0)
            self.counts['goal_bonus_total']+=float(info.get('goal_completion_bonus',0))
            self.counts['unknown_potential_before']+=int(not potential.get('before_known',True))
            self.counts['unknown_potential_after']+=int(not potential.get('after_known',True))
            battle=info.get('battle_handoff')
            if battle:
                self.counts['battle_'+str(battle.get('outcome'))]+=1
                self.counts['battle_frames']+=int(battle.get('frames',0))
        return True
    def _on_rollout_end(self):
        row={'timesteps':self.num_timesteps,'wall_seconds_segment':time.monotonic()-self.started,'counts_segment':dict(self.counts)}
        with (self.output/'progress.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
    def _on_training_end(self):save_checkpoint(self.model,self.training_env,self.output,self.identity)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--dataset',type=Path,required=True)
    p.add_argument('--initialization',choices=('scratch','b2'),required=True)
    p.add_argument('--coefficient',type=float,required=True);p.add_argument('--seed',type=int,required=True)
    p.add_argument('--bonus',type=float,required=True)
    p.add_argument('--target',type=int,choices=STAGES,required=True);p.add_argument('--resume',type=Path)
    p.add_argument('--null-probability',type=float,default=.2);p.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    args=p.parse_args()
    if args.seed not in (0,1,2) or not np.isfinite(args.coefficient) or args.coefficient<0 or not np.isfinite(args.bonus) or args.bonus<0 or not 0<args.null_probability<=1:
        p.error('Invalid seed, shaping coefficient or null probability')
    if args.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA requested but unavailable')
    output=args.output.resolve();dataset=args.dataset.resolve(strict=True);rom=(ROOT/'PokemonRed.gb').resolve(strict=True)
    data=OracleDataset(dataset,rom);foundation_path=ROOT/'research/controlled_experiments/llm-b2-foundation-v1.json'
    foundation=json.loads(foundation_path.read_text());source=None
    for name,expected in foundation['source_sha256'].items():
        if digest(ROOT/name)!=expected:raise ValueError(f'B2 foundation source changed: {name}')
    if args.initialization=='b2':
        selected=next(x for x in foundation['historical_checkpoints'] if x['seed']==args.seed)
        source=Path(selected['checkpoint'])/'model.zip'
        if digest(source)!=selected['model_sha256']:raise ValueError('B2 source checkpoint hash mismatch')
    spec={'version':'sampled-oracle-bonus-v1','initialization':args.initialization,'coefficient':args.coefficient,'bonus':args.bonus,
        'seed':args.seed,'device':args.device,'null_probability':args.null_probability,'workers':WORKERS,
        'n_steps':N_STEPS,'batch_size':512,'epochs':1,'gamma':.997,'learning_rate':.0003,'entropy_coefficient':.01,
        'max_episode_steps':5000,'dataset_manifest_sha256':digest(dataset/'manifest.json'),
        'foundation_sha256':digest(foundation_path),'source_checkpoint_sha256':digest(source) if source else None,
        'source_sha256':{name:digest(ROOT/name) for name in FILES}}
    identity=hash_obj(spec)
    if args.resume:
        if not output.exists():raise ValueError('Resume requires an existing output')
        old=json.loads((output/'protocol.json').read_text())
        if old['identity']!=identity or old['spec']!=spec:raise ValueError('Experiment protocol changed')
        resume=args.resume.resolve(strict=True);saved=validate_checkpoint(resume,identity);start=saved['timesteps']
        if resume.parent!=(output/'checkpoints').resolve():raise ValueError('Checkpoint must belong to output')
    else:
        output.mkdir(parents=True,exist_ok=False);(output/'checkpoints').mkdir();(output/'sessions').mkdir()
        (output/'protocol.json').write_text(json.dumps({'identity':identity,'spec':spec,
            'limits':['Sampling uses verified snapshot/goal pairs; goal success ends a goal episode.',
              'Null-goal episodes use B2 episode endings; worker 0 starts null and later episodes sample null at the configured rate.',
              'Only sampled-graph distances are known; missing graph coverage is not proof of unreachable.',
              'B2 initialization is optional local checkpoint warm-start with a new optimizer, not teacher imitation.']},indent=2)+'\n')
        resume=None;start=0
    if args.target<=start:raise ValueError('Target must exceed checkpoint transitions')
    config={'headless':True,'save_final_state':False,'early_stop':False,'action_freq':24,
        'init_state':str(dataset/next(row['file'] for row in data.states.values() if row['split']=='train')),
        'max_steps':5000,'print_rewards':False,'save_video':False,'fast_video':True,
        'session_path':output/'sessions','gb_path':str(rom),'debug':False,'reward_scale':.5,'explore_weight':.25,
        'rewards':{'level':True,'opponent_level':True,'death_penalty':True}}
    sys.path.insert(0,str(ROOT/'v2'));os.chdir(ROOT/'v2');torch.set_num_threads(1)
    env=SubprocVecEnv([factory(config,output/'archive',dataset,args.coefficient,args.bonus,args.null_probability,i) for i in range(WORKERS)],start_method='forkserver')
    try:
        if resume:
            model=PPO.load(str(resume/'model.zip'),env=env,device=args.device)
            if model.num_timesteps!=start:raise ValueError('Model/checkpoint transitions mismatch')
            samplers=json.loads((resume/'samplers.json').read_text())
            if len(samplers)!=WORKERS:raise ValueError('Worker sampler count mismatch')
            for index,sampler in enumerate(samplers):env.env_method('restore_sampler',sampler,indices=index)
            rng=torch.load(resume/'rng.pt',map_location='cpu',weights_only=False)
            random.setstate(rng['python']);np.random.set_state(rng['numpy']);torch.set_rng_state(rng['torch'])
            if rng['cuda'] is not None and torch.cuda.is_available():torch.cuda.set_rng_state_all(rng['cuda'])
        else:
            model=PPO('MultiInputPolicy',env,n_steps=N_STEPS,batch_size=512,n_epochs=1,gamma=.997,
                learning_rate=.0003,ent_coef=.01,seed=args.seed,device=args.device,verbose=1)
            if source:
                pretrained=PPO.load(str(source),device='cpu');detail=initialize_from_b2(pretrained,model);del pretrained
                (output/'initialization.json').write_text(json.dumps(detail,indent=2)+'\n')
            model.save(str(output/'initial_model.zip'))
            (output/'initial_model.json').write_text(json.dumps({'sha256':digest(output/'initial_model.zip'),
                'identity':identity,'note':'Initial policy before training; not a resumable worker checkpoint.'},indent=2)+'\n')
        if model.device.type!=args.device:raise RuntimeError('Policy device mismatch')
        recorder=Recorder(output,identity);model.learn(total_timesteps=args.target-start,callback=recorder,reset_num_timesteps=resume is None)
        result={'status':'completed','timesteps':model.num_timesteps,'target':args.target,
                'checkpoint':str(output/'checkpoints'/f'step-{model.num_timesteps:09d}'),'counts_segment':dict(recorder.counts)}
        (output/'status.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
    finally:env.close()


if __name__=='__main__':main()
