"""Separate matched 16K/100K GC0–GC3 tile-goal PPO screening run."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import random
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
from pokemon_game.oracle_navigation_v2 import digest
from pokemon_game.tile_goal_env_v1 import TileGoalEnv,TileTasks
from pokemon_game.train_oracle_investigation_v2 import hash_obj,save_checkpoint,validate_checkpoint

ROOT=Path(__file__).resolve().parents[1]
WORKERS=8;STAGES=(16384,102400)
FILES=('pokemon_game/train_tile_goal_v1.py','pokemon_game/tile_goal_env_v1.py',
       'pokemon_game/tile_goal_data_v1.py','pokemon_game/tile_goal_bc_v1.py',
       'pokemon_game/oracle_navigation_v2.py','pokemon_game/build_oracle_states.py',
       'pokemon_game/train_oracle_investigation_v2.py','pokemon_game/executive_goals.py',
       'pokemon_game/bootstrap_b2_goal_policy.py','pokemon_game/battle_handoff.py',
       'pokemon_game/battle_env.py','pokemon_game/adaptive_curriculum.py',
       'v2/red_gym_env_v2.py','v2/global_map.py','v2/events.json','v2/map_data.json')


def factory(config,dataset,demos,condition,worker,output):
    def create():
        from red_gym_env_v2 import RedGymEnv
        tasks=TileTasks(dataset,demos,config['gb_path'])
        base=RedGymEnv(config);base.pyboy.set_emulation_speed(0)
        starts=AdaptiveStarts(WildBattleHandoff(base),config['init_state'],Path(output)/'archive','initial')
        return TileGoalEnv(starts,tasks,condition=condition,worker_id=worker)
    return create


class Recorder(BaseCallback):
    def __init__(self,output,identity):
        super().__init__();self.output=output;self.identity=identity;self.counts=Counter();self.start=time.monotonic()
    def _on_rollout_start(self):
        if self.num_timesteps and self.num_timesteps%16384==0:save_checkpoint(self.model,self.training_env,self.output,self.identity)
    def _on_step(self):
        for info in self.locals['infos']:
            self.counts['transitions']+=1;goal=info.get('tile_goal',{})
            self.counts['null_steps' if goal.get('target') is None else 'goal_steps']+=1
            self.counts['goal_completions']+=int(bool(goal.get('completed')))
            self.counts['unknown_or_unrecorded_steps']+=int(goal.get('target') is not None and not goal.get('distance_known',False))
            self.counts['progress_reward']+=float(goal.get('progress_reward',0))
            self.counts['completion_reward']+=float(goal.get('completion_reward',0))
            if info.get('battle_handoff'):self.counts['battle_'+str(info['battle_handoff']['outcome'])]+=1
        return True
    def _on_rollout_end(self):
        samplers=self.training_env.env_method('export_sampler');exposures=Counter()
        for sampler in samplers:exposures.update(sampler['exposures'])
        row={'timesteps':self.num_timesteps,'wall_seconds_segment':time.monotonic()-self.start,
             'counts_segment':dict(self.counts),'goal_episode_exposures':dict(exposures)}
        with (self.output/'progress.jsonl').open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
    def _on_training_end(self):save_checkpoint(self.model,self.training_env,self.output,self.identity)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--condition',choices=('GC0','GC1','GC2','GC3'),required=True)
    p.add_argument('--dataset',type=Path,required=True);p.add_argument('--demos',type=Path,required=True)
    p.add_argument('--bc-dir',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--target',type=int,choices=STAGES,default=16384);p.add_argument('--seed',type=int,default=0)
    p.add_argument('--device',choices=('cpu','cuda'),default='cpu');p.add_argument('--resume',type=Path);a=p.parse_args()
    if a.seed<0:p.error('Seed must be nonnegative')
    if a.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA requested but unavailable')
    dataset=a.dataset.resolve(strict=True);demos=a.demos.resolve(strict=True);bc=a.bc_dir.resolve(strict=True);out=a.output.resolve()
    tasks=TileTasks(dataset,demos,ROOT/'PokemonRed.gb');bc_report=json.loads((bc/'report.json').read_text())
    if bc_report['dataset_manifest_sha256']!=digest(dataset/'manifest.json') or bc_report['demos_manifest_sha256']!=digest(demos/'manifest.json'):
        raise ValueError('BC inputs do not match')
    for name,key in [('initial.zip','initial_policy_sha256'),('bc.zip','bc_policy_sha256')]:
        if digest(bc/name)!=bc_report[key]:raise ValueError('BC policy checksum mismatch')
    if a.seed!=bc_report['seed']:raise ValueError('BC initialization seed mismatch')
    source=bc/('bc.zip' if a.condition=='GC3' else 'initial.zip')
    spec={'version':'tile-goal-ppo-v1','condition':a.condition,'seed':a.seed,'device':a.device,
        'dataset_sha256':digest(dataset/'manifest.json'),'demos_sha256':digest(demos/'manifest.json'),
        'bc_report_sha256':digest(bc/'report.json'),'initial_policy_sha256':digest(source),
        'source_sha256':{name:digest(ROOT/name) for name in FILES},'workers':WORKERS,'n_steps':512,
        'batch_size':512,'n_epochs':1,'gamma':.997,'learning_rate':.0003,'ent_coef':.01,
        'episode_limit':128,'null_probability':.2,'alpha_goal':.1,'alpha_null':1.0,'distance_weight':.1,
        'completion_bonus':5.0,'battle':'original wild handoff; trainer encounters unsupported',
        'limits':['All goal conditions terminate upon goal completion; null uses time limit or base termination.',
            'Direct distance change is not potential-based and is not policy-invariant.',
            'Partial graph, few correlated training and held-out positions; no cross-history generalization claim.',
            'GC3 uses separate BC updates and extra demonstration compute.']}
    identity=hash_obj(spec);resume=None;start=0
    if a.resume:
        old=json.loads((out/'protocol.json').read_text())
        if old['identity']!=identity or old['spec']!=spec:raise ValueError('Protocol changed')
        resume=a.resume.resolve(strict=True)
        if resume.parent!=(out/'checkpoints').resolve():raise ValueError('Checkpoint must belong to output')
        start=validate_checkpoint(resume,identity)['timesteps']
    else:
        out.mkdir(parents=True,exist_ok=False)
        for name in ('sessions','checkpoints'):(out/name).mkdir()
        (out/'protocol.json').write_text(json.dumps({'identity':identity,'spec':spec},indent=2)+'\n')
    if start>=a.target:raise ValueError('Target must exceed prior checkpoint')
    first=next(x for x in tasks.oracle.states.values() if x['split']=='train')
    config={'headless':True,'save_final_state':False,'early_stop':False,'action_freq':24,
        'init_state':str(dataset/first['file']),'max_steps':128,'print_rewards':False,'save_video':False,
        'fast_video':True,'session_path':out/'sessions','gb_path':str(ROOT/'PokemonRed.gb'),'debug':False,
        'reward_scale':.5,'explore_weight':.25,'rewards':{'level':True,'opponent_level':True,'death_penalty':True}}
    torch.set_num_threads(1);sys.path.insert(0,str(ROOT/'v2'));os.chdir(ROOT/'v2')
    env=SubprocVecEnv([factory(config,dataset,demos,a.condition,i,out) for i in range(WORKERS)],start_method='forkserver')
    try:
        model=PPO.load(str(resume/'model.zip' if resume else source),env=env,device=a.device)
        if resume:
            if model.num_timesteps!=start:raise ValueError('Checkpoint step mismatch')
            samplers=json.loads((resume/'samplers.json').read_text())
            if len(samplers)!=WORKERS:raise ValueError('Invalid sampler count')
            for i,s in enumerate(samplers):env.env_method('restore_sampler',s,indices=i)
            rng=torch.load(resume/'rng.pt',map_location='cpu',weights_only=False)
            random.setstate(rng['python']);np.random.set_state(rng['numpy']);torch.set_rng_state(rng['torch'])
            if rng['cuda'] is not None and torch.cuda.is_available():torch.cuda.set_rng_state_all(rng['cuda'])
        else:
            if model.num_timesteps!=0:raise ValueError('Expected fresh policy checkpoint')
            model.set_random_seed(a.seed)
        model.verbose=1;recorder=Recorder(out,identity)
        model.learn(total_timesteps=a.target-start,callback=recorder,reset_num_timesteps=resume is None)
        result={'status':'complete','condition':a.condition,'timesteps':model.num_timesteps,'counts':dict(recorder.counts)}
        (out/'status.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
    finally:env.close()


if __name__=='__main__':main()
