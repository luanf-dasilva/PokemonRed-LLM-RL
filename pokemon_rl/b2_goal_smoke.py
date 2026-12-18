"""Bounded oracle/null goal-input PPO smoke test on the B2 environment.

This is not the matched L0–L5 runner. It runs exactly four B2-sized rollouts,
does not implement resumption, and does not prove goal following.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time

os.environ['OMP_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
os.environ['OPENBLAS_NUM_THREADS']='1'

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import SubprocVecEnv

from pokemon_game.adaptive_curriculum import AdaptiveStarts
from pokemon_game.battle_handoff import WildBattleHandoff
from pokemon_game.bootstrap_b2_goal_policy import initialize_from_b2
from pokemon_game.executive_goals import ExecutiveGoalWrapper
from pokemon_game.experiment_suite_5m import sha
from pokemon_game.oracle_goal_probe import GOALS
from pokemon_game.state_encoder import load_lookups

ROOT=Path(__file__).resolve().parents[1]
WORKERS,N_STEPS,BATCH,ROLLOUTS=8,512,512,4


def factory(config,archive,lookups,condition,goal):
    def create():
        from red_gym_env_v2 import RedGymEnv
        base=RedGymEnv(config);base.pyboy.set_emulation_speed(0)
        env=AdaptiveStarts(WildBattleHandoff(base),config['init_state'],archive,'initial')
        def oracle(state,reason):
            return {'kind':'null'} if reason in ('goal_completed','goal_timeout') else goal
        return ExecutiveGoalWrapper(env,lookups,None if condition=='null' else oracle,timeout_steps=1000)
    return create


class Recorder(BaseCallback):
    def __init__(self,output):
        super().__init__();self.output=output;self.completed=0;self.events=0
    def _on_step(self):
        for worker,info in enumerate(self.locals['infos']):
            self.completed+=int(info.get('executive_goal_completed',False))
            if info.get('executive'):
                self.events+=1
                with (self.output/'events.jsonl').open('a') as f:
                    f.write(json.dumps({'timesteps':self.num_timesteps,'worker':worker,**info['executive']})+'\n')
        return True


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--start-state',type=Path,required=True)
    p.add_argument('--condition',choices=('null','oracle'),required=True);p.add_argument('--goal',choices=GOALS,default='C3')
    p.add_argument('--b2-checkpoint',type=Path,help='Optional common B2 weight initialization; PPO optimizer starts fresh')
    p.add_argument('--device',choices=('cpu','cuda'),default='cuda');p.add_argument('--seed',type=int,default=0)
    args=p.parse_args()
    if args.seed<0:p.error('seed must be nonnegative')
    if args.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA requested but unavailable')
    start=args.start_state.resolve(strict=True);rom=(ROOT/'PokemonRed.gb').resolve(strict=True)
    checkpoint=args.b2_checkpoint.resolve(strict=True) if args.b2_checkpoint else None
    output=args.output.resolve();output.mkdir(parents=True,exist_ok=False);(output/'sessions').mkdir()
    lookups=load_lookups(ROOT/'pokemon_rag/data/pret-pokered/processed/lookups.json')
    config={'headless':True,'save_final_state':False,'early_stop':False,'action_freq':24,
        'init_state':str(start),'max_steps':5000,'print_rewards':False,'save_video':False,
        'fast_video':True,'session_path':output/'sessions','gb_path':str(rom),'debug':False,
        'reward_scale':0.5,'explore_weight':0.25,
        'rewards':{'level':True,'opponent_level':True,'death_penalty':True}}
    sys.path.insert(0,str(ROOT/'v2'));os.chdir(ROOT/'v2');torch.set_num_threads(1)
    env=None;started=time.perf_counter()
    try:
        env=SubprocVecEnv([factory(config,output/'archive',lookups,args.condition,GOALS[args.goal])
                           for _ in range(WORKERS)],start_method='forkserver')
        model=PPO('MultiInputPolicy',env,n_steps=N_STEPS,batch_size=BATCH,n_epochs=1,gamma=0.997,
                  learning_rate=0.0003,ent_coef=0.01,seed=args.seed,device=args.device,verbose=1)
        if model.device.type!=args.device:raise RuntimeError('Requested training device was not used')
        initialization=None
        if checkpoint:
            source=PPO.load(str(checkpoint),device='cpu')
            initialization=initialize_from_b2(source,model);del source
        protocol={'version':'b2-goal-smoke-v1','condition':args.condition,
            'goal':GOALS[args.goal] if args.condition=='oracle' else {'kind':'null'},
            'workers':WORKERS,'n_steps':N_STEPS,'batch_size':BATCH,'epochs':1,'rollouts':ROLLOUTS,
            'transitions':WORKERS*N_STEPS*ROLLOUTS,'seed':args.seed,'device':str(model.device),
            'start_state':str(start),'start_state_sha256':sha(start),'rom_sha256':sha(rom),
            'source_checkpoint':str(checkpoint) if checkpoint else None,
            'source_checkpoint_sha256':sha(checkpoint) if checkpoint else None,'initialization':initialization,
            'reward':'B2 base reward, no goal bonus or shaping','policy_note':'A goal observation does not establish that the policy follows it.',
            'limitations':['Smoke only; no checkpoint resumption or executive model is implemented.',
                'Oracle supplies a single fixed goal then a null goal after completion or timeout.',
                'Goal initialization from B2, if selected, is common warm-start transfer with a fresh optimizer, not teacher imitation.']}
        (output/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
        recorder=Recorder(output);model.learn(total_timesteps=protocol['transitions'],callback=recorder)
        model.save(str(output/'model.zip'))
        result={'timesteps':model.num_timesteps,'goal_completions':recorder.completed,'replanning_events':recorder.events,
                'wall_seconds':time.perf_counter()-started,'model_sha256':sha(output/'model.zip')}
        (output/'complete.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
    finally:
        if env is not None:env.close()


if __name__=='__main__':main()
