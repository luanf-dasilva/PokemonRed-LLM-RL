"""Record one manually specified goal probe using B2's environment and rewards.

Historical B2 checkpoints do not accept the new goal feature; in that case the
goal is used only for monitoring and does not influence policy actions.
"""
import argparse
import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from stable_baselines3 import PPO

from pokemon_game.adaptive_curriculum import AdaptiveStarts
from pokemon_game.battle_handoff import WildBattleHandoff
from pokemon_game.executive_goals import ExecutiveGoalWrapper, GOAL_KEY, goal_vector
from pokemon_game.experiment_suite_5m import sha
from pokemon_game.state_encoder import encode_state, load_lookups

ROOT=Path(__file__).resolve().parents[1]
GOALS={
    'C1':{'kind':'leave_region','map_ids':[37,38]},
    'C2':{'kind':'leave_region','map_ids':[40]},
    'C3':{'kind':'reach_map','map_id':1},
    'C4':{'kind':'reach_map','map_id':42},
    'C5':{'kind':'reach_map','map_id':0},
    'C6':{'kind':'reach_map','map_id':13},
    'C7':{'kind':'reach_map','map_id':51},
    'C8':{'kind':'reach_map','map_id':2},
}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--start-state',type=Path,required=True)
    p.add_argument('--goal',choices=GOALS,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--horizon',type=int,default=1000);p.add_argument('--seed',type=int,default=0)
    p.add_argument('--null-input',action='store_true',help='Monitor the goal while giving a goal-aware policy the null input')
    args=p.parse_args()
    if args.horizon<1 or args.seed<0:p.error('horizon must be positive and seed nonnegative')
    checkpoint=args.checkpoint.resolve(strict=True);start=args.start_state.resolve(strict=True)
    rom=(ROOT/'PokemonRed.gb').resolve(strict=True);output=args.output.resolve()
    output.mkdir(parents=True,exist_ok=False);(output/'sessions').mkdir()
    lookups=load_lookups(ROOT/'pokemon_rag/data/pret-pokered/processed/lookups.json')
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed);torch.set_num_threads(1)
    model=PPO.load(str(checkpoint),device='cpu')
    if not hasattr(model.observation_space,'spaces'):raise ValueError('Expected dict policy observations')
    conditioned=GOAL_KEY in model.observation_space.spaces
    if args.null_input and not conditioned:raise ValueError('Null input requires a goal-aware policy')
    goal=GOALS[args.goal]
    def oracle(state,reason):
        return {'kind':'null'} if reason in ('goal_completed','goal_timeout') else goal
    sys.path.insert(0,str(ROOT/'v2'));os.chdir(ROOT/'v2')
    from red_gym_env_v2 import RedGymEnv
    config={'headless':True,'save_final_state':False,'early_stop':False,'action_freq':24,
        'init_state':str(start),'max_steps':args.horizon,'print_rewards':False,'save_video':False,
        'fast_video':True,'session_path':output/'sessions','gb_path':str(rom),'debug':False,
        'reward_scale':0.5,'explore_weight':0.25,
        'rewards':{'level':True,'opponent_level':True,'death_penalty':True}}
    base=RedGymEnv(config);base.pyboy.set_emulation_speed(0)
    b2_env=AdaptiveStarts(WildBattleHandoff(base),start,output/'archive','initial')
    env=ExecutiveGoalWrapper(b2_env,lookups,oracle,timeout_steps=args.horizon+1)
    started=time.perf_counter();outcome='horizon';total_reward=0.0;battle_frames=0
    try:
        obs,info=env.reset(seed=args.seed)
        policy_keys=set(model.observation_space.spaces)
        if policy_keys != (set(obs) if conditioned else set(obs)-{GOAL_KEY}):
            raise ValueError('Policy observation space does not match the B2 probe')
        initial=encode_state(base.pyboy.memory,lookups)
        with (output/'trajectory.jsonl').open('x') as log:
            log.write(json.dumps({'step':0,'state':initial,'executive':info['executive']})+'\n')
            for step in range(1,args.horizon+1):
                policy_obs=({**obs,GOAL_KEY:goal_vector({'kind':'null'})} if args.null_input else obs) if conditioned else {k:v for k,v in obs.items() if k!=GOAL_KEY}
                action,_=model.predict(policy_obs,deterministic=True)
                obs,reward,terminated,truncated,info=env.step(int(action));total_reward+=float(reward)
                battle=info.get('battle_handoff');battle_frames+=int((battle or {}).get('frames',0))
                state=encode_state(base.pyboy.memory,lookups)
                log.write(json.dumps({'step':step,'action':int(action),'reward':float(reward),
                    'map_id':state['map_id'],'x':state['x'],'y':state['y'],
                    'terminated':bool(terminated),'truncated':bool(truncated),
                    'battle_handoff':battle,'executive':info.get('executive'),
                    'goal_completed':info.get('executive_goal_completed',False)},allow_nan=False)+'\n')
                if info.get('executive_goal_completed'):
                    outcome='goal_completed';break
                if terminated or truncated:
                    outcome='environment_ended';break
        result={'version':'b2-oracle-probe-v1','goal_id':args.goal,'goal':goal,'outcome':outcome,
            'actions':step,'horizon':args.horizon,'deterministic':True,'seed':args.seed,
            'policy_conditioned_on_goal':conditioned and not args.null_input,
            'policy_note':('Null goal input; objective is monitored only' if args.null_input else
                'Goal is supplied as observation; goal-following is not established' if conditioned else
                'Historical B2 ignores goal; this is a monitoring-only baseline'),
            'checkpoint':str(checkpoint),'checkpoint_sha256':sha(checkpoint),
            'start_state':str(start),'start_state_sha256':sha(start),'rom_sha256':sha(rom),
            'goal_wrapper_sha256':sha(ROOT/'pokemon_game/executive_goals.py'),
            'initial_state':initial,'final_state':encode_state(base.pyboy.memory,lookups),
            'world_action_frames':step*24,'battle_controller_frames':battle_frames,
            'reward':total_reward,'wall_seconds':time.perf_counter()-started}
        (output/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        print(json.dumps({k:result[k] for k in ('goal_id','outcome','actions','policy_conditioned_on_goal','wall_seconds')}))
    finally:base.pyboy.stop(save=False)


if __name__=='__main__':main()
