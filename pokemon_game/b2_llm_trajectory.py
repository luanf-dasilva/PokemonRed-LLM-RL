"""Record a single exploratory LLM-only or RAG-guided B2 trajectory.

This is not the matched training/evaluation experiment and cannot establish
that the policy's actions were caused by the goal input.
"""
import argparse
import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import requests
import torch
from stable_baselines3 import PPO

from pokemon_game.adaptive_curriculum import AdaptiveStarts
from pokemon_game.battle_handoff import WildBattleHandoff
from pokemon_game.executive_goals import ExecutiveGoalWrapper, GOAL_KEY
from pokemon_game.experiment_suite_5m import sha
from pokemon_game.guidance_executive import ExecutiveAbstained, LlmGoalSelector
from pokemon_game.state_encoder import encode_state, load_lookups
from pokemon_rag.planner import MODEL, PokemonPlanner

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--start-state',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--backend',choices=('llm','rag'),required=True)
    p.add_argument('--index',type=Path);p.add_argument('--model',default=MODEL)
    p.add_argument('--retrieval-mode',choices=('top4','multi'),default='top4')
    p.add_argument('--server',default='http://127.0.0.1:11434');p.add_argument('--model-digest',required=True)
    p.add_argument('--horizon',type=int,default=1000);p.add_argument('--seed',type=int,default=0)
    p.add_argument('--objective',default='Obtain the Boulder Badge')
    args=p.parse_args()
    if args.horizon<1 or args.seed<0:p.error('Invalid horizon or seed')
    if args.backend=='rag' and args.index is None:p.error('--index required for RAG')
    server=args.server.rstrip('/');tags=requests.get(server+'/api/tags',timeout=10);tags.raise_for_status()
    info=next((x for x in tags.json().get('models',[]) if x.get('name')==args.model or x.get('model')==args.model),None)
    if not info or info.get('digest')!=args.model_digest:raise ValueError('Executive model digest mismatch')
    checkpoint=args.checkpoint.resolve(strict=True);start=args.start_state.resolve(strict=True)
    rom=(ROOT/'PokemonRed.gb').resolve(strict=True);output=args.output.resolve()
    output.mkdir(parents=True,exist_ok=False);(output/'sessions').mkdir()
    lookups=load_lookups(ROOT/'pokemon_rag/data/pret-pokered/processed/lookups.json')
    retriever=None
    if args.backend=='rag':
        from pokemon_rag.retriever import PokemonRetriever
        retriever=PokemonRetriever(args.index.resolve(strict=True))
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed);torch.set_num_threads(1)
    model=PPO.load(str(checkpoint),device='cpu')
    if not hasattr(model.observation_space,'spaces') or GOAL_KEY not in model.observation_space.spaces:
        raise ValueError('A policy with the common executive goal observation is required')
    executive=PokemonPlanner(model=args.model,url=server+'/api/chat',timeout=180)
    selector=LlmGoalSelector(executive,lookups,args.objective,retriever=retriever,trace_path=output/'plans.jsonl',
                             retrieval_mode=args.retrieval_mode)
    sys.path.insert(0,str(ROOT/'v2'));os.chdir(ROOT/'v2')
    from red_gym_env_v2 import RedGymEnv
    config={'headless':True,'save_final_state':False,'early_stop':False,'action_freq':24,
        'init_state':str(start),'max_steps':args.horizon,'print_rewards':False,'save_video':False,
        'fast_video':True,'session_path':output/'sessions','gb_path':str(rom),'debug':False,
        'reward_scale':0.5,'explore_weight':0.25,
        'rewards':{'level':True,'opponent_level':True,'death_penalty':True}}
    base=RedGymEnv(config);base.pyboy.set_emulation_speed(0)
    env=ExecutiveGoalWrapper(AdaptiveStarts(WildBattleHandoff(base),start,output/'archive','initial'),
                             lookups,selector,timeout_steps=1000)
    protocol={'version':'b2-llm-trajectory-v1','backend':args.backend,'objective':args.objective,
        'model':info,'checkpoint':str(checkpoint),'checkpoint_sha256':sha(checkpoint),
        'start_state':str(start),'start_state_sha256':sha(start),'rom_sha256':sha(rom),
        'horizon':args.horizon,'seed':args.seed,'policy_device':'cpu',
        'goal_observation':'provided to policy; causal goal following has not been established',
        'limitations':['Single exploratory trajectory; not a controlled effectiveness result.',
                       'Wild battle handoff is limited to supported encounters.']}
    if retriever is not None:
        protocol['index_sha256']={name:sha(args.index/name) for name in ('pokemon.index','chunks.json','index_metadata.json')}
        protocol['retrieval_mode']=args.retrieval_mode
    protocol['source_sha256']={name:sha(ROOT/name) for name in ('pokemon_game/b2_llm_trajectory.py',
        'pokemon_game/guidance_executive.py','pokemon_game/executive_goals.py','pokemon_rag/planner.py',
        'pokemon_rag/retriever.py','pokemon_rag/retrieval_experiments.py','pokemon_game/battle_handoff.py',
        'pokemon_game/adaptive_curriculum.py','pokemon_game/state_encoder.py','v2/red_gym_env_v2.py')}
    (output/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    outcome='horizon';step=0;started=time.perf_counter()
    try:
        obs,info=env.reset(seed=args.seed)
        if set(obs)!=set(model.observation_space.spaces):raise ValueError('Policy observation keys mismatch')
        with (output/'trajectory.jsonl').open('x') as log:
            log.write(json.dumps({'step':0,'state':encode_state(base.pyboy.memory,lookups),'executive':info['executive']})+'\n')
            for step in range(1,args.horizon+1):
                action,_=model.predict(obs,deterministic=True)
                obs,reward,terminated,truncated,info=env.step(int(action))
                s=encode_state(base.pyboy.memory,lookups)
                log.write(json.dumps({'step':step,'action':int(action),'map_id':s['map_id'],'x':s['x'],'y':s['y'],
                    'reward':float(reward),'battle_handoff':info.get('battle_handoff'),
                    'executive':info.get('executive'),'goal_completed':info.get('executive_goal_completed',False),
                    'terminated':bool(terminated),'truncated':bool(truncated)},allow_nan=False)+'\n')
                if info.get('executive',{}).get('reason')=='goal_completed':
                    outcome='goal_completed_and_replanned';break
                if terminated or truncated:outcome='environment_ended';break
    except ExecutiveAbstained as exc:
        outcome='abstained';error=f'{type(exc).__name__}: {exc}'
    except Exception as exc:
        outcome='error';error=f'{type(exc).__name__}: {exc}'
    finally:
        base.pyboy.stop(save=False)
    result={'outcome':outcome,'actions':step,'wall_seconds':time.perf_counter()-started}
    if outcome in ('error','abstained'):result['error']=error
    (output/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
