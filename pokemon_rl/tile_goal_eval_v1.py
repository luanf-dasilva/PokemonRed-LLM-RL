"""Paired held-out tile-goal versus null-goal emulator evaluation."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from stable_baselines3 import PPO

from pokemon_game.evaluate_oracle_causality import js_divergence
from pokemon_game.executive_goals import GOAL_KEY,goal_vector
from pokemon_game.oracle_navigation_v2 import digest
from pokemon_game.tile_goal_bc_v1 import make_env
from pokemon_game.tile_goal_data_v1 import TILE_KEY
from pokemon_game.tile_goal_env_v1 import TileTasks

ROOT=Path(__file__).resolve().parents[1]


def obs_hash(obs):
    h=hashlib.sha256()
    for k in sorted(set(obs)-{GOAL_KEY,TILE_KEY}):
        a=np.asarray(obs[k]);h.update(k.encode());h.update(str(a.shape).encode());h.update(str(a.dtype).encode());h.update(a.tobytes())
    return h.hexdigest()


def distribution(policy,obs):
    t,_=policy.obs_to_tensor(obs)
    with torch.no_grad():p=policy.get_distribution(t).distribution.probs[0].cpu().numpy().astype(np.float64)
    return p/p.sum()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dataset',type=Path,required=True)
    p.add_argument('--demos',type=Path,required=True);p.add_argument('--model',nargs=2,action='append',required=True,metavar=('LABEL','PATH'))
    p.add_argument('--output',type=Path,required=True);p.add_argument('--horizon',type=int,default=64)
    p.add_argument('--stochastic-seeds',type=int,nargs='*',default=[0,1,2,3,4]);args=p.parse_args()
    if args.horizon<1 or len(set(args.stochastic_seeds))!=len(args.stochastic_seeds) or any(x<0 for x in args.stochastic_seeds):p.error('Invalid evaluation options')
    if len({x[0] for x in args.model})!=len(args.model):p.error('Duplicate model label')
    dataset=args.dataset.resolve(strict=True);demos=args.demos.resolve(strict=True)
    models=[(label,Path(path).resolve(strict=True)) for label,path in args.model]
    tasks=TileTasks(dataset,demos,ROOT/'PokemonRed.gb');output=args.output.resolve();output.mkdir(parents=True,exist_ok=False)
    (output/'sessions').mkdir();torch.set_num_threads(1);sys.path.insert(0,str(ROOT/'v2'));os.chdir(ROOT/'v2')
    protocol={'version':'tile-goal-eval-v1','dataset_sha256':digest(dataset/'manifest.json'),
        'demos_sha256':digest(demos/'manifest.json'),'models':{label:digest(path) for label,path in models},
        'source_sha256':{n:digest(ROOT/n) for n in ('pokemon_game/tile_goal_eval_v1.py','pokemon_game/tile_goal_env_v1.py',
            'pokemon_game/tile_goal_data_v1.py','pokemon_game/battle_handoff.py','v2/red_gym_env_v2.py')},
        'horizon':args.horizon,'stochastic_seeds':args.stochastic_seeds,'heldout_tasks':len(tasks.trials['heldout']),
        'limitations':['Same game lineage and nearby starts across train and heldout; this is not independent generalization.',
            'Policy goal targets and null are evaluated as matched rollouts; successful null visits are not attributed to goals.',
            'Battle handoff limitations may terminate a rollout; failed episodes remain in denominators.']}
    (output/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n');results=[];start=time.monotonic()
    for label,path in models:
        model=PPO.load(str(path),device='cpu');env=make_env(tasks,output,split='heldout')
        try:
            for task in tasks.trials['heldout']:
                for mode,seed in [('deterministic',0)]+[('stochastic',s) for s in args.stochastic_seeds]:
                    for null in (False,True):
                        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
                        obs,_=env.reset(seed=seed,options={'task':task,'null_goal':null})
                        initial_hash=obs_hash(obs);initial=env.position();target=tuple(task['target'])
                        action_initial=distribution(model.policy,obs)
                        if not null:
                            alternate={**obs,GOAL_KEY:goal_vector({'kind':'null'}),TILE_KEY:np.zeros(2,dtype=np.float32)}
                            initial_js=js_divergence(action_initial,distribution(model.policy,alternate))
                        else:initial_js=None
                        trajectory=[];reached=False;termination='horizon';events=Counter()
                        for step in range(1,args.horizon+1):
                            action,_=model.predict(obs,deterministic=mode=='deterministic')
                            obs,_,terminated,truncated,info=env.step(int(action))
                            pos=env.position();trajectory.append({'position':list(pos),'action':int(action)})
                            if info.get('battle_handoff'):events[str(info['battle_handoff'].get('outcome'))]+=1
                            if pos==target and env.unwrapped.pyboy.memory[0xD057]==0:
                                reached=True;termination='goal_visited';break
                            if terminated or truncated:termination='environment_ended';break
                        row={'model':label,'state_id':task['state_id'],'target':list(target),'task':task['trajectory'],
                            'mode':mode,'seed':seed,'null_goal':null,'initial_observation_sha256':initial_hash,
                            'initial_position':list(initial),'initial_distance':tasks.distance(target,initial),
                            'final_position':list(env.position()),'final_distance':tasks.distance(target,env.position()),
                            'reached':reached,'steps':step,'termination':termination,'battle_outcomes':dict(events),
                            'first_action_probabilities':action_initial.tolist(),'first_goal_vs_null_js_nats':initial_js,
                            'trajectory':trajectory}
                        results.append(row)
                        with (output/'episodes.jsonl').open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
        finally:env.close()
        print(f'{label}: {len([x for x in results if x["model"]==label])} rollouts',flush=True)
    summary={}
    for label,_ in models:
        rows=[x for x in results if x['model']==label];active=[x for x in rows if not x['null_goal']];null=[x for x in rows if x['null_goal']]
        key=lambda x:(x['state_id'],tuple(x['target']),x['mode'],x['seed'])
        null_by_key={key(x):x for x in null}
        if len(null_by_key)!=len(active):raise ValueError('Unpaired goal and null evaluations')
        for row in active:
            if row['initial_observation_sha256']!=null_by_key[key(row)]['initial_observation_sha256']:
                raise ValueError('Paired initial observations differ')
        summary[label]={'trials':len(active),'goal_success':sum(x['reached'] for x in active),
            'null_success':sum(x['reached'] for x in null),'goal_only_success':sum(x['reached'] and not null_by_key[key(x)]['reached'] for x in active),
            'null_only_success':sum(not x['reached'] and null_by_key[key(x)]['reached'] for x in active),
            'delta_goal':sum(x['reached'] for x in active)/len(active)-sum(x['reached'] for x in null)/len(null),
            'environment_ended_goal':sum(x['termination']=='environment_ended' for x in active),
            'mean_first_goal_null_js_nats':sum(x['first_goal_vs_null_js_nats'] for x in active)/len(active)}
    report={'protocol':protocol,'summary':summary,'wall_seconds':time.monotonic()-start}
    (output/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':main()
