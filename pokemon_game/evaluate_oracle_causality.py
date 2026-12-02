"""Evaluate counterfactual goals on identical B2 policy observations and saves."""
import argparse
import hashlib
import itertools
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
from pokemon_game.executive_goals import GOAL_KEY, goal_vector
from pokemon_game.oracle_navigation_v2 import GraphPotential, OracleDataset, SampledOracle, digest

ROOT=Path(__file__).resolve().parents[1]


def js_divergence(p,q):
    p=np.asarray(p,dtype=np.float64);q=np.asarray(q,dtype=np.float64)
    if p.shape!=q.shape or p.ndim!=1 or np.any(p<0) or np.any(q<0) or not np.isclose(p.sum(),1) or not np.isclose(q.sum(),1):
        raise ValueError('Invalid probability vectors')
    m=(p+q)/2
    def kl(x):
        mask=x>0
        return float(np.sum(x[mask]*np.log(x[mask]/m[mask])))
    return (kl(p)+kl(q))/2


def distributions(model,obs,dataset):
    output={}
    for name in ('null',*dataset.goals):
        goal={'kind':'null'} if name=='null' else {'kind':'reach_map','map_id':dataset.goals[name]}
        tensor,_=model.policy.obs_to_tensor({**obs,GOAL_KEY:goal_vector(goal)})
        with torch.no_grad():prob=model.policy.get_distribution(tensor).distribution.probs[0].cpu().numpy().astype(np.float64)
        output[name]=prob/prob.sum()
    pairs={f'{a}|{b}':js_divergence(output[a],output[b]) for a,b in itertools.combinations(output,2)}
    return output,pairs


def observation_hash(obs):
    h=hashlib.sha256()
    for key in sorted(set(obs)-{GOAL_KEY}):
        array=np.asarray(obs[key]);h.update(key.encode());h.update(str(array.shape).encode());h.update(str(array.dtype).encode());h.update(array.tobytes())
    return h.hexdigest()


def make_env(dataset,rom,sessions,split):
    from red_gym_env_v2 import RedGymEnv
    sample=next(row for row in dataset.states.values() if row['split']==split)
    config={'headless':True,'save_final_state':False,'early_stop':False,'action_freq':24,
        'init_state':str(dataset.root/sample['file']),'max_steps':5000,'print_rewards':False,
        'save_video':False,'fast_video':True,'session_path':sessions,'gb_path':str(rom),'debug':False,
        'reward_scale':.5,'explore_weight':.25,'rewards':{'level':True,'opponent_level':True,'death_penalty':True}}
    base=RedGymEnv(config);base.pyboy.set_emulation_speed(0)
    env=SampledOracle(AdaptiveStarts(WildBattleHandoff(base),config['init_state'],sessions/'archive','initial'),dataset,split=split)
    return GraphPotential(env,0.0),base


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--dataset',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--horizon',type=int,default=120)
    p.add_argument('--states',nargs='+',default=['heldout-08','heldout-12'])
    p.add_argument('--stochastic-seeds',type=int,nargs='*',default=[0,1,2,3,4]);p.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    args=p.parse_args()
    if args.horizon<1 or any(x<0 for x in args.stochastic_seeds) or len(set(args.stochastic_seeds))!=len(args.stochastic_seeds):p.error('Invalid horizon or seeds')
    if args.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA requested but unavailable')
    checkpoint=args.checkpoint.resolve(strict=True);rom=ROOT/'PokemonRed.gb';dataset=OracleDataset(args.dataset,rom)
    if any(name not in dataset.states for name in args.states):p.error('Unknown state')
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=False);(out/'sessions').mkdir()
    torch.set_num_threads(1);model=PPO.load(str(checkpoint),device=args.device)
    if GOAL_KEY not in model.observation_space.spaces:raise ValueError('Policy lacks the common goal observation')
    sys.path.insert(0,str(ROOT/'v2'));os.chdir(ROOT/'v2')
    results=[];started=time.perf_counter()
    try:
        with (out/'steps.jsonl').open('x') as log:
            for state_id in args.states:
                row=dataset.states[state_id];env,base=make_env(dataset,rom,out/'sessions',row['split'])
                try:
                    modes=[('deterministic',0)]+[('stochastic',seed) for seed in args.stochastic_seeds]
                    for mode,seed in modes:
                        for goal in (None,*dataset.goals):
                            random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
                            if args.device=='cuda':torch.cuda.manual_seed_all(seed)
                            obs,_=env.reset(seed=seed,options={'state_id':state_id,'goal':goal})
                            initial_hash=observation_hash(obs);initial_position=env.env.position()
                            initial_dist={name:dataset.distance(name,initial_position) for name in dataset.goals}
                            completed=False;termination='horizon';pair_sums={};step=0;battle_frames=0
                            visited_goals=set(name for name,map_id in dataset.goals.items() if map_id==initial_position[0])
                            first_probabilities=None;first_pairs=None
                            for step in range(1,args.horizon+1):
                                position=env.env.position();probs,pairs=distributions(model,obs,dataset)
                                if step==1:
                                    first_probabilities={k:v.tolist() for k,v in probs.items()};first_pairs=pairs.copy()
                                selected='null' if goal is None else goal
                                entropy=float(-sum(x*np.log(x) for x in probs[selected] if x>0))
                                for name,value in pairs.items():pair_sums[name]=pair_sums.get(name,0.0)+value
                                action,_=model.predict(obs,deterministic=(mode=='deterministic'))
                                next_obs,reward,terminated,truncated,info=env.step(int(action))
                                battle=info.get('battle_handoff');battle_frames+=int((battle or {}).get('frames',0))
                                log.write(json.dumps({'state_id':state_id,'mode':mode,'seed':seed,'goal':goal,'step':step,
                                    'position':position,'action':int(action),'entropy_nats':entropy,
                                    'action_probabilities':{k:v.tolist() for k,v in probs.items()},'js_nats':pairs,
                                    'shortest_actions':{k:dataset.shortest_actions(k,position) for k in dataset.goals},
                                    'distances_after':info['oracle']['distances'],'reward':float(reward),
                                    'battle_handoff':battle,'goal_completed':info['oracle']['completed'],
                                    'terminated':bool(terminated),'truncated':bool(truncated)},allow_nan=False)+'\n')
                                obs=next_obs;completed=bool(info['oracle']['completed'])
                                current_position=env.env.position()
                                if base.pyboy.memory[0xD057]==0:
                                    visited_goals.update(name for name,map_id in dataset.goals.items() if map_id==current_position[0])
                                if terminated or truncated:
                                    termination='goal_completed' if completed else 'environment_ended';break
                            final_position=env.env.position();final_dist={name:dataset.distance(name,final_position) for name in dataset.goals}
                            results.append({'state_id':state_id,'state_split':row['split'],'mode':mode,'seed':seed,'goal':goal,
                                'heldout_goal_combination':goal in row['heldout_goals'] if goal is not None else None,
                                'initial_observation_sha256':initial_hash,'initial_position':initial_position,'initial_distances':initial_dist,
                                'final_position':final_position,'final_distances':final_dist,'actions':step,'completed':completed,
                                'termination':termination,'battle_controller_frames':battle_frames,
                                'visited_goals':sorted(visited_goals),'first_action_probabilities':first_probabilities,
                                'first_js_nats':first_pairs,
                                'mean_js_nats':{k:v/step for k,v in pair_sums.items()}})
                finally:base.pyboy.stop(save=False)
    except BaseException as exc:
        (out/'failure.json').write_text(json.dumps({'error':f'{type(exc).__name__}: {exc}','completed_episodes':len(results)},indent=2)+'\n')
        raise
    group_hashes={}
    for row in results:group_hashes.setdefault((row['state_id'],row['mode'],row['seed']),set()).add(row['initial_observation_sha256'])
    if any(len(hashes)!=1 for hashes in group_hashes.values()):raise RuntimeError('Initial observations changed across goals')
    report={'version':'oracle-causality-v1','checkpoint':str(checkpoint),'checkpoint_sha256':digest(checkpoint),
        'dataset_manifest_sha256':digest(dataset.root/'manifest.json'),'horizon':args.horizon,'episodes':results,
        'source_sha256':{name:digest(ROOT/name) for name in ('pokemon_game/evaluate_oracle_causality.py',
            'pokemon_game/oracle_navigation_v2.py','pokemon_game/executive_goals.py','pokemon_game/battle_handoff.py',
            'pokemon_game/adaptive_curriculum.py','v2/red_gym_env_v2.py')},
        'initial_observations_identical_across_goals':True,'wall_seconds':time.perf_counter()-started,
        'limitations':['Counterfactual probabilities hold the observed state fixed; trajectories diverge after actions differ.',
            'Verified snapshots share one save lineage; held-out positions are not independent histories.',
            'Distances cover sampled directed graph edges; null means unknown, not proven unreachable.',
            'Wild battle handoff is limited and may truncate episodes.']}
    (out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'episodes':len(results),'wall_seconds':report['wall_seconds'],'output':str(out)}),flush=True)


if __name__=='__main__':main()
