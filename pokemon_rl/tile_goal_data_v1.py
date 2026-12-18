"""Build small, emulator-verified goal-conditioned navigation demonstrations."""
import argparse
from collections import deque
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

from pokemon_game.adaptive_curriculum import AdaptiveStarts
from pokemon_game.build_oracle_states import read_graph
from pokemon_game.emulator_simulator import BATTLE_FLAG
from pokemon_game.executive_goals import GOAL_KEY, goal_vector
from pokemon_game.oracle_navigation_v2 import OracleDataset, digest
from pokemon_game.state_encoder import MAP_ID, X_COORD, Y_COORD

ROOT=Path(__file__).resolve().parents[1]
TILE_KEY='tile_goal_delta'


def tile_goal(target, position):
    if any(len(p)!=3 or any(type(v) is not int or not 0<=v<=255 for v in p) for p in (target,position)):
        raise ValueError('Expected canonical map,x,y bytes')
    if target[0]!=position[0]:raise ValueError('Local tile goal must be in the current map')
    delta=np.clip((np.asarray(target[1:],dtype=np.float32)-np.asarray(position[1:],dtype=np.float32))/32.0,-1,1)
    return goal_vector({'kind':'reach_map','map_id':target[0]}),delta


def reverse_distances(edges,target):
    reverse={}
    for source,actions in edges.items():
        for dst in actions.values():reverse.setdefault(dst,set()).add(source)
    distance={target:0};q=deque([target])
    while q:
        node=q.popleft()
        for prev in reverse.get(node,()):
            if prev not in distance:distance[prev]=distance[node]+1;q.append(prev)
    return distance


def build(dataset_path,output,lengths=(1,3,5)):
    dataset_path=dataset_path.resolve(strict=True);data=OracleDataset(dataset_path,ROOT/'PokemonRed.gb')
    out=output.resolve();out.mkdir(parents=True,exist_ok=False);(out/'sessions').mkdir()
    lengths=tuple(sorted(set(lengths)))
    if not lengths or any(type(x) is not int or x<1 for x in lengths):raise ValueError('Invalid prefix lengths')
    graphs={name:read_graph(data.root/entry['file'])[2] for name,entry in data.manifest['graphs'].items()}
    edges=next(iter(data.edges.values()));samples={'train':[],'heldout':[]};trials=[];started=time.monotonic()
    sys.path.insert(0,str(ROOT/'v2'));os.chdir(ROOT/'v2')
    from red_gym_env_v2 import RedGymEnv
    for row in data.states.values():
        split=row['split'];routes=('center','pallet') if split=='train' else ('center','pallet','mart')
        for route in routes:
            snapshot=data.root/row['file'];config={'headless':True,'save_final_state':False,'early_stop':False,
                'action_freq':24,'init_state':str(snapshot),'max_steps':256,'print_rewards':False,
                'save_video':False,'fast_video':True,'session_path':out/'sessions','gb_path':str(ROOT/'PokemonRed.gb'),
                'debug':False,'reward_scale':.5,'explore_weight':.25,
                'rewards':{'level':True,'opponent_level':True,'death_penalty':True}}
            base=RedGymEnv(config);base.pyboy.set_emulation_speed(0)
            env=AdaptiveStarts(base,snapshot,out/'archive','initial')
            obs,_=env.reset(seed=0);observations=[];positions=[];actions=[];next_positions=[];problem=None
            try:
                route_actions=row['verified_paths'][route]['actions'][:max(lengths)]
                for action in route_actions:
                    before=(int(base.pyboy.memory[MAP_ID]),int(base.pyboy.memory[X_COORD]),int(base.pyboy.memory[Y_COORD]))
                    expected=graphs[route].get(before,{}).get(action)
                    if expected is None:problem='missing_original_graph_edge';break
                    observations.append({k:np.asarray(v).copy() for k,v in obs.items()});positions.append(before);actions.append(action)
                    obs,_,terminated,truncated,_=env.step(action)
                    after=(int(base.pyboy.memory[MAP_ID]),int(base.pyboy.memory[X_COORD]),int(base.pyboy.memory[Y_COORD]))
                    if terminated or truncated or base.pyboy.memory[BATTLE_FLAG]!=0 or after!=expected:
                        observations.pop();positions.pop();actions.pop();problem=f'edge_mismatch_or_battle:{before}:{action}:{after}';break
                    next_positions.append(after)
                accepted=0
                for length in lengths:
                    if length>len(actions):continue
                    target=next_positions[length-1]
                    if target[0]!=positions[0][0]:continue  # initial curriculum is intra-map
                    distance=reverse_distances(edges,target)
                    if not all(distance.get(positions[i]) is not None and distance.get(next_positions[i])==distance[positions[i]]-1
                               and edges.get(positions[i],{}).get(actions[i])==next_positions[i] for i in range(length)):
                        continue
                    trajectory=f"{row['id']}:{route}:{length}"
                    for i in range(length):
                        goal,xy=tile_goal(target,positions[i])
                        samples[split].append({'obs':observations[i],'goal':goal,'tile':xy,'action':actions[i],
                            'position':positions[i],'target':target,'distance':distance[positions[i]],
                            'state_id':row['id'],'route':route,'trajectory':trajectory,'step':i})
                    trials.append({'state_id':row['id'],'split':split,'route':route,'length':length,
                        'target':list(target),'start':list(positions[0]),'initial_distance':distance[positions[0]],
                        'first_action':actions[0],'trajectory':trajectory})
                    accepted+=1
                if not accepted:trials.append({'state_id':row['id'],'split':split,'route':route,'error':problem or 'no_verified_shortest_prefix'})
            finally:base.pyboy.stop(save=False)
        # Probe all observed one-action same-map branches from the exact same
        # snapshot. This supplies conflicting goals without assuming a graph
        # edge remains valid for the snapshot's NPC/RNG state.
        for action,expected in edges.get(tuple(row['position']),{}).items():
            start=tuple(row['position'])
            if expected==start or expected[0]!=start[0]:continue
            snapshot=data.root/row['file'];config={'headless':True,'save_final_state':False,'early_stop':False,
                'action_freq':24,'init_state':str(snapshot),'max_steps':256,'print_rewards':False,
                'save_video':False,'fast_video':True,'session_path':out/'sessions','gb_path':str(ROOT/'PokemonRed.gb'),
                'debug':False,'reward_scale':.5,'explore_weight':.25,
                'rewards':{'level':True,'opponent_level':True,'death_penalty':True}}
            base=RedGymEnv(config);base.pyboy.set_emulation_speed(0);env=AdaptiveStarts(base,snapshot,out/'archive','initial')
            try:
                obs,_=env.reset(seed=0);initial={k:np.asarray(v).copy() for k,v in obs.items()}
                _,_,terminated,truncated,_=env.step(action)
                after=(int(base.pyboy.memory[MAP_ID]),int(base.pyboy.memory[X_COORD]),int(base.pyboy.memory[Y_COORD]))
                if terminated or truncated or base.pyboy.memory[BATTLE_FLAG]!=0 or after!=expected:continue
                goal,delta=tile_goal(after,start);trajectory=f"{row['id']}:branch:{action}"
                samples[split].append({'obs':initial,'goal':goal,'tile':delta,'action':action,'position':start,
                    'target':after,'distance':1,'state_id':row['id'],'route':'branch','trajectory':trajectory,'step':0})
                trials.append({'state_id':row['id'],'split':split,'route':'branch','length':1,'target':list(after),
                    'start':list(start),'initial_distance':1,'first_action':action,'trajectory':trajectory})
            finally:base.pyboy.stop(save=False)
    for split,rows in samples.items():
        if not rows:raise ValueError(f'No verified {split} samples')
        arrays={f'obs_{key}':np.stack([x['obs'][key] for x in rows]) for key in rows[0]['obs']}
        arrays.update({GOAL_KEY:np.stack([x['goal'] for x in rows]),TILE_KEY:np.stack([x['tile'] for x in rows]),
            'action':np.asarray([x['action'] for x in rows],dtype=np.int64),
            'position':np.asarray([x['position'] for x in rows],dtype=np.uint8),
            'target':np.asarray([x['target'] for x in rows],dtype=np.uint8),
            'distance':np.asarray([x['distance'] for x in rows],dtype=np.int32)})
        np.savez_compressed(out/f'{split}.npz',**arrays)
    train_trials=[r for r in trials if r['split']=='train' and 'error' not in r]
    conflict=[state for state in {x['state_id'] for x in train_trials}
              if len({x['first_action'] for x in train_trials if x['state_id']==state})>1]
    if not conflict:raise ValueError('No verified conflicting goals at a common training start')
    report={'version':'tile-goal-demos-v1','dataset_sha256':digest(data.root/'manifest.json'),
        'rom_sha256':digest(ROOT/'PokemonRed.gb'),'samples':{k:len(v) for k,v in samples.items()},
        'files':{f'{k}.npz':digest(out/f'{k}.npz') for k in samples},'trials':trials,'conflicting_training_states':conflict,
        'lengths':lengths,'generation_seconds':time.monotonic()-started,
        'goal_observation':'Map one-hot plus clipped (target_x-x,target_y-y)/32; null uses null kind and zero delta.',
        'limitations':['Graph is partial and snapshot-dependent; edge transitions are replayed, missing paths are unknown.',
            'Train and held-out snapshots share one save lineage and nearby geography.',
            'Shortest-step labels are verified graph actions, not necessarily globally optimal routes.',
            'No battles or LLM calls in demonstration generation.']}
    (out/'manifest.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dataset',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--lengths',type=int,nargs='+',default=[1,3,5])
    a=p.parse_args();r=build(a.dataset,a.output,tuple(a.lengths))
    print(json.dumps({'samples':r['samples'],'conflicting_training_states':r['conflicting_training_states'],
                      'trials':len(r['trials']),'seconds':r['generation_seconds']}))


if __name__=='__main__':main()
