"""Isolated sampled-goal B2 environment and static graph potential shaping."""
from collections import deque
import hashlib
import json
import math
from pathlib import Path

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from pokemon_game.build_oracle_states import read_graph
from pokemon_game.emulator_simulator import BATTLE_FLAG
from pokemon_game.executive_goals import GOAL_KEY, GOAL_SIZE, goal_vector
from pokemon_game.state_encoder import MAP_ID, X_COORD, Y_COORD


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class OracleDataset:
    """Load hash-checked snapshots and fixed, directed, sampled tile graphs."""
    def __init__(self,root,rom):
        self.root=Path(root).resolve(strict=True);self.manifest=json.loads((self.root/'manifest.json').read_text())
        if self.manifest.get('version')!='oracle-states-v1' or digest(rom)!=self.manifest['rom_sha256']:
            raise ValueError('Oracle dataset version or ROM hash mismatch')
        self.goals=self.manifest['goals'];self.states={row['id']:row for row in self.manifest['states']}
        if len(self.states)!=len(self.manifest['states']):raise ValueError('Duplicate oracle state')
        self.distances={};self.edges={};graphs={};choices={}
        for name,entry in self.manifest['graphs'].items():
            path=self.root/entry['file']
            if digest(path)!=entry['sha256']:raise ValueError(f'Graph hash mismatch: {name}')
            _,target,edges=read_graph(path)
            if target[0]!=self.goals[name]:raise ValueError('Graph goal mismatch')
            graphs[name]=(target,edges)
            for source,actions in edges.items():
                for action,dest in actions.items():choices.setdefault((source,action),set()).add(dest)
        # Merge only unambiguous observed edges; ambiguous snapshot-dependent
        # transitions are unknown, never silently assigned a destination.
        merged={}
        for (source,action),destinations in choices.items():
            if len(destinations)==1:merged.setdefault(source,{})[action]=next(iter(destinations))
        self.conflicting_edges=sum(len(destinations)>1 for destinations in choices.values())
        for name,(target,_) in graphs.items():
            edges=merged;self.edges[name]=edges
            reverse={};all_nodes={target}
            for source,actions in edges.items():
                all_nodes.add(source)
                for dest in actions.values():all_nodes.add(dest);reverse.setdefault(dest,[]).append(source)
            # Completion is entering the destination map, not one particular interior tile.
            distances={node:0 for node in all_nodes if node[0]==self.goals[name]};queue=deque(distances)
            while queue:
                node=queue.popleft()
                for before in reverse.get(node,[]):
                    if before not in distances:distances[before]=distances[node]+1;queue.append(before)
            self.distances[name]=distances
        if set(self.goals)!=set(self.distances):raise ValueError('Missing goal graph')
        for row in self.states.values():
            if digest(self.root/row['file'])!=row['sha256']:raise ValueError('Snapshot hash mismatch')
            for goal in row['training_goals']+row['heldout_goals']:
                if goal not in self.goals or self.distance(goal,tuple(row['position'])) is None:
                    raise ValueError('State goal lacks a recorded graph path')

    def distance(self,goal,position):
        if goal is None:return None
        if goal not in self.goals:raise ValueError('Unknown oracle goal')
        if len(position)!=3 or any(type(x) is not int or not 0<=x<=255 for x in position):
            raise ValueError('Invalid position')
        return 0 if position[0]==self.goals[goal] else self.distances[goal].get(tuple(position))

    def shortest_actions(self,goal,position):
        distance=self.distance(goal,position)
        if distance is None or distance==0:return []
        return [action for action,nxt in self.edges[goal].get(tuple(position),{}).items()
                if self.distance(goal,nxt)==distance-1]


class SampledOracle(gym.Wrapper):
    """Draw only verified starts/goals; null episodes preserve B2 exploration.

    Completion terminates a goal episode; null episodes use B2 episode endings.
    This change is shared by all oracle conditions and is recorded separately
    from the historical, unconditioned B2 baseline.
    """
    def __init__(self,env,dataset,*,split='train',null_probability=0.2,worker_id=0):
        super().__init__(env)
        if split not in ('train','heldout') or not 0<=null_probability<=1 or type(worker_id) is not int or worker_id<0:
            raise ValueError('Invalid sampling configuration')
        if not isinstance(env.observation_space,spaces.Dict) or GOAL_KEY in env.observation_space.spaces:
            raise ValueError('Expected B2 dictionary observations')
        self.observation_space=spaces.Dict({**env.observation_space.spaces,
            GOAL_KEY:spaces.Box(0.0,1.0,shape=(GOAL_SIZE,),dtype=np.float32)})
        self.dataset,self.split,self.null_probability,self.worker_id=dataset,split,float(null_probability),worker_id
        self.eligible=[r for r in dataset.states.values() if r['split']==split]
        if not self.eligible:raise ValueError('No states for split')
        self.rng=np.random.default_rng();self.goal=None;self.state_id=None;self.last_obs=None;self._restored=False;self._ended=True
        self.episodes=0

    def position(self):
        m=self.unwrapped.pyboy.memory
        return int(m[MAP_ID]),int(m[X_COORD]),int(m[Y_COORD])

    def _obs(self,obs):
        spec={'kind':'null'} if self.goal is None else {'kind':'reach_map','map_id':self.dataset.goals[self.goal]}
        return {**obs,GOAL_KEY:goal_vector(spec)}

    def reset(self,*,seed=None,options=None):
        if seed is not None and not self._restored:self.rng=np.random.default_rng(seed)
        self._restored=False;options=options or {}
        if 'state_id' in options:
            row=self.dataset.states.get(options['state_id'])
            if row is None:raise ValueError('Unknown oracle state')
        else:row=self.eligible[int(self.rng.integers(len(self.eligible)))]
        allowed=row['training_goals'] if row['split']=='train' else row['heldout_goals']
        if 'goal' in options:
            goal=options['goal']
            if goal is not None and goal not in allowed and goal not in row['heldout_goals']:
                raise ValueError('Goal was not verified for this state')
        else:
            # Guarantee a null episode in each fresh vector run, then use the
            # configured independent Bernoulli sampling for subsequent episodes.
            first_null=self.worker_id==0 and self.episodes==0 and self.null_probability>0
            goal=None if first_null or self.rng.random()<self.null_probability else allowed[int(self.rng.integers(len(allowed)))]
        self.env.initial_state=self.dataset.root/row['file']
        obs,info=self.env.reset(seed=seed)
        if self.position()!=tuple(row['position']) or self.unwrapped.pyboy.memory[BATTLE_FLAG]!=0:
            raise ValueError('Snapshot start differs from verified position')
        self.state_id,self.goal,self.last_obs,self._ended=row['id'],goal,obs,False
        self.episodes+=1
        return self._obs(obs),{**info,'oracle':{'state_id':self.state_id,'goal':goal}}

    def set_goal(self,goal):
        if self.last_obs is None or self._ended:raise RuntimeError('Reset required')
        if goal is not None:
            distance=self.dataset.distance(goal,self.position())
            if distance is None or distance==0:raise ValueError('Goal is already complete or has no known path')
        self.goal=goal
        return self._obs(self.last_obs)

    def export_sampler(self):return {'rng':self.rng.bit_generator.state,'episodes':self.episodes,'worker_id':self.worker_id}
    def restore_sampler(self,snapshot):
        if snapshot.get('worker_id')!=self.worker_id or type(snapshot.get('episodes')) is not int or snapshot['episodes']<0:
            raise ValueError('Sampler identity or episode count mismatch')
        self.rng.bit_generator.state=snapshot['rng'];self.episodes=snapshot['episodes'];self._restored=True

    def step(self,action):
        if self.last_obs is None or self._ended:raise RuntimeError('Reset required')
        obs,reward,terminated,truncated,info=self.env.step(action);self.last_obs=obs
        position=self.position();completed=(self.goal is not None and position[0]==self.dataset.goals[self.goal]
            and self.unwrapped.pyboy.memory[BATTLE_FLAG]==0)
        info=dict(info);info['oracle']={'state_id':self.state_id,'goal':self.goal,'completed':bool(completed),
            'position':position,'distances':{name:self.dataset.distance(name,position) for name in self.dataset.goals}}
        if completed and not truncated:terminated=True
        self._ended=bool(terminated or truncated)
        return self._obs(obs),reward,terminated,truncated,info


class GraphPotential(gym.Wrapper):
    """Apply lambda*(gamma*Phi(next goal/state)-Phi(current goal/state)).

    Unknown sampled-graph distances have a fixed potential of zero; they are
    reported as unknown, not called unreachable. True termination has zero next
    potential. Truncations retain the observed next potential for bootstrapping.
    """
    def __init__(self,env,coefficient,gamma=0.997):
        super().__init__(env)
        if not math.isfinite(coefficient) or coefficient<0 or not math.isfinite(gamma) or not 0<gamma<=1:
            raise ValueError('Invalid potential parameters')
        self.coefficient=float(coefficient);self.gamma=float(gamma)

    def potential(self,goal,position):
        if goal is None:return 0.0,True
        distance=self.env.dataset.distance(goal,position)
        return (0.0,False) if distance is None else (1/(1+distance),True)

    def set_goal(self,goal):return self.env.set_goal(goal)
    def export_sampler(self):return self.env.export_sampler()
    def restore_sampler(self,state):return self.env.restore_sampler(state)

    def step(self,action):
        before,known_before=self.potential(self.env.goal,self.env.position())
        obs,reward,terminated,truncated,info=self.env.step(action)
        after,known_after=self.potential(self.env.goal,self.env.position())
        if terminated:after=0.0
        bonus=self.coefficient*(self.gamma*after-before)
        info=dict(info);info['potential']={'before':before,'after':after,'bonus':bonus,
            'before_known':known_before,'after_known':known_after,'termination_zeroed':bool(terminated)}
        return obs,float(reward)+bonus,terminated,truncated,info
