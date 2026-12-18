"""Separate local tile-goal environment and explicit GC0–GC3 rewards."""
from collections import Counter
import json
import math
from pathlib import Path

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from pokemon_game.emulator_simulator import BATTLE_FLAG
from pokemon_game.executive_goals import GOAL_KEY, GOAL_SIZE, goal_vector
from pokemon_game.oracle_navigation_v2 import OracleDataset, digest
from pokemon_game.state_encoder import MAP_ID, X_COORD, Y_COORD
from pokemon_game.tile_goal_data_v1 import TILE_KEY, reverse_distances, tile_goal


class TileTasks:
    """Hash-check demonstrations and expose verified same-map task pairs."""
    def __init__(self,oracle_dir,demo_dir,rom):
        self.oracle=OracleDataset(oracle_dir,rom);self.root=Path(demo_dir).resolve(strict=True)
        self.manifest=json.loads((self.root/'manifest.json').read_text())
        if self.manifest.get('version')!='tile-goal-demos-v1' or self.manifest['dataset_sha256']!=digest(self.oracle.root/'manifest.json'):
            raise ValueError('Tile demonstrations mismatch oracle dataset')
        for name,expected in self.manifest['files'].items():
            if digest(self.root/name)!=expected:raise ValueError('Tile demonstration checksum mismatch')
        self.edges=next(iter(self.oracle.edges.values()));self.trials={}
        for split in ('train','heldout'):
            # Deduplicate equivalent goals: routes can share initial prefixes.
            unique={}
            for row in self.manifest['trials']:
                if row.get('split')!=split or 'error' in row:continue
                key=(row['state_id'],tuple(row['target']))
                unique.setdefault(key,row)
            self.trials[split]=list(unique.values())
            if not self.trials[split]:raise ValueError('No verified tile tasks')
        self.distances={}

    def distance(self,target,position):
        target=tuple(target);position=tuple(position)
        if target not in self.distances:self.distances[target]=reverse_distances(self.edges,target)
        return self.distances[target].get(position)


class TileGoalEnv(gym.Wrapper):
    """Sample fixed local goals or null episodes; no external executive.

    GC0 uses scaled B2 only; GC1 adds completion; GC2/GC3 additionally use
    direct distance change. All conditions use full B2 reward under null.
    Unknown distances and battle displacement do not produce progress reward.
    """
    def __init__(self,env,tasks,*,condition,split='train',worker_id=0,null_probability=.2,
                 alpha=.1,progress=.1,completion=5.0):
        super().__init__(env)
        if condition not in ('GC0','GC1','GC2','GC3') or split not in tasks.trials:
            raise ValueError('Invalid condition or split')
        if type(worker_id) is not int or worker_id<0 or not 0<null_probability<=1:
            raise ValueError('Invalid worker or null probability')
        if any(not math.isfinite(x) or x<0 for x in (alpha,progress,completion)):
            raise ValueError('Invalid reward coefficients')
        if not isinstance(env.observation_space,spaces.Dict) or GOAL_KEY in env.observation_space.spaces or TILE_KEY in env.observation_space.spaces:
            raise ValueError('Expected original B2 observations')
        self.observation_space=spaces.Dict({**env.observation_space.spaces,
            GOAL_KEY:spaces.Box(0,1,shape=(GOAL_SIZE,),dtype=np.float32),
            TILE_KEY:spaces.Box(-1,1,shape=(2,),dtype=np.float32)})
        self.tasks,self.condition,self.split,self.worker_id=tasks,condition,split,worker_id
        self.null_probability,self.alpha,self.progress,self.completion=null_probability,alpha,progress,completion
        self.rng=np.random.default_rng();self.episodes=0;self.restored=False;self.goal=None;self.task=None;self.ended=True
        self.exposures=Counter()

    def position(self):
        m=self.unwrapped.pyboy.memory;return (int(m[MAP_ID]),int(m[X_COORD]),int(m[Y_COORD]))

    def _obs(self,obs):
        position=self.position()
        if self.goal is None:goal=goal_vector({'kind':'null'});delta=np.zeros(2,dtype=np.float32)
        elif self.goal[0]==position[0]:goal,delta=tile_goal(self.goal,position)
        else:goal=goal_vector({'kind':'reach_map','map_id':self.goal[0]});delta=np.zeros(2,dtype=np.float32)
        return {**obs,GOAL_KEY:goal,TILE_KEY:delta}

    def reset(self,*,seed=None,options=None):
        if seed is not None and not self.restored:self.rng=np.random.default_rng(seed)
        self.restored=False;options=options or {};available=self.tasks.trials[self.split]
        if 'task' in options:
            task=options['task']
            if task not in available:raise ValueError('Task is not in the permitted split')
        else:
            # Select state, first-action class and goal uniformly to avoid
            # overwhelming the rare conflicting directions with duplicate routes.
            states=sorted({x['state_id'] for x in available});state=states[int(self.rng.integers(len(states)))]
            rows=[x for x in available if x['state_id']==state]
            directions=sorted({x['first_action'] for x in rows});direction=directions[int(self.rng.integers(len(directions)))]
            rows=[x for x in rows if x['first_action']==direction];task=rows[int(self.rng.integers(len(rows)))]
        if 'null_goal' in options:
            if type(options['null_goal']) is not bool:raise ValueError('null_goal must be boolean')
            null=options['null_goal']
        else:null=(self.worker_id==0 and self.episodes==0) or self.rng.random()<self.null_probability
        row=self.tasks.oracle.states[task['state_id']]
        if row['split']!=self.split:raise ValueError('State split mismatch')
        self.env.initial_state=self.tasks.oracle.root/row['file']
        obs,info=self.env.reset(seed=seed)
        if self.position()!=tuple(task['start']) or self.unwrapped.pyboy.memory[BATTLE_FLAG]!=0:
            raise ValueError('Snapshot does not match verified start')
        self.task=task;self.goal=None if null else tuple(task['target']);self.episodes+=1;self.ended=False
        label='null' if null else str(self.goal);self.exposures[label]+=1
        return self._obs(obs),{**info,'tile_goal':{'state_id':row['id'],'target':self.goal,'task':task['trajectory']}}

    def export_sampler(self):
        return {'worker_id':self.worker_id,'episodes':self.episodes,'rng':self.rng.bit_generator.state,
                'exposures':dict(self.exposures)}

    def restore_sampler(self,snapshot):
        if snapshot.get('worker_id')!=self.worker_id or type(snapshot.get('episodes')) is not int or snapshot['episodes']<0:
            raise ValueError('Invalid sampler checkpoint')
        self.rng.bit_generator.state=snapshot['rng'];self.episodes=snapshot['episodes']
        self.exposures=Counter(snapshot.get('exposures',{}));self.restored=True

    def step(self,action):
        if self.ended:raise RuntimeError('Reset required')
        before=self.position();old=self.tasks.distance(self.goal,before) if self.goal else None
        obs,base_reward,terminated,truncated,info=self.env.step(action)
        after=self.position();new=self.tasks.distance(self.goal,after) if self.goal else None
        achieved=(self.goal is not None and after==self.goal and self.unwrapped.pyboy.memory[BATTLE_FLAG]==0)
        # Ignore distance jumps caused by battle control or unsupported graph regions.
        recorded_edge=(after==before or self.tasks.edges.get(before,{}).get(int(action))==after)
        known=old is not None and new is not None and recorded_edge and not info.get('battle_handoff')
        change=old-new if known else 0
        progress=self.progress*change if self.goal is not None and self.condition in ('GC2','GC3') else 0.0
        bonus=self.completion if achieved and self.condition!='GC0' else 0.0
        scaled=float(base_reward) if self.goal is None else self.alpha*float(base_reward)
        self.ended=bool(terminated or truncated or achieved)
        info=dict(info);info['tile_goal']={'target':self.goal,'position_before':before,'position_after':after,
            'old_distance':old,'new_distance':new,'distance_known':known,'progress_reward':progress,
            'completion_reward':bonus,'b2_reward':float(base_reward),'scaled_b2_reward':scaled,'completed':achieved}
        return self._obs(obs),scaled+progress+bonus,bool(terminated or achieved),bool(truncated),info
