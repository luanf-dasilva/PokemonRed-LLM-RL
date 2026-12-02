"""Experimental, RAM-verifiable objectives; separate from existing goal inputs."""
import math
import gymnasium as gym

from pokemon_game.emulator_simulator import BATTLE_FLAG
from pokemon_game.state_encoder import EVENT_FLAGS, MAP_ID, PARTY_COUNT, PARTY_HP, PARTY_LEVEL, PARTY_MAX_HP, PARTY_STRIDE

TRAINER_EVENTS={'route22_rival_first':1317,'route22_rival_second':1318,'brock':119}


def _event(memory, offset):
    return bool(memory[EVENT_FLAGS+offset//8] & (1 << (offset%8)))


def _word(memory,address):return (memory[address]<<8)|memory[address+1]


def validate(goal):
    if not isinstance(goal,dict):raise ValueError('Goal must be a dictionary')
    kind=goal.get('kind')
    keys={'REACH_LOCATION':{'kind','map_id'},'HEAL':{'kind','min_hp_fraction'},
          'LEVEL_UP':{'kind','party_index','target_level'},'DEFEAT_TRAINER':{'kind','trainer'},
          'COMPLETE_EVENT':{'kind','event_offset'}}
    if kind not in keys or set(goal)!=keys[kind]:raise ValueError('Unknown goal or invalid fields')
    if kind=='REACH_LOCATION' and (type(goal['map_id']) is not int or not 0<=goal['map_id']<=255):raise ValueError('Invalid map')
    if kind=='HEAL' and (type(goal['min_hp_fraction']) not in (int,float) or not math.isfinite(goal['min_hp_fraction']) or not 0<goal['min_hp_fraction']<=1):raise ValueError('Invalid HP threshold')
    if kind=='LEVEL_UP' and (type(goal['party_index']) is not int or not 0<=goal['party_index']<6 or type(goal['target_level']) is not int or not 1<=goal['target_level']<=100):raise ValueError('Invalid level target')
    if kind=='DEFEAT_TRAINER' and goal['trainer'] not in TRAINER_EVENTS:raise ValueError('Unverified trainer')
    if kind=='COMPLETE_EVENT' and (type(goal['event_offset']) is not int or not 0<=goal['event_offset']<(0xD87E-EVENT_FLAGS)*8):raise ValueError('Invalid event offset')
    return dict(goal)


def complete(goal,memory):
    goal=validate(goal);kind=goal['kind']
    if memory[BATTLE_FLAG]!=0:return False
    if kind=='REACH_LOCATION':return memory[MAP_ID]==goal['map_id']
    if kind=='DEFEAT_TRAINER':return _event(memory,TRAINER_EVENTS[goal['trainer']])
    if kind=='COMPLETE_EVENT':return _event(memory,goal['event_offset'])
    count=memory[PARTY_COUNT]
    if not 0<count<=6:return False
    if kind=='LEVEL_UP':
        index=goal['party_index']
        return index<count and memory[PARTY_LEVEL+index*PARTY_STRIDE]>=goal['target_level']
    for index in range(count):
        hp=_word(memory,PARTY_HP+index*PARTY_STRIDE);maximum=_word(memory,PARTY_MAX_HP+index*PARTY_STRIDE)
        if maximum<=0 or hp>maximum or hp/maximum<goal['min_hp_fraction']:return False
    return True


class ObjectiveTracker:
    """Separate inherited satisfaction from an observed false-to-true change."""
    def __init__(self,goal,memory):
        self.goal=validate(goal);self.initial=complete(self.goal,memory);self.previous=self.initial;self.newly_achieved=False
    def observe(self,memory):
        now=complete(self.goal,memory)
        # Battle-in-progress is temporarily ineligible, not evidence that a
        # previously satisfied objective became false.
        if memory[BATTLE_FLAG]==0:
            if now and not self.previous:self.newly_achieved=True
            self.previous=now
        return {'completed':now,'inherited_at_start':self.initial,'newly_achieved':self.newly_achieved}


class StrategicObjectiveMonitor(gym.Wrapper):
    """Monitor an explicit objective without changing policy observations/reward.

    This is an execution interface for a future executive, not a controller
    capable of navigating, healing or training by itself.
    """
    def __init__(self,env,goal):
        super().__init__(env);self.goal=validate(goal);self.tracker=None

    def set_objective(self,goal):
        if self.tracker is None:raise RuntimeError('Reset required')
        self.goal=validate(goal);self.tracker=ObjectiveTracker(self.goal,self.unwrapped.pyboy.memory)

    def reset(self,**kwargs):
        obs,info=self.env.reset(**kwargs);self.tracker=ObjectiveTracker(self.goal,self.unwrapped.pyboy.memory)
        info=dict(info);info['strategic_objective']={'goal':self.goal,**self.tracker.observe(self.unwrapped.pyboy.memory)}
        return obs,info

    def step(self,action):
        if self.tracker is None:raise RuntimeError('Reset required')
        obs,reward,terminated,truncated,info=self.env.step(action);info=dict(info)
        info['strategic_objective']={'goal':self.goal,**self.tracker.observe(self.unwrapped.pyboy.memory)}
        return obs,reward,terminated,truncated,info
