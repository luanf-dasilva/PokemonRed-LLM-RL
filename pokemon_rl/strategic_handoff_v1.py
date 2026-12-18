"""Opt-in experimental PPO battle handoff, separate from frozen environments."""
from pathlib import Path

import gymnasium as gym
from pyboy import PyBoy

from pokemon_game.emulator_simulator import BATTLE_FLAG
from pokemon_game.state_encoder import PARTY_COUNT
from pokemon_game.strategic_battle_v1 import Knowledge, run_battle


class StrategicBattleHandoff(gym.Wrapper):
    """Resolve normal battles after an overworld step; no LLM inference.

    A true observed defeat terminates this experimental task. Controller and
    resource limits truncate. Verified or unverified normal exits continue.
    The wrapper must directly wrap the base environment; nesting it over the
    old wild handoff would double-handle encounters.
    """
    def __init__(self, env, rom, strategy='C1', max_decisions=30, frame_limit=6000, max_branches=32):
        super().__init__(env)
        if env is not env.unwrapped:raise ValueError('Wrap the base environment directly')
        if strategy not in ('C0','C1','C2','C3'):raise ValueError('Unknown battle strategy')
        if min(max_decisions,frame_limit,max_branches)<1:raise ValueError('Budgets must be positive')
        self.strategy,self.max_decisions,self.frame_limit,self.max_branches=strategy,max_decisions,frame_limit,max_branches
        self.knowledge=Knowledge()
        self.sim=PyBoy(str(Path(rom).resolve(strict=True)),window='null');self.sim.set_emulation_speed(0)

    def step(self, action):
        observation,reward,terminated,truncated,info=self.env.step(action)
        base=self.unwrapped;flag=base.pyboy.memory[BATTLE_FLAG]
        if terminated or truncated or flag==0:return observation,reward,terminated,truncated,info
        info=dict(info)
        if flag not in (1,2):
            info['strategic_battle']={'outcome':'unexpected_battle_flag','battle_flag':int(flag)}
            return observation,reward,False,True,info
        result=run_battle(base.pyboy,self.sim,self.strategy,self.knowledge,self.max_decisions,self.frame_limit,self.max_branches)
        base.update_seen_coords();base.update_explore_map();base.update_heal_reward()
        base.party_size=base.pyboy.memory[PARTY_COUNT]
        reward += base.update_reward()
        base.last_health=base.read_hp_fraction();base.update_map_progress()
        observation=base._get_obs()
        info['strategic_battle']=result
        outcome=result['outcome']
        terminated=outcome=='defeat'
        truncated=outcome not in ('defeat','verified_victory','ended_unverified')
        return observation,reward,terminated,truncated,info

    def close(self):
        try:self.sim.stop(save=False)
        finally:self.env.close()
