"""Separate opt-in goal-completion bonus for future controlled experiments."""
import math

import gymnasium as gym


class GoalCompletionBonus(gym.Wrapper):
    """Credit each non-null goal at most once per episode, only on termination.

    This does not change O0–O3 or alter the underlying potential function.
    It expects the existing oracle info contract and must be enabled explicitly.
    """
    def __init__(self,env,bonus):
        super().__init__(env)
        if not math.isfinite(bonus) or bonus<0:raise ValueError('Invalid goal bonus')
        self.bonus=float(bonus);self.awarded=set()

    def reset(self,**kwargs):
        self.awarded=set()
        return self.env.reset(**kwargs)

    def set_goal(self,goal):
        return self.env.set_goal(goal)

    def step(self,action):
        obs,reward,terminated,truncated,info=self.env.step(action)
        oracle=info.get('oracle',{});goal=oracle.get('goal');bonus=0.0
        if goal is not None and oracle.get('completed') and terminated and not truncated and goal not in self.awarded:
            bonus=self.bonus;self.awarded.add(goal)
        info=dict(info);info['goal_completion_bonus']=bonus
        return obs,float(reward)+bonus,terminated,truncated,info
