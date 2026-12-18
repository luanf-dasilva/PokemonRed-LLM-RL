import unittest
import gymnasium as gym

from pokemon_game.goal_completion_bonus_v1 import GoalCompletionBonus


class FakeEnv(gym.Env):
    def __init__(self):self.goal='center';self.terminal=True;self.truncated=False
    def reset(self,**kwargs):return 0,{}
    def step(self,action):return 0,2.0,self.terminal,self.truncated,{'oracle':{'goal':self.goal,'completed':True}}
    def set_goal(self,goal):self.goal=goal;return 0


class BonusTests(unittest.TestCase):
    def test_bonus_once_per_goal_and_reset(self):
        env=GoalCompletionBonus(FakeEnv(),.5);env.reset()
        self.assertEqual(env.step(0)[1],2.5);self.assertEqual(env.step(0)[1],2)
        env.set_goal('pallet');self.assertEqual(env.step(0)[1],2.5)
        env.set_goal('center');self.assertEqual(env.step(0)[1],2)
        env.reset();self.assertEqual(env.step(0)[1],2.5)

    def test_no_bonus_for_null_or_truncation(self):
        raw=FakeEnv();env=GoalCompletionBonus(raw,1);env.reset();raw.goal=None
        self.assertEqual(env.step(0)[1],2)
        raw.goal='center';raw.truncated=True;self.assertEqual(env.step(0)[1],2)
        raw.truncated=False;raw.terminal=False;self.assertEqual(env.step(0)[1],2)
        raw.terminal=True;self.assertEqual(env.step(0)[1],3)


if __name__=='__main__':unittest.main()
