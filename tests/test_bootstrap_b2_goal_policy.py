import unittest
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from gymnasium import spaces
from stable_baselines3 import PPO

from pokemon_game.bootstrap_b2_goal_policy import initialize_from_b2
from pokemon_game.executive_goals import GOAL_KEY, GOAL_SIZE, goal_vector


class SpaceOnlyEnv(gym.Env):
    def __init__(self,observation_space,action_space):
        self.observation_space=observation_space;self.action_space=action_space
    def reset(self,**kwargs):return self.observation_space.sample(),{}
    def step(self,action):return self.observation_space.sample(),0.0,False,False,{}


class B2BootstrapTests(unittest.TestCase):
    def test_real_b2_policy_preserves_outputs_and_goal_columns_can_learn(self):
        root=Path(__file__).resolve().parents[1]
        path=root/'pokemon_game/data/controlled-5m-20261130/runs/B2-seed-0/checkpoints/step-005001216/model.zip'
        if not path.exists():self.skipTest('Completed B2 checkpoint required')
        torch.set_num_threads(1);source=PPO.load(str(path),device='cpu')
        expanded=spaces.Dict({**source.observation_space.spaces,
            GOAL_KEY:spaces.Box(0,1,shape=(GOAL_SIZE,),dtype=np.float32)})
        env=SpaceOnlyEnv(expanded,source.action_space)
        target=PPO('MultiInputPolicy',env,n_steps=8,batch_size=8,n_epochs=1,device='cpu',seed=0)
        detail=initialize_from_b2(source,target)
        obs=source.observation_space.sample()
        original,_=source.policy.obs_to_tensor(obs)
        for goal in ({'kind':'null'},{'kind':'reach_map','map_id':1},
                     {'kind':'event','event':'EVENT_GOT_STARTER'}):
            with_goal,_=target.policy.obs_to_tensor({**obs,GOAL_KEY:goal_vector(goal)})
            with torch.no_grad():
                self.assertTrue(torch.allclose(source.policy.get_distribution(original).distribution.probs,
                    target.policy.get_distribution(with_goal).distribution.probs,atol=1e-6))
                self.assertTrue(torch.allclose(source.policy.predict_values(original),
                    target.policy.predict_values(with_goal),atol=1e-6))
        target.policy.optimizer.zero_grad()
        _,logp,_=target.policy.evaluate_actions(with_goal,torch.tensor([0]))
        (-logp.mean()).backward()
        gradient=target.policy.mlp_extractor.policy_net[0].weight.grad
        start=detail['goal_offset'];self.assertGreater(float(gradient[:,start:start+GOAL_SIZE].abs().sum()),0)
        self.assertEqual(len(target.policy.optimizer.state),0)


if __name__=='__main__':unittest.main()
