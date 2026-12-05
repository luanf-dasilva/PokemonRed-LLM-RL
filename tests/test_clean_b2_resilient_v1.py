import json
from pathlib import Path
import unittest

import numpy as np
import torch
from stable_baselines3 import PPO

from pokemon_game.bootstrap_b2_goal_policy import _blocks
from pokemon_game.executive_goals import GOAL_KEY, goal_vector
from pokemon_game.oracle_navigation_v2 import digest


class Tests(unittest.TestCase):
    def test_common_fresh_b2_initialization_and_matching_protocol(self):
        root=Path(__file__).resolve().parents[1]/'pokemon_game/data/clean-b2-resilient-v1-20261203'
        if not (root/'pair.json').exists():self.skipTest('Prepared clean B2 pair required')
        pair=json.loads((root/'pair.json').read_text());arms=[json.loads((Path(a['path'])/'protocol.json').read_text())['spec'] for a in pair['arms']]
        self.assertEqual({a['arm'] for a in arms},{'null','l2_guided'})
        keys=('initial_model_sha256','b2_checkpoint_sha256','dataset_sha256','workers','n_steps','batch_size',
              'epochs','gamma','learning_rate','ent_coef','max_episode_steps','action_freq','target','environment')
        for key in keys:self.assertEqual(arms[0][key],arms[1][key],key)
        self.assertEqual(pair['initial_model_sha256'],digest(root/'initial_model.zip'))
        model=PPO.load(str(root/'initial_model.zip'),device='cpu')
        self.assertEqual(model.num_timesteps,0);self.assertFalse(model.policy.optimizer.state)
        offset,width=_blocks(model.policy)[GOAL_KEY]
        for layer in (model.policy.mlp_extractor.policy_net[0],model.policy.mlp_extractor.value_net[0]):
            self.assertEqual(int(torch.count_nonzero(layer.weight[:,offset:offset+width])),0)
        obs=model.observation_space.sample();obs[GOAL_KEY]=goal_vector({'kind':'null'})
        def prob(value):
            tensor,_=model.policy.obs_to_tensor({**obs,GOAL_KEY:value})
            with torch.no_grad():return model.policy.get_distribution(tensor).distribution.probs.numpy()
        self.assertTrue(np.allclose(prob(obs[GOAL_KEY]),prob(goal_vector({'kind':'reach_map','map_id':54}))))
        fixed=root/'l2-citation-fixed/protocol.json'
        if fixed.exists():
            fixed_spec=json.loads(fixed.read_text())['spec']
            for key in keys:self.assertEqual(fixed_spec[key],arms[0][key],key)
            self.assertEqual(fixed_spec['arm'],'l2_citation_fixed')


if __name__=='__main__':unittest.main()
