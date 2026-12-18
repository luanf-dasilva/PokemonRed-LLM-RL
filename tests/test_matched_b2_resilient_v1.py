import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

from pokemon_game.executive_goals import GOAL_KEY, goal_vector
from pokemon_game.matched_b2_resilient_v1 import make_factory, parent_inputs


class Tests(unittest.TestCase):
    def test_prepared_pair_pins_common_model_and_world_rng(self):
        root=Path(__file__).resolve().parents[1]
        pair=root/'pokemon_game/data/matched-b2-resilient-v1-20261203/pair.json'
        if not pair.exists():self.skipTest('Prepared matched pair not present')
        info=json.loads(pair.read_text());a,b=[json.loads((Path(x['path'])/'protocol.json').read_text())['spec'] for x in info['arms']]
        for key in ('parent_checkpoint','parent_step','parent_identity','parent_manifest_sha256','workers',
                    'n_steps','target','checkpoint_interval','dataset_sha256','world_persistence','battle'):
            self.assertEqual(a[key],b[key],key)
        self.assertEqual({a['matched_arm'],b['matched_arm']},{'null','l2_guided'})
        self.assertEqual(info['step'],a['parent_step'])
        self.assertIn('previously trained with L2',a['parent_exposure'])

    def test_null_arm_restores_real_world_and_policy_consumes_null_goal(self):
        root=Path(__file__).resolve().parents[1]
        checkpoint=root/'pokemon_game/data/l2-resilient-50m-32w-cuda-20261203/checkpoints/step-003112960'
        dataset=root/'pokemon_game/data/oracle-goal-states-v2-20261202';rom=root/'PokemonRed.gb'
        if not all(x.exists() for x in (checkpoint,dataset,rom)):self.skipTest('Checkpoint and ROM required')
        from stable_baselines3 import PPO
        from pokemon_game.oracle_navigation_v2 import OracleDataset
        import numpy as np
        import torch
        torch.set_num_threads(1);_,_,manifest=parent_inputs(checkpoint)
        self.assertEqual(manifest['timesteps'],3112960)
        rows=json.loads((checkpoint/'samplers.json').read_text());data=OracleDataset(dataset,rom)
        initial=data.root/next(x['file'] for x in data.states.values() if x['split']=='train')
        old=os.getcwd();sys.path.insert(0,str(root/'v2'));os.chdir(root/'v2')
        try:
            with tempfile.TemporaryDirectory() as tmp:
                config={'headless':True,'save_final_state':False,'early_stop':False,'action_freq':24,
                    'init_state':str(initial),'max_steps':5000,'print_rewards':False,'save_video':False,
                    'fast_video':True,'session_path':Path(tmp),'gb_path':str(rom),'debug':False,
                    'reward_scale':.5,'explore_weight':.25,
                    'rewards':{'level':True,'opponent_level':True,'death_penalty':True}}
                env=make_factory(True)(config,dataset,0,'L2',None,None,1800,Path(tmp))()
                try:
                    env.restore_sampler(rows[0]);obs,info=env.reset()
                    self.assertEqual(info['guidance_start'],'worker_world')
                    self.assertTrue(np.array_equal(obs[GOAL_KEY],goal_vector({'kind':'null'})))
                    policy=PPO.load(str(checkpoint/'model.zip'),device='cpu')
                    action,_=policy.predict(obs,deterministic=True)
                    obs,_,terminated,truncated,_=env.step(int(action))
                    self.assertTrue(np.array_equal(obs[GOAL_KEY],goal_vector({'kind':'null'})))
                finally:env.unwrapped.pyboy.stop(save=False)
        finally:os.chdir(old);sys.path.remove(str(root/'v2'))


if __name__=='__main__':unittest.main()
