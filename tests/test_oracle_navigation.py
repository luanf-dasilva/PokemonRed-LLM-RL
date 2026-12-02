import os
from pathlib import Path
import sys
import tempfile
import unittest

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from pokemon_game.oracle_navigation_v2 import GraphPotential, OracleDataset, SampledOracle
from pokemon_game.state_encoder import MAP_ID, X_COORD, Y_COORD


class TinyDataset:
    def __init__(self):
        self.root=Path('/tmp');self.goals={'center':41,'pallet':0}
        self.states={'a':{'id':'a','split':'train','file':'a','position':[1,1,1],
                          'training_goals':['center','pallet'],'heldout_goals':[]}}
    def distance(self,goal,pos):
        if goal not in self.goals:raise ValueError('Unknown oracle goal')
        if pos[0]==self.goals[goal]:return 0
        return {('center',(1,1,1)):2,('center',(1,2,1)):1,
                ('pallet',(1,1,1)):2,('pallet',(1,2,1)):3}.get((goal,pos))


class TinyEnv(gym.Env):
    def __init__(self):
        self.observation_space=spaces.Dict({'image':spaces.Box(0,255,(1,),dtype=np.uint8)})
        self.action_space=spaces.Discrete(5);self.pyboy=self;self.memory=bytearray(65536);self.initial_state=None
    def reset(self,**kwargs):
        self.memory[MAP_ID]=1;self.memory[X_COORD]=1;self.memory[Y_COORD]=1
        return {'image':np.array([0],dtype=np.uint8)},{}
    def step(self,action):
        if action==1:self.memory[MAP_ID]=41
        elif action==4:self.memory[X_COORD]=9
        else:self.memory[X_COORD]=2
        return {'image':np.array([action],dtype=np.uint8)},2.0,action==3,action==2,{}


def make(coefficient=1):return GraphPotential(SampledOracle(TinyEnv(),TinyDataset()),coefficient,gamma=.9)


class OracleNavigationTests(unittest.TestCase):
    def test_reward_is_unchanged_for_null_and_zero_coefficient(self):
        env=make();env.reset(options={'state_id':'a','goal':None})
        _,r,_,_,info=env.step(0);self.assertEqual(r,2);self.assertEqual(info['potential']['bonus'],0)
        env=make(0);env.reset(options={'state_id':'a','goal':'center'})
        _,r,_,_,info=env.step(0);self.assertEqual(r,2);self.assertEqual(info['potential']['bonus'],0)

    def test_shaping_uses_terminal_and_truncation_semantics(self):
        env=make();env.reset(options={'state_id':'a','goal':'center'})
        _,r,term,trunc,info=env.step(0)
        self.assertAlmostEqual(r,2+.9/2-1/3);self.assertFalse(term);self.assertFalse(trunc)
        env.reset(options={'state_id':'a','goal':'center'});_,r,term,trunc,info=env.step(1)
        self.assertTrue(term);self.assertFalse(trunc);self.assertAlmostEqual(r,2-1/3)
        with self.assertRaisesRegex(RuntimeError,'Reset required'):env.set_goal('pallet')
        env.reset(options={'state_id':'a','goal':'center'});_,r,term,trunc,info=env.step(2)
        self.assertFalse(term);self.assertTrue(trunc);self.assertAlmostEqual(r,2+.9/2-1/3)

    def test_discounted_shaping_telescopes_through_goal_termination(self):
        env=make();env.reset(options={'state_id':'a','goal':'center'})
        *_,first=env.step(0);*_,second=env.step(1)
        self.assertAlmostEqual(first['potential']['bonus']+.9*second['potential']['bonus'],-1/3)

    def test_goal_changes_and_unknown_distances_are_explicit(self):
        env=make();env.reset(options={'state_id':'a','goal':'center'})
        env.set_goal('pallet');_,r,_,_,info=env.step(0)
        self.assertAlmostEqual(r,2+.9/4-1/3)
        with self.assertRaisesRegex(ValueError,'Unknown'):env.set_goal('fake')
        env.reset(options={'state_id':'a','goal':'center'});_,r,_,_,info=env.step(4)
        self.assertAlmostEqual(r,2-1/3);self.assertFalse(info['potential']['after_known'])
        with self.assertRaisesRegex(ValueError,'no known path'):env.set_goal('pallet')

    def test_sampler_state_roundtrips(self):
        a=make();b=make();a.reset(seed=17);state=a.export_sampler();b.restore_sampler(state)
        decisions_a=[a.reset()[1]['oracle']['goal'] for _ in range(12)]
        decisions_b=[b.reset(seed=999 if i==0 else None)[1]['oracle']['goal'] for i in range(12)]
        self.assertEqual(decisions_a,decisions_b)

    def test_first_worker_guarantees_null_and_sampler_identity_is_checked(self):
        env=SampledOracle(TinyEnv(),TinyDataset(),worker_id=0,null_probability=.2)
        _,info=env.reset(seed=0);self.assertIsNone(info['oracle']['goal'])
        state=env.export_sampler()
        other=SampledOracle(TinyEnv(),TinyDataset(),worker_id=1,null_probability=.2)
        with self.assertRaisesRegex(ValueError,'identity'):other.restore_sampler(state)

    def test_training_sampler_does_not_draw_heldout_states_or_goals(self):
        data=TinyDataset();data.states['held']={'id':'held','split':'heldout','file':'b',
            'position':[1,1,1],'training_goals':[],'heldout_goals':['center']}
        env=SampledOracle(TinyEnv(),data,split='train',worker_id=0)
        for i in range(40):
            _,info=env.reset(seed=12 if i==0 else None)
            self.assertEqual(info['oracle']['state_id'],'a')
            self.assertIn(info['oracle']['goal'],(None,'center','pallet'))

    def test_real_verified_path_reaches_center(self):
        root=Path(__file__).resolve().parents[1];data=root/'pokemon_game/data/oracle-goal-states-v2-20261202';rom=root/'PokemonRed.gb'
        if not (data/'manifest.json').exists() or not rom.exists():self.skipTest('Verified oracle states required')
        from pokemon_game.adaptive_curriculum import AdaptiveStarts
        from pokemon_game.battle_handoff import WildBattleHandoff
        dataset=OracleDataset(data,rom);row=dataset.states['train-00'];path=row['verified_paths']['center']['actions']
        for candidate in dataset.states.values():
            position=tuple(candidate['position'])
            center=set(dataset.shortest_actions('center',position));pallet=set(dataset.shortest_actions('pallet',position))
            self.assertTrue(center and pallet)
            self.assertFalse(center & pallet,'Center and Pallet must have conflicting shortest first actions')
        old=os.getcwd();sys.path.insert(0,str(root/'v2'));os.chdir(root/'v2')
        try:
            from red_gym_env_v2 import RedGymEnv
            with tempfile.TemporaryDirectory() as tmp:
                config={'headless':True,'save_final_state':False,'early_stop':False,'action_freq':24,
                    'init_state':str(data/row['file']),'max_steps':5000,'print_rewards':False,'save_video':False,
                    'fast_video':True,'session_path':Path(tmp),'gb_path':str(rom),'debug':False,
                    'reward_scale':.5,'explore_weight':.25,'rewards':{'level':True,'opponent_level':True,'death_penalty':True}}
                base=RedGymEnv(config);base.pyboy.set_emulation_speed(0)
                env=make_env=GraphPotential(SampledOracle(AdaptiveStarts(WildBattleHandoff(base),data/row['file'],Path(tmp)/'archive','initial'),dataset),.1)
                try:
                    env.reset(options={'state_id':'train-00','goal':'center'})
                    for action in path:obs,reward,terminated,truncated,info=env.step(action)
                    self.assertTrue(terminated);self.assertFalse(truncated);self.assertTrue(info['oracle']['completed'])
                    self.assertTrue(info['potential']['termination_zeroed'])
                finally:base.pyboy.stop(save=False)
        finally:os.chdir(old);sys.path.remove(str(root/'v2'))


if __name__=='__main__':unittest.main()
