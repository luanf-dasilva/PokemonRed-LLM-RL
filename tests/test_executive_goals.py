import unittest
from pathlib import Path
import os
import sys
import tempfile

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from pokemon_game.emulator_simulator import BATTLE_FLAG
from pokemon_game.executive_goals import (ExecutiveGoalWrapper, GOAL_KEY, GOAL_SIZE,
    goal_completed, goal_vector, planner_goal, validate_goal)
from pokemon_game.state_encoder import MAP_ID, encode_state, load_lookups


def state(memory, lookups):
    return {'map_id': memory[MAP_ID], 'location': 'test', 'completed_events': lookups['events'][:],
            'has_starter':lookups['starter'], 'has_oaks_parcel':lookups['parcel'],
            'delivered_oaks_parcel':lookups['delivered'], 'badges':0}


class FakeGame(gym.Env):
    def __init__(self):
        self.observation_space=spaces.Dict({'image':spaces.Box(0,255,(1,),dtype=np.uint8)})
        self.action_space=spaces.Discrete(3);self.pyboy=self;self.memory=bytearray(65536)
        self.done=False
    def reset(self, **kwargs):
        self.memory[MAP_ID]=0;self.memory[BATTLE_FLAG]=0
        return {'image':np.array([0],dtype=np.uint8)},{}
    def step(self, action):
        if action==1:self.memory[MAP_ID]=1
        if action==2:self.memory[BATTLE_FLAG]=1
        return {'image':np.array([action],dtype=np.uint8)},2.5,self.done,False,{}


def flags():return {'starter':True,'parcel':False,'delivered':False,'events':[]}


class ExecutiveGoalTests(unittest.TestCase):
    def test_goals_are_unambiguous_and_validate_fields(self):
        options=[{'kind':'null'},{'kind':'reach_map','map_id':1},
                 {'kind':'leave_region','map_ids':[37,38]},
                 {'kind':'event','event':'EVENT_GOT_STARTER'}]
        vectors=[goal_vector(g) for g in options]
        self.assertTrue(all(x.shape==(GOAL_SIZE,) for x in vectors))
        self.assertEqual(len({x.tobytes() for x in vectors}),4)
        for bad in ({'kind':'reach_map','map_id':True},{'kind':'leave_region','map_ids':[1,1]},
                    {'kind':'event','event':'ARBITRARY_CODE'}, {'kind':'null','target':1}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):validate_goal(bad)

    def test_completion_requires_overworld_and_events_are_explicit(self):
        location={'map_id':1,'completed_events':['EVENT_GOT_STARTER']}
        self.assertFalse(goal_completed({'kind':'reach_map','map_id':1},location,True))
        self.assertTrue(goal_completed({'kind':'reach_map','map_id':1},location,False))
        self.assertTrue(goal_completed({'kind':'leave_region','map_ids':[37,38]},location,False))
        self.assertTrue(goal_completed({'kind':'event','event':'EVENT_GOT_STARTER'},location,False))
        self.assertFalse(goal_completed({'kind':'null'},location,False))
        with self.assertRaisesRegex(ValueError,'Event state unavailable'):
            goal_completed({'kind':'event','event':'EVENT_GOT_STARTER'},{'map_id':1},False)

    def test_planner_compiles_only_supported_goals(self):
        lookup={'maps':{'VIRIDIAN_CITY':{'id':1}}}
        self.assertEqual(planner_goal({'goal_type':'REACH_LOCATION','target':'Viridian City'},lookup),
                         {'kind':'reach_map','map_id':1})
        self.assertEqual(planner_goal({'goal_type':'COMPLETE_EVENT','target':'EVENT_GOT_STARTER'},lookup),
                         {'kind':'event','event':'EVENT_GOT_STARTER'})
        with self.assertRaisesRegex(ValueError,'Unsupported'):
            planner_goal({'goal_type':'HEAL','target':'PARTY'},lookup)

    def test_completion_triggers_replanning_without_changing_reward(self):
        seen=[]
        def selector(s,reason):
            seen.append(reason)
            return {'kind':'reach_map','map_id':1 if s['map_id']==0 else 2}
        env=ExecutiveGoalWrapper(FakeGame(),flags(),selector,timeout_steps=5,state_reader=state)
        obs,info=env.reset();self.assertEqual(seen,['episode_start'])
        obs,reward,terminated,truncated,info=env.step(0)
        self.assertEqual((reward,terminated,truncated),(2.5,False,False));self.assertEqual(len(seen),1)
        obs,reward,terminated,truncated,info=env.step(1)
        self.assertEqual(seen,['episode_start','goal_completed'])
        self.assertTrue(info['executive_goal_completed']);self.assertEqual(info['executive']['previous_goal']['map_id'],1)
        self.assertEqual(env.goal['map_id'],2);self.assertEqual(reward,2.5)

    def test_timeout_story_invalidation_and_no_battle_replanning(self):
        seen=[];f=flags()
        def select(s,reason):seen.append(reason);return {'kind':'reach_map','map_id':2}
        env=ExecutiveGoalWrapper(FakeGame(),f,select,timeout_steps=2,state_reader=state)
        env.reset();env.step(0);env.step(0);self.assertEqual(seen[-1],'goal_timeout')
        f['parcel']=True;env.step(0);self.assertEqual(seen[-1],'story_changed')
        env.invalidate_goal('test invalidation');env.step(0);self.assertEqual(seen[-1],'goal_invalid')
        env.step(2);env.step(0);self.assertEqual(seen[-1],'goal_invalid')
        env.unwrapped.memory[BATTLE_FLAG]=0;env.step(0);self.assertEqual(seen[-1],'goal_timeout')

    def test_null_condition_never_calls_executive_and_terminal_success_is_recorded(self):
        env=ExecutiveGoalWrapper(FakeGame(),flags(),None,timeout_steps=1,state_reader=state)
        obs,_=env.reset();self.assertEqual(obs[GOAL_KEY].shape,(GOAL_SIZE,))
        for _ in range(3):self.assertNotIn('executive',env.step(0)[-1])
        target=ExecutiveGoalWrapper(FakeGame(),flags(),lambda s,r:{'kind':'reach_map','map_id':1},state_reader=state)
        target.reset();target.unwrapped.done=True
        _,_,terminated,_,info=target.step(1)
        self.assertTrue(terminated);self.assertTrue(info['executive_goal_completed'])

    def test_existing_real_saves_support_goal_predicates(self):
        root=Path(__file__).resolve().parents[1];rom=root/'PokemonRed.gb'
        saves=[(root/'init.state',38),(root/'has_pokedex.state',40),
               (root/'pokemon_game/data/cache-benchmark-20261127/pallet-post-starter.state',0)]
        if not rom.exists() or not all(p.exists() for p,_ in saves):self.skipTest('Local ROM and saves required')
        from pyboy import PyBoy
        lookups=load_lookups(root/'pokemon_rag/data/pret-pokered/processed/lookups.json')
        pyboy=PyBoy(str(rom),window='null')
        try:
            for path,map_id in saves:
                with path.open('rb') as stream:pyboy.load_state(stream)
                snapshot=encode_state(pyboy.memory,lookups)
                self.assertEqual(snapshot['map_id'],map_id)
                self.assertTrue(goal_completed({'kind':'reach_map','map_id':map_id},snapshot,False))
                self.assertFalse(goal_completed({'kind':'reach_map','map_id':map_id},snapshot,True))
        finally:pyboy.stop(save=False)

    def test_real_b2_policy_reaches_oracle_lab_exit_without_conditioning(self):
        root=Path(__file__).resolve().parents[1];rom=root/'PokemonRed.gb';save=root/'has_pokedex.state'
        checkpoint=root/'pokemon_game/data/controlled-5m-20261130/runs/B2-seed-0/checkpoints/step-005001216/model.zip'
        if not all(p.exists() for p in (rom,save,checkpoint)):self.skipTest('B2 checkpoint, ROM and save required')
        from stable_baselines3 import PPO
        import torch
        from pokemon_game.adaptive_curriculum import AdaptiveStarts
        from pokemon_game.battle_handoff import WildBattleHandoff
        old=os.getcwd();sys.path.insert(0,str(root/'v2'));os.chdir(root/'v2');torch.set_num_threads(1)
        try:
            from red_gym_env_v2 import RedGymEnv
            with tempfile.TemporaryDirectory() as tmp:
                config={'headless':True,'save_final_state':False,'early_stop':False,'action_freq':24,
                    'init_state':str(save),'max_steps':1000,'print_rewards':False,'save_video':False,
                    'fast_video':True,'session_path':Path(tmp),'gb_path':str(rom),'debug':False,
                    'reward_scale':0.5,'explore_weight':0.25,
                    'rewards':{'level':True,'opponent_level':True,'death_penalty':True}}
                base=RedGymEnv(config);base.pyboy.set_emulation_speed(0);lookups=load_lookups(root/'pokemon_rag/data/pret-pokered/processed/lookups.json')
                calls=[]
                def oracle(s,reason):
                    calls.append(reason)
                    return {'kind':'leave_region','map_ids':[40]} if reason!='goal_completed' else {'kind':'reach_map','map_id':1}
                b2_env=AdaptiveStarts(WildBattleHandoff(base),save,Path(tmp)/'archive','initial')
                env=ExecutiveGoalWrapper(b2_env,lookups,oracle,timeout_steps=1200)
                try:
                    model=PPO.load(str(checkpoint),device='cpu');obs,_=env.reset();completed=False
                    for _ in range(1000):
                        # The historical B2 checkpoint cannot consume the new goal feature.
                        action,_=model.predict({k:v for k,v in obs.items() if k!=GOAL_KEY},deterministic=True)
                        obs,_,terminated,truncated,info=env.step(int(action))
                        if info.get('executive',{}).get('reason')=='goal_completed':completed=True;break
                        if terminated or truncated:break
                    self.assertTrue(completed,'Historical B2 did not leave Oak’s Lab in this oracle probe')
                    self.assertEqual(calls[:2],['episode_start','goal_completed'])
                finally:base.pyboy.stop(save=False)
        finally:
            os.chdir(old);sys.path.remove(str(root/'v2'))


if __name__=='__main__':unittest.main()
