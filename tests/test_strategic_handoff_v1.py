import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import gymnasium as gym

from pokemon_game.emulator_simulator import BATTLE_FLAG
from pokemon_game.state_encoder import EVENT_FLAGS, PARTY_COUNT, PARTY_HP, PARTY_MAX_HP, PARTY_LEVEL
from pokemon_game.strategic_handoff_v1 import StrategicBattleHandoff
from pokemon_game.strategic_objectives_v1 import ObjectiveTracker, StrategicObjectiveMonitor, complete, validate

ROOT=Path(__file__).resolve().parents[1]
CAPTURE=ROOT/'pokemon_game/data/trainer-battle-investigation-20261202/capture-o2-seed0/before-action.state'
TIMEOUT=ROOT/'pokemon_game/data/strategic-battle-20261202/wild-timeout-o0/before-action.state'
WILD=ROOT/'pokemon_game/data/battle-v2-0/battle_0001.state'


class ObjectivesTests(unittest.TestCase):
    def setUp(self):
        self.mem=bytearray(65536);self.mem[PARTY_COUNT]=1;self.mem[PARTY_HP+1]=5
        self.mem[PARTY_MAX_HP+1]=10;self.mem[PARTY_LEVEL]=6

    def test_heal_and_level_are_verified_and_outside_battle(self):
        heal={'kind':'HEAL','min_hp_fraction':1.0};level={'kind':'LEVEL_UP','party_index':0,'target_level':7}
        self.assertFalse(complete(heal,self.mem));self.assertFalse(complete(level,self.mem))
        self.mem[PARTY_HP+1]=10;self.mem[PARTY_LEVEL]=7
        self.assertTrue(complete(heal,self.mem));self.assertTrue(complete(level,self.mem))
        self.mem[BATTLE_FLAG]=1;self.assertFalse(complete(heal,self.mem));self.assertFalse(complete(level,self.mem))

    def test_trainer_event_tracks_inherited_and_new_win(self):
        goal={'kind':'DEFEAT_TRAINER','trainer':'route22_rival_first'};tracker=ObjectiveTracker(goal,self.mem)
        self.assertFalse(tracker.observe(self.mem)['completed'])
        self.mem[EVENT_FLAGS+1317//8] |= 1<<(1317%8)
        self.assertEqual(tracker.observe(self.mem),{'completed':True,'inherited_at_start':False,'newly_achieved':True})
        inherited=ObjectiveTracker(goal,self.mem).observe(self.mem)
        self.assertTrue(inherited['inherited_at_start']);self.assertFalse(inherited['newly_achieved'])
        tracker=ObjectiveTracker(goal,self.mem);self.mem[BATTLE_FLAG]=1;tracker.observe(self.mem)
        self.mem[BATTLE_FLAG]=0;self.assertFalse(tracker.observe(self.mem)['newly_achieved'])

    def test_invalid_objectives_rejected(self):
        for goal in ({'kind':'HEAL','min_hp_fraction':0},{'kind':'LEVEL_UP','party_index':0,'target_level':101},
                     {'kind':'DEFEAT_TRAINER','trainer':'unverified'}):
            with self.assertRaises(ValueError):validate(goal)

    def test_objective_monitor_preserves_reward_and_marks_completion(self):
        memory=self.mem
        class Fake(gym.Env):
            def __init__(self):self.pyboy=self;self.memory=memory
            def reset(self,**kwargs):return 'obs',{}
            def step(self,action):
                self.memory[PARTY_HP+1]=10
                return 'obs',2.5,False,False,{}
        env=StrategicObjectiveMonitor(Fake(),{'kind':'HEAL','min_hp_fraction':1.0})
        _,info=env.reset();self.assertFalse(info['strategic_objective']['completed'])
        _,reward,terminated,truncated,info=env.step(0)
        self.assertEqual((reward,terminated,truncated),(2.5,False,False))
        self.assertTrue(info['strategic_objective']['newly_achieved'])


@unittest.skipUnless((ROOT/'PokemonRed.gb').exists() and CAPTURE.exists() and TIMEOUT.exists() and WILD.exists(),'Local ROM and captures required')
class IntegrationTests(unittest.TestCase):
    def make(self, path):
        old=Path.cwd();os.chdir(ROOT/'v2');self.addCleanup(os.chdir,old);sys.path.insert(0,str(ROOT/'v2'))
        from red_gym_env_v2 import RedGymEnv
        tmp=tempfile.TemporaryDirectory();self.addCleanup(tmp.cleanup)
        config={'headless':True,'save_final_state':False,'early_stop':False,'action_freq':24,
            'init_state':str(path),'max_steps':5000,'print_rewards':False,'save_video':False,
            'fast_video':True,'session_path':Path(tmp.name),'gb_path':str(ROOT/'PokemonRed.gb'),'debug':False,
            'reward_scale':.5,'explore_weight':.25,'rewards':{'level':True,'opponent_level':True,'death_penalty':True}}
        base=RedGymEnv(config);base.pyboy.set_emulation_speed(0)
        env=StrategicBattleHandoff(base,ROOT/'PokemonRed.gb','C1')
        self.addCleanup(lambda:base.pyboy.stop(save=False));self.addCleanup(env.close)
        env.reset(seed=0);return env,base

    def test_natural_trainer_defeat_terminates_and_reward_is_incremental(self):
        env,base=self.make(CAPTURE);before=base.total_reward
        updates=[];original=base.update_reward
        def capture_update():
            previous=dict(base.progress_reward);delta=original();current=dict(base.progress_reward)
            differences={k:current.get(k,0)-previous.get(k,0) for k in set(previous)|set(current)}
            updates.append(differences);self.assertAlmostEqual(delta,sum(differences.values()));return delta
        with patch.object(base,'update_reward',side_effect=capture_update):
            obs,reward,terminated,truncated,info=env.step(3)
        self.assertTrue(terminated);self.assertFalse(truncated)
        self.assertEqual(info['strategic_battle']['outcome'],'defeat')
        self.assertEqual(base.pyboy.memory[BATTLE_FLAG],255)
        self.assertAlmostEqual(reward,base.total_reward-before)
        self.assertEqual(len(updates),2)  # base step and post-battle reconciliation
        self.assertAlmostEqual(reward,sum(sum(delta.values()) for delta in updates))
        self.assertAlmostEqual(base.update_reward(),0)
        self.assertEqual(base.party_size,base.pyboy.memory[PARTY_COUNT])
        self.assertAlmostEqual(float(obs['health'][0]),base.read_hp_fraction())

    def test_reported_wild_timeout_is_actually_true_defeat(self):
        env,base=self.make(TIMEOUT);before=base.total_reward
        _,reward,terminated,truncated,info=env.step(0)
        self.assertEqual(info['strategic_battle']['outcome'],'defeat')
        self.assertTrue(terminated);self.assertFalse(truncated)
        self.assertEqual(base.pyboy.memory[BATTLE_FLAG],255)
        self.assertAlmostEqual(reward,base.total_reward-before)
        self.assertAlmostEqual(base.update_reward(),0)

    def test_natural_wild_victory_reconciles_and_continues(self):
        env,base=self.make(WILD);before=base.total_reward
        obs,reward,terminated,truncated,info=env.step(6)
        self.assertEqual(info['strategic_battle']['outcome'],'verified_victory')
        self.assertFalse(terminated);self.assertFalse(truncated)
        self.assertEqual(base.pyboy.memory[BATTLE_FLAG],0)
        self.assertAlmostEqual(reward,base.total_reward-before)
        self.assertAlmostEqual(base.update_reward(),0)
        self.assertEqual(base.party_size,base.pyboy.memory[PARTY_COUNT])
        self.assertAlmostEqual(float(obs['health'][0]),base.read_hp_fraction())
        x,y,m=base.get_game_coords();self.assertIn(f'x:{x} y:{y} m:{m}',base.seen_coords)

    def test_controller_limit_is_truncation_not_defeat(self):
        env,_=self.make(CAPTURE)
        with patch('pokemon_game.strategic_handoff_v1.run_battle',return_value={'outcome':'frame_limit'}):
            _,_,terminated,truncated,info=env.step(3)
        self.assertFalse(terminated);self.assertTrue(truncated)
        self.assertEqual(info['strategic_battle']['outcome'],'frame_limit')

    def test_old_nested_handoff_reward_reconciles_incrementally(self):
        from pokemon_game.battle_handoff import WildBattleHandoff
        from pokemon_game.experimental_trainer_battle import ExperimentalTrainerHandoff
        env,base=self.make(CAPTURE)
        # Reuse the same fresh base but bypass the new wrapper completely.
        old=ExperimentalTrainerHandoff(WildBattleHandoff(base));old.reset(seed=0);before=base.total_reward
        updates=[];original=base.update_reward
        def capture_update():
            previous=dict(base.progress_reward);delta=original();current=dict(base.progress_reward)
            differences={k:current.get(k,0)-previous.get(k,0) for k in set(previous)|set(current)}
            updates.append(differences);self.assertAlmostEqual(delta,sum(differences.values()));return delta
        with patch.object(base,'update_reward',side_effect=capture_update):
            obs,reward,terminated,truncated,info=old.step(3)
        self.assertEqual(info['trainer_battle_handoff']['outcome'],'defeat')
        self.assertFalse(terminated);self.assertTrue(truncated)  # historical semantics
        self.assertAlmostEqual(reward,base.total_reward-before)
        self.assertEqual(len(updates),3)  # base, wild handoff and trainer handoff
        self.assertAlmostEqual(reward,sum(sum(delta.values()) for delta in updates))
        self.assertAlmostEqual(base.update_reward(),0)
        self.assertEqual(base.party_size,base.pyboy.memory[PARTY_COUNT])
        self.assertAlmostEqual(float(obs['health'][0]),base.read_hp_fraction())


if __name__=='__main__':unittest.main()
