import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from pokemon_game.battle_recovery_handoff_v1 import BattleRecoveryHandoff, party_health, recover_blackout
from pokemon_game.emulator_simulator import BATTLE_FLAG
from pokemon_game.state_encoder import PARTY_COUNT, PARTY_HP, PARTY_LEVEL, PARTY_MAX_HP
from pokemon_game.battle_env import ENEMY
from pokemon_game.battle_handoff import party_experience
from pokemon_game.strategic_battle_v1 import BattleDriver, Knowledge, event, run_battle
from pokemon_game.adaptive_curriculum import AdaptiveStarts
from pokemon_game.persistent_world_v1 import PersistentWorldStarts

ROOT = Path(__file__).resolve().parents[1]
TRAINER = ROOT / 'pokemon_game/data/trainer-battle-investigation-20261202/capture-o2-seed0'
WILD_LOSS = ROOT / 'pokemon_game/data/strategic-battle-20261202/wild-timeout-o0'
WILD_WIN = ROOT / 'pokemon_game/data/battle-v2-0/battle_0001.state'
PREPARED_TRAINER = ROOT / 'pokemon_game/data/strategic-battle-20261202/prepared-trainer-v2/trainer.state'
DATASET = ROOT / 'pokemon_game/data/oracle-goal-states-v2-20261202'
L2_CHECKPOINT = ROOT / 'pokemon_game/data/l2-50m-32w-cuda-20261202/checkpoints/step-000163840/model.zip'


class SyntheticOneHPDriver(BattleDriver):
    """Explicitly synthetic fixture: set each encountered opponent to 1 HP."""
    def command(self, action):
        self.pyboy.memory[ENEMY + 1] = 0
        self.pyboy.memory[ENEMY + 2] = 1
        return super().command(action)


class FakeBoy:
    def __init__(self):
        self.memory = bytearray(65536)
        self.memory[BATTLE_FLAG] = 255
        self.memory[PARTY_COUNT] = 1
        self.memory[PARTY_MAX_HP + 1] = 10
        self.inputs = 0
    def tick(self, frames, render): pass
    def button_press(self, button): self.inputs += 1
    def button_release(self, button): pass


class RecoveryTests(unittest.TestCase):
    def test_timeout_is_bounded_and_not_reported_as_recovery(self):
        boy = FakeBoy()
        result = recover_blackout(boy, max_frames=800)
        self.assertEqual(result['outcome'], 'recovery_timeout')
        self.assertEqual(result['frames'], 800)
        self.assertGreaterEqual(boy.inputs, 2)

    def test_rejects_non_defeat_and_living_party(self):
        boy = FakeBoy()
        boy.memory[PARTY_HP + 1] = 3
        with self.assertRaises(ValueError): recover_blackout(boy)
        boy.memory[PARTY_HP + 1] = 0
        boy.memory[BATTLE_FLAG] = 0
        with self.assertRaises(ValueError): recover_blackout(boy)


@unittest.skipUnless(all(p.exists() for p in (ROOT/'PokemonRed.gb', TRAINER/'before-action.state',
                                              WILD_LOSS/'before-action.state', WILD_WIN)),
                     'Requires local ROM and captured emulator states')
class RealEmulatorTests(unittest.TestCase):
    def make(self, snapshot):
        old = Path.cwd(); os.chdir(ROOT/'v2'); self.addCleanup(os.chdir, old)
        sys.path.insert(0, str(ROOT/'v2'))
        from red_gym_env_v2 import RedGymEnv
        tmp = tempfile.TemporaryDirectory(); self.addCleanup(tmp.cleanup)
        config = {'headless': True, 'save_final_state': False, 'early_stop': False,
                  'action_freq': 24, 'init_state': str(snapshot), 'max_steps': 5000,
                  'print_rewards': False, 'save_video': False, 'fast_video': True,
                  'session_path': Path(tmp.name), 'gb_path': str(ROOT/'PokemonRed.gb'),
                  'debug': False, 'reward_scale': .5, 'explore_weight': .25,
                  'rewards': {'level': True, 'opponent_level': True, 'death_penalty': True}}
        base = RedGymEnv(config); base.pyboy.set_emulation_speed(0)
        env = BattleRecoveryHandoff(base)
        self.addCleanup(env.close)
        env.reset(seed=0)
        return env, base

    def assert_recovery(self, env, base, action, mode):
        before = base.total_reward
        level_before = base.pyboy.memory[PARTY_LEVEL]
        obs, reward, terminated, truncated, info = env.step(action)
        handoff = info['battle_handoff']
        self.assertEqual(handoff['mode'], mode)
        self.assertEqual(handoff['battle_outcome'], 'defeat')
        self.assertEqual(handoff['outcome'], 'defeat_recovered')
        self.assertEqual(handoff['recovery']['outcome'], 'recovered')
        self.assertFalse(handoff['verified_victory'])
        self.assertFalse(terminated); self.assertFalse(truncated)
        self.assertEqual(base.pyboy.memory[BATTLE_FLAG], 0)
        self.assertTrue(all(p['hp'] == p['max_hp'] for p in party_health(base.pyboy.memory)))
        self.assertEqual(base.pyboy.memory[PARTY_LEVEL], level_before)
        self.assertEqual(base.died_count, 1)
        self.assertAlmostEqual(base.total_healing_rew, 0)
        self.assertAlmostEqual(reward, base.total_reward - before)
        self.assertAlmostEqual(base.update_reward(), 0)
        self.assertAlmostEqual(float(obs['health'][0]), base.read_hp_fraction())
        self.assertEqual(set(obs), set(env.observation_space.spaces))
        _, _, terminated, truncated, _ = env.step(3)
        self.assertFalse(terminated); self.assertFalse(truncated)

    def test_natural_trainer_defeat_recovers_and_continues(self):
        env, base = self.make(TRAINER/'before-action.state')
        action = json.loads((TRAINER/'capture.json').read_text())['action']
        self.assert_recovery(env, base, action, 'trainer')

    def test_natural_wild_defeat_recovers_and_continues(self):
        env, base = self.make(WILD_LOSS/'before-action.state')
        action = json.loads((WILD_LOSS/'capture.json').read_text())['action']
        self.assert_recovery(env, base, action, 'wild')

    def test_natural_wild_victory_continues(self):
        env, base = self.make(WILD_WIN)
        before = base.total_reward
        _, reward, terminated, truncated, info = env.step(6)
        self.assertEqual(info['battle_handoff']['outcome'], 'verified_victory')
        self.assertFalse(terminated); self.assertFalse(truncated)
        self.assertAlmostEqual(reward, base.total_reward - before)

    def test_synthetic_trainer_victory_verifies_event_and_continues(self):
        env, base = self.make(TRAINER/'before-action.state')
        self.assertFalse(event(base.pyboy.memory, 1317))
        action = json.loads((TRAINER/'capture.json').read_text())['action']
        with patch('pokemon_game.strategic_battle_v1.BattleDriver', SyntheticOneHPDriver):
            _, _, terminated, truncated, info = env.step(action)
        self.assertFalse(terminated); self.assertFalse(truncated)
        self.assertEqual(info['battle_handoff']['outcome'], 'verified_victory')
        self.assertTrue(info['battle_handoff']['verified_victory'])
        self.assertGreaterEqual(info['battle_handoff']['decisions'], 2)
        self.assertTrue(event(base.pyboy.memory, 1317))

    def test_time_limit_and_sampler_restart_preserve_game_progress(self):
        battle, base = self.make(TRAINER/'before-action.state')
        base.max_steps = 2
        tmp = tempfile.TemporaryDirectory(); self.addCleanup(tmp.cleanup)
        dataset = SimpleNamespace(root=TRAINER, states={'train': {'id':'train', 'split':'train', 'file':'before-action.state'}})
        starts = AdaptiveStarts(battle, TRAINER/'before-action.state', Path(tmp.name)/'archive', 'initial')
        env = PersistentWorldStarts(starts, dataset, 0, tmp.name)
        env.reset(seed=0)
        _, _, _, truncated, info = env.step(3)
        self.assertFalse(truncated)
        self.assertEqual(info['battle_handoff']['outcome'], 'defeat_recovered')
        _, _, terminated, truncated, info = env.step(3)
        self.assertFalse(terminated); self.assertTrue(truncated)
        self.assertTrue(info['persistent_world']['saved'])
        expected_position = base.get_game_coords()
        expected_party = party_experience(base.pyboy.memory)
        _, reset_info = env.reset()
        self.assertEqual(reset_info['guidance_start'], 'worker_world')
        self.assertEqual(base.get_game_coords(), expected_position)
        self.assertEqual(party_experience(base.pyboy.memory), expected_party)
        snapshot = env.export_sampler()
        env.step(0)
        env.restore_sampler(snapshot)
        env.reset()
        self.assertEqual(base.get_game_coords(), expected_position)
        self.assertEqual(party_experience(base.pyboy.memory), expected_party)
        # Recreate the wrapper in a new interpreter, then restore its sampler
        # and immutable snapshot exactly as a resumed worker would.
        child = r'''
import json,os,sys
from pathlib import Path
from types import SimpleNamespace
root=Path(sys.argv[1]); trainer=Path(sys.argv[2]); tmp=Path(sys.argv[3]); saved=json.loads(sys.argv[4])
sys.path.insert(0,str(root));sys.path.insert(0,str(root/'v2'));os.chdir(root/'v2')
from red_gym_env_v2 import RedGymEnv
from pokemon_game.adaptive_curriculum import AdaptiveStarts
from pokemon_game.battle_handoff import party_experience
from pokemon_game.battle_recovery_handoff_v1 import BattleRecoveryHandoff
from pokemon_game.persistent_world_v1 import PersistentWorldStarts
c={'headless':True,'save_final_state':False,'early_stop':False,'action_freq':24,'init_state':str(trainer/'before-action.state'),
   'max_steps':2,'print_rewards':False,'save_video':False,'fast_video':True,'session_path':tmp/'child-session',
   'gb_path':str(root/'PokemonRed.gb'),'debug':False,'reward_scale':.5,'explore_weight':.25,
   'rewards':{'level':True,'opponent_level':True,'death_penalty':True}}
b=RedGymEnv(c);b.pyboy.set_emulation_speed(0)
d=SimpleNamespace(root=trainer,states={'train':{'id':'train','split':'train','file':'before-action.state'}})
e=PersistentWorldStarts(AdaptiveStarts(BattleRecoveryHandoff(b),trainer/'before-action.state',tmp/'archive','initial'),d,0,tmp)
try:
 e.restore_sampler(saved);e.reset();print(json.dumps({'position':b.get_game_coords(),'party':party_experience(b.pyboy.memory)}))
finally:e.close()
'''
        result = subprocess.run([sys.executable, '-c', child, str(ROOT), str(TRAINER), tmp.name,
                                 json.dumps(snapshot)], check=True, text=True, capture_output=True)
        reloaded = json.loads(result.stdout.splitlines()[-1])
        self.assertEqual(tuple(reloaded['position']), expected_position)
        self.assertEqual(reloaded['party'], json.loads(json.dumps(expected_party)))
        Path(snapshot['resume_world']['path']).write_bytes(b'corrupt')
        with self.assertRaises(ValueError): env.restore_sampler(snapshot)

    @unittest.skipUnless(DATASET.exists() and L2_CHECKPOINT.exists(), 'Requires local dataset and L2 checkpoint')
    def test_new_l2_factory_loads_existing_goal_policy_without_shape_change(self):
        from stable_baselines3 import PPO
        from pokemon_game.l_guidance_battle_recovery_v1 import factory
        from pokemon_game.oracle_navigation_v2 import OracleDataset
        old=Path.cwd();os.chdir(ROOT/'v2');self.addCleanup(os.chdir,old);sys.path.insert(0,str(ROOT/'v2'))
        tmp=tempfile.TemporaryDirectory();self.addCleanup(tmp.cleanup);output=Path(tmp.name)
        data=OracleDataset(DATASET,ROOT/'PokemonRed.gb')
        initial=next(x for x in data.states.values() if x['split']=='train')
        config={'headless':True,'save_final_state':False,'early_stop':False,'action_freq':24,
                'init_state':str(DATASET/initial['file']),'max_steps':5000,'print_rewards':False,
                'save_video':False,'fast_video':True,'session_path':output/'sessions',
                'gb_path':str(ROOT/'PokemonRed.gb'),'debug':False,'reward_scale':.5,'explore_weight':.25,
                'rewards':{'level':True,'opponent_level':True,'death_penalty':True}}
        # L0 uses the same L2 policy observation interface without requiring an LLM broker.
        env=factory(config,DATASET,0,'L0',None,None,360,output)()
        self.addCleanup(env.close)
        model=PPO.load(str(L2_CHECKPOINT),env=env,device='cpu')
        obs,_=env.reset(seed=0)
        self.assertEqual(obs['executive_goal'].shape,model.observation_space.spaces['executive_goal'].shape)
        action,_=model.predict(obs,deterministic=True)
        next_obs,_,_,_,_=env.step(int(action))
        self.assertEqual(next_obs['executive_goal'].shape,obs['executive_goal'].shape)

    @unittest.skipUnless(PREPARED_TRAINER.exists(), 'Requires natural trainer snapshot')
    def test_earned_experience_survives_natural_defeat_and_blackout(self):
        from pyboy import PyBoy
        boy = PyBoy(str(ROOT/'PokemonRed.gb'), window='null'); boy.set_emulation_speed(0)
        self.addCleanup(lambda: boy.stop(save=False))
        with PREPARED_TRAINER.open('rb') as f: boy.load_state(f)
        before = party_experience(boy.memory)
        result = run_battle(boy, None, 'C1', Knowledge())
        self.assertEqual(result['outcome'], 'defeat')
        after_battle = party_experience(boy.memory)
        self.assertGreater(after_battle[0]['experience'], before[0]['experience'])
        recovery = recover_blackout(boy)
        self.assertEqual(recovery['outcome'], 'recovered')
        self.assertEqual(party_experience(boy.memory), after_battle)


if __name__ == '__main__':
    unittest.main()
