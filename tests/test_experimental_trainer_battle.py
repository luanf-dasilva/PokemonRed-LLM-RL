import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pyboy import PyBoy

from pokemon_game.battle_env import PLAYER, mon
from pokemon_game.battle_handoff import WildBattleHandoff
from pokemon_game.emulator_simulator import BATTLE_FLAG
from pokemon_game.experimental_trainer_battle import ExperimentalTrainerHandoff, TrainerController
from pokemon_game.oracle_navigation_v2 import digest
from pokemon_game.probe_trainer_battle import ROUTE22_RIVAL_VICTORY, SyntheticOneHPController, event

ROOT = Path(__file__).resolve().parents[1]
CAPTURE = ROOT / 'pokemon_game/data/trainer-battle-investigation-20261202/capture-o2-seed0'
AVAILABLE = (ROOT / 'PokemonRed.gb').exists() and (CAPTURE / 'capture.json').exists()


@unittest.skipUnless(AVAILABLE, 'Requires local ROM and replayed trainer capture')
class RealTrainerBattleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = json.loads((CAPTURE / 'capture.json').read_text())
        if digest(ROOT / 'PokemonRed.gb') != cls.manifest['rom_sha256']:
            raise AssertionError('ROM hash mismatch')
        for name, expected in cls.manifest['snapshots'].items():
            if digest(CAPTURE / name) != expected:
                raise AssertionError('Capture hash mismatch')

    def open_battle(self):
        boy = PyBoy(str(ROOT / 'PokemonRed.gb'), window='null')
        boy.set_emulation_speed(0)
        with (CAPTURE / 'unsupported-battle.state').open('rb') as f:
            boy.load_state(f)
        self.addCleanup(lambda: boy.stop(save=False))
        return boy

    def test_real_unmodified_rival_battle_reports_defeat(self):
        boy = self.open_battle()
        self.assertEqual(boy.memory[BATTLE_FLAG], 2)
        self.assertFalse(event(boy.memory, ROUTE22_RIVAL_VICTORY))
        result = TrainerController(boy).resolve()
        self.assertEqual(result['outcome'], 'defeat')
        self.assertEqual(result['battle_flag'], 255)
        self.assertEqual(len(result['decisions']), 3)
        self.assertEqual(mon(boy.memory, PLAYER)['hp'], 0)
        self.assertFalse(event(boy.memory, ROUTE22_RIVAL_VICTORY))

    def test_synthetic_two_opponent_exit_requires_event_to_verify_win(self):
        boy = self.open_battle()
        self.assertFalse(event(boy.memory, ROUTE22_RIVAL_VICTORY))
        controller = SyntheticOneHPController(boy)
        result = controller.resolve()
        self.assertEqual(result['outcome'], 'ended_unverified')
        self.assertEqual(len(result['decisions']), 2)
        opponent_ids = [x['before']['opponent']['species_id'] for x in result['decisions']]
        self.assertEqual(len(set(opponent_ids)), 2)
        for _ in range(10):
            controller.advance_text()
        self.assertTrue(event(boy.memory, ROUTE22_RIVAL_VICTORY))

    def test_decision_limit_does_not_claim_a_win(self):
        boy = self.open_battle()
        result = TrainerController(boy).resolve(max_decisions=1)
        self.assertEqual(result['outcome'], 'decision_limit')
        self.assertEqual(result['battle_flag'], 2)
        self.assertEqual(len(result['decisions']), 1)

    def test_opt_in_handoff_at_original_action_truncates_actual_defeat(self):
        sys.path.insert(0, str(ROOT / 'v2'))
        from red_gym_env_v2 import RedGymEnv
        original_dir = Path.cwd()
        os.chdir(ROOT / 'v2')
        self.addCleanup(os.chdir, original_dir)
        with tempfile.TemporaryDirectory() as tmp:
            config = {'headless': True, 'save_final_state': False, 'early_stop': False,
                      'action_freq': 24, 'init_state': str(CAPTURE / 'before-action.state'),
                      'max_steps': 5000, 'print_rewards': False, 'save_video': False,
                      'fast_video': True, 'session_path': Path(tmp), 'gb_path': str(ROOT / 'PokemonRed.gb'),
                      'debug': False, 'reward_scale': .5, 'explore_weight': .25,
                      'rewards': {'level': True, 'opponent_level': True, 'death_penalty': True}}
            base = RedGymEnv(config)
            base.pyboy.set_emulation_speed(0)
            try:
                env = ExperimentalTrainerHandoff(WildBattleHandoff(base))
                env.reset(seed=0)
                _, _, terminated, truncated, info = env.step(self.manifest['action'])
                self.assertFalse(terminated)
                self.assertTrue(truncated)
                self.assertEqual(info['battle_handoff']['outcome'], 'unsupported_battle')
                self.assertEqual(info['trainer_battle_handoff']['outcome'], 'defeat')
                self.assertEqual(base.pyboy.memory[BATTLE_FLAG], 255)
            finally:
                base.pyboy.stop(save=False)

    def test_synthetic_successful_exit_allows_world_step(self):
        sys.path.insert(0, str(ROOT / 'v2'))
        from red_gym_env_v2 import RedGymEnv
        original_dir = Path.cwd()
        os.chdir(ROOT / 'v2')
        self.addCleanup(os.chdir, original_dir)
        with tempfile.TemporaryDirectory() as tmp:
            config = {'headless': True, 'save_final_state': False, 'early_stop': False,
                      'action_freq': 24, 'init_state': str(CAPTURE / 'before-action.state'),
                      'max_steps': 5000, 'print_rewards': False, 'save_video': False,
                      'fast_video': True, 'session_path': Path(tmp), 'gb_path': str(ROOT / 'PokemonRed.gb'),
                      'debug': False, 'reward_scale': .5, 'explore_weight': .25,
                      'rewards': {'level': True, 'opponent_level': True, 'death_penalty': True}}
            base = RedGymEnv(config)
            base.pyboy.set_emulation_speed(0)
            try:
                env = ExperimentalTrainerHandoff(WildBattleHandoff(base))
                env.reset(seed=0)
                with patch('pokemon_game.experimental_trainer_battle.TrainerController', SyntheticOneHPController):
                    obs, _, terminated, truncated, info = env.step(self.manifest['action'])
                self.assertFalse(terminated)
                self.assertFalse(truncated)
                self.assertEqual(info['trainer_battle_handoff']['outcome'], 'ended_unverified')
                self.assertEqual(set(obs), set(env.observation_space.spaces))
                for name, value in obs.items():
                    self.assertEqual(value.shape, env.observation_space.spaces[name].shape)
                self.assertEqual(base.pyboy.memory[BATTLE_FLAG], 0)
                _, _, _, truncated, _ = env.step(3)
                self.assertFalse(truncated)
            finally:
                base.pyboy.stop(save=False)


if __name__ == '__main__':
    unittest.main()
