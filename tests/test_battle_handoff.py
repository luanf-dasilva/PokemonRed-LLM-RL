import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import gymnasium as gym

from pokemon_game.adaptive_curriculum import SnapshotArchive
from pokemon_game.battle_handoff import WildBattleHandoff
from pokemon_game.emulator_simulator import BATTLE_FLAG


class FakeEnv(gym.Env):
    def __init__(self, mode):
        self.pyboy = type('Boy', (), {'memory': bytearray(65536)})()
        self.pyboy.memory[BATTLE_FLAG] = mode
        self.pyboy.memory[0xD163] = 1
        self.party_size = 1
        self.last_health = 1

    def step(self, action):
        return 'before', 2.0, False, False, {}

    def update_seen_coords(self): pass
    def update_explore_map(self): pass
    def update_heal_reward(self): pass
    def update_map_progress(self): pass
    def update_reward(self): return 3.0
    def read_hp_fraction(self): return 0.5
    def _get_obs(self): return 'after'


class BattleHandoffTests(unittest.TestCase):
    def test_wild_battle_is_delegated_and_rewards_reconciled(self):
        base = FakeEnv(1)

        class Controller:
            frames = 40
            inputs = 2
            def __init__(self, pyboy): self.pyboy = pyboy
            def advance(self): return 'decision'
            def command(self, action):
                self.pyboy.memory[BATTLE_FLAG] = 0
                return 'ended'

        ours = {'moves': [4, 0, 0, 0], 'pp': [1, 0, 0, 0]}
        with patch('pokemon_game.battle_handoff.BattleController', Controller), \
             patch('pokemon_game.battle_handoff.validate_decision', return_value=(ours, {})):
            obs, reward, terminated, truncated, info = WildBattleHandoff(base).step(3)
        self.assertEqual((obs, reward, terminated, truncated), ('after', 5.0, False, False))
        self.assertEqual(info['battle_handoff']['outcome'], 'ended')
        self.assertEqual(info['battle_handoff']['decisions'], 1)

    def test_unsupported_battle_truncates(self):
        base = FakeEnv(2)
        _, _, _, truncated, info = WildBattleHandoff(base).step(3)
        self.assertTrue(truncated)
        self.assertEqual(info['battle_handoff']['outcome'], 'unsupported_battle')

    def test_archive_excludes_battle_snapshots_when_handoff_enabled(self):
        with tempfile.TemporaryDirectory() as directory:
            archive = SnapshotArchive(Path(directory), overworld_only=True)
            candidates = [
                {'eligible': True, 'snapshot': b'bad', 'original_return': 99, 'state': {'mode': 'wild_battle'}},
                {'eligible': True, 'snapshot': b'good', 'original_return': 1, 'state': {'mode': 'overworld'}},
            ]
            result = archive.publish(candidates, 1)
            self.assertEqual(result['states']['best']['original_return'], 1)


if __name__ == '__main__':
    unittest.main()
