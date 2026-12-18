import unittest

import gymnasium as gym
import numpy as np

from pokemon_game.battle_handoff import experience_events, party_experience
from pokemon_game.reward_features import RewardFeatures, experience_bonus, novelty_key
from pokemon_game.state_encoder import MAP_ID, X_COORD, Y_COORD


class FakeEnv(gym.Env):
    def __init__(self):
        self.pyboy = type('Boy', (), {})()
        self.pyboy.memory = bytearray(65536)
        self.pyboy.screen = type('Screen', (), {'ndarray': np.zeros((144, 160, 3), dtype=np.uint8)})()

    def reset(self, **kwargs): return {}, {}
    def step(self, action):
        self.pyboy.memory[X_COORD] = action
        return {}, 1.0, False, False, {}


class RewardFeaturesTests(unittest.TestCase):
    def test_hash_uses_map_coordinates_and_screen(self):
        blank = np.zeros((144, 160, 3), dtype=np.uint8)
        bright = np.full_like(blank, 255)
        self.assertEqual(novelty_key(1, 2, 3, blank), novelty_key(1, 2, 3, blank.copy()))
        self.assertNotEqual(novelty_key(1, 2, 3, blank), novelty_key(2, 2, 3, blank))
        self.assertNotEqual(novelty_key(1, 2, 3, blank), novelty_key(1, 2, 4, blank))
        self.assertNotEqual(novelty_key(1, 2, 3, blank), novelty_key(1, 2, 3, bright))

    def test_stationary_changes_do_not_earn_novelty_and_visits_are_capped(self):
        env = FakeEnv()
        env.pyboy.memory[MAP_ID] = 1
        env.pyboy.memory[Y_COORD] = 2
        wrapped = RewardFeatures(env)
        wrapped.reset()
        env.pyboy.screen.ndarray[:] = 128
        self.assertEqual(wrapped.step(0)[-1]['reward_features']['novelty'], 0)
        self.assertEqual(wrapped.step(1)[-1]['reward_features']['novelty'], 0.025)
        self.assertEqual(wrapped.step(0)[-1]['reward_features']['novelty'], 0.025)
        self.assertEqual(wrapped.step(1)[-1]['reward_features']['novelty'], 0)

    def test_experience_rewards_matching_levels_and_caps_overlevel(self):
        def event(level, enemy, xp=100):
            return {'level': level, 'opponent_level': enemy, 'experience_gained': xp}
        self.assertGreater(experience_bonus([event(5, 5)]), experience_bonus([event(2, 5)]))
        self.assertGreater(experience_bonus([event(5, 5)]), experience_bonus([event(8, 5)]))
        self.assertEqual(experience_bonus([event(10, 5)]), 0)
        self.assertLessEqual(experience_bonus([event(5, 5, 999999)]), 0.5)

    def test_distinct_screen_variants_are_capped_and_reset_each_episode(self):
        env = FakeEnv()
        env.pyboy.memory[MAP_ID] = 1
        wrapped = RewardFeatures(env)
        wrapped.reset()
        earned = []
        for shade in (0, 48, 96, 144, 192):
            env.pyboy.screen.ndarray[:] = shade
            earned.append(wrapped.step(1)[-1]['reward_features']['novelty'])
            wrapped.step(0)
        self.assertEqual(earned, [0.025, 0.025, 0.025, 0.025, 0.0])
        wrapped.reset()
        self.assertEqual(wrapped.step(1)[-1]['reward_features']['novelty'], 0.025)

    def test_party_experience_uses_three_bytes_and_rejects_reordering(self):
        memory = bytearray(65536)
        memory[0xD163] = 1
        memory[0xD16B] = 177
        memory[0xD179:0xD17C] = bytes([1, 2, 3])
        memory[0xD18C] = 7
        before = party_experience(memory)
        self.assertEqual(before[0]['experience'], 66051)
        memory[0xD17B] += 10
        after = party_experience(memory)
        self.assertEqual(experience_events(before, after, 6)[0]['experience_gained'], 10)
        memory[0xD16B] = 1
        self.assertEqual(experience_events(before, party_experience(memory), 6), [])


if __name__ == '__main__':
    unittest.main()
