import unittest
import gymnasium as gym
import numpy as np

from pokemon_game.exploration_reward import ExplorationConfig, ExplorationReward
from pokemon_game.reward_features import RewardFeatures
from pokemon_game.state_encoder import MAP_ID, X_COORD, Y_COORD
from pokemon_game.emulator_simulator import BATTLE_FLAG


class FakeGame(gym.Env):
    def __init__(self):
        self.pyboy = type('Boy', (), {})()
        self.pyboy.memory = bytearray(65536)
        self.pyboy.screen = type('Screen', (), {'ndarray': np.zeros((144, 160, 3), dtype=np.uint8)})()
        self.next_position = (1, 0, 0)
    def reset(self, **kwargs):
        self.pyboy.memory[MAP_ID] = 1
        self.pyboy.memory[X_COORD] = self.pyboy.memory[Y_COORD] = 0
        self.pyboy.memory[BATTLE_FLAG] = 0
        return {}, {}
    def step(self, action):
        m = self.pyboy.memory
        m[MAP_ID], m[X_COORD], m[Y_COORD] = self.next_position
        return {}, 0.0, False, False, {}


class ExplorationRewardTests(unittest.TestCase):
    def setUp(self):
        self.base = FakeGame()
        self.env = ExplorationReward(self.base, ExplorationConfig(tile=1, map=2, visual=1,
            repetition_penalty=0.5, visual_variants_per_tile=2, oscillation_transitions=3,
            positive_cap_per_step=2))
        self.env.reset()

    def step_to(self, position, action=2):
        self.base.next_position = position
        return self.env.step(action)[-1]['experimental_exploration']

    def test_map_tile_and_positive_cap_are_distinct(self):
        first = self.step_to((2, 1, 0))
        self.assertTrue(first['cap_applied'])
        self.assertAlmostEqual(first['tile'] + first['map'] + first['visual'], 2.0)
        back = self.step_to((1, 0, 0))
        self.assertEqual(back['map'], 0)
        self.assertEqual(back['tile'], 0)

    def test_stationary_interactions_never_trigger_repetition_penalty(self):
        for _ in range(20):
            info = self.step_to((1, 0, 0), action=4)
            self.assertEqual(info['repetition'], 0)
        self.base.pyboy.memory[BATTLE_FLAG] = 1
        self.assertEqual(self.step_to((1, 0, 0), action=4)['repetition'], 0)

    def test_oscillation_and_episode_reset(self):
        values = [self.step_to((1, x, 0))['repetition'] for x in (1, 0, 1, 0, 1)]
        self.assertEqual(values[:3], [0, 0, 0])
        self.assertEqual(values[3:], [-0.5, -0.5])
        self.env.reset()
        self.assertEqual(self.step_to((1, 1, 0))['repetition'], 0)
        self.assertGreater(self.step_to((1, 2, 0))['tile'], 0)

    def test_visual_variants_capped_per_coordinate(self):
        self.step_to((1, 1, 0))
        self.step_to((1, 0, 0))
        self.base.pyboy.screen.ndarray[:] = 64
        self.assertGreater(self.step_to((1, 1, 0))['visual'], 0)
        self.step_to((1, 0, 0))
        self.base.pyboy.screen.ndarray[:] = 128
        self.assertEqual(self.step_to((1, 1, 0))['visual'], 0)

    def test_existing_novelty_wrapper_caps_four_variants_and_resets(self):
        base = FakeGame()
        wrapper = RewardFeatures(base)
        wrapper.reset()
        earned = []
        for shade in (0, 48, 96, 144, 192):
            base.pyboy.screen.ndarray[:] = shade
            base.next_position = (1, 1, 0)
            earned.append(wrapper.step(2)[-1]['reward_features']['novelty'])
            base.next_position = (1, 0, 0)
            wrapper.step(1)
        self.assertEqual(earned, [0.025, 0.025, 0.025, 0.025, 0.0])
        wrapper.reset()
        base.next_position = (1, 1, 0)
        self.assertEqual(wrapper.step(2)[-1]['reward_features']['novelty'], 0.025)


if __name__ == '__main__':
    unittest.main()
