import json
import tempfile
import time
import unittest
from pathlib import Path

from pokemon_game.exploration_experiment_v2 import CONDITIONS, ExperienceOnly, early_geography, load_custom_config, make_factory, recorder_class
from tests.test_exploration_reward_v2 import FakeGame, make_state


class ExplorationExperimentV2Tests(unittest.TestCase):
    def test_conditions_change_only_the_stated_mechanisms(self):
        e2, e3, e4, e5 = (CONDITIONS[name] for name in ('E2', 'E3', 'E4', 'E5'))
        self.assertEqual(e2.tile_reward, e3.tile_reward)
        self.assertEqual(e3.tile_reward, e4.tile_reward)
        self.assertFalse(e2.preserve_lineage)
        self.assertTrue(e3.preserve_lineage)
        self.assertFalse(e3.decay_enabled)
        self.assertTrue(e4.decay_enabled)
        self.assertEqual((e5.tile_reward, e5.map_reward, e5.tile_episode_budget, e5.map_episode_budget),
                         (0.01, 0.25, 1.5, 0.5))
        self.assertEqual((CONDITIONS['E1'].tile_reward, CONDITIONS['E1'].map_reward), (0, 0))

    def test_geography_uses_explicit_partial_route_order_not_map_id_order(self):
        self.assertIsNone(early_geography({33}))  # Route 22 is not ranked.
        result = early_geography({51, 2, 33})
        self.assertEqual(result['name'], 'Pewter City')
        self.assertEqual(result['stage'], 5)

    def test_custom_config_matches_proposed_profile_and_rejects_ignored_options(self):
        path = Path(__file__).resolve().parents[1] / 'configs/exploration_v2.yaml'
        self.assertEqual(load_custom_config(path), CONDITIONS['E5'])
        with tempfile.TemporaryDirectory() as directory:
            invalid = Path(directory) / 'config.yaml'
            invalid.write_text(path.read_text().replace('visual_reward: 0.0', 'visual_reward: 0.1'))
            with self.assertRaises(ValueError):
                load_custom_config(invalid)
            invalid.write_text(path.read_text().replace('episodic: true', 'episodic: false'))
            with self.assertRaises(ValueError):
                load_custom_config(invalid)
            invalid.write_text(path.read_text().replace('map_reward: 0.25', 'map_rewards: 0.25'))
            with self.assertRaises(ValueError):
                load_custom_config(invalid)

    def test_worker_factory_can_be_serialized_for_subprocesses(self):
        import cloudpickle
        from pokemon_game.state_encoder import load_lookups
        factory = make_factory('E5', load_lookups())
        worker = factory({'init_state': '/tmp/example.state'}, '/tmp/archive', 'best',
                         battle_handoff=True, reward_features=True)
        self.assertTrue(callable(cloudpickle.loads(cloudpickle.dumps(worker))))

    def test_experience_only_does_not_reintroduce_hash_novelty(self):
        with tempfile.TemporaryDirectory() as directory:
            state = Path(directory) / 'state'
            make_state(state)
            env = ExperienceOnly(FakeGame(state))
            env.reset()
            env.unwrapped.next_position = (1, 1, 0)
            _, reward, _, _, info = env.step(2)
            self.assertEqual(reward, 1.0)
            self.assertEqual(info['reward_features']['novelty'], 0)
            self.assertEqual(info['reward_features']['experience'], 0)

    def test_actual_factory_composes_reward_wrappers_without_double_counting(self):
        import sys
        from unittest.mock import patch
        import numpy as np
        from pokemon_game.state_encoder import load_lookups
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            state = root / 'state'
            make_state(state)
            class FakeRed(FakeGame):
                def __init__(self, config):
                    super().__init__(config['init_state'])
                    self.pyboy.set_emulation_speed = lambda value: None
                    self.pyboy.screen = type('Screen', (), {'ndarray': np.zeros((144, 160, 3), dtype=np.uint8)})()
            fake_module = type('FakeModule', (), {'RedGymEnv': FakeRed})()
            for condition, expected in [('E1', 0.025), ('E2', 0.025), ('E5', 0.01)]:
                factory = make_factory(condition, load_lookups())
                with patch.dict(sys.modules, {'red_gym_env_v2': fake_module}):
                    env = factory({'init_state': str(state)}, root / condition, 'initial',
                                  battle_handoff=True, reward_features=True)()
                    env.reset()
                    env.unwrapped.next_position = (1, 1, 0)
                    _, reward, _, _, info = env.step(2)
                    self.assertAlmostEqual(reward, 1.0 + expected, msg=condition)
                    self.assertEqual(info['reward_features']['experience'], 0)
                    if condition == 'E1':
                        self.assertAlmostEqual(info['reward_features']['novelty'], expected)
                    else:
                        self.assertEqual(info['reward_features']['novelty'], 0)
                        self.assertAlmostEqual(info['exploration_v2']['tile_reward'], expected)
                    env.close()

    def test_rollout_metrics_report_exact_cross_worker_coverage(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive = type('Archive', (), {'publish': lambda self, candidates, rollout: None})()
            recorder = recorder_class('E5')(root, archive, 'adaptive', [], 1, 1, time.perf_counter())
            data = {'position': [1, 2, 3], 'episode_start_position': [1, 0, 0], 'tile_reward': 0.01, 'map_reward': 0.25,
                    'lost_to_decay': 0.02, 'lost_to_cap': 0.03, 'lost_to_lineage': 0.04,
                    'qualified_movement': True, 'first_tile_in_episode': True,
                    'episode_unique_tiles': 2, 'episode_unique_maps': 1, 'episode_revisits': 0,
                    'inherited_tiles': 3, 'inherited_maps': 1, 'worker_unique_tiles': 4, 'worker_unique_maps': 1}
            info = {'curriculum_transition': {'role': 'initial', 'source': 'initial'}, 'exploration_v2': data}
            recorder.locals = {'infos': [info, info]}
            recorder.num_timesteps = 2
            recorder._on_step()
            recorder._on_rollout_end()
            result = json.loads((root / 'training.jsonl').read_text())['exploration_v2']
            self.assertEqual(result['unique_tiles_across_workers'], 2)
            self.assertEqual(result['unique_maps_across_workers'], 1)
            self.assertAlmostEqual(result['reward_lost_to_decay'], 0.04)
            self.assertAlmostEqual(result['reward_lost_to_cap'], 0.06)
            self.assertEqual(len(result['workers']), 2)
            self.assertEqual(result['maximum_geographical_progression']['name'], 'Viridian City')
            self.assertEqual(result['maximum_geographical_progression']['stage'], 2)
            self.assertTrue((root / 'exploration-protocol.json').is_file())
            recorder.writer.close()


if __name__ == '__main__':
    unittest.main()
