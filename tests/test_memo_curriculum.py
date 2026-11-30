import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from pokemon_game.memo_curriculum import PlannedGoal, PlanController, validate_plan, make_env, PlannedRecorder, ROOT
from pokemon_game.state_encoder import MAP_ID, load_lookups
from pokemon_game.emulator_simulator import BATTLE_FLAG
from pokemon_game.wait_for_memo_run import sanity_gate


class FakeGame(gym.Env):
    def __init__(self):
        self.observation_space = spaces.Dict({'image': spaces.Box(0, 255, (1,), dtype=np.uint8)})
        self.action_space = spaces.Discrete(2)
        self.pyboy = self
        self.memory = bytearray(65536)

    def reset(self, **kwargs):
        self.memory[MAP_ID] = 0
        return {'image': np.array([0], dtype=np.uint8)}, {}

    def step(self, action):
        self.memory[MAP_ID] = action
        return {'image': np.array([0], dtype=np.uint8)}, 1.0, False, False, {}


def plan(target='VIRIDIAN_CITY'):
    return {'schema_valid': True, 'citation_ids_valid': True, 'evidence_present': True,
            'goal': {'goal_type': 'REACH_LOCATION', 'target': target}}


class CurriculumTests(unittest.TestCase):
    def test_planned_goal_stays_fixed_until_reset_and_rewards_success(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'goal.json'
            path.write_text(json.dumps({'goal_map_id': 1}))
            env = PlannedGoal(FakeGame(), path, {}, 5.0)
            obs, _ = env.reset()
            self.assertEqual(np.argmax(obs['goal_map']), 1)
            path.write_text(json.dumps({'goal_map_id': 2}))
            obs, reward, terminated, truncated, info = env.step(1)
            self.assertEqual((reward, terminated, truncated), (6.0, True, False))
            self.assertTrue(info['goal_reached'])
            self.assertEqual(np.argmax(obs['goal_map']), 1)
            obs, _ = env.reset()
            self.assertEqual(np.argmax(obs['goal_map']), 2)

    def test_goal_requires_outside_battle(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'goal.json'
            path.write_text('{"goal_map_id": 1}')
            env = PlannedGoal(FakeGame(), path, {}, 5)
            env.reset()
            env.unwrapped.memory[BATTLE_FLAG] = 1
            _, reward, terminated, _, info = env.step(1)
            self.assertEqual(reward, 1)
            self.assertFalse(terminated)
            self.assertFalse(info['goal_reached'])

    def test_reject_invalid_plan_and_retain_previous_goal(self):
        lookups = {'maps': {'PALLET_TOWN': {'id': 0}, 'VIRIDIAN_CITY': {'id': 1}}}
        self.assertEqual(validate_plan(plan(), lookups, 0, 2), 1)
        with self.assertRaises(ValueError):
            validate_plan(plan(), lookups, 0, 1)
        bad = {**plan(), 'citation_ids_valid': False}
        class Planner:
            def generate(self, state, objective):
                return bad
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)
            (path / 'current-goal.json').write_text('{"goal_map_id": 42}')
            controller = PlanController(Planner(), 'objective', lookups, 0, path)
            self.assertFalse(controller.update({'map_id': 0}, 10))
            self.assertEqual(json.loads((path / 'current-goal.json').read_text())['goal_map_id'], 42)
            self.assertFalse(json.loads((path / 'planner.jsonl').read_text())['accepted'])

    def test_sanity_gate_rejects_hallucinations_and_requires_multiple_correct_topics(self):
        def comparison(answers):
            return {'cases': [{'id': key, 'memory_answer': value} for key, value in answers.items()]}
        good = {'Q01': 'Choose a Pokémon in Oak’s lab.',
                'Q02': 'Deliver the parcel to Professor Oak.',
                'Q05': 'Heal Pokémon at a Pokémon Center.',
                'Q08': 'Continue north to Route 2.'}
        self.assertTrue(sanity_gate(comparison(good))['passed'])
        bad = {**good, 'Q02': 'Pick up a new Pokémon at a center.',
               'Q05': 'Press A to restore health.'}
        self.assertFalse(sanity_gate(comparison(bad))['passed'])

    def test_real_emulator_ppo_goal_flow_and_replanning(self):
        from stable_baselines3 import PPO
        from stable_baselines3.common.vec_env import SubprocVecEnv
        from pokemon_game.adaptive_curriculum import SnapshotArchive, role_for_worker
        import time
        import torch
        rom = ROOT / 'PokemonRed.gb'
        start = ROOT / 'pokemon_game/data/cache-benchmark-20261127/pallet-post-starter.state'
        if not rom.exists() or not start.exists():
            self.skipTest('Local ROM and prepared save are required')
        lookups = load_lookups(ROOT / 'pokemon_rag/data/pret-pokered/processed/lookups.json')
        class Planner:
            def generate(self, state, objective):
                return plan()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive = SnapshotArchive(root / 'archive', overworld_only=True)
            controller = PlanController(Planner(), 'objective', lookups, 0, root)
            self.assertTrue(controller.update({'map_id': 0}, 0))
            config = {'headless': True, 'save_final_state': False, 'early_stop': False, 'action_freq': 24,
                'init_state': str(start), 'max_steps': 30, 'print_rewards': False, 'save_video': False,
                'fast_video': True, 'session_path': root / 'sessions', 'gb_path': str(rom), 'debug': False,
                'reward_scale': 0.5, 'explore_weight': 0,
                'rewards': {'level': True, 'opponent_level': True, 'death_penalty': True}}
            config['session_path'].mkdir()
            old = os.getcwd()
            sys.path.insert(0, str(ROOT / 'v2'))
            env = None
            try:
                os.chdir(ROOT / 'v2')
                env = SubprocVecEnv([make_env(config, archive.directory, role_for_worker(i, 4),
                    root / 'current-goal.json', lookups, 5.0) for i in range(4)], start_method='forkserver')
                torch.set_num_threads(1)
                model = PPO('MultiInputPolicy', env, n_steps=4, batch_size=16, n_epochs=1, device='cpu')
                callback = PlannedRecorder(root, archive, 'adaptive', [], 30, 999, time.perf_counter(),
                    planner=controller, plan_interval=1)
                model.learn(total_timesteps=32, callback=callback)
                self.assertEqual(model.num_timesteps, 32)
                self.assertEqual(len((root / 'goals.jsonl').read_text().splitlines()), 2)
                plans = [json.loads(row) for row in (root / 'planner.jsonl').read_text().splitlines()]
                self.assertEqual(len(plans), 2)
                self.assertTrue(plans[-1]['accepted'])
                class BadPlanner:
                    def generate(self, state, objective):
                        return {**plan(), 'citation_ids_valid': False}
                controller.planner = BadPlanner()
                failed = PlannedRecorder(root, archive, 'adaptive', [], 30, 999, time.perf_counter(),
                    planner=controller, plan_interval=1, max_plan_failures=1)
                model.learn(total_timesteps=32, callback=failed)
                self.assertEqual(model.num_timesteps, 20)
                self.assertEqual(failed.stop_reason, '1 consecutive planner failures')
            finally:
                if env is not None:
                    env.close()
                os.chdir(old)


if __name__ == '__main__':
    unittest.main()
