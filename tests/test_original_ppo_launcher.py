import importlib.util
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[1] / 'research/original_ppo/baseline.py'
spec = importlib.util.spec_from_file_location('original_ppo_baseline', SCRIPT)
baseline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(baseline)


class OriginalLauncherTests(unittest.TestCase):
    def test_prepare_pins_original_and_detects_changed_source(self):
        with tempfile.TemporaryDirectory() as directory:
            bundle = Path(directory) / 'bundle'
            protocol = baseline.prepare(bundle)
            self.assertEqual(protocol['upstream_commit'], baseline.UPSTREAM)
            self.assertEqual(protocol['actual_transitions'], 8 * 2560 * 49)
            self.assertEqual(baseline.validate(bundle), protocol)
            (bundle / 'upstream-v2/events.json').write_text('{}')
            with self.assertRaises(ValueError):
                baseline.validate(bundle)

    def test_50m_budget_rounds_to_original_rollouts(self):
        with tempfile.TemporaryDirectory() as directory:
            bundle = Path(directory) / 'bundle'
            protocol = baseline.prepare(bundle, 50000000)
            self.assertEqual(protocol['actual_transitions'], 50012160)
            self.assertEqual(protocol['actual_transitions'], 2442 * 8 * 2560)
            self.assertEqual(baseline.validate(bundle), protocol)

    def test_32_worker_gpu_budget_is_explicit(self):
        with tempfile.TemporaryDirectory() as directory:
            bundle = Path(directory) / 'bundle'
            protocol = baseline.prepare(bundle, 50000000, 32, 'cuda')
            self.assertEqual(protocol['workers'], 32)
            self.assertEqual(protocol['device'], 'cuda')
            self.assertEqual(protocol['actual_transitions'], 50053120)
            self.assertEqual(protocol['actual_transitions'], 611 * 32 * 2560)
            self.assertEqual(baseline.validate(bundle), protocol)
            with self.assertRaises(ValueError):
                baseline.prepare(Path(directory) / 'invalid', 100, 0, 'cuda')

    def test_resume_budget_preserves_cumulative_timestep_semantics(self):
        import gymnasium as gym
        import torch
        from stable_baselines3 import PPO
        from stable_baselines3.common.vec_env import DummyVecEnv
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as directory:
            env = DummyVecEnv([lambda: gym.make('CartPole-v1')])
            model = PPO('MlpPolicy', env, n_steps=8, batch_size=8, n_epochs=1, device='cpu', seed=0)
            model.learn(total_timesteps=16)
            path = Path(directory) / 'checkpoint.zip'
            model.save(path)
            saved_weights = {key: value.clone() for key, value in model.policy.state_dict().items()}
            resumed = PPO.load(path, env=env, device='cpu', force_reset=True)
            self.assertEqual(resumed.num_timesteps, 16)
            self.assertTrue(resumed.policy.optimizer.state)
            for key, value in resumed.policy.state_dict().items():
                self.assertTrue(torch.equal(saved_weights[key], value), key)
            remaining = baseline.remaining_budget(32, resumed.num_timesteps, 1, 8)
            resumed.learn(total_timesteps=remaining, reset_num_timesteps=False)
            self.assertEqual(resumed.num_timesteps, 32)
            env.close()
        with self.assertRaises(ValueError):
            baseline.remaining_budget(32, 17, 1, 8)
        with self.assertRaises(ValueError):
            baseline.remaining_budget(16, 16, 1, 8)

    def test_restart_accepts_only_complete_checkpoint_with_matching_metadata(self):
        import gymnasium as gym
        import torch
        from stable_baselines3 import PPO
        from stable_baselines3.common.vec_env import DummyVecEnv
        from research.original_ppo import restart_after_checkpoint as restart
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as directory:
            env = DummyVecEnv([lambda: gym.make('CartPole-v1')])
            model = PPO('MlpPolicy', env, n_steps=8, batch_size=8, n_epochs=1, device='cpu', seed=0)
            model.learn(total_timesteps=8)
            model.num_timesteps = 80
            checkpoint = Path(directory) / 'checkpoint.zip'
            model.save(checkpoint)
            info = restart.checkpoint_info(checkpoint, {'workers': 1, 'n_steps': 8})
            self.assertEqual(info['timesteps'], 80)
            self.assertEqual(info['sha256'], baseline.sha(checkpoint))
            with self.assertRaises(ValueError):
                restart.checkpoint_info(checkpoint, {'workers': 2, 'n_steps': 8})
            env.close()

    def test_queue_fails_closed_if_existing_smoke_failed(self):
        with tempfile.TemporaryDirectory() as directory:
            bundle = Path(directory) / 'bundle'
            baseline.prepare(bundle)
            prior = Path(directory) / 'prior.json'
            prior.write_text(json.dumps({'stage': 'smoke_failed'}))
            with patch.object(baseline.subprocess, 'call') as launch:
                self.assertEqual(baseline.queue(bundle, prior, Path('/tmp/unused')), 1)
                launch.assert_not_called()
            self.assertEqual(json.loads((bundle / 'status.json').read_text())['stage'], 'blocked_by_existing_job')

    def test_intentional_teacher_stop_only_unblocks_when_enabled(self):
        with tempfile.TemporaryDirectory() as directory:
            bundle = Path(directory) / 'bundle'
            baseline.prepare(bundle)
            prior = Path(directory) / 'stop.json'
            prior.write_text(json.dumps({'stage': 'teacher_intentionally_stopped'}))
            with patch.object(baseline.time, 'sleep', side_effect=TimeoutError), patch.object(baseline.subprocess, 'call') as no_launch:
                with self.assertRaises(TimeoutError):
                    baseline.queue(bundle, prior, Path('/tmp/supervisor'))
                no_launch.assert_not_called()
            launches = []
            def fake_call(command, **kwargs):
                stage = 'smoke' if '--smoke' in command else 'run'
                launches.append(stage)
                (bundle / stage).mkdir()
                (bundle / stage / 'complete.json').write_text(json.dumps({'timesteps': 128 if stage == 'smoke' else 1003520}))
                return 0
            with patch.object(baseline.subprocess, 'call', side_effect=fake_call):
                self.assertEqual(baseline.queue(bundle, prior, Path('/tmp/supervisor'), True), 0)
            self.assertEqual(launches, ['smoke', 'run'])

    def test_queue_runs_smoke_before_full_and_verifies_completion(self):
        with tempfile.TemporaryDirectory() as directory:
            bundle = Path(directory) / 'bundle'
            baseline.prepare(bundle)
            prior = Path(directory) / 'prior.json'
            prior.write_text(json.dumps({'stage': 'smoke_complete'}))
            launches = []
            def fake_call(command, **kwargs):
                stage = 'smoke' if '--smoke' in command else 'run'
                launches.append(stage)
                (bundle / stage).mkdir()
                (bundle / stage / 'complete.json').write_text(json.dumps({'timesteps': 128 if stage == 'smoke' else 1003520}))
                return 0
            with patch.object(baseline.subprocess, 'call', side_effect=fake_call):
                self.assertEqual(baseline.queue(bundle, prior, Path('/tmp/supervisor')), 0)
            self.assertEqual(launches, ['smoke', 'run'])
            self.assertEqual(json.loads((bundle / 'status.json').read_text())['stage'], 'complete')


if __name__ == '__main__':
    unittest.main()
