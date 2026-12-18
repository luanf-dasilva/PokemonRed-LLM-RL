import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from pokemon_game.curriculum_experiment import Recorder


class CallbackTests(unittest.TestCase):
    @patch('pokemon_game.controlled_scorecard.evaluate')
    @patch('pokemon_game.curriculum_experiment.save_training_checkpoint')
    def test_checkpoint_scorecards_follow_the_saved_policy(self, save, evaluate):
        evaluate.return_value = {'initial_state': {'map_id': 0}, 'initial_mode': 'overworld',
            'world_policy_transitions': 16, 'truncation_reason': 'environment_episode_limit', 'error': None}
        with tempfile.TemporaryDirectory() as d:
            output = Path(d)
            scorecard = {'max_steps': 16, 'lookups': {}, 'version': 'v', 'manifest_sha256': 'hash',
                'saves': {'initial': {'id': 'pallet', 'sha256': 'savehash', 'expected_map_id': 0,
                                       'expected_mode': 'overworld'}}}
            recorder = Recorder(output, Mock(), 'control', [('initial', object())], 300, 1, 0,
                                checkpoint_every=1, scorecard=scorecard)
            recorder.model = Mock()
            recorder._on_training_start()
            recorder.rollouts = 1
            recorder.num_timesteps = 4096
            recorder._on_rollout_start()
            recorder._on_training_end()
            rows = [json.loads(line) for line in (output / 'scorecard.jsonl').read_text().splitlines()]
            self.assertEqual([row['phase'] for row in rows], ['initial', 'checkpoint', 'final'])
            self.assertEqual(rows[1]['checkpoint'], 'ppo-rollout-0001.zip')
            self.assertEqual(rows[2]['checkpoint'], 'final_model.zip')
            self.assertEqual(rows[1]['timesteps'], 4096)
            save.assert_called_once()
            self.assertEqual(evaluate.call_count, 3)

    @patch('pokemon_game.controlled_scorecard.evaluate')
    def test_native_and_common_are_both_labeled_and_common_can_reuse_native(self, evaluate):
        evaluate.return_value = {'initial_state': {'map_id': 0}, 'initial_mode': 'overworld',
            'world_policy_transitions': 16, 'truncation_reason': None, 'error': None}
        with tempfile.TemporaryDirectory() as d:
            output = Path(d)
            scorecard = {'max_steps': 16, 'lookups': {}, 'version': 'v', 'manifest_sha256': 'hash',
                'common_enabled': True, 'common_envs': {},
                'saves': {'initial': {'id': 'pallet', 'sha256': 'savehash', 'expected_map_id': 0,
                                       'expected_mode': 'overworld'}}}
            recorder = Recorder(output, Mock(), 'control', [('initial', object())], 300, 1, 0, scorecard=scorecard)
            recorder.model = Mock()
            recorder.record_eval('initial')
            rows = [json.loads(line) for line in (output / 'scorecard.jsonl').read_text().splitlines()]
            self.assertEqual([r['evaluation_mode'] for r in rows], ['native', 'common'])
            self.assertTrue(rows[1]['reused_native_episode'])
            self.assertEqual(evaluate.call_count, 1)

    @patch('pokemon_game.controlled_scorecard.evaluate')
    def test_scorecard_error_is_recorded_and_aborts_training(self, evaluate):
        evaluate.return_value = {'initial_state': {'map_id': 0}, 'initial_mode': 'overworld',
            'world_policy_transitions': 2, 'truncation_reason': None, 'error': 'emulator error'}
        with tempfile.TemporaryDirectory() as d:
            output = Path(d)
            scorecard = {'max_steps': 16, 'lookups': {}, 'version': 'v', 'manifest_sha256': 'hash',
                'saves': {'initial': {'id': 'pallet', 'sha256': 'savehash', 'expected_map_id': 0,
                                       'expected_mode': 'overworld'}}}
            recorder = Recorder(output, Mock(), 'control', [('initial', object())], 300, 1, 0, scorecard=scorecard)
            recorder.model = Mock()
            with self.assertRaisesRegex(RuntimeError, 'Scorecard failed'):
                recorder.record_eval('initial')
            row = json.loads((output / 'scorecard.jsonl').read_text())
            self.assertEqual(row['error'], 'emulator error')


if __name__ == '__main__':
    unittest.main()
