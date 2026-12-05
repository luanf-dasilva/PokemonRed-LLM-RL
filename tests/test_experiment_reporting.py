import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from pokemon_game.experiment_status import inspect_run, last_complete_json_line, latest_checkpoint, service_status
from pokemon_game.milestone_analysis_v1 import analyze, validate_episodes


def write_json(path, value):
    path.write_text(json.dumps(value))


class ExperimentStatusTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        write_json(self.root / 'protocol.json', {'identity': 'abc', 'spec': {'target': 100}})

    def checkpoint(self, step, identity='abc', contents=b'model', expected=None):
        directory = self.root / 'checkpoints' / f'step-{step:09d}'
        directory.mkdir(parents=True)
        files = {}
        for name in ('model.zip', 'rng.pt', 'samplers.json'):
            (directory / name).write_bytes(contents)
            files[name] = expected or hashlib.sha256(contents).hexdigest()
        write_json(directory / 'manifest.json', {
            'version': 'l2-32w-checkpoint-v1', 'identity': identity, 'timesteps': step,
            'files': files,
        })
        return directory

    def test_progress_is_last_complete_record_not_restart_status(self):
        write_json(self.root / 'status.json', {'state': 'running', 'checkpoint_step': 10})
        (self.root / 'progress.jsonl').write_text(
            '{"timesteps": 20, "counts_segment": {"transitions": 10}}\n'
            '{"timesteps": 30, "counts_segment": {"transitions": 20}}\n'
            '{"timesteps": 40')
        self.checkpoint(20)
        report = inspect_run(self.root)
        self.assertEqual(report['recorded_restart_status']['checkpoint_step'], 10)
        self.assertEqual(report['latest_complete_rollout']['timesteps'], 30)
        self.assertEqual(report['latest_checkpoint']['step'], 20)
        self.assertEqual(report['latest_checkpoint']['integrity'], 'structural-only')
        self.assertEqual(report['progress_percent'], 30)
        self.assertEqual(report['service']['state'], 'not checked')

    def test_long_line_partial_append_and_missing_file(self):
        path = self.root / 'progress.jsonl'
        self.assertIsNone(last_complete_json_line(path))
        path.write_text(json.dumps({'blob': 'x' * 20000}) + '\n{"partial":')
        self.assertEqual(len(last_complete_json_line(path)['blob']), 20000)
        path.write_text('{"partial":')
        self.assertIsNone(last_complete_json_line(path))
        path.write_text('{bad}\n')
        with self.assertRaisesRegex(ValueError, 'Malformed completed'):
            last_complete_json_line(path)

    def test_incomplete_or_foreign_checkpoint_is_skipped(self):
        self.checkpoint(10)
        self.checkpoint(20, identity='another run')
        (self.root / 'checkpoints' / 'step-000000030').mkdir()
        (self.root / 'checkpoints' / 'step-000000040.tmp').mkdir()
        checkpoint, skipped = latest_checkpoint(self.root, 'abc')
        self.assertEqual(checkpoint['step'], 10)
        self.assertEqual(len(skipped), 2)

    def test_hash_verification_finds_corruption(self):
        self.checkpoint(10)
        self.checkpoint(20, expected='incorrect')
        checkpoint, skipped = latest_checkpoint(self.root, 'abc', verify_hashes=True)
        self.assertEqual(checkpoint['step'], 10)
        self.assertEqual(checkpoint['integrity'], 'sha256-verified')
        self.assertIn('hash mismatch', skipped[0]['reason'])

    def test_service_unavailable_is_not_reported_as_stopped(self):
        with patch('pokemon_game.experiment_status.subprocess.run', side_effect=OSError('no bus')):
            self.assertEqual(service_status('training.service')['state'], 'unavailable')
        with self.assertRaises(ValueError):
            service_status('../bad.service')


class EvaluationValidationTests(unittest.TestCase):
    def setUp(self):
        self.spec = {'snapshots': [{'id': 'a'}], 'conditions': ['null', 'existing'],
                     'action_modes': ['deterministic', 'stochastic:2'], 'horizons': [300, 1000],
                     'policy_timesteps': 42, 'limitations': []}
        self.row = {'state_id': 'a', 'condition': 'null', 'mode': 'deterministic', 'seed': 0,
                    'boundaries': [{'horizon': 300}, {'horizon': 1000}]}

    def test_partial_evaluation_reports_missing_combinations(self):
        self.assertEqual(validate_episodes(self.spec, [self.row]), (4, 3))

    def test_duplicates_cannot_be_mistaken_for_completed_runs(self):
        with self.assertRaisesRegex(ValueError, 'Duplicate evaluation episode'):
            validate_episodes(self.spec, [self.row, self.row])

    def test_wrong_seed_or_horizon_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'outside frozen protocol'):
            validate_episodes(self.spec, [{**self.row, 'seed': 2}])
        with self.assertRaisesRegex(ValueError, 'horizons differ'):
            validate_episodes(self.spec, [{**self.row, 'boundaries': [{'horizon': 300}]}])

    def test_duplicate_protocol_combinations_are_rejected(self):
        with self.assertRaisesRegex(ValueError, 'Duplicate evaluation combinations'):
            validate_episodes({**self.spec, 'conditions': ['null', 'null']}, [])

    def test_incomplete_tail_never_reports_complete(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            spec = {**self.spec, 'snapshots': [], 'conditions': []}
            write_json(root / 'protocol.json', spec)
            (root / 'episodes.jsonl').write_text('{"incomplete":')
            result = analyze(root)
            self.assertFalse(result['complete'])
            self.assertTrue(result['incomplete_last_line_ignored'])

    def test_malformed_complete_row_fails_loudly(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            write_json(root / 'protocol.json', self.spec)
            (root / 'episodes.jsonl').write_text('{bad}\n')
            with self.assertRaisesRegex(ValueError, 'Malformed complete episode'):
                analyze(root)


if __name__ == '__main__':
    unittest.main()
