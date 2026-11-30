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
