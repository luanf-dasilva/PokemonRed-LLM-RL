import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

MODULE = Path(__file__).resolve().parents[1] / 'pokemon_game/interim_comparison_5m.py'
spec = importlib.util.spec_from_file_location('interim_comparison_5m', MODULE)
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)


class CurrentCheckpointTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.run_id = 'B3-seed-0'
        self.manifest = {'rom_sha256': 'rom', 'states': [{'id': 'original', 'sha256': 'save'}]}
        self.registry = {'inputs': {'state_manifest_sha256': 'manifest'},
                         'source_sha256': {'pokemon_game/common_scorecard_v4.py': 'source'},
                         'evaluation': {'horizons': [300], 'stochastic_seeds': [0, 1, 2, 3, 4]},
                         'runs': {self.run_id: {'condition': 'B3', 'seed': 0, 'timesteps': 200,
                                                'checkpoint': '/old/location/step-000000200'}}}
        self.write_checkpoint(100, b'old')
        self.write_checkpoint(200, b'current')

    def write_checkpoint(self, step, model):
        name = f'step-{step:09d}'
        base = self.root/'runs'/self.run_id
        ck = base/'checkpoints'/name
        ev = base/'evaluations'/name
        ck.mkdir(parents=True)
        ev.mkdir(parents=True)
        digest = hashlib.sha256(model).hexdigest()
        (ck/'model.zip').write_bytes(model)
        (ck/'manifest.json').write_text(json.dumps({'run_id': self.run_id, 'condition': 'B3', 'seed': 0,
                                                    'timesteps': step, 'files': {'model.zip': digest}}))
        rows = [{'save_id':'original', 'save_sha256':'save', 'horizon':300, 'policy_mode':mode,
                 'evaluation_seed':seed, 'error':None} for mode, seed in [('deterministic', 0)] + [('stochastic', i) for i in range(5)]]
        card = {'version':'common-scorecard-v4.1', 'checkpoint_sha256':digest, 'condition':'B3',
                'training_seed':0, 'training_transitions':step, 'state_manifest_sha256':'manifest',
                'rom_sha256':'rom', 'source_sha256':{'pokemon_game/common_scorecard_v4.py':'source'}, 'results':rows}
        (ev/'scorecard.json').write_text(json.dumps(card))
        return ev/'scorecard.json'

    def load(self):
        return report.load_scorecard(self.root, self.registry, self.run_id, self.manifest)

    def test_restart_uses_registry_checkpoint_even_if_progress_is_ahead(self):
        self.registry['runs'][self.run_id]['checkpoint'] = '/old/location/step-000000100'
        self.registry['runs'][self.run_id]['timesteps'] = 999
        step, card, _ = self.load()
        self.assertEqual(step, 100)
        self.assertEqual(card['checkpoint_sha256'], hashlib.sha256(b'old').hexdigest())

    def test_no_fallback_when_current_evaluation_missing(self):
        (self.root/'runs'/self.run_id/'evaluations/step-000000200/scorecard.json').unlink()
        with self.assertRaisesRegex(ValueError, 'no completed scorecard'):
            self.load()

    def test_superseded_scorecard_at_same_step_is_rejected(self):
        path = self.root/'runs'/self.run_id/'evaluations/step-000000200/scorecard.json'
        data = json.loads(path.read_text())
        data['checkpoint_sha256'] = hashlib.sha256(b'old').hexdigest()
        path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, 'does not match'):
            self.load()

    def test_incomplete_duplicate_and_error_rows_are_rejected(self):
        path = self.root/'runs'/self.run_id/'evaluations/step-000000200/scorecard.json'
        original = json.loads(path.read_text())
        for mutation in ('missing', 'duplicate', 'error'):
            data = json.loads(json.dumps(original))
            if mutation == 'missing': data['results'].pop()
            if mutation == 'duplicate': data['results'][-1] = data['results'][0]
            if mutation == 'error': data['results'][0]['error'] = 'failure'
            path.write_text(json.dumps(data))
            with self.subTest(mutation=mutation), self.assertRaises(ValueError): self.load()

    def test_valid_current_scorecard(self):
        self.assertEqual(self.load()[0], 200)


if __name__ == '__main__':
    unittest.main()
