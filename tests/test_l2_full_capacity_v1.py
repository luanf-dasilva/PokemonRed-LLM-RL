import json
from pathlib import Path
import tempfile
import unittest

from pokemon_game.l2_full_capacity_v1 import WORKERS, save_checkpoint, validate_checkpoint


class FakeModel:
    num_timesteps = 163840
    def save(self, path):
        Path(path).write_bytes(b'policy and optimizer')


class FakeEnv:
    def env_method(self, name):
        assert name == 'export_sampler'
        return [{'worker_id': i, 'episodes': 0, 'rng': {}} for i in range(WORKERS)]


class FullCapacityCheckpointTests(unittest.TestCase):
    def test_checkpoint_roundtrip_and_corruption_detection(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'checkpoints').mkdir()
            save_checkpoint(FakeModel(), FakeEnv(), root, 'run-id')
            path = root / 'checkpoints/step-000163840'
            self.assertEqual(validate_checkpoint(path, 'run-id')['timesteps'], 163840)
            self.assertEqual(len(json.loads((path / 'samplers.json').read_text())), 32)
            (path / 'model.zip').write_bytes(b'corrupt')
            with self.assertRaises(ValueError):
                validate_checkpoint(path, 'run-id')

    def test_rejects_wrong_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'checkpoints').mkdir()
            save_checkpoint(FakeModel(), FakeEnv(), root, 'run-id')
            with self.assertRaises(ValueError):
                validate_checkpoint(root / 'checkpoints/step-000163840', 'other')


if __name__ == '__main__':
    unittest.main()
