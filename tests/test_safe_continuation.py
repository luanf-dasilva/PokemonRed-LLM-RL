import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from pokemon_game.resume_curriculum import restore_archive, run


class SafeContinuationTests(unittest.TestCase):
    def test_restores_last_archive_no_later_than_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            original = root / 'original'
            (original / 'archive').mkdir(parents=True)
            rows = []
            for rollout in (5, 10):
                states = {}
                for role in ('best', 'worst'):
                    data = f'{role}-{rollout}'.encode()
                    filename = f'{role}-{rollout}.state'
                    (original / 'archive' / filename).write_bytes(data)
                    states[role] = {'filename': filename, 'sha256': hashlib.sha256(data).hexdigest()}
                rows.append({'rollout': rollout, 'published': {'rollout': rollout, 'states': states}})
            (original / 'training.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))
            result = restore_archive(original, root / 'restored', 7)
            self.assertEqual(result['rollout'], 5)
            self.assertEqual((root / 'restored' / 'best-5.state').read_bytes(), b'best-5')
            self.assertFalse((root / 'restored' / 'best-10.state').exists())
            (original / 'archive' / 'best-5.state').write_bytes(b'corrupt')
            with self.assertRaises(ValueError):
                restore_archive(original, root / 'bad', 7)

    def test_continuation_uses_saved_step_count_and_remaining_budget(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            original = root / 'original'
            (original / 'archive').mkdir(parents=True)
            rom, start = root / 'rom', root / 'start'
            rom.write_bytes(b'rom')
            start.write_bytes(b'start')
            checksum = lambda data: hashlib.sha256(data).hexdigest()
            protocol = {'condition': 'adaptive', 'goal_map_id': None, 'battle_handoff': 'first move',
                        'rom_sha256': checksum(b'rom'), 'initial_sha256': checksum(b'start'),
                        'workers': 4, 'rollout_steps': 2, 'episode_limit': 10, 'base_rewards': {}}
            (original / 'protocol.json').write_text(json.dumps(protocol))
            checkpoint = original / 'ppo-rollout-0001.zip'
            checkpoint.write_bytes(b'checkpoint')
            states = {}
            for role in ('best', 'worst'):
                data = role.encode()
                filename = f'{role}.state'
                (original / 'archive' / filename).write_bytes(data)
                states[role] = {'filename': filename, 'sha256': checksum(data)}
            row = {'rollout': 1, 'published': {'rollout': 1, 'states': states}}
            (original / 'training.jsonl').write_text(json.dumps(row) + '\n')

            class Model:
                num_timesteps = 8
                n_steps = 2
                batch_size = 4
                def learn(self, total_timesteps, callback, reset_num_timesteps):
                    self.budget, self.reset_count = total_timesteps, reset_num_timesteps
                    self.num_timesteps += total_timesteps
                def save(self, path): pass
            class Env:
                def close(self): pass
            model = Model()
            args = SimpleNamespace(original=original, checkpoint=checkpoint, output=root / 'resume',
                                   start_state=start, rom=rom, eval_state=[], workers=4,
                                   checkpoint_every=1, eval_every=1, target_timesteps=16)
            with patch('pokemon_game.resume_curriculum.PPO.load', return_value=model) as load, \
                 patch('pokemon_game.resume_curriculum.SubprocVecEnv', return_value=Env()), \
                 patch('pokemon_game.resume_curriculum.make_env', return_value=lambda: Env()), \
                 patch('pokemon_game.resume_curriculum.os.chdir'):
                run(args)
            self.assertEqual(load.call_count, 2)
            self.assertTrue(load.call_args.kwargs['force_reset'])
            self.assertEqual(load.call_args.kwargs['env'].__class__, Env)
            self.assertEqual(model.budget, 8)
            self.assertFalse(model.reset_count)
            self.assertEqual(json.loads((root / 'resume' / 'complete.json').read_text())['timesteps'], 16)
            self.assertEqual(json.loads((original / 'training.jsonl').read_text())['rollout'], 1)


if __name__ == '__main__':
    unittest.main()
