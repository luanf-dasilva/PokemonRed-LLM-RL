import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pokemon_game import matched_comparison_plan as plan
from pokemon_game import matched_upstream


class MatchedComparisonPlanTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.matrix = json.loads(plan.MATRIX.read_text())
        cls.original = json.loads((plan.ROOT / 'research/controlled_experiments/ppo-matrix-v1.json').read_text())

    def test_only_intended_training_settings_changed(self):
        current, previous = copy.deepcopy(self.matrix), copy.deepcopy(self.original)
        for key in ('version', 'status', 'decision', 'limitations'):
            current.pop(key)
            previous.pop(key)
        for key in ('rollouts', 'total_transitions', 'max_episode_steps', 'checkpoint_every_rollouts'):
            current['training'].pop(key)
            previous['training'].pop(key)
        current['common'].pop('evaluation_frequency_rollouts')
        previous['common'].pop('evaluation_frequency_rollouts')
        for key in ('maximum_training_transitions', 'checkpoints'):
            current['stop_resume_policy'].pop(key)
            previous['stop_resume_policy'].pop(key)
        self.assertEqual(current, previous)

    def test_all_commands_have_matched_budget_and_condition(self):
        cmds = plan.commands(self.matrix, '/tmp/example-comparison')
        self.assertEqual(set(cmds), set(plan.CONDITIONS))
        for name, cmd in cmds.items():
            if name == 'E0':
                self.assertIn('pokemon_game.matched_upstream', cmd)
                continue
            def value(flag):
                return cmd[cmd.index(flag) + 1]
            self.assertEqual(value('--workers'), '8', name)
            self.assertEqual(value('--n-steps'), '512', name)
            self.assertEqual(value('--rollouts'), '4883', name)
            self.assertEqual(value('--max-steps'), '5000', name)
            self.assertEqual(value('--seed'), '0', name)
            self.assertEqual(value('--checkpoint-every'), '100', name)
            self.assertEqual(value('--eval-every'), '100', name)
            self.assertEqual(value('--start-state'), 'pokemon_game/data/cache-benchmark-20261127/pallet-post-starter.state', name)
            self.assertIn('--scorecard-common', cmd)
            self.assertEqual(value('--output'), f'/tmp/example-comparison/{name}')
            if name.startswith('E'):
                self.assertEqual(value('--exploration-condition'), name)
                self.assertIn('pokemon_game.exploration_experiment_v2', cmd)
        self.assertEqual(8 * 512 * 4883, 20000768)
        self.assertIn('--teacher-initialize', cmds['B5'])
        self.assertIn('--teacher-no-imitation', cmds['B5'])
        self.assertIn('--teacher-initialize', cmds['B6'])
        self.assertNotIn('--teacher-initialize', cmds['B7'])

    def test_upstream_spec_uses_same_settings_and_validates_save(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'save.state').write_bytes(b'save')
            state = {'id': self.matrix['training']['training_start'], 'path': 'save.state',
                     'sha256': matched_upstream.baseline.sha(root / 'save.state')}
            spec = {'differences_from_upstream_launcher': []}
            with patch.object(matched_upstream.baseline, 'ROOT', root):
                matched_upstream.matched_spec(spec, self.matrix, state)
                self.assertEqual(spec['actual_transitions'], 20000768)
                self.assertEqual(spec['episode_limit'], 5000)
                self.assertEqual((spec['workers'], spec['n_steps']), (8, 512))
                self.assertEqual(spec['device'], 'cpu')
                self.assertEqual(spec['start_state_sha256'], state['sha256'])
                state['sha256'] = 'invalid'
                with self.assertRaisesRegex(ValueError, 'hash mismatch'):
                    matched_upstream.matched_spec(spec, self.matrix, state)


if __name__ == '__main__':
    unittest.main()
