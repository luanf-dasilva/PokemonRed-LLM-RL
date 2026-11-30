import json
import hashlib
import unittest

from pokemon_game.controlled_matrix import command_for
from pokemon_game.curriculum_experiment import ROOT


class ControlledMatrixTests(unittest.TestCase):
    def test_all_eight_commands_represent_selected_factors(self):
        manifest = json.loads((ROOT / 'research/controlled_experiments/ppo-matrix-v1.json').read_text())
        self.assertEqual(manifest['training']['total_transitions'], 8 * 512 * 245)
        for path, expected in manifest['candidate_environment_sha256'].items():
            self.assertEqual(hashlib.sha256((ROOT / path).read_bytes()).hexdigest(), expected, path)
        for condition in manifest['conditions']:
            command = command_for(manifest, condition['id'], '/tmp/example-output')
            self.assertEqual('--battle-handoff' in command, condition['wild_battle_handoff'])
            self.assertEqual('--reward-features' in command, condition['reward_package'])
            self.assertEqual('--teacher-initialize' in command, condition['teacher_initialization'])
            self.assertEqual('--teacher-no-imitation' in command,
                             condition['teacher_initialization'] and not condition['teacher_distillation'])
            self.assertEqual('--teacher-interval' in command, condition['teacher_distillation'])
            smoke = command_for(manifest, condition['id'], '/tmp/smoke-output', smoke=True)
            self.assertEqual(smoke[smoke.index('--rollouts') + 1], '4')
            self.assertEqual(smoke[smoke.index('--scorecard-max-steps') + 1], '16')
            if condition['teacher_distillation']:
                self.assertEqual(smoke[smoke.index('--teacher-interval') + 1], '1')
        conditions = {row['id']: row for row in manifest['conditions']}
        self.assertNotEqual(conditions['B3']['coordinate_explore_weight'], conditions['B4']['coordinate_explore_weight'])


if __name__ == '__main__':
    unittest.main()
