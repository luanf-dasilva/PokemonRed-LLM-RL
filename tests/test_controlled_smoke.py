import json
import tempfile
import unittest
from pathlib import Path

from pokemon_game.controlled_smoke import validate_condition


class ControlledSmokeTests(unittest.TestCase):
    def test_distillation_condition_requires_actual_teacher_update(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'complete.json').write_text(json.dumps({'timesteps': 16384}))
            (root / 'protocol.json').write_text(json.dumps({'total_timesteps': 16384, 'condition': 'adaptive',
                'battle_handoff': 'wild', 'reward_features': 'features',
                'teacher': {'initialize_policy_weights': True, 'imitation_enabled': True}}))
            phases = [('initial', 0, None), ('checkpoint', 1, 'ppo-rollout-0001.zip'),
                      ('checkpoint', 2, 'ppo-rollout-0002.zip'), ('checkpoint', 3, 'ppo-rollout-0003.zip'),
                      ('final', 4, 'final_model.zip')]
            rows = [{'save_id': save, 'version': 'controlled-scorecard-v3', 'error': None, 'evaluation_mode': mode,
                     'phase': phase, 'completed_rollouts': rollout, 'checkpoint': checkpoint}
                    for save in ('original', 'oaks_lab', 'pallet_post_starter')
                    for phase, rollout, checkpoint in phases for mode in ('native', 'common')]
            (root / 'scorecard.jsonl').write_text(''.join(json.dumps(x) + '\n' for x in rows))
            for name in ('ppo-rollout-0001.zip', 'ppo-rollout-0002.zip', 'ppo-rollout-0003.zip', 'final_model.zip'):
                (root / name).touch()
            with self.assertRaisesRegex(ValueError, 'distillation'):
                validate_condition(root, 'B6')
            (root / 'teacher_updates.jsonl').write_text('{"rollout": 1}\n')
            (root / 'final_model.teacher.pt').touch()
            self.assertEqual(validate_condition(root, 'B6')['teacher_updates'], 1)


if __name__ == '__main__':
    unittest.main()
