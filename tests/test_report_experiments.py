import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pokemon_game.report_experiments import MATRIX, REPORT, STATES, compare, make_plan, read_json
from pokemon_game.report_results import summarize
from pokemon_game.report_experiments import digest


class ReportExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report, cls.matrix, cls.states = map(read_json, (REPORT, MATRIX, STATES))

    @patch('pokemon_game.report_experiments.preflight', return_value={})
    def test_controlled_commands_and_budgets(self, _preflight):
        expected = {'smoke': 16384, 'screening': 1003520, 'main': 5001216,
                    'extended': 10002432, 'final': 50003968}
        for stage, total in expected.items():
            plan = make_plan(self.report, self.matrix, self.states, 'B', ['B5', 'B6', 'B7'], stage, [0, 1], Path('/tmp/report-example'))
            self.assertFalse(plan['launches_processes'])
            self.assertEqual(len(plan['plans']), 6)
            for item in plan['plans']:
                self.assertEqual(item['actual_transitions'], total)
                cmd = item['argv']
                self.assertEqual(cmd[cmd.index('--seed') + 1], str(item['seed']))
                self.assertEqual('--teacher-initialize' in cmd, item['requested_group'] != 'B7')
                self.assertEqual('--teacher-interval' in cmd, item['requested_group'] != 'B5')
                if stage not in ('smoke', 'screening'):
                    self.assertIn('protocol_warning', item)

    @patch('pokemon_game.report_experiments.preflight', return_value={})
    def test_report_proxies_are_opt_in_and_blocked_groups_remain_blocked(self, _preflight):
        groups = ['G0', 'G5', 'G6', 'G7', 'G10', 'G11']
        blocked = make_plan(self.report, self.matrix, self.states, 'G', groups, 'smoke', [0], Path('/tmp/r'))
        self.assertTrue(all(x['status'] == 'blocked' for x in blocked['plans']))
        plan = make_plan(self.report, self.matrix, self.states, 'G', groups, 'smoke', [0], Path('/tmp/r'), True)
        self.assertEqual([x.get('controlled_condition') for x in plan['plans']], ['B0', 'B5', 'B6', None, None, None])
        self.assertIn('not the named G group', plan['plans'][0]['interpretation'])
        self.assertTrue(all(x['status'] == 'blocked' for x in plan['plans'][3:]))
        with self.assertRaises(ValueError):
            make_plan(self.report, self.matrix, self.states, 'G', ['G8'], 'smoke', [0], Path('/tmp/r'))
        with self.assertRaises(ValueError):
            make_plan(self.report, self.matrix, self.states, 'B', ['B0'], 'smoke', [0, 0], Path('/tmp/r'))

    def test_comparison_requires_matched_initialization_and_known_rewards(self):
        contrasts = {tuple(x['groups']): x for x in compare(self.report)}
        self.assertEqual(contrasts['G5', 'G6']['changed_factors'], {'imitation': [False, True]})
        self.assertTrue(contrasts['G5', 'G6']['single_factor_as_proposed'])
        self.assertIn('rewards', contrasts['G10', 'G4']['unspecified_factors'])
        self.assertFalse(contrasts['G10', 'G4']['single_factor_as_proposed'])


class ReportResultsTests(unittest.TestCase):
    def test_summary_requires_complete_matched_common_scorecards(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            states = {'states': [{'id': 'first', 'sha256': 'abc'}]}
            state_path = root / 'states.json'
            state_path.write_text(json.dumps(states))
            hash_value = digest(state_path)
            protocol = {'seed': 1, 'total_timesteps': 100, 'scorecard': {'common_enabled': True, 'manifest_sha256': hash_value}}
            complete = {'timesteps': 100, 'wall_seconds': 12}
            score = {'phase': 'final', 'evaluation_mode': 'common', 'save_id': 'first', 'save_sha256': 'abc',
                     'manifest_sha256': hash_value, 'timesteps': 100, 'checkpoint': 'final_model.zip', 'error': None,
                     'battle_records': [{'handoff_outcome': 'ended', 'verified_victory': None}],
                     'verified_story_milestones': [], 'badge_count_delta': 0, 'visited_map_ids': [1, 2],
                     'party_experience_deltas': [5], 'battle_outcome_counts': {'ended': 1},
                     'world_policy_transitions': 20, 'accounted_emulator_frames': 500,
                     'truncated': False, 'truncation_reason': None}
            for name, item in [('protocol.json', protocol), ('complete.json', complete)]:
                (root / name).write_text(json.dumps(item))
            (root / 'final_model.zip').write_bytes(b'checkpoint')
            (root / 'scorecard.jsonl').write_text(json.dumps(score) + '\n')
            (root / 'training.jsonl').write_text(json.dumps({'timesteps': 100, 'accounted_emulator_frames': 1000}) + '\n')
            output = summarize(root, state_path)
            self.assertEqual(output['training_accounted_emulator_frames'], 1000)
            self.assertEqual(output['fixed_start_evaluations'][0]['evaluation_accounted_emulator_frames'], 500)
            self.assertIsNone(output['fixed_start_evaluations'][0]['verified_battle_win_rate'])
            (root / 'scorecard.jsonl').write_text((json.dumps(score) + '\n') * 2)
            with self.assertRaises(ValueError):
                summarize(root, state_path)
            (root / 'complete.json').write_text(json.dumps({'timesteps': 99, 'wall_seconds': 12}))
            with self.assertRaises(ValueError):
                summarize(root, state_path)


if __name__ == '__main__':
    unittest.main()
