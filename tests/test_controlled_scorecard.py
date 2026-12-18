import unittest
from unittest.mock import patch

from pokemon_game.controlled_scorecard import evaluate, event_changes


class ScorecardTests(unittest.TestCase):
    def test_raw_flag_bits_are_not_milestones(self):
        self.assertEqual(event_changes([0b0010, 0], [0b1000, 1]),
                         {'rising_bit_indices': [3, 8], 'falling_bit_indices': [1]})
        with self.assertRaises(ValueError):
            event_changes([0], [0, 0])

    def test_ended_battle_is_not_reported_as_victory(self):
        class Memory:
            step = 0
            def __getitem__(self, address):
                return self.step
        class Env:
            unwrapped = None
            act_freq = 24
            def __init__(self):
                self.unwrapped = self
                self.pyboy = type('Boy', (), {'memory': Memory()})()
            def reset(self):
                return {}, {}
            def step(self, action):
                self.pyboy.memory.step += 1
                return {}, 1.0, False, True, {'battle_handoff': {'outcome': 'ended', 'frames': 72,
                    'experience_events': [{'experience_gained': 8}]}}
        class Model:
            def predict(self, obs, deterministic):
                return 4, None
        def encoded(mem, lookups):
            return {'map_id': mem.step, 'x': 0, 'y': 0, 'badges': mem.step, 'completed_events': []}
        def progress(mem):
            return {'badges': 0, 'event_flags': [mem.step], 'party_levels': []}
        def state(mem):
            return {'map_id': mem.step, 'x': 0, 'y': 0, 'mode': 'overworld'}
        with patch('pokemon_game.controlled_scorecard.encode_state', encoded), \
             patch('pokemon_game.controlled_scorecard.progress_info', progress), \
             patch('pokemon_game.controlled_scorecard.state_info', state), \
             patch('pokemon_game.controlled_scorecard.party_experience', return_value=[]), \
             patch('pokemon_game.controlled_scorecard.MilestoneTracker') as tracker, \
             patch('pokemon_game.controlled_scorecard.temperature_c', return_value=None):
            tracker.return_value.results.return_value = [{'type': 'badge_acquired', 'badge_bit': 0,
                                                         'newly_achieved': True}]
            result = evaluate(Model(), Env(), 10, {})
        self.assertEqual(result['world_policy_transitions'], 1)
        self.assertEqual(result['world_action_frames'], 24)
        self.assertEqual(result['battle_controller_frames'], 72)
        self.assertEqual(result['accounted_emulator_frames'], 96)
        self.assertIsNone(result['battle_records'][0]['verified_victory'])
        self.assertEqual(result['verified_story_milestones'][0]['type'], 'badge_acquired')
        self.assertEqual(result['verified_story_milestones'][0]['badge_bit'], 0)
        self.assertEqual(result['raw_event_bit_changes']['rising_bit_indices'], [0])
        self.assertTrue(result['truncated'])
        self.assertEqual(result['experience_gained_in_reported_battle_events'], 8)

    def test_unsupported_battle_is_explicit_truncation(self):
        class Memory:
            def __getitem__(self, address): return 0
        class Env:
            act_freq = 24
            def __init__(self):
                self.unwrapped = self
                self.pyboy = type('Boy', (), {'memory': Memory()})()
            def reset(self): return {}, {}
            def step(self, action):
                return {}, 0.0, False, True, {'battle_handoff': {'outcome': 'unsupported_battle', 'frames': 0}}
        class Model:
            def predict(self, obs, deterministic): return 0, None
        with patch('pokemon_game.controlled_scorecard.encode_state', return_value={
                    'map_id': 0, 'x': 0, 'y': 0, 'badges': 0, 'completed_events': []}), \
             patch('pokemon_game.controlled_scorecard.progress_info', return_value={
                    'badges': 0, 'event_flags': [0], 'party_levels': []}), \
             patch('pokemon_game.controlled_scorecard.state_info', return_value={'map_id': 0, 'x': 0, 'y': 0, 'mode': 'overworld'}), \
             patch('pokemon_game.controlled_scorecard.party_experience', return_value=[]), \
             patch('pokemon_game.controlled_scorecard.MilestoneTracker') as tracker, \
             patch('pokemon_game.controlled_scorecard.temperature_c', return_value=None):
            tracker.return_value.results.return_value = []
            result = evaluate(Model(), Env(), 10, {})
        self.assertEqual(result['truncation_reason'], 'battle_handoff:unsupported_battle')
        self.assertEqual(result['battle_outcome_counts'], {'unsupported_battle': 1})
        self.assertIsNone(result['battle_records'][0]['verified_victory'])


if __name__ == '__main__':
    unittest.main()
