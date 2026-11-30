import unittest

from pokemon_game.controlled_milestones import EVENTS, MAPS, MilestoneTracker
from pokemon_game.state_encoder import BADGES, EVENT_FLAGS, MAP_ID


def lookups():
    return {'events': {name: {'id': index} for _, name, index in EVENTS.values()},
            'maps': {**{name: {'id': index} for _, name, index in MAPS.values()},
                     'REDS_HOUSE_1F': {'id': 37}, 'REDS_HOUSE_2F': {'id': 38}}}


def set_flag(memory, index):
    memory[EVENT_FLAGS + index // 8] |= 1 << (index % 8)


class MilestoneTests(unittest.TestCase):
    def test_inherited_event_flags_never_count_as_new(self):
        memory = bytearray(65536)
        memory[MAP_ID] = 0
        for index in (34, 35, 37, 56, 57):
            set_flag(memory, index)
        tracker = MilestoneTracker(memory, lookups())
        tracker.observe(memory, 1)
        rows = {row['id']: row for row in tracker.results()}
        for key in ('M01', 'M02', 'M03', 'M04', 'M05', 'M06', 'M07'):
            self.assertTrue(rows[key]['inherited_at_start'])
            self.assertFalse(rows[key]['newly_achieved'])

    def test_new_flags_and_unknown_map_history_are_distinct(self):
        memory = bytearray(65536)
        memory[MAP_ID] = 38
        tracker = MilestoneTracker(memory, lookups())
        memory[MAP_ID] = 0
        set_flag(memory, 34)
        tracker.observe(memory, 3)
        memory[MAP_ID] = 1
        tracker.observe(memory, 7)
        set_flag(memory, 119)
        memory[BADGES] |= 1
        tracker.observe(memory, 8)
        rows = {row['id']: row for row in tracker.results()}
        self.assertTrue(rows['M02']['newly_achieved'])
        self.assertEqual(rows['M02']['first_observed_world_transition'], 3)
        self.assertTrue(rows['M04']['observed_during_evaluation'])
        self.assertIsNone(rows['M04']['newly_achieved'])
        self.assertTrue(rows['M11']['newly_achieved'])
        self.assertTrue(rows['M12']['newly_achieved'])

    def test_mismatched_event_offsets_fail_closed(self):
        values = lookups()
        values['events']['EVENT_BEAT_BROCK']['id'] = 1
        with self.assertRaisesRegex(ValueError, 'mapping'):
            MilestoneTracker(bytearray(65536), values)


if __name__ == '__main__':
    unittest.main()
