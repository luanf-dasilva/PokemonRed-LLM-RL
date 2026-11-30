import unittest

from pokemon_game.exploration_trace import global_position, reconstruct


def step(before, after, key, new=(), battle='overworld'):
    return {'event': 'step', 'before': {'map_id': before[0], 'x': before[1], 'y': before[2]},
            'after': {'map_id': after[0], 'x': after[1], 'y': after[2], 'battle_mode': battle},
            'novelty_key': key, 'original_new_coordinate_keys': list(new)}


class TraceReconstructionTests(unittest.TestCase):
    def test_retrospective_rewards_respect_resets_and_visual_caps(self):
        a, b = (1, 0, 0), (1, 1, 0)
        rows = [{'event': 'episode_start', 'map_id': 1, 'x': 0, 'y': 0, 'novelty_key': 'a0'},
                step(a, b, 'b0', ['b']), step(b, a, 'a1', ['a']), step(a, b, 'b1'),
                step(b, a, 'a2'), step(a, b, 'b2'), step(b, a, 'a3'), step(a, b, 'b3'),
                step(b, a, 'a4'), step(a, a, 'stationary'),
                {'event': 'episode_start', 'map_id': 1, 'x': 0, 'y': 0, 'novelty_key': 'a0'},
                step(a, b, 'b0', ['b'])]
        totals = reconstruct(rows)
        self.assertAlmostEqual(totals['original_coordinate'], 0.0375)
        self.assertAlmostEqual(totals['tile_only'], 0.05)
        # Four variants on B and three additional variants on seeded A, plus B after reset.
        self.assertAlmostEqual(totals['current_novelty'], 0.2)

    def test_unknown_or_invalid_global_coordinates_are_not_fabricated(self):
        maps = {1: {'coordinates': [10, 20]}}
        self.assertEqual(global_position((1, 3, 4), maps), {'x': 33, 'y': 44})
        self.assertIsNone(global_position((2, 3, 4), maps))
        self.assertIsNone(global_position((1, 255, 255), {1: {'coordinates': [500, 500]}}))


if __name__ == '__main__':
    unittest.main()
