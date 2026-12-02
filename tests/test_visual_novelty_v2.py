import copy
import math
import unittest

import numpy as np

from pokemon_game.visual_novelty_v2 import SpatialConfig, SpatialNoveltyScorer, TransitionSettlingGate


class VisualNoveltyV2Tests(unittest.TestCase):
    def test_radius_and_map_scope(self):
        s = SpatialNoveltyScorer(SpatialConfig(radius=2, threshold=1))
        a, b, far, other_map = (1, 0, 0), (1, 2, 0), (1, 8, 0), (2, 8, 0)
        s.start_episode(a, 0)
        self.assertEqual(s.step(a, b, visual_observation=(b, 1))['visual'], 0)
        self.assertEqual(s.step(b, far, visual_observation=(far, 0))['visual'], .005)
        self.assertEqual(s.step(far, other_map, visual_observation=(other_map, 0))['visual'], .005)

    def test_delayed_visual_credit_and_no_cross_position_credit(self):
        s = SpatialNoveltyScorer(SpatialConfig())
        a, b = (1, 0, 0), (2, 0, 0)
        s.start_episode(a, 0)
        self.assertEqual(s.step(a, b)['visual'], 0)
        self.assertEqual(s.step(b, b, qualifying=False, visual_observation=(b, 1))['visual'], .005)
        with self.assertRaises(ValueError):
            s.step(b, b, visual_observation=(a, 1))

    def test_transition_gate_defers_and_does_not_tick(self):
        gate = TransitionSettlingGate(min_change=3, max_difference=2, min_std=1)
        a, b = (1, 0, 0), (2, 0, 0)
        old = np.zeros((4, 4), dtype=np.uint8)
        new = np.indices((4, 4)).sum(axis=0).astype(np.uint8) * 20
        self.assertFalse(gate.observe(a, b, old, old))
        self.assertFalse(gate.observe(b, b, old, old))
        self.assertFalse(gate.observe(b, b, old, new))
        self.assertTrue(gate.observe(b, b, new, new))
        self.assertIsNone(gate.pending)
        self.assertFalse(gate.observe(a, b, old, old))
        self.assertFalse(gate.observe(b, b, old, new, valid=False))
        self.assertFalse(gate.observe(b, b, old, new, episode_done=True))
        self.assertIsNone(gate.pending)

    def test_counts_decay_over_100_episodes(self):
        s = SpatialNoveltyScorer(SpatialConfig(visual=0, map=0, edge=0))
        a = (1, 0, 0)
        for episode in range(1, 101):
            s.start_episode(a)
            score = s.step(a, (1, 1, 0))['tile']
            self.assertAlmostEqual(score, .01 / math.sqrt(episode))

    def test_lineage_bound_to_snapshot_and_excludes_inherited_novelty(self):
        a, b, c = (1, 0, 0), (1, 1, 0), (1, 2, 0)
        parent = SpatialNoveltyScorer(SpatialConfig(radius=0, threshold=0))
        parent.start_episode(a, 0)
        parent.step(a, b, visual_observation=(b, 1))
        package = parent.export_lineage('a' * 64)
        child = SpatialNoveltyScorer(SpatialConfig(radius=0, threshold=0))
        child.start_episode(a, 0, lineage=package, snapshot_sha256='a' * 64)
        inherited = child.step(a, b, visual_observation=(b, 1))
        self.assertEqual(sum(inherited.values()), 0)
        self.assertEqual(child.step(b, c, visual_observation=(c, 2))['tile'], .01)
        with self.assertRaises(ValueError):
            child.start_episode(a, lineage=package, snapshot_sha256='b' * 64)
        with self.assertRaises(RuntimeError):
            child.step(a, b)
        damaged = copy.deepcopy(package)
        damaged['lineage']['tiles'][0][1] += 1
        with self.assertRaises(ValueError):
            child.start_episode(a, lineage=damaged, snapshot_sha256='a' * 64)
        # Parent lineage remains unchanged by a child branch.
        self.assertEqual(len(package['lineage']['tiles']), 2)

    def test_conditional_edge_does_not_reward_new_tile_or_reverse(self):
        a, b, c, d = (1, 0, 0), (1, 1, 0), (1, 0, 1), (1, 1, 1)
        conditional = SpatialNoveltyScorer(SpatialConfig(edge_mode='known_endpoints'))
        ordinary = SpatialNoveltyScorer(SpatialConfig(edge_mode='all'))
        for s in (conditional, ordinary):
            s.start_episode(a)
        self.assertEqual(ordinary.step(a, b)['edge'], .005)
        self.assertEqual(conditional.step(a, b)['edge'], 0)
        self.assertEqual(conditional.step(b, a)['edge'], 0)
        self.assertEqual(conditional.step(a, c)['edge'], 0)
        self.assertEqual(conditional.step(c, d)['edge'], 0)
        self.assertEqual(conditional.step(d, b)['edge'], .005)
        self.assertEqual(conditional.step(b, d)['edge'], 0)


if __name__ == '__main__':
    unittest.main()
