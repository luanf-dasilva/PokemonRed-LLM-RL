import math
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from pokemon_game.visual_novelty import FrozenConvSimHash, NoveltyConfig, NoveltyScorer, difference_hash, hamming
from pokemon_game.visual_novelty_replay import global_position, replay


class VisualNoveltyTests(unittest.TestCase):
    def test_deterministic_64_bit_hashes_and_input_validation(self):
        frame = np.tile(np.arange(80, dtype=np.uint8), (72, 1))
        conv = FrozenConvSimHash(0)
        self.assertEqual(conv(frame), FrozenConvSimHash(0)(frame))
        self.assertTrue(0 <= conv(frame) < 2**64)
        self.assertEqual(hamming(conv(frame), conv(frame)), 0)
        self.assertEqual(difference_hash(frame), difference_hash(frame.copy()))
        with self.assertRaises(ValueError):
            conv(np.zeros((72, 80, 3), dtype=np.uint8))
        with self.assertRaises(ValueError):
            NoveltyConfig(threshold=65)

    def test_undirected_ladder_and_corridor_discoveries(self):
        a, b, c = (1, 1, 1), (2, 3, 3), (2, 3, 4)
        scorer = NoveltyScorer(NoveltyConfig(threshold=0))
        scorer.start_episode(a, 0)
        self.assertEqual(scorer.step(a, b, 1)['edge'], .005)
        self.assertEqual(scorer.step(b, a, 0)['edge'], 0)
        self.assertEqual(scorer.step(a, b, 1)['edge'], 0)
        self.assertEqual(scorer.step(b, c, 1)['edge'], .005)

    def test_visual_gate_threshold_map_scope_and_episode_decay(self):
        a, b, c = (1, 0, 0), (1, 1, 0), (1, 2, 0)
        scorer = NoveltyScorer(NoveltyConfig(threshold=1))
        scorer.start_episode(a, 0)
        self.assertEqual(scorer.step(a, b, 1)['visual'], 0)
        self.assertEqual(scorer.step(b, c, 3)['visual'], .005)
        scorer.start_episode(a, 0)
        self.assertAlmostEqual(scorer.step(a, c, 3)['visual'], .005 / math.sqrt(2))
        self.assertEqual(scorer.step(c, (2, 2, 0), 3)['visual'], .005)

    def test_budgets_and_ineligible_actions(self):
        scorer = NoveltyScorer(NoveltyConfig(tile_budget=.015, visual_budget=0, map=0, edge=0))
        a, b, c = (1, 0, 0), (1, 1, 0), (1, 2, 0)
        scorer.start_episode(a, 0)
        self.assertEqual(sum(scorer.step(a, b, 7, qualifying=False).values()), 0)
        self.assertEqual(scorer.step(a, b, 7)['tile'], .01)
        self.assertAlmostEqual(scorer.step(b, c, 15)['tile'], .005)
        self.assertEqual(scorer.step(c, a, 0)['tile'], 0)

    def test_visual_capacity_fails_closed(self):
        scorer = NoveltyScorer(NoveltyConfig(threshold=0, max_classes_per_map=1))
        scorer.start_episode((1, 0, 0), 0)
        self.assertEqual(scorer.step((1, 0, 0), (1, 1, 0), 1)['visual'], 0)
        self.assertEqual(scorer.overflow, 1)

    def test_global_projection_is_optional_and_does_not_define_identity(self):
        regions = {1: {'coordinates': [0, 0]}, 2: {'coordinates': [0, 0]}}
        self.assertEqual(global_position((1, 1, 2), regions), global_position((2, 1, 2), regions))
        self.assertIsNone(global_position((3, 1, 2), regions))
        s = NoveltyScorer()
        s.start_episode((1, 1, 2), 0)
        self.assertEqual(s.step((1, 1, 2), (2, 1, 2), 0)['tile'], .01)

    def test_replay_records_provenance_rewards_and_steps(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            demo = root / 'demo'
            (demo / 'transitions').mkdir(parents=True)
            (demo / 'manifest.json').write_text(json.dumps({'transitions': 1, 'episodes': 1}))
            state = {'map_id': 0, 'x': 1, 'y': 2, 'mode': 'overworld'}
            next_state = {**state, 'x': 2}
            metadata = {'episode': 0, 'episode_step': 0, 'state': state, 'next_state': next_state,
                        'action': 2, 'reward_components': {'explore': .0125}}
            frame = np.zeros((72, 80, 3), dtype=np.uint8)
            np.savez_compressed(demo / 'transitions/00000000.npz', metadata=json.dumps(metadata),
                                obs__screens=frame, next__screens=frame)
            result = replay(demo, root / 'report')
            self.assertEqual(result['transition_count'], 1)
            self.assertEqual(result['baseline_sums']['V0_recorded_original_explore'], .0125)
            self.assertEqual(result['variant_component_sums']['V6_tile_simhash_decay_edge']['edge'], .005)
            self.assertEqual(len(result['transition_files_sha256']), 64)
            self.assertEqual(len((root / 'report/steps.jsonl').read_text().splitlines()), 1)


if __name__ == '__main__':
    unittest.main()
