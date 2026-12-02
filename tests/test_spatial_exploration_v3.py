import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from pokemon_game.adaptive_curriculum import SnapshotArchive
from pokemon_game.spatial_exploration_v3 import SpatialExplorationV3, SpatialLineageAdaptiveStarts, SpatialV3Config
from test_exploration_reward_v2 import FakeGame, make_state


class SpatialV3Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.initial = self.root / 'initial.state'
        make_state(self.initial)
        self.base = FakeGame(self.initial)

    def visit(self, env, position, *, done=False):
        self.base.next_position, self.base.done_next = position, done
        return env.step(2)[-1]

    def test_decay_exponents_and_budget(self):
        for exponent in (.5, .75, 1.):
            env = SpatialExplorationV3(self.base, SpatialV3Config(decay_exponent=exponent, map_reward=0))
            for n in range(1, 4):
                env.reset()
                info = self.visit(env, (1, 1, 0))['exploration_v2']
                self.assertAlmostEqual(info['tile_reward'], .01 / n**exponent)

    def test_conditional_edge_and_reverse(self):
        env = SpatialExplorationV3(self.base, SpatialV3Config(edge_mode='known_endpoints', map_reward=0))
        env.reset()
        a, b, c, d = (1, 0, 0), (1, 1, 0), (1, 0, 1), (1, 1, 1)
        for target in (b, a, c, d):
            self.assertEqual(self.visit(env, target)['spatial_v3']['edge_reward'], 0)
        self.assertEqual(self.visit(env, b)['spatial_v3']['edge_reward'], .005)
        self.assertEqual(self.visit(env, d)['spatial_v3']['edge_reward'], 0)

    def test_cross_map_cycle_includes_recent_spatial_reward(self):
        env = SpatialExplorationV3(self.base, SpatialV3Config(edge_mode='all'))
        env.reset()
        a, b = (1, 0, 0), (2, 0, 0)
        self.visit(env, b)
        self.visit(env, a)
        cycle = self.visit(env, b)['spatial_v3']['cycle']
        self.assertEqual(cycle['length'], 2)
        self.assertEqual(cycle['maps'], [1, 2])
        self.assertEqual(cycle['spatial_reward_last_cycle'], 0)

    def test_snapshot_lineage_and_unshaped_archive_ranking(self):
        archive = SnapshotArchive(self.root / 'archive', overworld_only=True)
        parent = SpatialLineageAdaptiveStarts(SpatialExplorationV3(self.base, SpatialV3Config(edge_mode='all')),
                                               self.initial, archive.directory, 'initial')
        parent.reset()
        self.visit(parent, (1, 1, 0))
        candidate = self.visit(parent, (1, 2, 0), done=True)['curriculum_episode']
        self.assertAlmostEqual(candidate['original_return'], 2.0)
        manifest = archive.publish([candidate], 1)
        other_base = FakeGame(self.initial)
        child = SpatialLineageAdaptiveStarts(SpatialExplorationV3(other_base, SpatialV3Config(edge_mode='all')),
                                              self.initial, archive.directory, 'best')
        _, info = child.reset()
        self.assertEqual(info['curriculum_start']['source'], 'best')
        self.assertEqual(len(child.env.inherited_edges), 2)
        other_base.next_position = (1, 1, 0)
        info = child.step(2)[-1]
        self.assertEqual(info['exploration_v2']['tile_reward'], 0)
        self.assertEqual(info['spatial_v3']['edge_reward'], 0)
        other_base.next_position = (1, 3, 0)
        self.assertEqual(child.step(2)[-1]['exploration_v2']['tile_reward'], .01)
        # Even a newly checksummed malformed V3 lineage falls back before reset.
        payload = json.loads(archive.manifest.read_text())
        line = payload['states']['best']['exploration_lineage_v2']
        del line['visited_edges']
        payload['states']['best']['exploration_lineage_sha256'] = hashlib.sha256(json.dumps(line, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
        archive.manifest.write_text(json.dumps(payload))
        _, info = child.reset()
        self.assertEqual(info['curriculum_start']['source'], 'initial_fallback')
        self.assertIn('fallback_reason', info['exploration_lineage_v2'])
        self.assertEqual(manifest['states']['best']['exploration_lineage_v2']['spatial_version'], 3)


if __name__ == '__main__':
    unittest.main()
