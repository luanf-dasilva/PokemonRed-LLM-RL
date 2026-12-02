import json
import math
import tempfile
import unittest
from pathlib import Path

import gymnasium as gym
import numpy as np

from pokemon_game.adaptive_curriculum import SnapshotArchive
from pokemon_game.exploration_curriculum_v2 import LineageAdaptiveStarts
from pokemon_game.exploration_reward_v2 import ExplorationRewardV2, ExplorationV2Config, validate_lineage
from pokemon_game.state_encoder import MAP_ID, X_COORD, Y_COORD, PARTY_COUNT
from pokemon_game.emulator_simulator import BATTLE_FLAG


class FakeBoy:
    def __init__(self):
        self.memory = bytearray(65536)
    def save_state(self, stream):
        memory = self.memory
        stream.write(json.dumps({'map': memory[MAP_ID], 'x': memory[X_COORD], 'y': memory[Y_COORD],
                                 'party': memory[PARTY_COUNT], 'battle': memory[BATTLE_FLAG]}).encode())
    def stop(self, save=False):
        pass


class FakeGame(gym.Env):
    def __init__(self, path):
        self.init_state = str(path)
        self.pyboy = FakeBoy()
        self.next_position = (1, 0, 0)
        self.done_next = False
        self.next_info = {}
    def reset(self, **kwargs):
        data = json.loads(Path(self.init_state).read_text())
        memory = self.pyboy.memory
        for key, address in (('map', MAP_ID), ('x', X_COORD), ('y', Y_COORD),
                             ('party', PARTY_COUNT), ('battle', BATTLE_FLAG)):
            memory[address] = data[key]
        self.recent_screens = np.zeros((2, 2, 3), dtype=np.uint8)
        self.last_health, self.party_size = 1.0, 0
        return {'screens': self.recent_screens.copy()}, {}
    def read_hp_fraction(self):
        return 1.0
    def step(self, action):
        memory = self.pyboy.memory
        memory[MAP_ID], memory[X_COORD], memory[Y_COORD] = self.next_position
        done, self.done_next = self.done_next, False
        info, self.next_info = self.next_info, {}
        return {'screens': self.recent_screens.copy()}, 1.0, False, done, info


def make_state(path):
    path.write_text(json.dumps({'map': 1, 'x': 0, 'y': 0, 'party': 1, 'battle': 0}))


class ExplorationV2Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / 'initial.state'
        make_state(self.path)
        self.base = FakeGame(self.path)

    def visit(self, env, pos, action=2, done=False, info=None):
        self.base.next_position, self.base.done_next, self.base.next_info = pos, done, info or {}
        return env.step(action)

    def test_first_entry_decay_across_episodes_and_no_stationary_farming(self):
        env = ExplorationRewardV2(self.base, ExplorationV2Config(map_reward=0, preserve_lineage=False))
        env.reset()
        for _ in range(10):
            self.assertEqual(self.visit(env, (1, 0, 0), action=4)[-1]['exploration_v2']['tile_reward'], 0)
        info = self.visit(env, (1, 1, 0))[-1]['exploration_v2']
        self.assertAlmostEqual(info['tile_reward'], 0.01)
        self.visit(env, (1, 0, 0))
        self.assertEqual(self.visit(env, (1, 1, 0))[-1]['exploration_v2']['tile_reward'], 0)
        self.assertEqual(env.tile_visits[(1, 1, 0)], 1)
        env.reset()
        info = self.visit(env, (1, 1, 0))[-1]['exploration_v2']
        self.assertAlmostEqual(info['tile_reward'], 0.01 / math.sqrt(2))
        self.assertAlmostEqual(info['lost_to_decay'], 0.01 - 0.01 / math.sqrt(2))
        self.assertEqual(env.tile_visits[(1, 1, 0)], 2)

    def test_map_decay_and_independent_episode_budgets(self):
        config = ExplorationV2Config(tile_reward=0.6, map_reward=0.4, preserve_lineage=False,
                                     tile_episode_budget=0.8, map_episode_budget=0.5)
        env = ExplorationRewardV2(self.base, config)
        env.reset()
        a = self.visit(env, (2, 1, 0))[-1]['exploration_v2']
        b = self.visit(env, (3, 2, 0))[-1]['exploration_v2']
        self.assertAlmostEqual(a['tile_reward'], 0.6)
        self.assertAlmostEqual(a['map_reward'], 0.4)
        self.assertAlmostEqual(b['tile_reward'], 0.2)
        self.assertAlmostEqual(b['map_reward'], 0.1)
        self.assertAlmostEqual(b['lost_to_cap'], 0.7)
        env.reset()
        again = self.visit(env, (2, 1, 0))[-1]['exploration_v2']
        self.assertAlmostEqual(again['map_reward'], 0.4 / math.sqrt(2))

    def test_non_directional_and_battle_handoff_do_not_grant_rewards(self):
        env = ExplorationRewardV2(self.base)
        env.reset()
        self.assertEqual(self.visit(env, (1, 1, 0), action=4)[-1]['exploration_v2']['tile_reward'], 0)
        self.visit(env, (1, 0, 0))
        self.assertEqual(self.visit(env, (1, 1, 0))[-1]['exploration_v2']['tile_reward'], 0)
        info = self.visit(env, (2, 2, 0), info={'battle_handoff': {'outcome': 'ended'}})[-1]['exploration_v2']
        self.assertFalse(info['qualified_movement'])
        self.assertEqual(info['map_reward'], 0)
        self.assertNotIn((2, 2, 0), env.tile_visits)

    def test_lineage_follows_the_matching_archived_snapshot_across_workers(self):
        root = Path(self.tmp.name)
        archive = SnapshotArchive(root / 'archive', overworld_only=True)
        env = LineageAdaptiveStarts(ExplorationRewardV2(self.base), self.path, archive.directory, 'initial')
        env.reset()
        self.visit(env, (1, 1, 0))
        candidate = self.visit(env, (1, 2, 0), done=True)[-1]['curriculum_episode']
        published = archive.publish([candidate], 1)
        self.assertEqual(published['states']['best']['exploration_lineage_v2']['visited_tiles'],
                         [[1, 0, 0], [1, 1, 0], [1, 2, 0]])
        other_base = FakeGame(self.path)
        other = LineageAdaptiveStarts(ExplorationRewardV2(other_base), self.path, archive.directory, 'best')
        _, info = other.reset()
        self.assertEqual(info['curriculum_start']['source'], 'best')
        self.assertEqual(info['exploration_lineage_v2']['inherited_tiles'], 3)
        other_base.next_position = (1, 1, 0)
        inherited = other.step(2)[-1]['exploration_v2']
        self.assertEqual(inherited['tile_reward'], 0)
        self.assertEqual(other.env.tile_visits[(1, 1, 0)], 1)
        other_base.next_position = (1, 3, 0)
        self.assertEqual(other.step(2)[-1]['exploration_v2']['tile_reward'], 0.01)
        self.assertEqual(env.env.tile_visits[(1, 1, 0)], 1)

    def test_missing_or_corrupt_lineage_falls_back(self):
        root = Path(self.tmp.name)
        archive = SnapshotArchive(root / 'archive')
        normal = LineageAdaptiveStarts(ExplorationRewardV2(self.base), self.path, archive.directory, 'initial')
        normal.reset()
        candidate = self.visit(normal, (1, 2, 0), done=True)[-1]['curriculum_episode']
        published = archive.publish([candidate], 1)
        manifest = json.loads(archive.manifest.read_text())
        del manifest['states']['best']['exploration_lineage_v2']
        archive.manifest.write_text(json.dumps(manifest))
        other = LineageAdaptiveStarts(ExplorationRewardV2(FakeGame(self.path)), self.path, archive.directory, 'best')
        _, info = other.reset()
        self.assertEqual(info['curriculum_start']['source'], 'initial_fallback')
        self.assertIn('fallback_reason', info['exploration_lineage_v2'])
        archive.manifest.write_text(json.dumps(published))
        tampered = json.loads(archive.manifest.read_text())
        tampered['states']['best']['exploration_lineage_v2']['visited_tiles'][0][1] = 99
        archive.manifest.write_text(json.dumps(tampered))
        _, info = other.reset()
        self.assertEqual(info['curriculum_start']['source'], 'initial_fallback')
        self.assertIn('hash mismatch', info['exploration_lineage_v2']['fallback_reason'])
        archive.manifest.write_text(json.dumps(published))
        (archive.directory / published['states']['best']['filename']).write_bytes(b'corrupt')
        _, info = other.reset()
        self.assertEqual(info['curriculum_start']['source'], 'initial_fallback')

    def test_verified_milestones_are_preserved_without_treating_raw_bits_as_milestones(self):
        from pokemon_game.controlled_milestones import EVENTS, MAPS
        from pokemon_game.state_encoder import EVENT_FLAGS
        lookups = {'events': {name: {'id': offset} for _, name, offset in EVENTS.values()},
                   'maps': {name: {'id': map_id} for _, name, map_id in MAPS.values()}}
        lookups['maps'].update(REDS_HOUSE_1F={'id': 37}, REDS_HOUSE_2F={'id': 38})
        env = ExplorationRewardV2(self.base, lookups=lookups)
        env.reset()
        self.base.pyboy.memory[EVENT_FLAGS + 34 // 8] |= 1 << (34 % 8)
        result = self.visit(env, (1, 1, 0), done=True)[-1]['exploration_v2']
        self.assertIn('M02', result['episode_verified_milestones'])
        self.assertIn('M02', env.export_lineage()['milestones'])
        self.assertNotIn('M06', env.export_lineage()['milestones'])

    def test_lineage_validation_and_configuration(self):
        with self.assertRaises(ValueError):
            validate_lineage({'version': 1, 'visited_tiles': [[1, 2, 3]], 'visited_maps': [], 'milestones': []})
        with self.assertRaises(ValueError):
            ExplorationV2Config(tile_reward=float('nan'))
        with self.assertRaises(ValueError):
            ExplorationV2Config(tile_episode_budget=-1)
        with self.assertRaises(ValueError):
            ExplorationV2Config(decay_enabled='false')


if __name__ == '__main__':
    unittest.main()
