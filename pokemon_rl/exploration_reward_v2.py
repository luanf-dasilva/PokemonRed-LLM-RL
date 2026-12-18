"""Opt-in, movement-based tile/map exploration with worker-local memory."""
import math
from collections import Counter
from dataclasses import dataclass

import gymnasium as gym

from pokemon_game.emulator_simulator import BATTLE_FLAG
from pokemon_game.state_encoder import MAP_ID, X_COORD, Y_COORD


@dataclass(frozen=True)
class ExplorationV2Config:
    tile_reward: float = 0.01
    map_reward: float = 0.25
    decay_enabled: bool = True
    decay_exponent: float = 0.5
    preserve_lineage: bool = True
    tile_episode_budget: float | None = 1.5
    map_episode_budget: float | None = 0.5

    def __post_init__(self):
        for name in ('tile_reward', 'map_reward', 'decay_exponent'):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError(f'{name} must be a finite nonnegative number')
        for name in ('tile_episode_budget', 'map_episode_budget'):
            value = getattr(self, name)
            if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))
                                      or not math.isfinite(value) or value < 0):
                raise ValueError(f'{name} must be None or a finite nonnegative number')
        for name in ('decay_enabled', 'preserve_lineage'):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f'{name} must be boolean')


def _byte(value):
    return isinstance(value, int) and not isinstance(value, bool) and 0 <= value <= 255


def validate_lineage(data):
    """Parse JSON-safe lineage; reject absent, malformed or inconsistent metadata."""
    if not isinstance(data, dict) or data.get('version') != 1:
        raise ValueError('Missing or unsupported exploration lineage')
    tiles, maps, milestones = data.get('visited_tiles'), data.get('visited_maps'), data.get('milestones')
    if not isinstance(tiles, list) or not isinstance(maps, list) or not isinstance(milestones, list):
        raise ValueError('Invalid exploration lineage fields')
    if any(not isinstance(tile, list) or len(tile) != 3 or not all(_byte(x) for x in tile) for tile in tiles):
        raise ValueError('Invalid lineage tile')
    if any(not _byte(value) for value in maps):
        raise ValueError('Invalid lineage map')
    if any(not isinstance(value, str) or not value for value in milestones):
        raise ValueError('Invalid verified milestone identifier')
    tile_set, map_set, milestone_set = {tuple(tile) for tile in tiles}, set(maps), set(milestones)
    if len(tile_set) != len(tiles) or len(map_set) != len(maps) or len(milestone_set) != len(milestones):
        raise ValueError('Duplicate lineage entries')
    if any(tile[0] not in map_set for tile in tile_set):
        raise ValueError('Lineage tiles must belong to visited maps')
    parent = data.get('parent_snapshot')
    if parent is not None and not isinstance(parent, dict):
        raise ValueError('Invalid parent snapshot metadata')
    return tile_set, map_set, milestone_set


class ExplorationRewardV2(gym.Wrapper):
    """First entry per episode; lineage exclusion; per-worker inverse-count decay.

    Counts and run-wide coverage remain local to this wrapper instance. They are
    not shared between workers. Loading a lineage is a separate, explicit action
    after reset so the adaptive wrapper can confirm which snapshot actually loaded.
    Directional input with both endpoints in the overworld is a conservative
    movement proxy, not proof that every scripted displacement was voluntary.
    """
    def __init__(self, env, config=ExplorationV2Config(), lookups=None):
        super().__init__(env)
        self.config, self.lookups = config, lookups
        self.tile_visits, self.map_visits = Counter(), Counter()
        self.run_tiles, self.run_maps = set(), set()
        self.total_transitions = 0
        self.run_revisits = 0
        self.verified_milestones = set()
        self.tracker = None
        self.ready = False

    def position(self):
        memory = self.unwrapped.pyboy.memory
        return int(memory[MAP_ID]), int(memory[X_COORD]), int(memory[Y_COORD])

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        pos = self.position()
        self.episode_tiles, self.episode_maps = {pos}, {pos[0]}
        self.lineage_tiles, self.lineage_maps = {pos}, {pos[0]}
        self.lineage_milestones = set()
        self.parent_snapshot = None
        self.run_tiles.add(pos)
        self.run_maps.add(pos[0])
        self.tile_paid = self.map_paid = 0.0
        self.episode_revisits = 0
        self.episode_new_tiles = self.episode_new_maps = 0
        self.inherited_tiles = self.inherited_maps = 0
        self.previous_position = pos
        self.previous_overworld = self.unwrapped.pyboy.memory[BATTLE_FLAG] == 0
        self.episode_start_position = pos if self.previous_overworld else None
        self.episode_transitions = 0
        if self.lookups is not None:
            from pokemon_game.controlled_milestones import MilestoneTracker
            self.tracker = MilestoneTracker(self.unwrapped.pyboy.memory, self.lookups)
        else:
            self.tracker = None
        self.ready = True
        return obs, info

    def set_lineage(self, data=None, parent_snapshot=None):
        """Import snapshot ancestry once reset has loaded the matching emulator state."""
        if not self.ready or self.episode_transitions:
            raise RuntimeError('Lineage may only be installed immediately after reset')
        if data is None:
            self.parent_snapshot = parent_snapshot
            return
        tiles, maps, milestones = validate_lineage(data)
        if not self.config.preserve_lineage:
            raise ValueError('This condition does not preserve lineage')
        self.lineage_tiles.update(tiles)
        self.lineage_maps.update(maps)
        self.lineage_milestones.update(milestones)
        self.inherited_tiles, self.inherited_maps = len(tiles), len(maps)
        self.parent_snapshot = parent_snapshot

    def export_lineage(self):
        if not self.ready:
            raise RuntimeError('Reset required')
        milestones = set(self.lineage_milestones)
        if self.tracker is not None:
            milestones.update(row['id'] for row in self.tracker.results() if row['newly_achieved'] is True)
        return {'version': 1, 'visited_tiles': [list(pos) for pos in sorted(self.lineage_tiles)],
                'visited_maps': sorted(self.lineage_maps), 'milestones': sorted(milestones),
                'parent_snapshot': self.parent_snapshot}

    def _reward(self, amount, count, inherited, paid, budget):
        if inherited:
            return 0.0, 0.0, 0.0, amount
        decayed = amount / ((count + 1) ** self.config.decay_exponent) if self.config.decay_enabled else amount
        allowed = decayed if budget is None else min(decayed, max(0.0, budget - paid))
        return allowed, amount - decayed, decayed - allowed, 0.0

    def step(self, action):
        if not self.ready:
            raise RuntimeError('Reset required before stepping')
        before, before_overworld = self.previous_position, self.previous_overworld
        obs, reward, terminated, truncated, info = self.env.step(action)
        pos = self.position()
        overworld = self.unwrapped.pyboy.memory[BATTLE_FLAG] == 0
        moved = (before_overworld and overworld and pos != before and int(action) in (0, 1, 2, 3)
                 and not info.get('battle_handoff'))
        self.episode_transitions += 1
        self.total_transitions += 1
        tile = map_reward = decay_loss = cap_loss = lineage_loss = 0.0
        new_tile = new_map = False
        if overworld:
            self.run_tiles.add(pos)
            self.run_maps.add(pos[0])
            if pos != before and not moved:
                # Remember script/battle displacements without rewarding or counting them.
                self.episode_tiles.add(pos)
                self.episode_maps.add(pos[0])
                self.lineage_tiles.add(pos)
                self.lineage_maps.add(pos[0])
        if moved:
            new_tile = pos not in self.episode_tiles
            new_map = pos[0] not in self.episode_maps
            if new_tile:
                count = self.tile_visits[pos]
                self.tile_visits[pos] += 1
                inherited = self.config.preserve_lineage and pos in self.lineage_tiles
                tile, d, c, l = self._reward(self.config.tile_reward, count, inherited,
                                              self.tile_paid, self.config.tile_episode_budget)
                decay_loss += d; cap_loss += c; lineage_loss += l
                self.tile_paid += tile
                self.episode_new_tiles += 1
            else:
                self.episode_revisits += 1
                self.run_revisits += 1
            if new_map:
                count = self.map_visits[pos[0]]
                self.map_visits[pos[0]] += 1
                inherited = self.config.preserve_lineage and pos[0] in self.lineage_maps
                map_reward, d, c, l = self._reward(self.config.map_reward, count, inherited,
                                                    self.map_paid, self.config.map_episode_budget)
                decay_loss += d; cap_loss += c; lineage_loss += l
                self.map_paid += map_reward
                self.episode_new_maps += 1
            self.episode_tiles.add(pos)
            self.episode_maps.add(pos[0])
            self.lineage_tiles.add(pos)
            self.lineage_maps.add(pos[0])
        if self.tracker is not None:
            self.tracker.observe(self.unwrapped.pyboy.memory, self.episode_transitions)
        self.previous_position, self.previous_overworld = pos, overworld
        info = dict(info)
        data = {'tile_reward': tile, 'map_reward': map_reward, 'lost_to_decay': decay_loss,
                'lost_to_cap': cap_loss, 'lost_to_lineage': lineage_loss, 'qualified_movement': moved,
                'first_tile_in_episode': new_tile, 'first_map_in_episode': new_map,
                'position': list(pos) if overworld else None,
                'episode_start_position': list(self.episode_start_position) if self.episode_transitions == 1 and self.episode_start_position is not None else None,
                'episode_unique_tiles': len(self.episode_tiles),
                'episode_unique_maps': len(self.episode_maps), 'episode_revisits': self.episode_revisits,
                'inherited_tiles': self.inherited_tiles, 'inherited_maps': self.inherited_maps,
                'worker_unique_tiles': len(self.run_tiles), 'worker_unique_maps': len(self.run_maps),
                'worker_transitions': self.total_transitions,
                'tile_budget_used': self.tile_paid, 'map_budget_used': self.map_paid}
        if terminated or truncated:
            verified = [row['id'] for row in self.tracker.results() if row['newly_achieved'] is True] if self.tracker else []
            self.verified_milestones.update(verified)
            data['episode_verified_milestones'] = verified
        info['exploration_v2'] = data
        return obs, float(reward) + tile + map_reward, terminated, truncated, info
