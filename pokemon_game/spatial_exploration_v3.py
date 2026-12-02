"""Opt-in spatial-only exploration; independent from existing E/B matrices."""
from collections import Counter, deque
from dataclasses import dataclass
import math

from pokemon_game.exploration_curriculum_v2 import LineageAdaptiveStarts
from pokemon_game.exploration_reward_v2 import ExplorationRewardV2, ExplorationV2Config, validate_lineage


@dataclass(frozen=True)
class SpatialV3Config(ExplorationV2Config):
    edge_mode: str = 'off'
    edge_reward: float = .005
    edge_episode_budget: float = .25
    max_cycle_length: int = 16

    def __post_init__(self):
        super().__post_init__()
        if self.edge_mode not in ('off', 'all', 'known_endpoints'):
            raise ValueError('edge_mode must be off, all, or known_endpoints')
        for name in ('edge_reward', 'edge_episode_budget'):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError(f'{name} must be finite and nonnegative')
        if type(self.max_cycle_length) is not int or not 2 <= self.max_cycle_length <= 64:
            raise ValueError('max_cycle_length must be an integer between 2 and 64')


def validate_spatial_lineage(data):
    tiles, maps, milestones = validate_lineage(data)
    if data.get('spatial_version') != 3 or not isinstance(data.get('visited_edges'), list):
        raise ValueError('Missing spatial-v3 edge lineage')
    edges = set()
    for edge in data['visited_edges']:
        if not isinstance(edge, list) or len(edge) != 2:
            raise ValueError('Invalid lineage edge')
        a, b = edge
        if not isinstance(a, list) or not isinstance(b, list) or len(a) != 3 or len(b) != 3:
            raise ValueError('Invalid lineage edge endpoints')
        if any(type(v) is not int or not 0 <= v <= 255 for v in a + b):
            raise ValueError('Invalid lineage edge coordinates')
        a, b = tuple(a), tuple(b)
        if a == b or a not in tiles or b not in tiles:
            raise ValueError('Invalid lineage edge: endpoints must differ and belong to lineage')
        edges.add(tuple(sorted((a, b))))
    if len(edges) != len(data['visited_edges']):
        raise ValueError('Duplicate lineage edge')
    return tiles, maps, milestones, edges


class SpatialExplorationV3(ExplorationRewardV2):
    """Spatial rewards, separate worker counts and snapshot lineage; no visuals."""
    def __init__(self, env, config=SpatialV3Config(), lookups=None):
        if not isinstance(config, SpatialV3Config) or not config.preserve_lineage:
            raise ValueError('Spatial V3 requires lineage-enabled SpatialV3Config')
        super().__init__(env, config, lookups)
        self.edge_visits = Counter()

    def reset(self, **kwargs):
        obs, info = super().reset(**kwargs)
        self.episode_edges, self.lineage_edges, self.inherited_edges = set(), set(), set()
        self.inherited_tile_set = set()
        self.edge_paid = 0.0
        self.cycle_positions = deque([self.previous_position], maxlen=2 * self.config.max_cycle_length + 1)
        self.cycle_rewards = deque(maxlen=2 * self.config.max_cycle_length + 1)
        return obs, info

    def set_lineage(self, data=None, parent_snapshot=None):
        if data is not None:
            tiles, _, _, edges = validate_spatial_lineage(data)
        else:
            tiles, edges = set(), set()
        super().set_lineage(data, parent_snapshot)
        self.inherited_tile_set = tiles
        self.lineage_edges.update(edges)
        self.inherited_edges = edges.copy()

    def export_lineage(self):
        data = super().export_lineage()
        data['spatial_version'] = 3
        data['visited_edges'] = [[list(a), list(b)] for a, b in sorted(self.lineage_edges)]
        validate_spatial_lineage(data)
        return data

    def step(self, action):
        before = self.previous_position
        source_known = before in self.lineage_tiles
        obs, reward, terminated, truncated, info = super().step(action)
        data = info['exploration_v2']
        edge_reward = edge_lost_decay = edge_lost_cap = edge_lost_lineage = 0.0
        is_new = False
        cycle = None
        if data['qualified_movement']:
            after = tuple(data['position'])
            edge = tuple(sorted((before, after)))
            dest_known = not data['first_tile_in_episode'] or after in self.inherited_tile_set
            is_new = edge not in self.episode_edges
            if is_new:
                count = self.edge_visits[edge]
                self.edge_visits[edge] += 1
                qualifies = self.config.edge_mode == 'all' or (self.config.edge_mode == 'known_endpoints' and source_known and dest_known)
                if qualifies:
                    edge_reward, edge_lost_decay, edge_lost_cap, edge_lost_lineage = self._reward(
                        self.config.edge_reward, count, edge in self.inherited_edges,
                        self.edge_paid, self.config.edge_episode_budget)
                    self.edge_paid += edge_reward
                self.episode_edges.add(edge)
            self.lineage_edges.add(edge)
            self.cycle_positions.append(after)
            self.cycle_rewards.append(float(data['tile_reward']) + float(data['map_reward']) + edge_reward)
            positions, rewards = list(self.cycle_positions), list(self.cycle_rewards)
            for length in range(2, self.config.max_cycle_length + 1):
                if len(positions) >= 2 * length and positions[-2*length:-length] == positions[-length:]:
                    cycle = {'length': length, 'maps': sorted({p[0] for p in positions[-length:]}),
                             'spatial_reward_last_cycle': sum(rewards[-length:]),
                             'overlapping_detection': True}
                    break
        elif data['position'] is None or tuple(data['position']) != before:
            # Do not bridge a battle or unexplained/scripted displacement.
            self.cycle_positions.clear()
            self.cycle_rewards.clear()
            if data['position'] is not None:
                self.cycle_positions.append(tuple(data['position']))
        info['spatial_v3'] = {'edge_reward': edge_reward, 'edge_first_in_episode': is_new,
                              'edge_lost_to_decay': edge_lost_decay, 'edge_lost_to_cap': edge_lost_cap,
                              'edge_lost_to_lineage': edge_lost_lineage, 'edge_budget_used': self.edge_paid,
                              'episode_unique_edges': len(self.episode_edges),
                              'inherited_edges': len(self.inherited_edges), 'cycle': cycle}
        return obs, float(reward) + edge_reward, terminated, truncated, info


class SpatialLineageAdaptiveStarts(LineageAdaptiveStarts):
    """Use only complete v3 snapshot lineage; rank by reward before spatial shaping."""
    def __init__(self, env, initial_state, archive_dir, role):
        if not isinstance(env, SpatialExplorationV3):
            raise ValueError('Expected a SpatialExplorationV3 wrapper')
        super().__init__(env, initial_state, archive_dir, role)

    def _starting_state(self):
        path, source = super()._starting_state()
        if source in ('best', 'worst'):
            try:
                validate_spatial_lineage(self._selected_lineage)
            except (ValueError, TypeError) as error:
                self._selected_lineage = None
                self._selected_parent = None
                self._lineage_error = str(error)
                return self.initial_state, 'initial_fallback'
        return path, source

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        data = info['exploration_v2']
        spatial = data['tile_reward'] + data['map_reward'] + info['spatial_v3']['edge_reward']
        if terminated or truncated:
            candidate = info.get('curriculum_episode')
            if candidate is not None:
                candidate['original_return'] -= spatial
                candidate['return_scope'] = 'environment and any inner wrappers, before spatial-v3 reward'
        else:
            self.original_return -= spatial
        return obs, reward, terminated, truncated, info
