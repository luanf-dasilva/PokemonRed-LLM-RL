"""Opt-in spatial reward with snapshot-bound ancestry and checkpointable worker memory."""
from collections import Counter
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path

from pokemon_game.emulator_simulator import BATTLE_FLAG
from pokemon_game.spatial_exploration_v3 import SpatialExplorationV3, SpatialLineageAdaptiveStarts, SpatialV3Config, validate_spatial_lineage


def canonical_hash(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class SpatialConfig(SpatialV3Config):
    tile_episode_budget: float = 1.25
    edge_mode: str = 'known_endpoints'

    def __post_init__(self):
        super().__post_init__()
        if self.decay_enabled is not True or self.preserve_lineage is not True:
            raise ValueError('Spatial experiment requires decay and lineage')
        if self.decay_exponent not in (.5, .75, 1.):
            raise ValueError('Supported exponents are 0.5, 0.75, 1.0')
        if self.edge_mode != 'known_endpoints':
            raise ValueError('This experiment uses conditional undirected edges')
        if self.tile_episode_budget is None or self.map_episode_budget is None:
            raise ValueError('Episode budgets are required')


class PersistentSpatialReward(SpatialExplorationV3):
    def __init__(self, env, config=SpatialConfig(), *, worker_id=0):
        if type(worker_id) is not int or worker_id < 0 or not isinstance(config, SpatialConfig):
            raise ValueError('Expected SpatialConfig and a nonnegative integer worker ID')
        super().__init__(env, config)
        self.worker_id = worker_id
        self.config_sha256 = canonical_hash(asdict(config))
        self.run_edges = set()
        self.cumulative = Counter()
        self.map_data = {int(x['id']): x['coordinates'] for x in json.loads(
            (Path(__file__).resolve().parent.parent / 'v2/map_data.json').read_text())['regions']}

    def projected(self, pos):
        xy = self.map_data.get(pos[0])
        if xy is None:
            return None
        gx, gy = pos[1] + xy[0] + 20, pos[2] + xy[1] + 20
        return [gx, gy] if 0 <= gx < 476 and 0 <= gy < 484 else None

    def reset(self, **kwargs):
        obs, info = super().reset(**kwargs)
        self.inherited_map_set = set()
        return obs, info

    def set_lineage(self, data=None, parent_snapshot=None):
        super().set_lineage(data, parent_snapshot)
        self.inherited_map_set = set(data['visited_maps']) if data is not None else set()

    def step(self, action):
        if not self.ready:
            raise RuntimeError('Reset required before stepping')
        before, before_overworld = self.previous_position, self.previous_overworld
        obs, reward, terminated, truncated, info = self.env.step(action)
        after = self.position()
        overworld = self.unwrapped.pyboy.memory[BATTLE_FLAG] == 0
        moved = (before_overworld and overworld and after != before and int(action) in (0, 1, 2, 3)
                 and not info.get('battle_handoff') and not info.get('scripted_displacement', False))
        # Evaluate conditional edge endpoints before adding the destination to any memory.
        source_known = before in self.run_tiles or before in self.lineage_tiles
        destination_known = after in self.run_tiles or after in self.lineage_tiles
        edge = tuple(sorted((before, after))) if before_overworld and overworld and before != after else None
        edge_first = bool(edge) and edge not in self.episode_edges
        tile = map_reward = edge_reward = decay_loss = cap_loss = lineage_loss = 0.0
        edge_decay = edge_cap = edge_lineage = 0.0
        new_tile = new_map = False
        inherited_tile = inherited_map = inherited_edge = False
        self.episode_transitions += 1
        self.total_transitions += 1
        if overworld:
            self.run_tiles.add(after); self.run_maps.add(after[0])
            if after != before and not moved:
                # Record observed displacement without claiming its cause or granting reward.
                self.episode_tiles.add(after); self.episode_maps.add(after[0])
                self.lineage_tiles.add(after); self.lineage_maps.add(after[0])
        if moved:
            new_tile, new_map = after not in self.episode_tiles, after[0] not in self.episode_maps
            if new_tile:
                count = self.tile_visits[after]; self.tile_visits[after] += 1
                inherited_tile = after in self.inherited_tile_set
                tile, d, c, l = self._reward(self.config.tile_reward, count, inherited_tile, self.tile_paid, self.config.tile_episode_budget)
                decay_loss += d; cap_loss += c; lineage_loss += l; self.tile_paid += tile; self.episode_new_tiles += 1
            else:
                self.episode_revisits += 1; self.run_revisits += 1
            if new_map:
                count = self.map_visits[after[0]]; self.map_visits[after[0]] += 1
                inherited_map = after[0] in self.inherited_map_set
                map_reward, d, c, l = self._reward(self.config.map_reward, count, inherited_map, self.map_paid, self.config.map_episode_budget)
                decay_loss += d; cap_loss += c; lineage_loss += l; self.map_paid += map_reward; self.episode_new_maps += 1
            self.episode_tiles.add(after); self.episode_maps.add(after[0])
            self.lineage_tiles.add(after); self.lineage_maps.add(after[0])
        if edge:
            self.run_edges.add(edge)
            if edge_first:
                if moved:
                    count = self.edge_visits[edge]; self.edge_visits[edge] += 1
                    inherited_edge = edge in self.inherited_edges
                    if source_known and destination_known:
                        edge_reward, edge_decay, edge_cap, edge_lineage = self._reward(
                            self.config.edge_reward, count, inherited_edge, self.edge_paid, self.config.edge_episode_budget)
                        self.edge_paid += edge_reward
                self.episode_edges.add(edge)
            self.lineage_edges.add(edge)
        if self.tracker is not None:
            self.tracker.observe(self.unwrapped.pyboy.memory, self.episode_transitions)
        self.previous_position, self.previous_overworld = after, overworld
        cycle = None
        if moved:
            self.cycle_positions.append(after); self.cycle_rewards.append(tile + map_reward + edge_reward)
            positions, rewards = list(self.cycle_positions), list(self.cycle_rewards)
            for length in range(2, self.config.max_cycle_length + 1):
                if len(positions) >= 2 * length and positions[-2*length:-length] == positions[-length:]:
                    cycle = {'length': length, 'maps': sorted({p[0] for p in positions[-length:]}),
                             'spatial_reward_last_cycle': sum(rewards[-length:]), 'overlapping_detection': True}
                    break
        elif not overworld or after != before:
            self.cycle_positions.clear(); self.cycle_rewards.clear()
            if overworld: self.cycle_positions.append(after)
        data = {'tile_reward': tile, 'map_reward': map_reward, 'lost_to_decay': decay_loss,
                'lost_to_cap': cap_loss, 'lost_to_lineage': lineage_loss, 'qualified_movement': moved,
                'first_tile_in_episode': new_tile, 'first_map_in_episode': new_map,
                'position': list(after) if overworld else None,
                'episode_start_position': list(self.episode_start_position) if self.episode_transitions == 1 and self.episode_start_position is not None else None,
                'episode_unique_tiles': len(self.episode_tiles), 'episode_unique_maps': len(self.episode_maps),
                'episode_revisits': self.episode_revisits, 'inherited_tiles': self.inherited_tiles,
                'inherited_maps': self.inherited_maps, 'worker_unique_tiles': len(self.run_tiles),
                'worker_unique_maps': len(self.run_maps), 'worker_transitions': self.total_transitions,
                'tile_budget_used': self.tile_paid, 'map_budget_used': self.map_paid}
        if terminated or truncated:
            verified = [r['id'] for r in self.tracker.results() if r['newly_achieved'] is True] if self.tracker else []
            self.verified_milestones.update(verified); data['episode_verified_milestones'] = verified
        v = {'edge_reward': edge_reward, 'edge_first_in_episode': edge_first,
             'edge_lost_to_decay': edge_decay, 'edge_lost_to_cap': edge_cap, 'edge_lost_to_lineage': edge_lineage,
             'edge_budget_used': self.edge_paid, 'episode_unique_edges': len(self.episode_edges),
             'inherited_edges': len(self.inherited_edges), 'cycle': cycle}
        for name, value in {
            'tile_reward': tile, 'map_reward': map_reward, 'edge_reward': edge_reward,
            'lost_to_decay': decay_loss + edge_decay, 'lost_to_cap': cap_loss + edge_cap,
            'lost_to_lineage': lineage_loss + edge_lineage, 'repeat_visits': int(moved and not new_tile),
            'inherited_tile_discoveries': int(inherited_tile), 'inherited_map_discoveries': int(inherited_map),
            'inherited_edge_discoveries': int(inherited_edge),
            'cross_map_cycles': int(bool(cycle) and len(cycle['maps']) > 1),
            'observed_unrewarded_displacements': int(bool(edge) and not moved),
        }.items(): self.cumulative[name] += value
        info = dict(info); info['exploration_v2'] = data; info['spatial_v3'] = v
        info['persistent_spatial'] = {**v, 'position': list(after) if overworld else None,
            'projected_world_position': self.projected(after) if overworld else None,
            'qualified_movement': moved, 'tile_reward': tile, 'map_reward': map_reward,
            'unique_worker_tiles': len(self.run_tiles), 'unique_worker_maps': len(self.run_maps),
            'unique_worker_edges': len(self.run_edges), 'inherited_tiles': self.inherited_tiles,
            'inherited_maps': self.inherited_maps, 'totals': dict(self.cumulative)}
        return obs, float(reward) + tile + map_reward + edge_reward, terminated, truncated, info

    def export_worker_memory(self):
        def counter3(counter):
            return [[*key, n] for key, n in sorted(counter.items()) if n]
        body = {'version': 1, 'worker_id': self.worker_id, 'config_sha256': self.config_sha256,
            'tiles': counter3(self.tile_visits), 'maps': [[key, n] for key, n in sorted(self.map_visits.items()) if n],
            'edges': [[list(a), list(b), n] for (a, b), n in sorted(self.edge_visits.items()) if n],
            'run_tiles': [list(p) for p in sorted(self.run_tiles)], 'run_maps': sorted(self.run_maps),
            'run_edges': [[list(a), list(b)] for a, b in sorted(self.run_edges)],
            'total_transitions': self.total_transitions, 'run_revisits': self.run_revisits,
            'cumulative': dict(self.cumulative)}
        return {'memory': body, 'sha256': canonical_hash(body)}

    def import_worker_memory(self, package):
        if self.ready:
            raise RuntimeError('Import worker memory before the first environment reset')
        if not isinstance(package, dict) or set(package) != {'memory', 'sha256'}:
            raise ValueError('Invalid worker memory package')
        m = package['memory']
        if not isinstance(m, dict) or canonical_hash(m) != package['sha256'] or m.get('version') != 1:
            raise ValueError('Worker memory checksum or version mismatch')
        if m.get('worker_id') != self.worker_id or m.get('config_sha256') != self.config_sha256:
            raise ValueError('Worker identity or spatial configuration mismatch')
        def pos(p):
            if not isinstance(p, list) or len(p) != 3 or any(type(x) is not int or not 0 <= x <= 255 for x in p):
                raise ValueError('Invalid location in worker memory')
            return tuple(p)
        def count(n):
            if type(n) is not int or n <= 0:
                raise ValueError('Invalid visitation count')
            return n
        tiles = Counter()
        for row in m['tiles']:
            if not isinstance(row, list) or len(row) != 4: raise ValueError('Invalid tile count')
            key = pos(row[:3]); n = count(row[3])
            if key in tiles: raise ValueError('Duplicate tile count')
            tiles[key] = n
        maps = Counter()
        for row in m['maps']:
            if not isinstance(row, list) or len(row) != 2 or type(row[0]) is not int or not 0 <= row[0] <= 255: raise ValueError('Invalid map count')
            if row[0] in maps: raise ValueError('Duplicate map count')
            maps[row[0]] = count(row[1])
        edges = Counter()
        for row in m['edges']:
            if not isinstance(row, list) or len(row) != 3: raise ValueError('Invalid edge count')
            a, b = pos(row[0]), pos(row[1]); key = tuple(sorted((a, b)))
            if a == b or key in edges: raise ValueError('Invalid or duplicate edge')
            edges[key] = count(row[2])
        run_tiles = {pos(p) for p in m['run_tiles']}
        run_maps = set(m['run_maps'])
        if any(type(k) is not int or not 0 <= k <= 255 for k in run_maps): raise ValueError('Invalid visited maps')
        run_edges = set()
        for edge in m['run_edges']:
            if not isinstance(edge, list) or len(edge) != 2: raise ValueError('Invalid visited edge')
            a, b = pos(edge[0]), pos(edge[1])
            if a == b: raise ValueError('Invalid visited edge')
            run_edges.add(tuple(sorted((a, b))))
        if any(type(m[k]) is not int or m[k] < 0 for k in ('total_transitions', 'run_revisits')):
            raise ValueError('Invalid worker totals')
        cumulative = m['cumulative']
        if not isinstance(cumulative, dict) or any(not isinstance(k, str) or type(v) not in (int, float) or v < 0 or not __import__('math').isfinite(v) for k, v in cumulative.items()):
            raise ValueError('Invalid cumulative totals')
        self.tile_visits, self.map_visits, self.edge_visits = tiles, maps, edges
        self.run_tiles, self.run_maps, self.run_edges = run_tiles, run_maps, run_edges
        self.total_transitions, self.run_revisits = m['total_transitions'], m['run_revisits']
        self.cumulative = Counter(cumulative)


class SnapshotBoundSpatialStarts(SpatialLineageAdaptiveStarts):
    """Bind ancestry to the exact snapshot bytes, not just a manifest entry."""
    def __init__(self, env, initial_state, archive_dir, role):
        if not isinstance(env, PersistentSpatialReward):
            raise ValueError('Expected PersistentSpatialReward')
        super().__init__(env, initial_state, archive_dir, role)

    def _starting_state(self):
        path, source = super()._starting_state()
        if source in ('best', 'worst') and self._selected_lineage.get('snapshot_sha256') != self._selected_parent['sha256']:
            self._selected_lineage = self._selected_parent = None
            self._lineage_error = 'Lineage does not bind to loaded snapshot hash'
            return self.initial_state, 'initial_fallback'
        return path, source

    def export_worker_memory(self):
        return self.env.export_worker_memory()

    def import_worker_memory(self, package):
        return self.env.import_worker_memory(package)

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        if terminated or truncated:
            candidate = info.get('curriculum_episode')
            if candidate and candidate.get('eligible') and isinstance(candidate.get('snapshot'), bytes):
                lineage = candidate['exploration_lineage_v2']
                validate_spatial_lineage(lineage)
                lineage['snapshot_sha256'] = hashlib.sha256(candidate['snapshot']).hexdigest()
                candidate['exploration_lineage_sha256'] = canonical_hash(lineage)
        return obs, reward, terminated, truncated, info
