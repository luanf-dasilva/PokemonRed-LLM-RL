"""Offline-only spatial visual memory and conservative transition settling.

No emulator ticks or PPO integration. See the investigation report before use.
"""
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import math
import re

import numpy as np

from pokemon_game.visual_novelty import NoveltyConfig, hamming


def _position(value):
    if not isinstance(value, (tuple, list)) or len(value) != 3 or any(type(x) is not int or not 0 <= x <= 255 for x in value):
        raise ValueError('Position must contain three integer bytes (map, x, y)')
    return tuple(value)


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


@dataclass(frozen=True)
class SpatialConfig(NoveltyConfig):
    # Manhattan distance in local tiles; map identity always remains separate.
    radius: int = 8
    edge_mode: str = 'all'

    def __post_init__(self):
        super().__post_init__()
        if type(self.radius) is not int or self.radius < 0:
            raise ValueError('radius must be a nonnegative integer')
        if self.edge_mode not in ('all', 'known_endpoints'):
            raise ValueError('edge_mode must be all or known_endpoints')


class SpatialNoveltyScorer:
    """Independent episode, inherited lineage and worker-local count memories."""
    def __init__(self, config=SpatialConfig()):
        self.config = config
        self.counts = {name: Counter() for name in ('tile', 'map', 'edge', 'visual')}
        # Reps carry local position so visually identical distant places differ.
        self.reps = {}
        self.ready = False
        self.overflow = 0

    def _class(self, pos, visual_hash):
        if visual_hash is None:
            return None
        if type(visual_hash) is not int or not 0 <= visual_hash < 2**64:
            raise ValueError('visual hash must be a 64-bit unsigned integer')
        reps = self.reps.setdefault(pos[0], [])
        candidates = []
        for i, (old_pos, old_hash) in enumerate(reps):
            distance = abs(pos[1] - old_pos[1]) + abs(pos[2] - old_pos[2])
            if distance <= self.config.radius:
                d = hamming(visual_hash, old_hash)
                if d <= self.config.threshold:
                    candidates.append((d, distance, i))
        if candidates:
            return (pos[0], min(candidates)[2])
        if len(reps) >= self.config.max_classes_per_map:
            self.overflow += 1
            return None
        reps.append((pos, visual_hash))
        return (pos[0], len(reps) - 1)

    def _read_lineage(self, package, snapshot_sha256):
        if not isinstance(package, dict) or set(package) != {'lineage', 'sha256'}:
            raise ValueError('Malformed lineage package')
        data = package['lineage']
        if not isinstance(data, dict) or _digest(data) != package['sha256'] or data.get('version') != 1:
            raise ValueError('Invalid lineage or checksum')
        if not re.fullmatch(r'[0-9a-f]{64}', snapshot_sha256 or '') or data.get('snapshot_sha256') != snapshot_sha256:
            raise ValueError('Lineage does not match loaded snapshot')
        if set(data) != {'version', 'snapshot_sha256', 'tiles', 'maps', 'edges', 'visual'}:
            raise ValueError('Unexpected or missing lineage fields')
        for name in ('tiles', 'maps', 'edges', 'visual'):
            if not isinstance(data[name], list):
                raise ValueError('Malformed lineage fields')
        tiles = {_position(item) for item in data['tiles']}
        maps = set(data['maps'])
        if any(type(x) is not int or not 0 <= x <= 255 for x in maps):
            raise ValueError('Invalid map')
        edges = set()
        for item in data['edges']:
            if not isinstance(item, list) or len(item) != 2:
                raise ValueError('Invalid edge')
            a, b = _position(item[0]), _position(item[1])
            if a == b:
                raise ValueError('Edge endpoints must differ')
            edges.add(tuple(sorted((a, b))))
        visuals = []
        for item in data['visual']:
            if not isinstance(item, dict) or set(item) != {'position', 'hash'}:
                raise ValueError('Invalid visual lineage')
            pos, value = _position(item['position']), item['hash']
            if type(value) is not int or not 0 <= value < 2**64:
                raise ValueError('Invalid visual hash')
            visuals.append((pos, value))
        if any(p[0] not in maps for p in tiles) or any(p not in tiles for edge in edges for p in edge):
            raise ValueError('Inconsistent lineage tiles, maps and edges')
        if any(p[0] not in maps for p, _ in visuals):
            raise ValueError('Visual lineage refers to an unknown map')
        if len(tiles) != len(data['tiles']) or len(maps) != len(data['maps']) or len(edges) != len(data['edges']) or len(set(visuals)) != len(visuals):
            raise ValueError('Duplicate lineage entries')
        return tiles, maps, edges, visuals

    def start_episode(self, pos, visual_hash=None, *, lineage=None, snapshot_sha256=None):
        # A rejected restore must never leave the previous episode active.
        self.ready = False
        pos = _position(pos)
        tiles, maps, edges, visuals = (set(), set(), set(), []) if lineage is None else self._read_lineage(lineage, snapshot_sha256)
        self.inherited = {'tile': tiles.copy(), 'map': maps.copy(), 'edge': edges.copy(), 'visual': set()}
        self.seen = {'tile': {pos}, 'map': {pos[0]}, 'edge': set(), 'visual': set()}
        self.lineage_tiles, self.lineage_maps, self.lineage_edges = tiles | {pos}, maps | {pos[0]}, edges.copy()
        self.lineage_visual = set(visuals)
        for old_pos, old_hash in visuals:
            key = self._class(old_pos, old_hash)
            if key is None:
                raise ValueError('Visual lineage exceeds class capacity')
            self.inherited['visual'].add(key)
        initial = self._class(pos, visual_hash)
        if initial is not None:
            self.seen['visual'].add(initial)
            self.lineage_visual.add((pos, visual_hash))
        self.paid = Counter()
        self.ready = True

    def export_lineage(self, snapshot_sha256):
        if not self.ready:
            raise RuntimeError('Start an episode first')
        if not re.fullmatch(r'[0-9a-f]{64}', snapshot_sha256 or ''):
            raise ValueError('A snapshot sha256 is required')
        data = {'version': 1, 'snapshot_sha256': snapshot_sha256,
                'tiles': [list(p) for p in sorted(self.lineage_tiles)],
                'maps': sorted(self.lineage_maps),
                'edges': [[list(a), list(b)] for a, b in sorted(self.lineage_edges)],
                'visual': [{'position': list(p), 'hash': h} for p, h in sorted(self.lineage_visual)]}
        return {'lineage': data, 'sha256': _digest(data)}

    def _pay(self, name, key):
        if key is None or key in self.seen[name]:
            return 0.0
        self.seen[name].add(key)
        count = self.counts[name][key]
        self.counts[name][key] += 1
        if key in self.inherited[name]:
            return 0.0
        value = getattr(self.config, name)
        if self.config.decay:
            value /= math.sqrt(count + 1)
        amount = min(value, max(0., getattr(self.config, name + '_budget') - self.paid[name]))
        self.paid[name] += amount
        return amount

    def step(self, before, after, *, qualifying=True, visual_observation=None):
        """Visual observation is separately credited to the *current* action.

        Caller may pass (current_position, hash) after the settling gate accepts
        it, even without movement. No reward is applied retroactively.
        """
        if not self.ready:
            raise RuntimeError('Start an episode first')
        before, after = _position(before), _position(after)
        out = {name: 0.0 for name in ('tile', 'map', 'edge', 'visual')}
        if qualifying and before != after:
            known_before = before in self.lineage_tiles
            known_after = after in self.lineage_tiles
            edge = tuple(sorted((before, after)))
            out['tile'] = self._pay('tile', after)
            out['map'] = self._pay('map', after[0])
            if self.config.edge_mode == 'all' or (known_before and known_after):
                out['edge'] = self._pay('edge', edge)
            else:
                # Track every traversal, so an edge to a new tile cannot pay on reversal.
                self.seen['edge'].add(edge)
                self.counts['edge'][edge] += 1
            self.lineage_tiles.update((before, after))
            self.lineage_maps.update((before[0], after[0]))
            self.lineage_edges.add(edge)
        if visual_observation is not None:
            pos, value = visual_observation
            pos = _position(pos)
            if pos != after:
                raise ValueError('Visual observation must be bound to current state')
            key = self._class(pos, value)
            out['visual'] = self._pay('visual', key)
            self.lineage_maps.add(pos[0])
            if key is not None:
                self.lineage_visual.add((pos, value))
        return out


class TransitionSettlingGate:
    """Conservative heuristic: changed, nonblank, two consecutive similar frames.

    It performs no emulator ticks, rejects the transition's own screenshot,
    cancels on a second transition, and is not proof of screen/state alignment.
    Pixel thresholds need validation against independently labeled settled frames.
    """
    def __init__(self, min_change=3.0, max_difference=4.0, min_std=5.0):
        self.min_change, self.max_difference, self.min_std = min_change, max_difference, min_std
        if any(not math.isfinite(x) or x < 0 for x in (min_change, max_difference, min_std)):
            raise ValueError('Gate thresholds must be finite and nonnegative')
        self.pending = None
        self.rejected = 0

    @staticmethod
    def _frame(frame):
        arr = np.asarray(frame)
        if arr.ndim != 2 or not arr.size or not np.issubdtype(arr.dtype, np.number) or not np.isfinite(arr).all() or arr.min() < 0 or arr.max() > 255:
            raise ValueError('Expected a finite 2-D grayscale image in [0, 255]')
        return arr.astype(np.float32)

    def observe(self, before, after, before_frame, after_frame, *, valid=True, episode_done=False):
        before, after = _position(before), _position(after)
        old, new = self._frame(before_frame), self._frame(after_frame)
        if old.shape != new.shape:
            raise ValueError('Frame shapes must match')
        if episode_done:
            self.pending = None
            return False
        if before[0] != after[0]:
            self.pending = {'map': after[0], 'source': old.copy(), 'candidate': None}
            self.rejected += 1
            return False
        if self.pending is None:
            return bool(valid)
        if after[0] != self.pending['map']:
            self.pending = None
            self.rejected += 1
            return False
        if not valid or new.std() < self.min_std or np.mean(np.abs(new - self.pending['source'])) < self.min_change:
            self.pending['candidate'] = None
            self.rejected += 1
            return False
        previous = self.pending['candidate']
        self.pending['candidate'] = new.copy()
        if previous is None or np.mean(np.abs(new - previous)) > self.max_difference:
            self.rejected += 1
            return False
        self.pending = None
        return True
