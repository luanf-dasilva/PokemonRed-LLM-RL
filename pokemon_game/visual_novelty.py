"""Offline prototype for independent spatial, visual and transition novelty.

This is deliberately not connected to any training environment. A visual class
is the first representative within a map and a Hamming threshold, so clustering
is order dependent and its threshold requires empirical calibration.
"""
from collections import Counter
from dataclasses import dataclass
import math

import numpy as np
from PIL import Image


def _resized_gray(frame, size):
    pixels = np.asarray(frame)
    if pixels.ndim != 2 or not pixels.size or not np.issubdtype(pixels.dtype, np.number):
        raise ValueError('Pass one nonempty 2-D grayscale frame')
    if not np.isfinite(pixels).all() or pixels.min() < 0 or pixels.max() > 255:
        raise ValueError('Frame pixels must be finite and in [0, 255]')
    return np.asarray(Image.fromarray(pixels.astype(np.uint8)).resize(size, Image.Resampling.BILINEAR), dtype=np.float32) / 255.0


def difference_hash(frame):
    image = _resized_gray(frame, (9, 8))
    return sum(int(b) << i for i, b in enumerate((image[:, 1:] > image[:, :-1]).ravel()))


class FrozenConvSimHash:
    """Fixed analytic 3x3 filters, 4x4 pooling, seeded 64-bit projection."""
    def __init__(self, seed=0):
        self.seed = seed
        self.projection = np.random.default_rng(seed).standard_normal((64, 64)).astype(np.float32)
        self.kernels = np.array([
            [[1, 2, 1], [2, 4, 2], [1, 2, 1]],
            [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
            [[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
            [[0, 1, 0], [1, -4, 1], [0, 1, 0]],
        ], dtype=np.float32)
        self.kernels[0] /= 16
        self.kernels[1:3] /= 8

    def __call__(self, frame):
        image = _resized_gray(frame, (32, 32))
        windows = np.lib.stride_tricks.sliding_window_view(np.pad(image, 1, mode='edge'), (3, 3))
        # Four 4x4 pooled feature maps: 64 frozen features, no learned model.
        maps = np.einsum('ijxy,kxy->kij', windows, self.kernels, optimize=False)
        features = maps.reshape(4, 4, 8, 4, 8).mean(axis=(2, 4)).ravel()
        features -= features.mean()
        norm = float(np.linalg.norm(features))
        if norm:
            features /= norm
        bits = self.projection @ features >= 0
        return sum(int(b) << i for i, b in enumerate(bits))


def hamming(a, b):
    return (a ^ b).bit_count()


@dataclass(frozen=True)
class NoveltyConfig:
    tile: float = .01
    visual: float = .005
    map: float = .25
    edge: float = .005
    tile_budget: float = 1.0
    visual_budget: float = .25
    map_budget: float = .5
    edge_budget: float = .25
    threshold: int = 8
    max_classes_per_map: int = 512
    decay: bool = True

    def __post_init__(self):
        for name in ('tile', 'visual', 'map', 'edge', 'tile_budget', 'visual_budget', 'map_budget', 'edge_budget'):
            value = getattr(self, name)
            if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value) or value < 0:
                raise ValueError(f'{name} must be finite and nonnegative')
        if isinstance(self.threshold, bool) or not isinstance(self.threshold, int) or not 0 <= self.threshold <= 64:
            raise ValueError('threshold must be an integer from 0 to 64')
        if isinstance(self.max_classes_per_map, bool) or not isinstance(self.max_classes_per_map, int) or self.max_classes_per_map < 1:
            raise ValueError('max_classes_per_map must be a positive integer')
        if not isinstance(self.decay, bool):
            raise ValueError('decay must be a boolean')


class NoveltyScorer:
    """Worker-local, in-memory episode gates and persistent visit counts.

    Only directional, overworld position changes qualify. Call start_episode
    with the actual initial frame; counts persist only for this instance.
    """
    def __init__(self, config=NoveltyConfig()):
        self.config = config
        self.counts = {n: Counter() for n in ('tile', 'visual', 'map', 'edge')}
        self.classes = {}
        self.overflow = 0
        self.ready = False

    def _class(self, map_id, visual_hash):
        if visual_hash is None:
            return None
        reps = self.classes.setdefault(map_id, [])
        matches = [(hamming(visual_hash, old), i) for i, old in enumerate(reps)]
        if matches:
            distance, index = min(matches)
            if distance <= self.config.threshold:
                return (map_id, index)
        if len(reps) >= self.config.max_classes_per_map:
            self.overflow += 1
            return None
        reps.append(visual_hash)
        return (map_id, len(reps) - 1)

    def start_episode(self, position, visual_hash=None):
        position = tuple(position)
        self.seen = {'tile': {position}, 'map': {position[0]}, 'edge': set(), 'visual': set()}
        initial_class = self._class(position[0], visual_hash)
        if initial_class is not None:
            self.seen['visual'].add(initial_class)
        self.paid = Counter()
        self.ready = True

    def step(self, before, after, visual_hash=None, *, qualifying=True):
        if not self.ready:
            raise RuntimeError('Start an episode first')
        before, after = tuple(before), tuple(after)
        result = dict.fromkeys(('tile', 'visual', 'map', 'edge'), 0.0)
        if not qualifying or before == after:
            return result
        edge = tuple(sorted((before, after)))
        keys = {'tile': after, 'visual': self._class(after[0], visual_hash), 'map': after[0], 'edge': edge}
        for name, key in keys.items():
            if key is None or key in self.seen[name]:
                continue
            self.seen[name].add(key)
            count = self.counts[name][key]
            self.counts[name][key] += 1
            value = getattr(self.config, name)
            if self.config.decay:
                value /= math.sqrt(count + 1)
            remaining = max(0., getattr(self.config, name + '_budget') - self.paid[name])
            result[name] = min(value, remaining)
            self.paid[name] += result[name]
        return result
