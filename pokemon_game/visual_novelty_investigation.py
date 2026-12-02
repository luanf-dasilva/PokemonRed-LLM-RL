"""Reproducible, CPU-only offline visual calibration and memory diagnostics."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import platform
import sys
import time

import numpy as np

from pokemon_game.visual_novelty import FrozenConvSimHash, difference_hash, hamming
from pokemon_game.visual_novelty_v2 import SpatialConfig, SpatialNoveltyScorer, TransitionSettlingGate

THRESHOLDS = (0, 2, 4, 6, 8, 12, 16)
RADII = (2, 4, 8, 16)


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _state(s):
    return tuple(int(s[k]) for k in ('map_id', 'x', 'y'))


def load_demo(path):
    path = Path(path)
    manifest = json.loads((path / 'manifest.json').read_bytes())
    files = sorted((path / 'transitions').glob('*.npz'))
    if not files or len(files) != manifest['transitions']:
        raise ValueError('Incomplete demonstration')
    digest = hashlib.sha256()
    rows = []
    previous = None
    for file in files:
        digest.update(file.name.encode() + b'\0' + file.read_bytes())
        with np.load(file, allow_pickle=False) as z:
            meta = json.loads(str(z['metadata'].item()))
            before_frame = z['obs__screens'][:, :, 0].copy()
            after_frame = z['next__screens'][:, :, 0].copy()
        before, after = _state(meta['state']), _state(meta['next_state'])
        if previous is not None and previous != before:
            raise ValueError(f'Position discontinuity: {file}')
        previous = after
        qualifying = (meta['state'].get('mode') == 'overworld' and meta['next_state'].get('mode') == 'overworld'
                      and meta['action'] in (0, 1, 2, 3) and before != after)
        rows.append({'file': file.name, 'before': before, 'after': after, 'before_frame': before_frame,
                     'after_frame': after_frame, 'qualifying': qualifying,
                     'valid': meta['state'].get('mode') == 'overworld' and meta['next_state'].get('mode') == 'overworld'})
    if manifest.get('episodes') != 1:
        raise ValueError('This experiment expects a single episode per demonstration')
    return rows, digest.hexdigest()


def evaluate_pairs(path, encoder):
    spec = json.loads(Path(path).read_text())
    hashes = {}
    for name, item in spec['images'].items():
        file = Path(item['file'])
        if _sha(file.read_bytes()) != item['file_sha256']:
            raise ValueError(f'Image source checksum mismatch: {file}')
        with np.load(file, allow_pickle=False) as z:
            frame = z[item['array']][:, :, item['channel']].copy()
        hashes[name] = {'simhash': encoder(frame), 'dhash': difference_hash(frame)}
    rows = []
    for pair in spec['pairs']:
        if pair['label'] not in ('similar', 'distinct'):
            raise ValueError('Invalid pair label')
        rows.append({**pair, **{method + '_distance': hamming(hashes[pair['a']][method], hashes[pair['b']][method]) for method in ('simhash', 'dhash')}})
    stats = {}
    for method in ('simhash', 'dhash'):
        stats[method] = {}
        for t in THRESHOLDS:
            similar = [x for x in rows if x['label'] == 'similar']
            distinct = [x for x in rows if x['label'] == 'distinct']
            false_new = sum(x[method + '_distance'] > t for x in similar)
            false_familiar = sum(x[method + '_distance'] <= t for x in distinct)
            stats[method][str(t)] = {'false_novelty_count': false_new, 'similar_count': len(similar),
                                     'false_novelty_rate': false_new / len(similar) if similar else None,
                                     'false_familiarity_count': false_familiar, 'distinct_count': len(distinct),
                                     'false_familiarity_rate': false_familiar / len(distinct) if distinct else None}
    return rows, stats


def run_gate_and_grid(route, encoder):
    for row in route:
        row['before_hash'] = encoder(row['before_frame'])
        row['after_hash'] = encoder(row['after_frame'])
    grid = []
    gate_rows = []
    for radius in RADII:
        for threshold in THRESHOLDS:
            scorer = SpatialNoveltyScorer(SpatialConfig(radius=radius, threshold=threshold))
            gate = TransitionSettlingGate()
            scorer.start_episode(route[0]['before'], route[0]['before_hash'])
            totals = Counter()
            for row in route:
                was_pending = gate.pending is not None
                accepted = gate.observe(row['before'], row['after'], row['before_frame'], row['after_frame'], valid=row['valid'])
                visual = (row['after'], row['after_hash']) if accepted and (row['qualifying'] or was_pending) else None
                reward = scorer.step(row['before'], row['after'], qualifying=row['qualifying'], visual_observation=visual)
                totals.update(reward)
                if radius == 8 and threshold == 8:
                    gate_rows.append({'file': row['file'], 'map_changed': row['before'][0] != row['after'][0],
                                      'was_pending': was_pending, 'accepted': accepted,
                                      'pending_after': gate.pending is not None, 'visual_paid': reward['visual']})
            grid.append({'radius_manhattan_tiles': radius, 'threshold': threshold,
                         'classes': sum(map(len, scorer.reps.values())), 'visual_reward': totals['visual'],
                         'deferred_or_rejected_frames': gate.rejected, 'pending_at_end': gate.pending is not None})
    return grid, gate_rows


def persistence(route, branch):
    scorer = SpatialNoveltyScorer(SpatialConfig(visual=0, map=0, edge=0))
    scores, branch_score = {}, None
    for episode in range(1, 101):
        scorer.start_episode(route[0]['before'])
        total = 0.0
        for row in route:
            total += scorer.step(row['before'], row['after'], qualifying=row['qualifying'])['tile']
        if episode in (1, 2, 3, 5, 10, 25, 100):
            scores[str(episode)] = total
        if episode == 25:
            if route[-1]['after'] != branch[0]['before']:
                raise ValueError('Branch does not start where route ends')
            branch_score = sum(scorer.step(row['before'], row['after'], qualifying=row['qualifying'])['tile'] for row in branch[:15])
    return {'episodes': scores, 'qualifying_route_transitions': sum(row['qualifying'] for row in route),
            'branch_transitions': 15, 'branch_tile_reward_episode_25': branch_score,
            'familiar_per_tile_episode_25': scores['25'] / sum(row['qualifying'] for row in route),
            'branch_per_tile_episode_25': branch_score / 15,
            'description': 'Same recorded 76-step route repeated with one scorer; first 15 recorded Center steps appended in episode 25.'}


def benchmark(route, encoder):
    frames = [r['after_frame'] for r in route]
    result = {}
    for name, method in (('dhash', difference_hash), ('conv_simhash', encoder)):
        method(frames[0])
        started_wall, started_cpu = time.perf_counter(), time.process_time()
        for _ in range(3):
            for frame in frames:
                method(frame)
        elapsed, cpu = time.perf_counter() - started_wall, time.process_time() - started_cpu
        n = len(frames) * 3
        result[name] = {'frames': n, 'wall_seconds': elapsed, 'process_cpu_seconds': cpu,
                        'wall_ms_per_frame': 1000 * elapsed / n, 'cpu_ms_per_frame': 1000 * cpu / n}
    started_wall, started_cpu = time.perf_counter(), time.process_time()
    for _ in range(3):
        scorer = SpatialNoveltyScorer(SpatialConfig(radius=8, threshold=8))
        gate = TransitionSettlingGate()
        scorer.start_episode(route[0]['before'], encoder(route[0]['before_frame']))
        for row in route:
            visual_hash = encoder(row['after_frame'])
            was_pending = gate.pending is not None
            accepted = gate.observe(row['before'], row['after'], row['before_frame'], row['after_frame'], valid=row['valid'])
            visual = (row['after'], visual_hash) if accepted and (row['qualifying'] or was_pending) else None
            scorer.step(row['before'], row['after'], qualifying=row['qualifying'], visual_observation=visual)
    n = len(frames) * 3
    elapsed, cpu = time.perf_counter() - started_wall, time.process_time() - started_cpu
    result['gate_encode_and_score'] = {'transitions': n, 'wall_seconds': elapsed,
        'process_cpu_seconds': cpu, 'wall_ms_per_transition': 1000 * elapsed / n,
        'cpu_ms_per_transition': 1000 * cpu / n,
        'scope': 'preloaded 72x80 frames; excludes emulator, disk, multiprocessing and larger memory indices'}
    return result


def compare_edges(route):
    result = {}
    for mode in ('all', 'known_endpoints'):
        scorer = SpatialNoveltyScorer(SpatialConfig(tile=0, map=0, visual=0, edge_mode=mode))
        scorer.start_episode(route[0]['before'])
        reward = sum(scorer.step(row['before'], row['after'], qualifying=row['qualifying'])['edge'] for row in route)
        result[mode] = {'route_reward': reward, 'unique_edges_tracked': len(scorer.seen['edge']),
                        'episode_budget': scorer.config.edge_budget}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pairs', required=True)
    parser.add_argument('--route', required=True)
    parser.add_argument('--branch', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    started = time.perf_counter()
    route, route_sha = load_demo(args.route)
    branch, branch_sha = load_demo(args.branch)
    encoder = FrozenConvSimHash(0)
    pair_rows, rates = evaluate_pairs(args.pairs, encoder)
    grid, gate_rows = run_gate_and_grid(route, encoder)
    repeated = persistence(route, branch)
    timing = benchmark(route, encoder)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    (out / 'pairs.json').write_text(json.dumps(pair_rows, indent=2) + '\n')
    (out / 'grid.json').write_text(json.dumps(grid, indent=2) + '\n')
    (out / 'gate-steps.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in gate_rows))
    result = {'pair_count': len(pair_rows), 'threshold_rates': rates, 'persistence': repeated,
              'edge_comparison': compare_edges(route),
              'benchmark': timing, 'route_input_sha256': route_sha, 'branch_input_sha256': branch_sha,
              'pairs_spec_sha256': _sha(Path(args.pairs).read_bytes()),
              'source_sha256': {str(p): _sha(p.read_bytes()) for p in (Path(__file__), Path(__file__).with_name('visual_novelty_v2.py'), Path(__file__).with_name('visual_novelty.py'))},
              'projection_sha256': _sha(encoder.projection.tobytes()), 'python': sys.version,
              'numpy': np.__version__, 'platform': platform.platform(), 'elapsed_wall_seconds': time.perf_counter() - started,
              'limitations': ['Hand-picked visual-only pairs, six per class, one reviewer, no held-out data',
                 'Radius grid measures class counts on one route, not labeled spatial error rates',
                 'The screen-settling gate is a heuristic and cannot establish semantic synchronization',
                 'Branch uses a real recorded continuation; the repeated episodes are synthetic offline replays',
                 'CPU timings are unloaded/mixed-load single-process microbenchmarks, not PPO throughput',
                 'No real Diglett cave trajectory or emulator snapshot-lineage integration was evaluated']}
    (out / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
