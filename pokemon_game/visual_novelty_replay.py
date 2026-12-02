"""Replay a saved demonstration through exploratory novelty variants on CPU."""
import argparse
from collections import Counter
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from pokemon_game.visual_novelty import NoveltyConfig, NoveltyScorer, FrozenConvSimHash, difference_hash, hamming


def position(state):
    return tuple(int(state[key]) for key in ('map_id', 'x', 'y'))


def global_position(pos, regions):
    """Return the approximate world projection; never use it as state identity."""
    region = regions.get(pos[0])
    if region is None:
        return None
    map_x, map_y = region['coordinates']
    gx, gy = pos[1] + map_x + 20, pos[2] + map_y + 20
    return (gx, gy) if 0 <= gx < 476 and 0 <= gy < 484 else None


def legacy_key(pos, frame):
    """Existing BLAKE2 key computed on recorded downsampled frames (a proxy)."""
    pixels = np.asarray(frame, dtype=np.uint8)
    rows = np.linspace(0, pixels.shape[0] - 1, 12, dtype=int)
    cols = np.linspace(0, pixels.shape[1] - 1, 10, dtype=int)
    return hashlib.blake2b(bytes(pos) + (pixels[np.ix_(rows, cols)] // 32).tobytes(), digest_size=16).hexdigest()


def replay(demo, output, threshold=8):
    demo, output = Path(demo), Path(output)
    manifest_path = demo / 'manifest.json'
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    map_path = Path(__file__).resolve().parent.parent / 'v2/map_data.json'
    map_bytes = map_path.read_bytes()
    regions = {int(region['id']): region for region in json.loads(map_bytes)['regions']}
    files = sorted((demo / 'transitions').glob('*.npz'))
    if not files or len(files) != manifest['transitions']:
        raise ValueError('Demonstration files do not match the manifest transition count')
    base = NoveltyConfig(threshold=threshold)
    # V2-V6 isolate the additional features. The full proposal is separate
    # because adding a map bonus at V6 would confound its edge comparison.
    variants = {
        'V2_tile': (replace(base, visual=0, map=0, edge=0, decay=False), None),
        'V3_tile_dhash': (replace(base, map=0, edge=0, decay=False), 'dhash'),
        'V4_tile_simhash': (replace(base, map=0, edge=0, decay=False), 'simhash'),
        'V5_tile_simhash_decay': (replace(base, map=0, edge=0), 'simhash'),
        'V6_tile_simhash_decay_edge': (replace(base, map=0), 'simhash'),
        'combined_tile_visual_map_edge': (base, 'simhash'),
    }
    scorers = {name: NoveltyScorer(cfg) for name, (cfg, _) in variants.items()}
    encoder = FrozenConvSimHash(seed=0)
    totals = {name: Counter() for name in variants}
    baseline_totals = Counter()
    distances = {'dhash': [], 'simhash': []}
    input_sha = hashlib.sha256()
    output_rows = []
    episode, previous_after, legacy_seen, legacy_positions = None, None, set(), Counter()
    qualified, modes, visited_tiles, visited_maps, visited_edges = 0, Counter(), set(), set(), set()
    start_time = time.perf_counter()
    for path in files:
        contents = path.read_bytes()
        input_sha.update(path.name.encode() + b'\0' + contents)
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z['metadata'].item()))
            # The recorder stores three temporal grayscale frames, newest at index 0.
            frame_before = z['obs__screens'][:, :, 0].copy()
            frame_after = z['next__screens'][:, :, 0].copy()
        before, after = position(meta['state']), position(meta['next_state'])
        modes[(meta['state'].get('mode'), meta['next_state'].get('mode'))] += 1
        if episode != meta['episode']:
            episode = meta['episode']
            initial = {'dhash': difference_hash(frame_before), 'simhash': encoder(frame_before)}
            for name, scorer in scorers.items():
                method = variants[name][1]
                scorer.start_episode(before, initial.get(method))
            legacy_seen, legacy_positions = {legacy_key(before, frame_before)}, Counter({before: 1})
            previous_after = None
        elif previous_after != before:
            raise ValueError(f'Discontinuous state sequence at {path}')
        previous_after = after
        before_hashes = {'dhash': difference_hash(frame_before), 'simhash': encoder(frame_before)}
        after_hashes = {'dhash': difference_hash(frame_after), 'simhash': encoder(frame_after)}
        for name in distances:
            distances[name].append(hamming(before_hashes[name], after_hashes[name]))
        is_qualifying = (meta['state'].get('mode') == 'overworld' and meta['next_state'].get('mode') == 'overworld'
                         and int(meta['action']) in (0, 1, 2, 3) and before != after)
        qualified += int(is_qualifying)
        visited_tiles.update((before, after)); visited_maps.update((before[0], after[0]))
        if before != after:
            visited_edges.add(tuple(sorted((before, after))))
        scores = {}
        for name, scorer in scorers.items():
            method = variants[name][1]
            score = scorer.step(before, after, after_hashes.get(method), qualifying=is_qualifying)
            totals[name].update(score)
            scores[name] = score
        # Existing RewardFeatures only checks post-battle state and displacement.
        legacy = 0.0
        if meta['next_state'].get('mode') == 'overworld' and before != after:
            key = legacy_key(after, frame_after)
            if key not in legacy_seen and legacy_positions[after] < 4:
                legacy = .025
                legacy_seen.add(key); legacy_positions[after] += 1
        observed = meta.get('reward_components', {}).get('explore')
        if observed is None:
            raise ValueError(f'No recorded exploration reward in {path}')
        baseline_totals.update({'V0_recorded_original_explore': float(observed), 'V1_legacy_hash_proxy': legacy})
        output_rows.append({'file': path.name, 'episode': episode, 'episode_step': meta['episode_step'],
                            'before': before, 'after': after, 'qualifying': is_qualifying,
                            'before_global': global_position(before, regions),
                            'after_global': global_position(after, regions),
                            'recorded_explore': observed, 'legacy_hash_proxy': legacy,
                            'distance': {name: hamming(before_hashes[name], after_hashes[name]) for name in distances},
                            'rewards': scores})
    elapsed = time.perf_counter() - start_time
    projected = [global_position(pos, regions) for pos in visited_tiles]
    summary = {'format_version': 1, 'demo': str(demo), 'source': manifest.get('source'),
               'rom_sha256': manifest.get('rom_sha256'), 'start_sha256': manifest.get('start_sha256'),
               'manifest_sha256': hashlib.sha256(manifest_bytes).hexdigest(),
               'transition_files_sha256': input_sha.hexdigest(), 'transition_count': len(files),
               'episodes': manifest.get('episodes'), 'qualifying_movements': qualified,
               'unique_positions': len(visited_tiles), 'unique_maps': len(visited_maps),
               'unique_projected_positions': len(set(p for p in projected if p is not None)),
               'positions_without_projection': sum(p is None for p in projected),
               'map_data_sha256': hashlib.sha256(map_bytes).hexdigest(),
               'unique_undirected_edges': len(visited_edges), 'mode_pairs': {str(k): v for k, v in modes.items()},
               'cpu_replay_elapsed_seconds': round(elapsed, 3),
               'configuration': {name: {'config': asdict(cfg), 'visual_method': method} for name, (cfg, method) in variants.items()},
               'projection_seed': encoder.seed, 'projection_sha256': hashlib.sha256(encoder.projection.tobytes()).hexdigest(),
               'source_sha256': {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(__file__), Path(__file__).with_name('visual_novelty.py'))},
               'baseline_sums': dict(baseline_totals),
               'variant_component_sums': {name: dict(value) for name, value in totals.items()},
               'visual_classes_per_variant': {name: sum(map(len, s.classes.values())) for name, s in scorers.items()},
               'class_overflows': {name: s.overflow for name, s in scorers.items()},
               'adjacent_hamming': {name: {'min': min(ds), 'median': float(np.median(ds)), 'max': max(ds)} for name, ds in distances.items()},
               'limitations': ['Offline recorded frames, not PPO training or policy outcomes',
                  'V0 is the recorded environment exploration component, not a rerun of upstream PPO',
                  'V1 is a proxy using downsampled grayscale observations, not the original full screen',
                  'Threshold is illustrative and uncalibrated; adjacent frames are not labeled similarity pairs',
                  'No snapshot ancestry or checkpoint persistence is reconstructed',
                  'Unqualified displacements are not entered into the prototype discovery memory',
                  'World projection can collide and is used only for reporting',
                  'Visual classes are per-map, greedy, order-dependent and capped',
                  'V7 frontier-directed exploration is undefined and not evaluated']}
    output.mkdir(parents=True, exist_ok=False)
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    (output / 'steps.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in output_rows))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--demo', required=True, help='Demonstration folder with manifest and transition NPZs')
    parser.add_argument('--output', required=True, help='New output directory')
    parser.add_argument('--threshold', type=int, default=8, help='Illustrative Hamming threshold; calibrate before use')
    args = parser.parse_args()
    print(json.dumps(replay(args.demo, args.output, args.threshold), indent=2))


if __name__ == '__main__':
    main()
