"""Export source-defined map warps separately from frozen Canonical Red v1."""
import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from pokemon_game.pret_data import REVISION, parse_constants
from pokemon_rag.knowledge.pret_pokered import extract, source


def parse_warps(root):
    root = Path(root)
    # This validates every pinned input file, including headers and object files.
    extract(root)
    maps = parse_constants((root / 'constants/map_constants.asm').read_text(), 'maps')
    data = {}
    for header in sorted((root / 'data/maps/headers').glob('*.asm')):
        found = re.search(r'^\s*map_header\s+\w+\s*,\s*([A-Z0-9_]+)', header.read_text(), re.M)
        if not found or found.group(1) not in maps:
            raise ValueError(f'Cannot identify map in {header}')
        key = found.group(1)
        objects = root / 'data/maps/objects' / header.name
        if objects.exists():
            object_map = re.search(r'^\s*def_warps_to\s+([A-Z0-9_]+)', objects.read_text(), re.M)
            if object_map and object_map.group(1) in maps:
                # A duplicate Route 7 header uses the original constant; its
                # object table explicitly identifies the distinct copy map.
                key = object_map.group(1)
        if key in data:
            raise ValueError(f'Duplicate map header: {key}')
        entries = []
        if objects.exists():
            for line in objects.read_text().splitlines():
                if not re.match(r'^\s*warp_event\s', line):
                    continue
                match = re.match(r'^\s*warp_event\s+(\d+)\s*,\s*(\d+)\s*,\s*([A-Z0-9_]+)\s*,\s*(\d+)(?:\s|;|$)', line)
                if not match:
                    raise ValueError(f'Unrecognized warp in {objects}: {line}')
                x, y, target, target_warp = match.groups()
                entries.append({'x': int(x), 'y': int(y), 'target': target, 'target_warp': int(target_warp)})
        data[key] = {'header': header, 'objects': objects, 'warps': entries}
    rows = []
    for map_name, meta in sorted(data.items()):
        for index, warp in enumerate(meta['warps'], 1):
            target = warp['target']
            if target != 'LAST_MAP' and target not in maps:
                raise ValueError(f'Unknown target map {target}')
            target_data = data.get(target)
            position = None
            if target_data and 1 <= warp['target_warp'] <= len(target_data['warps']):
                destination = target_data['warps'][warp['target_warp'] - 1]
                position = {'x': destination['x'], 'y': destination['y']}
            classification = ('dynamic_last_map' if target == 'LAST_MAP' else
                              'source_defined_destination' if position else 'unresolved_destination_index')
            sources = [source(root, str(meta['header'].relative_to(root))),
                       source(root, str(meta['objects'].relative_to(root))),
                       source(root, 'macros/scripts/maps.asm')]
            if position:
                sources.append(source(root, str(target_data['objects'].relative_to(root))))
            rows.append({'id': f'pret:warp:{map_name}:{index}', 'generation': 1, 'version': 'red',
                         'map': map_name, 'map_id': maps[map_name]['id'], 'source_warp_index_1based': index,
                         'x': warp['x'], 'y': warp['y'], 'destination_map': target,
                         'destination_map_id': maps[target]['id'] if target in maps else None,
                         'destination_warp_index_1based': warp['target_warp'],
                         'destination_coordinates': position, 'classification': classification,
                         'verification_status': 'automatically_parsed_from_pinned_source', 'sources': sources,
                         'limitations': ['Warp data does not establish walkability, event prerequisites, or reachability.',
                                         'Scripted overrides may change runtime behavior.']})
    return rows


def build(root, output):
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    rows = parse_warps(root)
    output.mkdir(parents=True, exist_ok=False)
    for label, predicate in (('static', lambda r: r['classification'] == 'source_defined_destination'),
                             ('unresolved', lambda r: r['classification'] != 'source_defined_destination')):
        (output / f'{label}-warps.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False, sort_keys=True) + '\n'
            for r in rows if predicate(r)), encoding='utf-8')
    manifest = {'format': 'pokemon-red-warp-overlay-v1', 'source_revision': REVISION, 'warps': len(rows),
                'classifications': dict(Counter(r['classification'] for r in rows)),
                'files': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in output.glob('*.jsonl')},
                'limitations': ['Separate overlay: frozen Canonical Red v1 is unchanged.',
                                'Source-defined warps may be blocked or changed by scripts.',
                                'No QA or memory training data is derived from these warps automatically.']}
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-dir', type=Path, default=Path('pokemon_rag/data/pret-pokered-full-1982c0c7'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build(args.source_dir, args.output), indent=2))


if __name__ == '__main__':
    main()
