"""Compare API and disassembly learnsets without silently resolving disagreements."""
import argparse
import json
import re
from pathlib import Path


def move_key(value):
    if value == 'PSYCHIC_M':
        return 'PSYCHIC'
    return re.sub(r'[^A-Z0-9]', '', value.upper())


def compare(records, source_dir):
    by_id = {r['id']: r for r in records}
    source_dir = Path(source_dir)
    base = (source_dir / 'data/pokemon/base_stats.asm').read_text()
    paths = re.findall(r'^INCLUDE "(data/pokemon/base_stats/[^\"]+\.asm)"', base, re.M)
    paths.append('data/pokemon/base_stats/mew.asm')
    if len(paths) != 151:
        raise ValueError(f'Expected 151 Pokédex-order species paths, got {len(paths)}')
    rows = []
    for dex_id, path in enumerate(paths, 1):
        match = re.search(r'db\s+DEX_([A-Z0-9_]+)', (source_dir / path).read_text())
        if not match:
            raise ValueError(f'Missing species ID in {path}')
        key = match.group(1)
        pret = by_id[f'pret:learnset:{key}']
        api = by_id[f'pokeapi:external_learnset:{dex_id}']
        left = {(x['level'], move_key(x['move'])) for x in pret['attributes']['level_up'] if x['level'] > 1}
        right = {(x['level'], move_key(x['move'])) for x in api['attributes']['level_up'] if x['level'] > 1}
        if left != right:
            rows.append({'species': key, 'dex_id': dex_id,
                         'pret_only': sorted(left - right), 'pokeapi_only': sorted(right - left),
                         'pret_record_id': pret['id'], 'pokeapi_record_id': api['id']})
    return {'compared_species': len(paths), 'species_with_differences': len(rows), 'differences': rows,
            'limitations': ['Name normalization is heuristic and needs review.',
                            'Level-1 entries and evolution, starting and TM/HM moves are excluded.',
                            'Differences are not automatically resolved or used as verified facts.']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--canonical', type=Path, required=True)
    parser.add_argument('--source-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    rows = [json.loads(line) for line in args.canonical.read_text().splitlines() if line.strip()]
    report = compare(rows, args.source_dir)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False)
        stream.write('\n')
    print(f"Compared {report['compared_species']} species; {report['species_with_differences']} need review.")


if __name__ == '__main__':
    main()
