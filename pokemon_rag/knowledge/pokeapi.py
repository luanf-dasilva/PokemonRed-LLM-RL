"""Cache PokéAPI Pokémon records and extract only explicitly Red/Blue level-up moves."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import requests
from pokemon_rag.knowledge.schemas import KnowledgeRecord

USER_AGENT = 'PokemonRedExperiments-Knowledge/1.0'


def extract(path):
    path = Path(path)
    raw = path.read_bytes()
    payload = json.loads(raw)
    pokemon_id = payload.get('id')
    if isinstance(pokemon_id, bool) or not isinstance(pokemon_id, int) or not 1 <= pokemon_id <= 151 or not payload.get('is_default'):
        raise ValueError(f'Not a default Generation I species: {path}')
    if not any(x.get('version', {}).get('name') == 'red' for x in payload.get('game_indices', [])):
        raise ValueError(f'Pokémon has no Red game index: {path}')
    learned = set()
    for entry in payload.get('moves', []):
        move = entry.get('move', {}).get('name')
        for detail in entry.get('version_group_details', []):
            level = detail.get('level_learned_at')
            if (detail.get('version_group', {}).get('name') == 'red-blue' and
                    detail.get('move_learn_method', {}).get('name') == 'level-up' and
                    isinstance(level, int) and not isinstance(level, bool) and 1 <= level <= 100 and
                    isinstance(move, str) and move):
                learned.add((level, move))
    digest = hashlib.sha256(raw).hexdigest()
    name = payload['name']
    source = {'url': f'https://pokeapi.co/api/v2/pokemon/{pokemon_id}/', 'path': str(path),
              'revision': 'snapshot-sha256:' + digest, 'sha256': digest}
    return KnowledgeRecord.model_validate({'id': f'pokeapi:external_learnset:{pokemon_id}',
        'entity': name.replace('-', ' ').title(), 'category': 'external_learnset',
        'attributes': {'pokemon_id': pokemon_id, 'species_api_name': name,
                       'version_group': 'red-blue',
                       'level_up': [{'level': level, 'move': move} for level, move in sorted(learned)],
                       'scope_note': 'Only positive-level Red/Blue level-up entries; modern fields omitted.'},
        'relations': [], 'source': source,
        'verification_status': 'api_red_blue_filtered_unverified'}).model_dump()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True, help='New directory for cached JSON snapshots')
    parser.add_argument('--limit', type=int, default=151, help='Fetch IDs 1 through N, at most 151')
    parser.add_argument('--delay', type=float, default=1.0, help='Minimum seconds between requests')
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if not 1 <= args.limit <= 151 or args.delay < 0.2:
        parser.error('limit must be 1..151 and delay at least 0.2 seconds')
    args.output.mkdir(parents=True, exist_ok=False)
    for index in range(1, args.limit + 1):
        started = time.monotonic()
        url = f'https://pokeapi.co/api/v2/pokemon/{index}/'
        response = requests.get(url, headers={'User-Agent': USER_AGENT}, timeout=30)
        response.raise_for_status()
        path = args.output / f'{index:03d}.json'
        path.write_bytes(response.content)
        extract(path)
        print(f'Cached Red/Blue learnset for Pokémon {index}/{args.limit}', flush=True)
        if index < args.limit:
            time.sleep(max(0, args.delay - (time.monotonic() - started)))


if __name__ == '__main__':
    main()
