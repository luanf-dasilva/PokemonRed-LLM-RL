"""Build a new canonical corpus and derived RAG/MeMo inputs without overwriting controls."""
import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from pokemon_rag.knowledge.generate_qa import generate, sections
from pokemon_rag.knowledge.html_tables import extract_tables
from pokemon_rag.knowledge.pret_pokered import REVISION, extract
from pokemon_rag.knowledge.schemas import KnowledgeRecord
from pokemon_rag.knowledge.validate import validate_qa, validate_records
from pokemon_rag.retrieval_experiments import generation_one_verified


def legacy_records(path):
    result, seen = [], set()
    for row in json.loads(Path(path).read_text(encoding='utf-8')):
        if not generation_one_verified(row):
            continue
        raw = json.dumps(row, ensure_ascii=False, sort_keys=True).encode()
        digest = hashlib.sha256(raw).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        is_walk = row['site'] == 'bulbapedia'
        key = hashlib.sha256((row['source'] + '\0' + row['section'] + '\0' + row['text']).encode()).hexdigest()[:20]
        if is_walk:
            part = row.get('part')
            raw_path = Path(f'pokemon_rag/data/raw/part_{part}.html') if part in (1, 2, 3) else Path(f'pokemon_rag/data/raw/bulbapedia/bulbapedia-walkthrough-{part}.html')
            if not raw_path.is_file():
                raise FileNotFoundError(f'Missing cached source HTML for walkthrough part {part}: {raw_path}')
            content = raw_path.read_bytes()
            found = re.search(rb'"wgRevisionId":(\d+)', content)
            source_revision = found.group(1).decode() if found else 'unknown'
            source_digest = hashlib.sha256(content).hexdigest()
            attributes = {'text': row['text'], 'location': row.get('location', ''), 'part': part,
                          'heading': row['section']}
            category, status = 'walkthrough', 'extracted_walkthrough_unverified'
            source_path = str(raw_path)
        else:
            raw_path = Path('pokemon_rag/structured_knowledge.json')
            source_digest = hashlib.sha256(raw_path.read_bytes()).hexdigest()
            source_revision = 'upstream-revision-unknown; curated-file-sha256:' + source_digest
            source_path = str(raw_path)
            attributes = {k: v for k, v in row.items() if k in ('event', 'location', 'target', 'prerequisites',
                          'unlocks', 'region', 'entrance', 'exit', 'next_major_destination', 'leader', 'badge',
                          'specialization', 'recommended_attack_types', 'additional_sources', 'source_section')}
            category = {'progression': 'story_progression', 'geography': 'geography', 'gym': 'gym'}[row['category']]
            status = 'curated_source_grounded_unverified'
        result.append(KnowledgeRecord.model_validate({'id': f'legacy:{category}:{key}', 'entity': row['section'],
            'category': category, 'attributes': attributes, 'relations': [], 'verification_status': status,
            'source': {'url': row['source'], 'revision': source_revision, 'sha256': source_digest, 'path': source_path}}).model_dump())
    return result


def build(root, output, legacy, pokeapi_dir=None):
    output = Path(output)
    if output.exists():
        raise FileExistsError(f'Choose a new output directory: {output}')
    records, notes = extract(root)
    if legacy is not None:
        records.extend(legacy_records(legacy))
    if pokeapi_dir is not None:
        from pokemon_rag.knowledge.pokeapi import extract as extract_pokeapi
        paths = sorted(Path(pokeapi_dir).glob('*.json'))
        if not paths:
            raise ValueError('No cached PokéAPI JSON files found')
        records.extend(extract_pokeapi(path) for path in paths)
    validate_records(records)
    qa = generate(records)
    validate_qa(qa, records)
    docs = sections(records)
    tables, seen_pages = [], set()
    for row in records:
        if row['category'] != 'walkthrough' or row['source']['url'] in seen_pages:
            continue
        seen_pages.add(row['source']['url'])
        raw = Path(row['source']['path']).read_text(encoding='utf-8')
        tables.extend(extract_tables(raw, row['source']['url'], row['attributes']['part'],
                                     row['source']['revision'], row['source']['sha256']))
    output.mkdir(parents=True, exist_ok=False)
    (output / 'canonical.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False, sort_keys=True) + '\n' for r in records), encoding='utf-8')
    (output / 'reflections.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False, sort_keys=True) + '\n' for r in qa), encoding='utf-8')
    (output / 'sections.json').write_text(json.dumps(docs, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    (output / 'tables-for-review.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False, sort_keys=True) + '\n' for r in tables), encoding='utf-8')
    manifest = {'schema_version': 1, 'pret_revision': REVISION, 'records': len(records), 'qa_examples': len(qa),
                'categories': dict(Counter(r['category'] for r in records)), 'tables_for_review': len(tables), 'notes': notes,
                'canonical_sha256': hashlib.sha256((output / 'canonical.jsonl').read_bytes()).hexdigest(),
                'qa_sha256': hashlib.sha256((output / 'reflections.jsonl').read_bytes()).hexdigest(),
                'limitations': ['Automatically parsed does not mean empirically verified.',
                    'Map connections do not prove reachability; warps and event prerequisites are not exported.',
                    'Move effects may override power; nominal accuracy is not guaranteed hit probability.',
                    'Encounter slot weights are conditional on an encounter; rod and static encounters are omitted.',
                    'Curated and walkthrough facts require review; legacy walkthrough covers only cached pages.',
                    'HTML table cells are retained for review and are not included in the RAG index or training examples.',
                    'PokéAPI import includes only Red/Blue positive-level moves; current stats, types and other modern values are excluded.',
                    'Reflection examples are training data; independent held-out factual evaluation is required.']}
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(manifest, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-dir', type=Path, default=Path('pokemon_rag/data/pret-pokered-full-1982c0c7'))
    parser.add_argument('--legacy-sections', type=Path, default=Path('pokemon_rag/data/expanded-bulbapedia-clean/sections.json'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--pokeapi-dir', type=Path, help='Optional directory of cached Pokémon API JSON')
    args = parser.parse_args()
    build(args.source_dir, args.output, args.legacy_sections, args.pokeapi_dir)


if __name__ == '__main__':
    main()
