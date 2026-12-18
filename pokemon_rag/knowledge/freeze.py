"""Create a verified, independently stored snapshot of a canonical corpus."""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import faiss

from pokemon_rag.knowledge.generate_qa import generate, sections
from pokemon_rag.knowledge.validate import validate_qa, validate_records


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def freeze(source, destination):
    source, destination = Path(source).resolve(strict=True), Path(destination).resolve()
    if destination.exists() or source in destination.parents:
        raise ValueError('Destination must be new and outside the source corpus')
    files = ('canonical.jsonl', 'reflections.jsonl', 'sections.json', 'chunks.json', 'pokemon.index',
             'index_metadata.json', 'manifest.json', 'tables-for-review.jsonl',
             'pokeapi-audit.json', 'retrieval-evaluation.json')
    manifest = json.loads((source / 'manifest.json').read_text())
    index = json.loads((source / 'index_metadata.json').read_text())
    for filename, expected in (('canonical.jsonl', manifest['canonical_sha256']),
                               ('reflections.jsonl', manifest['qa_sha256']),
                               ('chunks.json', index['chunks_sha256']), ('pokemon.index', index['index_sha256'])):
        if digest(source / filename) != expected:
            raise ValueError(f'Input checksum mismatch: {filename}')
    records = [json.loads(line) for line in (source / 'canonical.jsonl').read_text().splitlines() if line.strip()]
    qa = [json.loads(line) for line in (source / 'reflections.jsonl').read_text().splitlines() if line.strip()]
    validate_records(records)
    validate_qa(qa, records)
    if qa != generate(records) or json.loads((source / 'sections.json').read_text()) != sections(records):
        raise ValueError('Derived QA or sections do not match canonical records and current generation code')
    docs = json.loads((source / 'chunks.json').read_text())
    if len(records) != manifest['records'] or len(qa) != manifest['qa_examples'] or not docs:
        raise ValueError('Corpus counts do not match manifest')
    vector_index = faiss.read_index(str(source / 'pokemon.index'))
    if vector_index.ntotal != len(docs) or vector_index.metric_type != faiss.METRIC_INNER_PRODUCT:
        raise ValueError('FAISS index and chunk metadata are inconsistent')
    source_files = [Path('pokemon_rag/knowledge') / name for name in
                    ('schemas.py', 'pret_pokered.py', 'generate_qa.py', 'build.py', 'validate.py', 'html_tables.py', 'pokeapi.py')]
    source_files += [Path('pokemon_rag/build_index.py'), Path('pokemon_game/pret_data.py'),
                     Path('research/pokered/source_manifest.json'), Path('research/pokered/canonical_source_manifest.json')]
    commit = subprocess.run(['git', 'rev-parse', 'HEAD'], check=True, capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(['git', 'status', '--porcelain'], check=True, capture_output=True, text=True).stdout.strip())
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.corpus-freeze-', dir=destination.parent) as temp:
        temp_path = Path(temp) / 'snapshot'
        temp_path.mkdir()
        for filename in files:
            shutil.copy2(source / filename, temp_path / filename)
        provenance = temp_path / 'provenance'
        for path in source_files:
            target = provenance / path
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
        frozen = {'name': 'Canonical Red v1', 'source_directory': str(source), 'git_commit': commit,
                  'working_tree_dirty': dirty, 'records': len(records), 'qa_examples': len(qa), 'chunks': len(docs),
                  'files': {filename: digest(temp_path / filename) for filename in files},
                  'source_code_sha256': {str(path): digest(path) for path in source_files},
                  'note': 'Integrity snapshot, not independently verified facts or proof of a clean Git commit.'}
        (temp_path / 'freeze.json').write_text(json.dumps(frozen, indent=2) + '\n')
        os.rename(temp_path, destination)
    return frozen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(freeze(args.source, args.output), indent=2))


if __name__ == '__main__':
    main()
