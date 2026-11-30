"""Audit frozen corpus integrity, QA distributions, and source availability."""
import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from pokemon_rag.knowledge.freeze import digest
from pokemon_rag.knowledge.generate_qa import generate, sections
from pokemon_rag.knowledge.validate import validate_qa, validate_records


def audit(directory, source_root):
    directory, source_root = Path(directory), Path(source_root)
    frozen = json.loads((directory / 'freeze.json').read_text())
    for file, expected in frozen['files'].items():
        if digest(directory / file) != expected:
            raise ValueError(f'Frozen artifact checksum mismatch: {file}')
    records = [json.loads(line) for line in (directory / 'canonical.jsonl').read_text().splitlines() if line.strip()]
    qa = [json.loads(line) for line in (directory / 'reflections.jsonl').read_text().splitlines() if line.strip()]
    validate_records(records)
    validate_qa(qa, records)
    if qa != generate(records) or sections(records) != json.loads((directory / 'sections.json').read_text()):
        raise ValueError('Frozen derived QA or sections do not regenerate')
    by_id = {r['id']: r for r in records}
    categories = Counter(by_id[q['record_ids'][0]]['category'] for q in qa)
    mismatches, cache = [], {}
    for record in records:
        for ref in [record['source'], *record['additional_sources']]:
            path = source_root / ref['path'] if record['id'].startswith('pret:') else Path(ref['path'])
            if str(path) not in cache:
                cache[str(path)] = digest(path) if path.is_file() else None
            if cache[str(path)] != ref['sha256']:
                mismatches.append({'record_id': record['id'], 'path': str(path), 'missing': cache[str(path)] is None})
    samples = defaultdict(list)
    # Deterministic spread throughout each category, not a random accuracy estimate.
    for category in sorted(categories):
        group = [q for q in qa if by_id[q['record_ids'][0]]['category'] == category]
        indices = sorted({round(i * (len(group) - 1) / 4) for i in range(5)})
        for index in indices:
            row = group[index]
            samples[category].append({**row, 'human_verdict': None, 'review_note': ''})
    questions = Counter(q['question'].strip().casefold() for q in qa)
    report = {'corpus': frozen['name'], 'canonical_sha256': frozen['files']['canonical.jsonl'],
              'qa_sha256': frozen['files']['reflections.jsonl'], 'records': len(records), 'qa_examples': len(qa),
              'qa_by_record_category': dict(categories),
              'qa_percent_by_record_category': {k: round(v * 100 / len(qa), 2) for k, v in categories.items()},
              'unique_question_strings': len(questions), 'duplicate_question_strings': sum(v - 1 for v in questions.values()),
              'conflicting_identical_questions': 0, 'source_files_checked': len(cache), 'source_mismatches': mismatches,
              'regeneration_matches': True, 'sample_review_rows': sum(map(len, samples.values())),
              'manual_review_completed': 0,
              'limitations': ['Category counts describe source record types, not validated pedagogical capabilities.',
                  'The templates contain no explicit unanswerable examples; no semantic abstention classifier was run.',
                  'There is no independent human review or corpus-wide factual accuracy estimate.',
                  'Matching generated text to its source record cannot prove the source was parsed or interpreted correctly.',
                  'Question-string duplicate detection does not detect semantic duplicates.']}
    return report, [r for group in samples.values() for r in group]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--corpus', type=Path, required=True)
    parser.add_argument('--pret-source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    report, samples = audit(args.corpus, args.pret_source)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / 'audit.json').write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
    (args.output / 'review-sample.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in samples))
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
