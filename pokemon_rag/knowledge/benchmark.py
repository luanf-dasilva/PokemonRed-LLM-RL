"""Validate a draft knowledge benchmark and prepare a reference review template."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


def normalized(text):
    return ' '.join(text.casefold().split())


def check(benchmark, records, training, excluded_questions=()):
    cases = benchmark['cases']
    ids, questions = set(), set()
    records_by_id = {r['id']: r for r in records}
    training_questions = {normalized(r['question']) for r in training}
    training_questions.update(normalized(q) for q in excluded_questions if q.strip())
    for case in cases:
        if case['id'] in ids or normalized(case['question']) in questions:
            raise ValueError(f'Duplicate case ID or question: {case["id"]}')
        ids.add(case['id'])
        questions.add(normalized(case['question']))
        if normalized(case['question']) in training_questions:
            raise ValueError(f'Benchmark question exactly matches training: {case["id"]}')
        if not case['expected'].strip():
            raise ValueError(f'Empty expected answer: {case["id"]}')
        if case['category'] == 'unanswerable':
            if case['sources']:
                raise ValueError(f'Unanswerable case should not assume a source answer: {case["id"]}')
        elif not case['sources'] or any(ref not in records_by_id for ref in case['sources']):
            raise ValueError(f'Unknown or missing source record: {case["id"]}')
    return {'cases': len(cases), 'categories': dict(Counter(c['category'] for c in cases)),
            'exact_question_overlap_with_training': 0,
            'limitations': ['Exact-string checks do not rule out paraphrase or topical overlap.',
                            'Source IDs do not prove the reference answers; independent human review remains required.']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--benchmark', type=Path, required=True)
    parser.add_argument('--corpus', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--exclude-questions', type=Path, action='append', default=[],
                        help='Additional earlier JSON or JSONL question sets to check for exact overlap')
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    benchmark = json.loads(args.benchmark.read_text())
    records = [json.loads(line) for line in (args.corpus / 'canonical.jsonl').read_text().splitlines() if line.strip()]
    qa = [json.loads(line) for line in (args.corpus / 'reflections.jsonl').read_text().splitlines() if line.strip()]
    excluded = []
    for path in args.exclude_questions:
        content = path.read_text()
        data = ([json.loads(line) for line in content.splitlines() if line.strip()] if path.suffix == '.jsonl'
                else json.loads(content))
        if isinstance(data, dict):
            data = data['cases']
        for row in data:
            excluded.extend(value for value in (row.get('question'), row.get('query'), row.get('paraphrase'))
                            if isinstance(value, str) and value.strip())
    report = check(benchmark, records, qa, excluded)
    report['benchmark_sha256'] = hashlib.sha256(args.benchmark.read_bytes()).hexdigest()
    report['benchmark_status'] = benchmark['status']
    report['additional_overlap_files'] = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in args.exclude_questions}
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / 'validation.json').write_text(json.dumps(report, indent=2) + '\n')
    by_id = {r['id']: r for r in records}
    with (args.output / 'review.jsonl').open('x') as stream:
        for case in benchmark['cases']:
            review = {'id': case['id'], 'question': case['question'], 'expected': case['expected'],
                      'source_records': [by_id[ref] for ref in case['sources']],
                      'reference_supported': None, 'unambiguous': None, 'reviewer': None, 'notes': ''}
            stream.write(json.dumps(review, ensure_ascii=False) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
