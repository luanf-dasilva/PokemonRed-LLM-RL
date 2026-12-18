"""Compute reproducible dataset indicators and prepare source-linked manual review."""
import argparse
import collections
import json
import random
import re
from pathlib import Path


def normalized(text):
    return re.sub(r'\W+', ' ', text.casefold()).strip()


def audit(rows, chunks, sample_size=32, seed=0):
    by_id = {chunk['id']: chunk for chunk in chunks}
    pairs, questions, stages, sources = collections.Counter(), collections.defaultdict(set), collections.Counter(), collections.Counter()
    context_flags, abstention_flags, missing = [], [], []
    for index, row in enumerate(rows):
        q, a = row['question'], row['answer']
        pairs[(normalized(q), normalized(a))] += 1
        questions[normalized(q)].add(normalized(a))
        stages[row.get('stage', 'missing')] += 1
        for source in row.get('source_ids', []):
            sources[source] += 1
            if source not in by_id:
                missing.append({'index': index + 1, 'source_id': source})
        if re.search(r'\b(?:he|him|his|she|her|hers|it|its|they|them|their|there|this|that|these|those)\b',
                     f'{q} {a}', flags=re.IGNORECASE):
            context_flags.append(index + 1)
        if re.search(r"\b(?:unknown|uncertain|insufficient|cannot determine|can't determine|do not know|don't know)\b",
                     a, flags=re.IGNORECASE):
            abstention_flags.append(index + 1)
    duplicate_count = sum(count - 1 for count in pairs.values() if count > 1)
    different_answers = [{'question': q, 'answers': sorted(answers)} for q, answers in questions.items()
                         if len(answers) > 1]
    generator = random.Random(seed)
    indices = sorted(generator.sample(range(len(rows)), min(sample_size, len(rows))))
    review = []
    for index in indices:
        row = rows[index]
        review.append({'line': index + 1, **row, 'source_passages': [
            {'id': item, 'section': by_id[item].get('section'), 'text': by_id[item].get('text'),
             'source': by_id[item].get('source')} for item in row.get('source_ids', []) if item in by_id],
            'factual_accuracy': None, 'answer_complete': None, 'context_independent': None,
            'contradiction': None, 'notes': ''})
    return {'examples': len(rows), 'unique_normalized_question_answer_pairs': len(pairs),
        'exact_normalized_duplicate_rows': duplicate_count,
        'exact_normalized_duplicate_fraction': duplicate_count / len(rows) if rows else 0,
        'same_question_different_answer_groups': different_answers,
        'stages': dict(stages), 'unique_source_chunks': len(sources), 'source_example_counts': dict(sources),
        'pronoun_or_deictic_flagged_rows': context_flags, 'abstention_phrase_flagged_rows': abstention_flags,
        'missing_source_references': missing, 'manual_review_sample_size': len(review), 'manual_review_seed': seed,
        'limitations': ['Pronouns and deictics are flags, not proof of ambiguity.',
          'Different answers to the same normalized question require manual contradiction review.',
          'Exact duplicate counts do not capture paraphrases or semantically duplicate facts.',
          'Abstention phrase counts are not a measure of appropriate uncertainty.',
          'Factual accuracy, completeness, early-game coverage and contradiction rates require source review.']}, review


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--chunks', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--sample-size', type=int, default=32)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    if args.sample_size < 1:
        parser.error('sample-size must be positive')
    rows = [json.loads(line) for line in args.dataset.read_text().splitlines() if line.strip()]
    chunks = json.loads(args.chunks.read_text())
    summary, review = audit(rows, chunks, args.sample_size, args.seed)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n')
    (args.output / 'manual-review.jsonl').write_text(''.join(json.dumps(item, ensure_ascii=False) + '\n'
                                                           for item in review))
    print(json.dumps({key: summary[key] for key in ('examples', 'unique_normalized_question_answer_pairs',
          'exact_normalized_duplicate_rows', 'unique_source_chunks', 'stages', 'manual_review_sample_size')}, indent=2))


if __name__ == '__main__':
    main()
