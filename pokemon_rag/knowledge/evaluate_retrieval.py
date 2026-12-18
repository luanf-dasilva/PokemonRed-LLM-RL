"""Compare dense and hybrid retrieval on record-labelled factual queries."""
import argparse
import json
from pathlib import Path

from pokemon_rag.knowledge.hybrid import HybridRetriever
from pokemon_rag.retrieval_experiments import generation_one_verified
from pokemon_rag.retriever import PokemonRetriever


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--cases', type=Path, default=Path('research/pokered/canonical-retrieval-cases.json'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('-k', type=int, default=4)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.k < 1:
        parser.error('k must be positive')
    cases = json.loads(args.cases.read_text())
    dense = PokemonRetriever(args.data_dir)
    hybrid = HybridRetriever(dense, args.data_dir / 'canonical.jsonl')
    rows = []
    for case in cases:
        for condition, retriever in (('dense', dense), ('hybrid', hybrid)):
            docs = retriever.retrieve(case['query'], k=args.k, predicate=generation_one_verified)
            rank = next((i for i, d in enumerate(docs, 1) if d.get('record_id') in case['relevant_record_ids']), None)
            rows.append({'id': case['id'], 'condition': condition, 'query': case['query'], 'rank': rank,
                         'retrieved_record_ids': [d.get('record_id') for d in docs]})
    summary = {}
    for condition in ('dense', 'hybrid'):
        selected = [r for r in rows if r['condition'] == condition]
        summary[condition] = {'queries': len(selected), 'hits_at_k': sum(r['rank'] is not None for r in selected),
                              'hit_rate_at_k': sum(r['rank'] is not None for r in selected) / len(selected),
                              'mrr_at_k': sum(1 / r['rank'] if r['rank'] else 0 for r in selected) / len(selected)}
    report = {'k': args.k, 'cases_file': str(args.cases), 'summary': summary, 'results': rows,
              'limitations': ['Small record-specific development set; not a general benchmark.',
                              'Relevance labels identify a single expected source; other retrieved facts may also be useful.',
                              'This evaluates retrieval, not answer accuracy or gameplay.',
                              'Queries are independently phrased but cover facts present in memory training examples.']}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False)
        stream.write('\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
