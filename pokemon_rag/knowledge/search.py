"""Search a canonical RAG index using dense or hybrid retrieval."""
import argparse
import json
from pathlib import Path

from pokemon_rag.knowledge.hybrid import HybridRetriever
from pokemon_rag.retrieval_experiments import generation_one_verified
from pokemon_rag.retriever import PokemonRetriever


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('query')
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--method', choices=('dense', 'hybrid'), default='hybrid')
    parser.add_argument('-k', type=int, default=4)
    parser.add_argument('--expand-links', action='store_true', help='Expand a bounded set of entity links in hybrid mode')
    args = parser.parse_args()
    if args.expand_links and args.method != 'hybrid':
        parser.error('--expand-links requires --method hybrid')
    dense = PokemonRetriever(args.data_dir)
    retriever = HybridRetriever(dense, args.data_dir / 'canonical.jsonl') if args.method == 'hybrid' else dense
    kwargs = {'expand_links': True} if args.expand_links else {}
    results = retriever.retrieve(args.query, k=args.k, predicate=generation_one_verified, **kwargs)
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
