"""Record matching memory answers and RAG passages for manual review."""
import argparse
import json
import time
from pathlib import Path

from pokemon_rag.memo import MemoryModel
from pokemon_rag.retrieval_experiments import generation_one_verified
from pokemon_rag.retriever import PokemonRetriever


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--memory-model', type=Path, required=True)
    parser.add_argument('--memory-device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--index-path', type=Path, default=Path('pokemon_rag/data/expanded-bulbapedia-clean'))
    parser.add_argument('--cases', type=Path, default=Path('pokemon_rag/evaluation_cases.json'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('-k', type=int, default=4)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.k < 1:
        parser.error('k must be positive')
    memory, rag = MemoryModel(args.memory_model, device=args.memory_device), PokemonRetriever(args.index_path)
    rows = []
    for case in json.loads(args.cases.read_text()):
        start = time.perf_counter()
        answer = memory.answer(case['query'])
        memory_seconds = time.perf_counter() - start
        start = time.perf_counter()
        docs = rag.retrieve(case['query'], k=args.k, predicate=generation_one_verified)
        rows.append({'id': case['id'], 'query': case['query'], 'expected_relevant_sections': case['relevant'],
                     'memory_answer': answer, 'memory_seconds': memory_seconds,
                     'rag_documents': docs, 'rag_seconds': time.perf_counter() - start,
                     'memory_correct': None, 'notes': ''})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump({'memory_manifest': memory.manifest, 'k': args.k,
                   'limitations': ['Correctness requires manual review; semantic relevance is not factual accuracy.',
                                   'Inference timings exclude model and index loading.'], 'cases': rows},
                  stream, indent=2, ensure_ascii=False)
        stream.write('\n')
    print(f'Wrote {len(rows)} cases for manual review to {args.output}')


if __name__ == '__main__':
    main()
