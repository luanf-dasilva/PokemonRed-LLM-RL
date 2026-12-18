"""Run the structured planner with a trained memory model or traditional RAG."""
import argparse
import json
from pathlib import Path

from pokemon_game.goal_resolver import plan_goal


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('memo', 'rag'), default='memo')
    parser.add_argument('--state', type=Path, required=True, help='JSON object containing the game state')
    parser.add_argument('--objective', required=True)
    parser.add_argument('--memory-model', type=Path)
    parser.add_argument('--memory-device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--index-path', type=Path, default=Path('pokemon_rag/data/expanded-bulbapedia-clean'))
    parser.add_argument('--rag-retrieval', choices=('dense', 'hybrid'), default='dense')
    parser.add_argument('--output', type=Path, help='Optional new JSON trace file')
    args = parser.parse_args()
    if args.output and args.output.exists():
        raise FileExistsError(args.output)
    state = json.loads(args.state.read_text())
    if not isinstance(state, dict) or not isinstance(state.get('location'), str):
        raise ValueError('State must be an object with a location string')
    result = plan_goal(state, args.objective, args.index_path, args.backend, args.memory_model, args.memory_device,
                       args.rag_retrieval)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x', encoding='utf-8') as stream:
            json.dump(result, stream, indent=2, ensure_ascii=False)
            stream.write('\n')
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if not result['schema_valid'] or not result['citation_ids_valid']:
        raise ValueError('Planner returned an invalid schema or unknown evidence IDs')
    if result['goal']['goal_type'] != 'INSUFFICIENT_CONTEXT' and not result['evidence_present']:
        raise ValueError('Planner returned a goal without evidence IDs')


if __name__ == '__main__':
    main()
