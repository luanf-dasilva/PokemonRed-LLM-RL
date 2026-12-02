"""Paired executive comparisons with fixed questions and reviewed cases."""
import argparse
import hashlib
import json
import random
import time
from pathlib import Path

from pokemon_rag.memo import MemoryModel, UntunedMemoryModel
from pokemon_rag.planner import MODEL, PokemonPlanner
from pokemon_rag.retrieval_experiments import retrieve_context

CONDITIONS = ('heuristic', 'no_context', 'rag_top4', 'rag_multi', 'untuned_memory', 'trained_memory', 'trained_memory_rag')
REVIEW_FIELDS = ('factual_accuracy', 'state_consistency', 'goal_executable', 'hallucination',
                 'appropriate_abstention')


def summarize(rows, reviews):
    """Keep failed, malformed and abstaining trials in the trial denominator."""
    labels = {(r['case_id'], r['condition']): r for r in reviews}
    output = {}
    for condition in CONDITIONS:
        selected = [r for r in rows if r['condition'] == condition]
        result = {'trials': len(selected), 'errors': sum(bool(r.get('error')) for r in selected),
                  'malformed': sum(not r.get('schema_valid', False) for r in selected),
                  'abstentions': sum((r.get('goal') or {}).get('goal_type') == 'INSUFFICIENT_CONTEXT'
                                     for r in selected)}
        for field in REVIEW_FIELDS:
            values = [labels.get((r['case_id'], condition), {}).get(field) for r in selected]
            reviewed = [v for v in values if isinstance(v, bool)]
            result[field] = {'reviewed': len(reviewed), 'true': sum(reviewed),
                             'trial_denominator': len(selected)}
        output[condition] = result
    return output


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def artifact_tree(path):
    """Hash model files and tokenizer/config, following local snapshot symlinks."""
    path = Path(path).resolve(strict=True)
    files = sorted(p for p in path.rglob('*') if p.is_file())
    if not files:
        raise ValueError(f'Empty model artifact: {path}')
    return {str(p.relative_to(path)): sha(p) for p in files}


def check_cases(cases, review, cases_path):
    if not review.get('independently_reviewed') or not review.get('training_overlap_checked'):
        raise ValueError('Case review and training-overlap review must both be complete')
    if review.get('cases_sha256') != sha(cases_path) or not review.get('reviewer'):
        raise ValueError('Case review must name a reviewer and match the cases SHA-256')
    ids = set()
    for case in cases:
        if (not case.get('id') or case['id'] in ids or not case.get('objective')
            or not isinstance(case.get('state'), dict) or not case['state'].get('location')
            or not case.get('questions') or not all(isinstance(q, str) and q.strip() for q in case['questions'])):
            raise ValueError('Cases require unique IDs, state, objective and fixed nonempty questions')
        ids.add(case['id'])
    if not ids:
        raise ValueError('No cases')


def trial(case, condition, executive, retriever, untuned, trained):
    """The LLM arms share state, objective and executive; memory questions are fixed."""
    if condition not in CONDITIONS:
        raise ValueError(f'Unknown condition: {condition}')
    started = time.perf_counter()
    docs, trace = [], []
    if condition == 'heuristic':
        from pokemon_game.heuristic_executive import heuristic_goal
        goal = heuristic_goal(case['state'], case['objective'])
        return {'condition': condition, 'case_id': case['id'], 'state': case['state'],
                'objective': case['objective'], 'fixed_questions': case['questions'],
                'documents': [], 'memory_trace': [], 'goal': goal, 'schema_valid': True,
                'citation_ids_valid': True, 'evidence_present': False,
                'total_seconds': time.perf_counter()-started}
    context_kind = 'walkthrough'
    if condition in ('rag_top4', 'rag_multi', 'trained_memory_rag'):
        docs = list(retrieve_context(retriever, case['state'], case['objective'],
                                     'multi' if condition == 'rag_multi' else 'top4'))
        if not docs:
            raise ValueError('No eligible retrieved context')
    if condition in ('untuned_memory', 'trained_memory', 'trained_memory_rag'):
        context_kind = 'combined' if condition == 'trained_memory_rag' else 'memory'
        memory = untuned if condition == 'untuned_memory' else trained
        for index, question in enumerate(case['questions'], 1):
            answer = memory.answer(question)
            trace.append({'question': question, 'answer': answer})
            if answer.strip():
                if any(doc['id'] == f'memory_{index}' for doc in docs):
                    raise ValueError('Memory ID conflicts with retrieved document ID')
                docs.append({'id': f'memory_{index}', 'section': 'Unverified generated memory answer',
                             'text': f'Question: {question}\nAnswer: {answer}'})
        if not any(entry['answer'].strip() for entry in trace):
            raise ValueError('Memory model produced no usable answers')
    context_seconds = time.perf_counter() - started
    executive_objective = (case['objective'] + '\n\nConsider these same factual questions when selecting the goal:\n'
                           + '\n'.join(f'- {question}' for question in case['questions']))
    result = executive.generate(case['state'], executive_objective, docs, context_kind=context_kind)
    return {'condition': condition, 'case_id': case['id'], 'state': case['state'],
            'objective': case['objective'], 'executive_objective': executive_objective,
            'fixed_questions': case['questions'],
            'documents': docs, 'memory_trace': trace,
            'source_grounding_verified': False if condition in ('untuned_memory', 'trained_memory', 'trained_memory_rag') else None,
            'context_seconds': context_seconds, 'total_seconds': time.perf_counter() - started, **result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases', type=Path, required=True)
    parser.add_argument('--case-review', type=Path, required=True)
    parser.add_argument('--index', type=Path, required=True)
    parser.add_argument('--embedding-snapshot', type=Path, required=True,
                        help='Verified local embedding model snapshot used by the retriever')
    parser.add_argument('--untuned-base', type=Path, required=True)
    parser.add_argument('--trained-memory', type=Path, required=True)
    parser.add_argument('--training-data', type=Path, required=True)
    parser.add_argument('--executive-digest', required=True, help='Verified immutable Ollama model digest')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    args = parser.parse_args()
    cases_path, out = args.cases.resolve(strict=True), args.output.resolve()
    cases, review = json.loads(cases_path.read_text()), json.loads(args.case_review.read_text())
    check_cases(cases, review, cases_path)
    if out.exists():
        raise FileExistsError(out)
    trained_manifest = json.loads((args.trained_memory / 'memo_manifest.json').read_text())
    if trained_manifest.get('dataset_sha256') != sha(args.training_data):
        raise ValueError('Training data hash does not match trained memory manifest')
    if Path(trained_manifest['base_model']).resolve(strict=True) != args.untuned_base.resolve(strict=True):
        raise ValueError('Untuned base does not match recorded memory base model')
    from pokemon_rag.retriever import PokemonRetriever
    retriever = PokemonRetriever(args.index)
    # Verify the actual loaded embedding weights, not merely a user-supplied path.
    from sentence_transformers import SentenceTransformer
    reference = SentenceTransformer(str(args.embedding_snapshot.resolve(strict=True)), device='cpu')
    actual, expected = retriever.model.state_dict(), reference.state_dict()
    actual_tokenizer, expected_tokenizer = retriever.model.tokenizer, reference.tokenizer
    tokenizer_matches = (getattr(actual_tokenizer, 'backend_tokenizer', None) is not None
        and getattr(expected_tokenizer, 'backend_tokenizer', None) is not None
        and actual_tokenizer.backend_tokenizer.to_str() == expected_tokenizer.backend_tokenizer.to_str()
        and actual_tokenizer.special_tokens_map == expected_tokenizer.special_tokens_map
        and retriever.model.max_seq_length == reference.max_seq_length)
    if (set(actual) != set(expected) or any(not __import__('torch').equal(actual[k], expected[k]) for k in actual)
            or not tokenizer_matches):
        raise ValueError('Loaded retriever weights do not match the pinned embedding snapshot')
    untuned = UntunedMemoryModel(args.untuned_base, device=args.device)
    trained = MemoryModel(args.trained_memory, device=args.device)
    executive = PokemonPlanner(model=MODEL)
    import requests
    tags = requests.get(executive.url.rsplit('/', 2)[0] + '/api/tags', timeout=10)
    tags.raise_for_status()
    model_info = next((m for m in tags.json().get('models', [])
                       if m.get('name') == executive.model or m.get('model') == executive.model), None)
    if not model_info or model_info.get('digest') != args.executive_digest:
        raise ValueError('Local executive model digest does not match the pinned digest')
    out.mkdir(parents=True)
    protocol = {'version': 'controlled-knowledge-v2', 'conditions': CONDITIONS, 'seed': args.seed,
        'cases_sha256': sha(cases_path), 'case_review': review, 'executive_model': executive.model,
        'executive_model_info': model_info, 'training_data_sha256': sha(args.training_data),
        'trained_manifest': trained_manifest, 'trained_memory_files': artifact_tree(args.trained_memory),
        'untuned_base_files': artifact_tree(args.untuned_base), 'embedding_files': artifact_tree(args.embedding_snapshot),
        'index_files': {name: sha(args.index / name) for name in ('chunks.json', 'pokemon.index', 'index_metadata.json')},
        'memory_questions': 'identical fixed per-state questions for both memory conditions',
        'source_files': {str(p): sha(p) for p in (Path(__file__), Path(__file__).with_name('planner.py'),
                         Path(__file__).with_name('memo.py'), Path(__file__).with_name('retrieval_experiments.py'),
                         Path(__file__).with_name('schemas.py'),
                         Path(__file__).resolve().parent.parent / 'pokemon_game/heuristic_executive.py')},
        'timing': 'context and executive generation measured separately; excludes model loading',
        'review': 'correctness, state consistency, executable goals, hallucination and abstention are manual',
        'warning': 'Memory IDs identify generated answers and are not source citations.'}
    (out / 'protocol.json').write_text(json.dumps(protocol, indent=2, ensure_ascii=False) + '\n')
    rng = random.Random(args.seed)
    for case in cases:
        order = list(CONDITIONS)
        rng.shuffle(order)
        for condition in order:
            try:
                row = trial(case, condition, executive, retriever, untuned, trained)
            except Exception as exc:
                row = {'condition': condition, 'case_id': case['id'], 'error': f'{type(exc).__name__}: {exc}',
                       'schema_valid': False}
            with (out / 'results.jsonl').open('a') as stream:
                stream.write(json.dumps(row, ensure_ascii=False) + '\n')
            with (out / 'review.jsonl').open('a') as stream:
                stream.write(json.dumps({'condition': condition, 'case_id': case['id'],
                    'factual_accuracy': None, 'state_consistency': None, 'goal_executable': None,
                    'hallucination': None, 'appropriate_abstention': None, 'notes': ''}) + '\n')
            print(f'{case["id"]} {condition}: schema_valid={row.get("schema_valid")}', flush=True)
    rows = [json.loads(line) for line in (out / 'results.jsonl').read_text().splitlines()]
    reviews = [json.loads(line) for line in (out / 'review.jsonl').read_text().splitlines()]
    (out / 'summary.json').write_text(json.dumps(summarize(rows, reviews), indent=2) + '\n')


if __name__ == '__main__':
    main()
