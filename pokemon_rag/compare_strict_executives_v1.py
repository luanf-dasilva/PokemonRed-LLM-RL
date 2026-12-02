"""Compare pinned local executives on independently reviewed, fixed cases.

This measures goal-interface validity and records unscored outputs. Correctness,
state consistency and appropriateness must be assessed by a human reviewer.
"""
import argparse
import json
import random
import time
from pathlib import Path
from unittest.mock import patch

import requests

from pokemon_game.goal_resolver import resolve_goal
from pokemon_game.state_encoder import load_lookups
from pokemon_game.strict_goal_executive_v1 import StrictGoalSelector
from pokemon_rag.controlled_knowledge import check_cases, sha

ROOT = Path(__file__).resolve().parents[1]
TELEMETRY = ('prompt_eval_count', 'eval_count', 'total_duration', 'load_duration',
             'prompt_eval_duration', 'eval_duration')


def canonical_state(case, lookups):
    state = dict(case['state'])
    state['map_id'] = resolve_goal({'goal_type': 'REACH_LOCATION', 'target': state['location']}, lookups)
    fields = [('has_starter', 'EVENT_GOT_STARTER'), ('has_oaks_parcel', 'EVENT_GOT_OAKS_PARCEL'),
              ('delivered_oaks_parcel', 'EVENT_OAK_GOT_PARCEL')]
    if any(type(state.get(field)) is not bool for field, _ in fields):
        raise ValueError(f"{case['id']}: missing boolean event state")
    state['completed_events'] = [event for field, event in fields if state[field]]
    return state


def installed_models(tags, requested):
    if len(requested) < 2 or len({name for name, _ in requested}) != len(requested):
        raise ValueError('At least two distinct models are required')
    selected = []
    for name, digest in requested:
        info = next((model for model in tags if model.get('name') == name or model.get('model') == name), None)
        if not info or not digest or info.get('digest') != digest:
            raise ValueError(f'Model unavailable or digest does not match: {name}')
        selected.append(info)
    if len({model['digest'] for model in selected}) != len(selected):
        raise ValueError('The requested models have identical digests')
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases', required=True, type=Path)
    parser.add_argument('--case-review', required=True, type=Path)
    parser.add_argument('--model', required=True, action='append', nargs=2, metavar=('NAME', 'SHA256'))
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    cases = json.loads(args.cases.read_text())
    review = json.loads(args.case_review.read_text())
    check_cases(cases, review, args.cases)
    if args.output.exists():
        raise FileExistsError(args.output)
    response = requests.get('http://127.0.0.1:11434/api/tags', timeout=10)
    response.raise_for_status()
    models = installed_models(response.json().get('models', []), args.model)
    lookups_path = ROOT / 'pokemon_rag/data/pret-pokered/processed/lookups.json'
    lookups = load_lookups(lookups_path)
    states = {case['id']: canonical_state(case, lookups) for case in cases}
    args.output.mkdir(parents=True, exist_ok=False)
    protocol = {'version': 'strict-executive-comparison-v1', 'cases_sha256': sha(args.cases),
                'case_review': review, 'models': models, 'seed': args.seed,
                'lookups_sha256': sha(lookups_path),
                'source_sha256': {str(path.relative_to(ROOT)): sha(path) for path in (
                    Path(__file__).resolve(), ROOT / 'pokemon_game/strict_goal_executive_v1.py',
                    ROOT / 'pokemon_game/executive_goals.py')},
                'limitations': ['A valid goal is not proof of correctness or navigability.',
                                'State event flags are derived from the supplied reviewed booleans.',
                                'Factual correctness and state consistency require independent review.',
                                'Token counts and durations are Ollama reports, not monetary or energy costs.']}
    (args.output / 'protocol.json').write_text(json.dumps(protocol, indent=2) + '\n')
    rng = random.Random(args.seed)
    original_post = requests.post
    for case in cases:
        order = list(args.model)
        rng.shuffle(order)
        for name, digest in order:
            telemetry = {}
            def record_post(*a, **kw):
                response = original_post(*a, **kw)
                response.raise_for_status()
                data = response.json()
                telemetry.update({key: data.get(key) for key in TELEMETRY})
                return response
            objective = case['objective'] + '\nConsider these fixed questions:\n' + '\n'.join(case['questions'])
            selector = StrictGoalSelector(objective, model=name, trace_path=args.output / 'plans.jsonl')
            started = time.perf_counter()
            try:
                with patch('pokemon_game.strict_goal_executive_v1.requests.post', side_effect=record_post):
                    goal = selector(states[case['id']], 'reviewed_comparison')
                error = None
            except Exception as exc:
                goal, error = None, f'{type(exc).__name__}: {exc}'
            row = {'case_id': case['id'], 'model': name, 'model_digest': digest,
                   'goal': goal, 'error': error, 'valid_goal': goal is not None,
                   'wall_seconds': time.perf_counter() - started, 'ollama': telemetry}
            with (args.output / 'results.jsonl').open('a') as stream:
                stream.write(json.dumps(row, ensure_ascii=False) + '\n')
            with (args.output / 'review.jsonl').open('a') as stream:
                stream.write(json.dumps({'case_id': case['id'], 'model': name, 'factual_accuracy': None,
                    'state_consistency': None, 'goal_executable': None, 'appropriate_abstention': None,
                    'notes': ''}) + '\n')
            print(f"{case['id']} {name}: valid_goal={row['valid_goal']}", flush=True)


if __name__ == '__main__':
    main()
