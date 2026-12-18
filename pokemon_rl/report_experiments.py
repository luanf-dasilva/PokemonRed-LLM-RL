"""Inspect report groups and prepare inert, auditable B-matrix run plans."""
import argparse
import copy
import hashlib
import json
import math
import shlex
import subprocess
from pathlib import Path

from pokemon_game.controlled_matrix import command_for
from pokemon_game.curriculum_experiment import ROOT

REPORT = ROOT / 'research/report_experiments/groups-v1.json'
MATRIX = ROOT / 'research/controlled_experiments/ppo-matrix-v1.json'
STATES = ROOT / 'research/controlled_experiments/states-v1.json'


def read_json(path):
    return json.loads(path.read_text())


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def preflight(matrix, states, teacher_needed=False):
    checks = []
    paths = dict(matrix['candidate_environment_sha256'])
    paths['PokemonRed.gb'] = states['rom_sha256']
    paths.update({s['path']: s['sha256'] for s in states['states']})
    if teacher_needed:
        paths[matrix['training']['teacher_checkpoint']] = matrix['training']['teacher_sha256']
    for name, expected in paths.items():
        path = ROOT / name
        actual = digest(path) if path.is_file() else None
        checks.append({'path': name, 'expected_sha256': expected, 'actual_sha256': actual,
                       'ok': actual == expected})
    def git(*args):
        result = subprocess.run(['git', *args], cwd=ROOT, text=True, capture_output=True, check=False)
        return result.stdout.strip() if result.returncode == 0 else None
    head, status = git('rev-parse', 'HEAD'), git('status', '--porcelain')
    return {'head': head, 'working_tree_clean': status == '', 'input_checks': checks,
            'input_hashes_ok': all(c['ok'] for c in checks),
            'note': 'Informational only: this does not check active jobs, thermal conditions, or approve a launch.'}


def compare(report):
    groups = {g['id']: g for g in report['groups']}
    rows = []
    for comparison in report['comparisons']:
        a, b = (groups[x] for x in comparison['groups'])
        changes, unknown = {}, []
        for factor, before in a['factors'].items():
            after = b['factors'][factor]
            if 'unspecified' in (before, after):
                unknown.append(factor)
            elif before != after:
                changes[factor] = [before, after]
        rows.append({**comparison, 'changed_factors': changes, 'unspecified_factors': unknown,
                     'single_factor_as_proposed': len(changes) == 1 and not unknown,
                     'note': 'Proposed factor comparison only; runnable implementation and matched protocols still require verification.'})
    return rows


def make_plan(report, matrix, states, family, selected, stage, seeds, output_root, allow_proxy=False):
    if stage not in report['stages']:
        raise ValueError('Unknown stage')
    if not selected or len(set(selected)) != len(selected):
        raise ValueError('Choose at least one distinct group')
    if not seeds or len(set(seeds)) != len(seeds) or any(s < 0 for s in seeds):
        raise ValueError('Seeds must be distinct nonnegative integers')
    rows = {g['id']: g for g in report['groups']}
    conditions = {c['id']: c for c in matrix['conditions']}
    known = conditions if family == 'B' else rows if family == 'G' else {}
    if any(key not in known for key in selected):
        raise ValueError(f'Unknown {family} group')
    quantum = matrix['training']['workers'] * matrix['training']['n_steps']
    requested = report['stages'][stage]
    rollouts = 4 if stage == 'smoke' else math.ceil(requested / quantum)
    actual = rollouts * quantum
    plans = []
    teacher_needed = False
    for group in selected:
        row = rows.get(group, {})
        condition = group if family == 'B' else row.get('proxy') if allow_proxy else None
        for seed in seeds:
            item = {'requested_group': group, 'seed': seed, 'stage': stage,
                    'requested_transitions': requested, 'actual_transitions': actual,
                    'rollouts': rollouts, 'status': 'blocked'}
            if condition is None:
                item['reason'] = row.get('blocker', 'No exact report-group implementation is established; use --allow-proxy to inspect the explicitly qualified controlled approximation.')
            else:
                cfg = copy.deepcopy(matrix)
                cfg['training'].update(seed=seed, rollouts=rollouts, total_transitions=actual)
                dest = (output_root / f'{condition}-{stage}-seed{seed}').resolve()
                argv = command_for(cfg, condition, dest, smoke=stage == 'smoke')
                teacher_needed |= bool(conditions[condition]['teacher_initialization'] or conditions[condition]['teacher_distillation'])
                item.update(status='candidate_only', controlled_condition=condition,
                            interpretation='controlled B condition' if family == 'B' else 'non-equivalent B proxy, not the named G group',
                            caveat=row.get('proxy_caveat'), output=str(dest), output_already_exists=dest.exists(),
                            argv=argv, command=shlex.join(argv))
                if stage not in ('smoke', 'screening'):
                    item['protocol_warning'] = 'This duration exceeds the approved screening protocol; freeze and approve a separate protocol before launch.'
            plans.append(item)
    return {'version': report['version'], 'matrix_version': matrix['version'], 'family': family,
            'cwd': str(ROOT), 'launches_processes': False, 'plans': plans,
            'definition_sha256': {'report_groups': digest(REPORT), 'controlled_matrix': digest(MATRIX),
                                  'state_manifest': digest(STATES), 'plan_renderer': digest(Path(__file__))},
            'preflight': preflight(matrix, states, teacher_needed),
            'limitations': ['Commands are candidates, not launch authorization; resolve source, input, output, smoke, supervisor and thermal gates.',
                            'A matched seed aligns the protocol, but does not guarantee identical random trajectories.',
                            'Smoke uses a shorter evaluation horizon and teacher schedule; it is a pipeline check, not an outcome comparison.']}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    sub.add_parser('list', help='Show report groups and implementation status')
    sub.add_parser('compare', help='Inspect proposed factor contrasts')
    plan = sub.add_parser('plan', help='Print commands as JSON without running training')
    plan.add_argument('--family', choices=('B', 'G'), required=True)
    plan.add_argument('--groups', nargs='+', required=True)
    plan.add_argument('--stage', choices=('smoke', 'screening', 'main', 'extended', 'final'), required=True)
    plan.add_argument('--seeds', type=int, nargs='+', default=[0])
    plan.add_argument('--output-root', type=Path, required=True)
    plan.add_argument('--allow-proxy', action='store_true')
    args = parser.parse_args(argv)
    report = read_json(REPORT)
    if args.action == 'list':
        result = report['groups']
    elif args.action == 'compare':
        result = compare(report)
    else:
        try:
            result = make_plan(report, read_json(MATRIX), read_json(STATES), args.family, args.groups,
                               args.stage, args.seeds, args.output_root, args.allow_proxy)
        except ValueError as error:
            parser.error(str(error))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
