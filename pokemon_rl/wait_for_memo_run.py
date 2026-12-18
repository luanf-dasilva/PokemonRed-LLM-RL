"""Start the requested PPO run after memory preparation and a basic sanity gate."""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from pokemon_rag.memo_prepare import write_json

ROOT = Path(__file__).resolve().parent.parent


def sanity_gate(comparison):
    """Small conservative lexical checks, not a general factual evaluation."""
    cases = {row['id']: row['memory_answer'].lower() for row in comparison['cases']}
    q1, q2, q5, q8 = (cases.get(key, '') for key in ('Q01', 'Q02', 'Q05', 'Q08'))
    results = {
        'starter': ('oak' in q1 and ('lab' in q1 or 'pokémon' in q1 or 'pokemon' in q1)),
        'parcel_delivery': ('oak' in q2 and any(word in q2 for word in
                            ('deliver', 'return', 'take', 'bring', 'give', 'hand'))),
        'healing': (('center' in q5 or 'centre' in q5) and ('pokémon' in q5 or 'pokemon' in q5)),
        'post_parcel_progress': any(word in q8 for word in ('north', 'route 2', 'route two', 'viridian', 'pokédex', 'pokedex')),
    }
    passed = results['parcel_delivery'] and results['healing'] and sum(results.values()) >= 3
    return {'passed': passed, 'checks': results, 'answers': {k: cases.get(k, '') for k in ('Q01', 'Q02', 'Q05', 'Q08')},
            'limitations': ['Keyword checks are a minimal sanity screen, not factual proof.',
                            'The planner may still choose an inappropriate or unreachable goal.']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preparation', type=Path, required=True)
    parser.add_argument('--preparation-thermal-log', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--status', type=Path, required=True)
    parser.add_argument('--thermal-log', type=Path, required=True)
    parser.add_argument('--supervisor', type=Path,
                        default=Path('/home/lderahdo/sys-adm/monitors/amonitor/thermal_supervisor.py'))
    parser.add_argument('--start-state', type=Path,
                        default=ROOT / 'pokemon_game/data/cache-benchmark-20261127/pallet-post-starter.state')
    args = parser.parse_args()
    prep, thermal, output, status = (args.preparation.resolve(), args.preparation_thermal_log.resolve(),
                                     args.output.resolve(), args.status.resolve())
    if output.exists() or status.exists():
        raise FileExistsError('Choose new output and status paths')
    print('[Queue] Waiting for the expanded MeMo checkpoint and comparison.', flush=True)
    write_json(status, {'stage': 'waiting_for_memory', 'preparation': str(prep)})
    while True:
        events = []
        if thermal.exists():
            events = [json.loads(line) for line in thermal.read_text().splitlines() if line.strip()]
        # Ignore any earlier launch and use the last supervisor start.
        starts = [i for i, event in enumerate(events) if event.get('event') == 'monitor_started']
        latest = events[starts[-1]:] if starts else []
        exits = [event for event in latest if event.get('event') == 'child_exited']
        if exits:
            if exits[-1]['code'] != 0:
                write_json(status, {'stage': 'preparation_failed', 'exit_code': exits[-1]['code']})
                print('[Queue] Memory preparation failed; PPO was not started.', flush=True)
                return 1
            if not (prep / 'complete.json').exists():
                write_json(status, {'stage': 'preparation_failed', 'error': 'Completion marker missing'})
                return 1
            break
        time.sleep(15)
    gate = sanity_gate(json.loads((prep / 'comparison.json').read_text()))
    write_json(status, {'stage': 'memory_sanity_check', **gate})
    print('[Queue] Memory sanity check:', json.dumps(gate), flush=True)
    if not gate['passed']:
        write_json(status, {'stage': 'memory_rejected', **gate})
        print('[Queue] Checkpoint did not pass the basic sanity screen; PPO was not started.', flush=True)
        return 1
    command = [sys.executable, str(args.supervisor), '--log', str(args.thermal_log.resolve()),
        '--cpus', '2', '--hot', '95', '--cool', '94', '--stable-seconds', '1',
        '--on-seconds', '2', '--off-seconds', '1', '--temperature-only', '--',
        sys.executable, '-u', '-m', 'pokemon_game.memo_curriculum', '--output', str(output),
        '--memory-model', str(prep / 'memory'), '--start-state', str(args.start_state.resolve(strict=True)),
        '--workers', '4', '--n-steps', '500', '--batch-size', '500', '--rollouts', '25000']
    write_json(status, {'stage': 'training_supervisor_started', 'total_transitions': 50000000,
                       'output': str(output), 'gate': gate})
    print('[Queue] Starting guarded MeMo-planned PPO, target 50,000,000 transitions.', flush=True)
    code = subprocess.call(command, cwd=ROOT, env=os.environ.copy())
    if (output / 'complete.json').exists() and code == 0:
        stage = 'complete'
    elif (output / 'stopped.json').exists():
        stage = 'stopped_after_planner_failures'
    else:
        stage = 'training_failed'
    write_json(status, {'stage': stage, 'exit_code': code, 'output': str(output), 'gate': gate})
    print(f'[Queue] {stage}; supervisor exit code {code}.', flush=True)
    return code if code else (0 if stage == 'complete' else 1)


if __name__ == '__main__':
    raise SystemExit(main())
