"""Run eight short screening integration tests sequentially, not the screening queue."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

from pokemon_game.controlled_matrix import command_for
from pokemon_game.curriculum_experiment import ROOT


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def validate_condition(directory, condition):
    directory = Path(directory)
    complete = json.loads((directory / 'complete.json').read_text())
    protocol = json.loads((directory / 'protocol.json').read_text())
    rows = [json.loads(line) for line in (directory / 'scorecard.jsonl').read_text().splitlines()]
    if complete['timesteps'] != 16384 or protocol['total_timesteps'] != 16384:
        raise ValueError('Smoke transition count differs from 16,384')
    if (len(rows) != 30 or {row['save_id'] for row in rows} != {'original', 'oaks_lab', 'pallet_post_starter'}
            or {row.get('evaluation_mode') for row in rows} != {'native', 'common'}):
        raise ValueError('Missing one or more smoke scorecard phases or saves')
    if any(row.get('error') or row['version'] != 'controlled-scorecard-v3' for row in rows):
        raise ValueError('Scorecard error or unexpected scorecard version')
    expected_phases = {('initial', 0, None), ('checkpoint', 1, 'ppo-rollout-0001.zip'),
        ('checkpoint', 2, 'ppo-rollout-0002.zip'), ('checkpoint', 3, 'ppo-rollout-0003.zip'),
        ('final', 4, 'final_model.zip')}
    for save in ('original', 'oaks_lab', 'pallet_post_starter'):
        for mode in ('native', 'common'):
            selected = [row for row in rows if row['save_id'] == save and row['evaluation_mode'] == mode]
            phases = {(row['phase'], row['completed_rollouts'], row['checkpoint']) for row in selected}
            if len(selected) != 5 or phases != expected_phases:
                raise ValueError('Missing or misidentified checkpoint scorecards')
    for name in ('ppo-rollout-0001.zip', 'ppo-rollout-0002.zip', 'ppo-rollout-0003.zip', 'final_model.zip'):
        if not (directory / name).is_file():
            raise ValueError(f'Missing checkpoint: {name}')
    matrix = json.loads((ROOT / 'research/controlled_experiments/ppo-matrix-v1.json').read_text())
    expected = next(item for item in matrix['conditions'] if item['id'] == condition)
    teacher = protocol.get('teacher') or {}
    if (protocol['condition'] != expected['curriculum']
            or bool(protocol.get('battle_handoff')) != expected['wild_battle_handoff']
            or bool(protocol.get('reward_features')) != expected['reward_package']
            or bool(teacher.get('initialize_policy_weights')) != expected['teacher_initialization']
            or bool(teacher.get('imitation_enabled')) != expected['teacher_distillation']):
        raise ValueError('Smoke protocol does not match the approved condition')
    if condition in ('B6', 'B7'):
        updates = directory / 'teacher_updates.jsonl'
        if not updates.exists() or not updates.read_text().strip():
            raise ValueError('Teacher distillation did not execute')
        if not (directory / 'final_model.teacher.pt').is_file():
            raise ValueError('Missing final teacher optimizer state')
    return {'condition': condition, 'timesteps': complete['timesteps'], 'scorecard_rows': len(rows),
            'teacher_updates': len((directory / 'teacher_updates.jsonl').read_text().splitlines())
                if (directory / 'teacher_updates.jsonl').exists() else 0}


def write_status(path, data):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, indent=2) + '\n')
    os.replace(temporary, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--commit', required=True, help='Verified clean archived source revision')
    args = parser.parse_args()
    out = args.output.resolve()
    if out.exists():
        raise FileExistsError(out)
    matrix_path = ROOT / 'research/controlled_experiments/ppo-matrix-v1.json'
    matrix = json.loads(matrix_path.read_text())
    out.mkdir(parents=True)
    status = {'stage': 'running', 'commit': args.commit, 'matrix_sha256': sha(matrix_path),
              'note': 'Smoke uses four rollouts, a 16-action scorecard and distillation every rollout; not screening data.',
              'conditions': []}
    write_status(out / 'status.json', status)
    for index in range(8):
        condition = f'B{index}'
        command = command_for(matrix, condition, out / condition, smoke=True)
        print(f'[Smoke] Starting {condition}: 16,384 transitions.', flush=True)
        try:
            subprocess.run(command, cwd=ROOT, check=True)
            row = validate_condition(out / condition, condition)
        except Exception as exc:
            status['stage'] = 'failed'
            status['failure'] = {'condition': condition, 'error': f'{type(exc).__name__}: {exc}'}
            write_status(out / 'status.json', status)
            raise
        status['conditions'].append(row)
        write_status(out / 'status.json', status)
        print(f'[Smoke] {condition} passed: {json.dumps(row)}', flush=True)
    status['stage'] = 'complete'
    write_status(out / 'status.json', status)
    print('[Smoke] All eight conditions passed.', flush=True)


if __name__ == '__main__':
    main()
