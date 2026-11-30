"""Write a disabled, sequential B0–B7 screening plan; never launch jobs."""
import argparse
import hashlib
import json
import subprocess
import sys
import importlib.metadata
from pathlib import Path

from pokemon_game.controlled_matrix import command_for
from pokemon_game.controlled_scorecard import validate_inputs
from pokemon_game.curriculum_experiment import ROOT

CONTROLLED_PATHS = (
    'pokemon_game/curriculum_experiment.py', 'pokemon_game/controlled_matrix.py',
    'pokemon_game/controlled_queue.py', 'pokemon_game/controlled_scorecard.py',
    'pokemon_game/controlled_smoke.py', 'pokemon_game/controlled_smoke_wait.py',
    'pokemon_game/controlled_milestones.py', 'pokemon_game/adaptive_curriculum.py',
    'pokemon_game/battle_handoff.py', 'pokemon_game/battle_env.py', 'pokemon_game/reward_features.py',
    'pokemon_game/state_encoder.py', 'pokemon_game/emulator_simulator.py',
    'pokemon_game/demonstrations/teacher_training.py', 'v2/red_gym_env_v2.py',
    'v2/global_map.py', 'v2/map_data.json', 'v2/events.json',
    'research/controlled_experiments/ppo-matrix-v1.json', 'research/controlled_experiments/states-v1.json',
)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def prepare(output, experiment_root):
    matrix_path = ROOT / 'research/controlled_experiments/ppo-matrix-v1.json'
    states_path = ROOT / 'research/controlled_experiments/states-v1.json'
    matrix, states = json.loads(matrix_path.read_text()), json.loads(states_path.read_text())
    head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    for path in CONTROLLED_PATHS:
        subprocess.run(['git', 'ls-files', '--error-unmatch', path], cwd=ROOT, check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    dirty = subprocess.check_output(['git', 'status', '--porcelain', '--', *CONTROLLED_PATHS], cwd=ROOT, text=True)
    if dirty:
        raise ValueError('Controlled source files must match the selected clean commit')
    for path, expected in matrix['candidate_environment_sha256'].items():
        if sha(ROOT / path) != expected:
            raise ValueError(f'Candidate source hash mismatch: {path}')
    validate_inputs(states, ROOT / 'PokemonRed.gb')
    teacher = ROOT / matrix['training']['teacher_checkpoint']
    if sha(teacher) != matrix['training']['teacher_sha256']:
        raise ValueError('Teacher checkpoint hash mismatch')
    if Path(output).exists():
        raise FileExistsError(output)
    plan = {'version': 'controlled-screening-queue-v1', 'status': 'prepared_not_launched',
            'candidate_commit': head, 'matrix_sha256': sha(matrix_path), 'states_sha256': sha(states_path),
            'rom_sha256': states['rom_sha256'], 'teacher_sha256': matrix['training']['teacher_sha256'],
            'lookup_sha256': sha(ROOT / 'pokemon_rag/data/pret-pokered/processed/lookups.json'),
            'python_version': sys.version,
            'dependencies': {name: importlib.metadata.version(name)
                             for name in ('stable-baselines3', 'gymnasium', 'pyboy', 'torch', 'numpy')},
            'controlled_source_sha256': {path: sha(ROOT / path) for path in CONTROLLED_PATHS},
            'execution_order': [f'B{i}' for i in range(8)],
            'commands': {f'B{i}': command_for(matrix, f'B{i}', Path(experiment_root) / f'B{i}') for i in range(8)},
            'start_conditions': ['All eight 16,384-transition smoke tests pass.',
                'Existing heavy workload has ended; current load and thermal policy have been rechecked.',
                'Run from an isolated clean checkout at candidate_commit with all recorded hashes verified.',
                'Launch one condition at a time under a fail-closed thermal supervisor.'],
            'interrupted_runs': 'Incomplete; restart from zero, do not merge partial trajectories.',
            'launcher': None, 'note': 'This file is an inert plan and will not start jobs.'}
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    with Path(output).open('x') as stream:
        json.dump(plan, stream, indent=2)
        stream.write('\n')
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--experiment-root', required=True, type=Path)
    args = parser.parse_args()
    plan = prepare(args.output, args.experiment_root)
    print(f"Prepared {len(plan['commands'])} sequential commands; none launched.")


if __name__ == '__main__':
    main()
