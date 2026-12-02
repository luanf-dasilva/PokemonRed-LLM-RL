"""Render, but never run, equally budgeted B0–B7 and E0–E5 experiments."""
import argparse
import json
import shlex
import sys
from pathlib import Path

from pokemon_game.controlled_matrix import command_for
from pokemon_game.curriculum_experiment import ROOT

MATRIX = ROOT / 'research/controlled_experiments/ppo-matrix-20m-5k-v2.json'
CONDITIONS = tuple(f'B{i}' for i in range(8)) + tuple(f'E{i}' for i in range(6))


def commands(manifest, output_root):
    """Return preparation/launch commands; do not create outputs or start processes."""
    if {c['id'] for c in manifest['conditions']} != set(CONDITIONS[:8]):
        raise ValueError('Expected the eight distinct B conditions')
    output_root = Path(output_root)
    result = {name: command_for(manifest, name, output_root / name) for name in CONDITIONS[:8]}
    # The exploration runner shares B4's training context; only its novelty
    # implementation varies. E0 is a separate upstream environment.
    for name in CONDITIONS[9:]:
        cmd = command_for(manifest, 'B4', output_root / name)
        cmd[cmd.index('pokemon_game.curriculum_experiment')] = 'pokemon_game.exploration_experiment_v2'
        cmd.extend(['--exploration-condition', name])
        result[name] = cmd
    result['E0'] = [sys.executable, '-m', 'pokemon_game.matched_upstream',
                    '--bundle', str(output_root / 'E0')]
    return {name: result[name] for name in CONDITIONS}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-root', required=True, type=Path)
    parser.add_argument('--manifest', type=Path, default=MATRIX)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    print('Candidate commands only; no preparation or training was started.')
    for name, cmd in commands(manifest, args.output_root).items():
        print(f'\n{name}' + (' (prepare only)' if name == 'E0' else '') + ':')
        print(shlex.join(cmd))


if __name__ == '__main__':
    main()
