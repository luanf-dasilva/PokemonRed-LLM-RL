"""Run a small continuation smoke test, then start the requested continuation."""
import argparse
import ctypes
import json
import os
import signal
import subprocess
import sys
from pathlib import Path


def parent_death_signal():
    """Stop a pipeline child if its orchestration process disappears."""
    parent = os.getppid()
    if ctypes.CDLL(None, use_errno=True).prctl(1, signal.SIGKILL, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), 'prctl(PR_SET_PDEATHSIG) failed')
    if os.getppid() != parent:
        os.kill(os.getpid(), signal.SIGKILL)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--guardian-log', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--original', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    smoke_original = root / 'pokemon_game/data/thermal-resume-base-smoke-20261128'
    smoke_resume = root / 'pokemon_game/data/thermal-resume-continuation-smoke-20261128'
    start = root / 'pokemon_game/data/cache-benchmark-20261127/pallet-post-starter.state'
    common = [sys.executable, '-u', '-m']

    def invoke(command):
        print('[Pipeline] Running:', ' '.join(str(part) for part in command), flush=True)
        subprocess.run([str(part) for part in command], cwd=root, check=True,
                       preexec_fn=parent_death_signal)

    invoke(common + ['pokemon_game.curriculum_experiment', '--condition', 'adaptive', '--battle-handoff',
                     '--checkpoint-every', '1', '--output', smoke_original, '--start-state', start,
                     '--workers', '4', '--n-steps', '16', '--batch-size', '32', '--rollouts', '2',
                     '--max-steps', '10', '--eval-every', '2'])
    invoke(common + ['pokemon_game.resume_curriculum', '--original', smoke_original,
                     '--checkpoint', smoke_original / 'ppo-rollout-0001.zip', '--output', smoke_resume,
                     '--start-state', start, '--workers', '4', '--target-timesteps', '128',
                     '--checkpoint-every', '1', '--eval-every', '1'])
    result = json.loads((smoke_resume / 'complete.json').read_text())
    if result['timesteps'] != 128:
        raise RuntimeError('Continuation smoke test did not reach the expected total')
    events = [json.loads(line) for line in args.guardian_log.read_text().splitlines()]
    if not any(row['event'] == 'continued' for row in events) or not any(row['event'] == 'paused' for row in events):
        raise RuntimeError('Thermal supervisor did not demonstrate its process-group duty cycle')
    print('[Pipeline] Continuation smoke and supervisor duty cycle verified.', flush=True)
    invoke(common + ['pokemon_game.resume_curriculum', '--original', args.original.resolve(strict=True),
                     '--checkpoint', args.checkpoint.resolve(strict=True), '--output', args.output.resolve(),
                     '--start-state', start, '--eval-state', root / 'has_pokedex.state',
                     '--workers', '4', '--target-timesteps', '50003968',
                     '--checkpoint-every', '25', '--eval-every', '25'])


if __name__ == '__main__':
    main()
