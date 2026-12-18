"""Defer the authorized short smoke suite until the existing trainer and heat subside."""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from pokemon_game.controlled_scorecard import temperature_c


def write_status(path, data):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2) + '\n')
    os.replace(temp, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--teacher-complete', type=Path, required=True)
    parser.add_argument('--teacher-pid', type=int, required=True)
    parser.add_argument('--status', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--thermal-log', type=Path, required=True)
    parser.add_argument('--commit', required=True)
    parser.add_argument('--supervisor', type=Path, default=Path('/home/lderahdo/sys-adm/monitors/amonitor/thermal_supervisor.py'))
    args = parser.parse_args()
    status, output = args.status.resolve(), args.output.resolve()
    if status.exists() or output.exists():
        raise FileExistsError('Choose new smoke status and output paths')
    status.parent.mkdir(parents=True, exist_ok=True)
    state = {'stage': 'waiting_for_teacher_completion', 'commit': args.commit, 'output': str(output),
             'note': 'Smoke tests only; the separate 1M screening queue is not launched.'}
    write_status(status, state)
    while not args.teacher_complete.is_file():
        try:
            command = Path(f'/proc/{args.teacher_pid}/cmdline').read_bytes().replace(b'\0', b' ').decode()
        except (OSError, UnicodeDecodeError):
            command = ''
        if 'pokemon_game.curriculum_experiment' not in command or 'curriculum-teacher-50m-seed0-20261128' not in command:
            state['stage'] = 'teacher_stopped_without_completion'
            write_status(status, state)
            return 1
        time.sleep(30)
    completion = json.loads(args.teacher_complete.read_text())
    if completion.get('timesteps') != 50003968:
        state.update({'stage': 'teacher_completion_mismatch', 'completion': completion})
        write_status(status, state)
        raise ValueError('Unexpected teacher completion marker')
    state['stage'] = 'waiting_for_cool_idle_host'
    write_status(status, state)
    stable_since = None
    while True:
        temperature = temperature_c()
        load = os.getloadavg()[0]
        now = time.monotonic()
        if temperature is not None and temperature <= 80 and load <= 4:
            stable_since = now if stable_since is None else stable_since
            if now - stable_since >= 60:
                break
        else:
            stable_since = None
        time.sleep(5)
    state.update({'stage': 'running_smoke', 'temperature_at_start': temperature, 'load_at_start': load})
    write_status(status, state)
    command = [sys.executable, str(args.supervisor), '--log', str(args.thermal_log.resolve()),
        '--cpus', '1', '--hot', '85', '--cool', '80', '--stable-seconds', '10',
        '--on-seconds', '1', '--off-seconds', '4', '--temperature-only', '--',
        sys.executable, '-u', '-m', 'pokemon_game.controlled_smoke', '--output', str(output), '--commit', args.commit]
    code = subprocess.call(command)
    state.update({'stage': 'smoke_complete' if code == 0 else 'smoke_failed', 'exit_code': code})
    write_status(status, state)
    return code


if __name__ == '__main__':
    raise SystemExit(main())
