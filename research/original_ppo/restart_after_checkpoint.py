"""Wait for a verified upstream PPO checkpoint, then restart under the same guard."""
import argparse
import datetime
import hashlib
import json
import os
import signal
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
ORIGINAL = ROOT / 'pokemon_game/data/upstream-original-50m-32w-cuda-seed0-20261130'
RESUME = ROOT / 'pokemon_game/data/upstream-original-50m-32w-cuda-resume1-20261130'
SUPERVISOR = Path('/home/lderahdo/sys-adm/monitors/amonitor/thermal_supervisor.py')
TRAINER_PID = 476130
ROLLOUTS = 10


def write_json(path, data):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2) + '\n')
    os.replace(temp, path)


def proc_cmd(pid):
    try:
        return Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')
    except OSError:
        return []


def trainer_alive(pid=TRAINER_PID):
    return any(b'upstream-original-50m-32w-cuda-seed0-20261130/launcher.py' in part
               for part in proc_cmd(pid))


def parent_pid(pid):
    text = Path(f'/proc/{pid}/stat').read_text()
    return int(text[text.rfind(')') + 2:].split()[1])


def same_protocol(a, b):
    keys = ('upstream_commit', 'source_sha256', 'rom_sha256', 'start_state_sha256', 'packages', 'seed',
            'workers', 'n_steps', 'requested_transitions', 'actual_transitions', 'device', 'episode_limit',
            'batch_size', 'n_epochs', 'gamma', 'ent_coef', 'learning_rate')
    return all(a.get(key) == b.get(key) for key in keys)


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def checkpoint_info(path, protocol):
    with zipfile.ZipFile(path) as archive:
        if archive.testzip() is not None:
            raise ValueError('Checkpoint ZIP checksum failed')
        if not {'data', 'policy.pth', 'policy.optimizer.pth'}.issubset(archive.namelist()):
            raise ValueError('Checkpoint is missing policy or optimizer data')
        data = json.loads(archive.read('data'))
    expected = ROLLOUTS * protocol['workers'] * protocol['n_steps']
    if data.get('num_timesteps') != expected or data.get('n_steps') != protocol['n_steps'] or data.get('n_envs') != protocol['workers']:
        raise ValueError('Checkpoint rollout settings or timesteps do not match')
    return {'path': str(path), 'sha256': sha(path), 'timesteps': expected,
            'optimizer_updates': data.get('_n_updates'), 'bytes': path.stat().st_size}


def recent_rate(path, seconds=300):
    rows = []
    now = time.time()
    try:
        for line in path.read_text().splitlines():
            try:
                t = datetime.datetime.strptime(line[:19], '%Y-%m-%d %H:%M:%S').timestamp()
                steps = int(line.split('transitions=')[1].split('/')[0].replace(',', ''))
                if t >= now - seconds:
                    rows.append((t, steps))
            except (ValueError, IndexError):
                continue
    except FileNotFoundError:
        return None
    if len(rows) < 2 or rows[-1][0] <= rows[0][0]:
        return None
    elapsed = rows[-1][0] - rows[0][0]
    return {'start_time': rows[0][0], 'end_time': rows[-1][0],
            'start_transitions': rows[0][1], 'end_transitions': rows[-1][1],
            'wall_seconds': elapsed, 'transitions_per_second': (rows[-1][1] - rows[0][1]) / elapsed}


def after_rate(status_file, output, base):
    # Wait until the resumed run actually starts and reports a heartbeat.
    while True:
        try:
            state = json.loads(status_file.read_text())['stage']
            if state in ('resume_failed', 'complete'):
                return
            hb = json.loads((RESUME / 'run/heartbeat.json').read_text())
            if state == 'running' and hb['transitions'] >= base:
                break
        except (FileNotFoundError, KeyError, ValueError, json.JSONDecodeError):
            pass
        time.sleep(5)
    start_time, start_steps = time.time(), hb['transitions']
    while time.time() - start_time < 300:
        time.sleep(5)
        if not trainer_alive_resumed():
            return
    hb = json.loads((RESUME / 'run/heartbeat.json').read_text())
    elapsed = time.time() - start_time
    data = json.loads(output.read_text())
    data['after_restart'] = {'start_time': start_time, 'end_time': time.time(),
                             'start_transitions': start_steps, 'end_transitions': hb['transitions'],
                             'wall_seconds': elapsed, 'transitions_per_second': (hb['transitions'] - start_steps) / elapsed}
    data['interpretation'] = 'Observed wall-clock throughput only; short windows differ in rollout/update/cooling mix.'
    write_json(output, data)


def trainer_alive_resumed():
    # The supervisor writes the resumed child PID to its event log.
    try:
        events = [json.loads(line) for line in (RESUME / 'run-thermal.jsonl').read_text().splitlines()]
        pid = next(e['pid'] for e in reversed(events) if e.get('event') == 'child_started_stopped')
        return any(b'upstream-original-50m-32w-cuda-resume1-20261130/launcher.py' in part for part in proc_cmd(pid))
    except (OSError, ValueError, StopIteration, KeyError):
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    status = RESUME / 'restart-wait.json'
    if status.exists() or (RESUME / 'run').exists():
        raise FileExistsError('Resume already queued or started')
    old = json.loads((ORIGINAL / 'protocol.json').read_text())
    new = json.loads((RESUME / 'protocol.json').read_text())
    if not same_protocol(old, new):
        raise ValueError('Original and resume protocols do not match')
    if not trainer_alive():
        raise RuntimeError('Expected original trainer is not running')
    checkpoint = ORIGINAL / 'run' / f'ppo-rollout-{ROLLOUTS:04d}.zip'
    base_status = {'checkpoint': str(checkpoint), 'target_transitions': ROLLOUTS * old['workers'] * old['n_steps'],
                   'note': 'Waiting for a verified checkpoint; no trainer will be stopped before it is complete.'}
    write_json(status, {'stage': 'waiting_for_checkpoint', **base_status})
    prior_size, stable_since = None, None
    while True:
        if not trainer_alive():
            write_json(status, {'stage': 'original_stopped_unexpectedly', **base_status})
            return 1
        try:
            stat = checkpoint.stat()
            identity = (stat.st_size, stat.st_mtime_ns)
            if identity != prior_size:
                prior_size, stable_since = identity, time.monotonic()
            elif time.monotonic() - stable_since >= 5:
                try:
                    info = checkpoint_info(checkpoint, old)
                    break
                except (ValueError, OSError, zipfile.BadZipFile, json.JSONDecodeError):
                    pass
        except FileNotFoundError:
            pass
        time.sleep(5)
    # Ensure that the recorded process and its supervisor are still the expected ones.
    supervisor_pid = parent_pid(TRAINER_PID)
    supervisor_cmd = proc_cmd(supervisor_pid)
    if not any(b'thermal_supervisor.py' in part for part in supervisor_cmd) or not trainer_alive():
        raise RuntimeError('Could not verify the original trainer and supervisor')
    if not any(b'upstream-original-50m-32w-cuda-seed0-20261130/run-thermal.jsonl' in part for part in supervisor_cmd):
        raise RuntimeError('Supervisor does not belong to the original run')
    compare = RESUME / 'throughput-comparison.json'
    write_json(compare, {'before_restart': recent_rate(ORIGINAL / 'run/live_progress.log'),
                         'checkpoint': info, 'after_restart': None,
                         'note': 'The saved checkpoint is before the rollout update; emulator and RNG state reset.'})
    write_json(status, {'stage': 'checkpoint_verified_stopping_original', 'checkpoint': info})
    os.kill(supervisor_pid, signal.SIGTERM)
    deadline = time.monotonic() + 30
    while trainer_alive() and time.monotonic() < deadline:
        time.sleep(1)
    if trainer_alive():
        write_json(status, {'stage': 'original_did_not_stop', 'checkpoint': info})
        return 1
    # Parent queue may briefly write run_failed after a deliberate interrupt.
    time.sleep(2)
    write_json(ORIGINAL / 'status.json', {'stage': 'stopped_for_checkpoint_resume', 'checkpoint': info,
                                          'updated_unix': time.time()})
    write_json(status, {'stage': 'waiting_for_thermal_gate', 'checkpoint': info})
    command = ['taskset', '-c', '16-23', sys.executable, str(SUPERVISOR),
               '--log', str(RESUME / 'run-thermal.jsonl'), '--cpus', '8', '--hot', '85', '--cool', '80',
               '--stable-seconds', '60', '--on-seconds', '1', '--off-seconds', '4', '--temperature-only', '--',
               sys.executable, '-u', str(RESUME / 'launcher.py'), 'run', '--bundle', str(RESUME),
               '--checkpoint', str(checkpoint)]
    thread = threading.Thread(target=after_rate, args=(RESUME / 'status.json', compare, info['timesteps']), daemon=True)
    thread.start()
    with (RESUME / 'run.log').open('w') as log:
        code = subprocess.call(command, stdout=log, stderr=subprocess.STDOUT)
    complete = RESUME / 'run/complete.json'
    write_json(status, {'stage': 'complete' if code == 0 and complete.is_file() else 'resume_failed',
                        'exit_code': code, 'checkpoint': info})
    return code


if __name__ == '__main__':
    raise SystemExit(main())
