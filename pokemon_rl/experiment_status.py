"""Read-only status for an L2 resilient continuation run.

The last rollout, last structurally complete checkpoint, recorded restart
status, and systemd service state are separate sources of evidence.
"""

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess


def last_complete_json_line(path):
    """Read the last newline-terminated record, ignoring an in-progress tail."""
    path = Path(path)
    if not path.exists():
        return None
    with path.open('rb') as stream:
        stream.seek(0, 2)
        position = stream.tell()
        buffer = b''
        while position:
            size = min(position, 8192)
            position -= size
            stream.seek(position)
            buffer = stream.read(size) + buffer
            # A partial tail may follow the last completed record.
            parts = buffer.split(b'\n')
            candidates = parts[:-1]
            if position:
                candidates = candidates[1:]  # first line may begin before buffer
            candidates = [line for line in candidates if line.strip()]
            if candidates:
                try:
                    return json.loads(candidates[-1])
                except json.JSONDecodeError as exc:
                    raise ValueError(f'Malformed completed JSON record in {path}') from exc
        return None


def _hash(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def latest_checkpoint(root, identity, verify_hashes=False, rollout_size=None):
    """Return latest structurally complete checkpoint and skipped candidates.

    Hash verification is optional and applies to candidates until one passes.
    Structural checks alone do not establish checkpoint integrity.
    """
    directory = Path(root) / 'checkpoints'
    candidates = []
    if directory.exists():
        for path in directory.iterdir():
            match = re.fullmatch(r'step-(\d+)', path.name)
            if match and path.is_dir():
                candidates.append((int(match.group(1)), path))
    skipped = []
    for step, path in sorted(candidates, reverse=True):
        try:
            manifest = json.loads((path / 'manifest.json').read_text())
            files = manifest['files']
            if (manifest['version'] != 'l2-32w-checkpoint-v1'
                    or manifest['timesteps'] != step or manifest['identity'] != identity
                    or not isinstance(files, dict)
                    or set(files) != {'model.zip', 'rng.pt', 'samplers.json'}
                    or (rollout_size and step % rollout_size)):
                raise ValueError('manifest version, step, identity, or file list invalid')
            for name in files:
                if Path(name).name != name or not (path / name).is_file():
                    raise ValueError(f'missing or invalid file: {name}')
            if verify_hashes:
                for name, expected in files.items():
                    if _hash(path / name) != expected:
                        raise ValueError(f'hash mismatch: {name}')
            return {'step': step, 'path': str(path),
                    'integrity': 'sha256-verified' if verify_hashes else 'structural-only'}, skipped
        except (OSError, ValueError, KeyError, TypeError) as exc:
            skipped.append({'path': str(path), 'reason': str(exc)})
    return None, skipped


def service_status(unit):
    """Query systemd without assuming a recorded PID is still a live worker."""
    if not unit:
        return {'state': 'not checked'}
    if not re.fullmatch(r'[A-Za-z0-9_.@:-]+\.service', unit):
        raise ValueError('Expected a systemd service unit name')
    try:
        result = subprocess.run(
            ['systemctl', '--user', 'show', unit, '--property=LoadState',
             '--property=ActiveState', '--property=SubState', '--property=MainPID'],
            capture_output=True, text=True, timeout=3, check=True)
        fields = dict(line.split('=', 1) for line in result.stdout.splitlines() if '=' in line)
        if fields.get('LoadState') != 'loaded':
            return {'state': 'unavailable', 'reason': 'service not loaded'}
        return {'state': fields.get('ActiveState', 'unknown'),
                'substate': fields.get('SubState'), 'main_pid': int(fields.get('MainPID', '0')) or None}
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        return {'state': 'unavailable', 'reason': str(exc)}


def inspect_run(root, unit=None, verify_hashes=False):
    root = Path(root).resolve(strict=True)
    protocol = json.loads((root / 'protocol.json').read_text())
    spec = protocol['spec']
    rollout_size = spec.get('workers', 0) * spec.get('n_steps', 0)
    checkpoint, skipped = latest_checkpoint(root, protocol['identity'], verify_hashes, rollout_size)
    status_path = root / 'status.json'
    recorded_status = json.loads(status_path.read_text()) if status_path.exists() else None
    progress = last_complete_json_line(root / 'progress.jsonl')
    thermal = last_complete_json_line(root / 'thermal.jsonl')
    target = spec['target']
    step = progress.get('timesteps') if progress else None
    return {'run_directory': str(root), 'service': service_status(unit),
            'recorded_restart_status': recorded_status,
            'latest_complete_rollout': progress,
            'target_timesteps': target,
            'progress_percent': round(100 * step / target, 2) if step is not None and target else None,
            'latest_checkpoint': checkpoint, 'skipped_newer_checkpoints': skipped,
            'latest_thermal_event': thermal,
            'notes': ['Recorded status may be stale; service status is independent.',
                      'Rollout counts and wall time are cumulative only within the current restart segment.',
                      'The latest thermal event alone does not establish current process state.']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_directory', type=Path)
    parser.add_argument('--service', help='Optional systemd user service name')
    parser.add_argument('--verify-checkpoint', action='store_true', help='Hash all files in the latest checkpoint')
    args = parser.parse_args()
    print(json.dumps(inspect_run(args.run_directory, args.service, args.verify_checkpoint), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
