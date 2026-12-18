"""Read-only inventory of completed historical training and episode telemetry."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read_rows(path):
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def inspect_run(directory):
    directory = Path(directory)
    complete = json.loads((directory / 'complete.json').read_text())
    episodes_path, training_path = directory / 'episodes.jsonl', directory / 'training.jsonl'
    count, rewards, return_count, success_count = 0, 0.0, 0, 0
    roles, sources, ends, starts, termination = Counter(), Counter(), Counter(), Counter(), Counter()
    role_steps, role_return_totals = Counter(), Counter()
    gained_bits, lost_bits, badge_delta = 0, 0, 0
    fields, first, last, rollouts = set(), None, None, 0
    for row in read_rows(episodes_path):
        count += 1
        fields.update(row)
        if isinstance(row.get('original_return'), (int, float)):
            rewards += row['original_return']
            return_count += 1
        success_count += row.get('success') is True
        if row.get('start_role') is not None:
            roles[row['start_role']] += 1
            if isinstance(row.get('episode_steps'), int):
                role_steps[row['start_role']] += row['episode_steps']
            if isinstance(row.get('original_return'), (int, float)):
                role_return_totals[row['start_role']] += row['original_return']
        if row.get('start_source') is not None:
            sources[row['start_source']] += 1
        for key, counter in (('start_state', starts), ('state', ends)):
            item = row.get(key) or {}
            if 'map_id' in item:
                counter[str(item['map_id'])] += 1
        termination['terminated'] += bool(row.get('terminated'))
        termination['truncated'] += bool(row.get('truncated'))
        progress = row.get('progress') or {}
        gained_bits += progress.get('raw_event_flags_gained', 0)
        lost_bits += progress.get('raw_event_flags_lost', 0)
        badge_delta += progress.get('badge_delta', 0)
    for row in read_rows(training_path):
        first = row if first is None else first
        last, rollouts = row, rollouts + 1
    return {'path': str(directory), 'completed_timesteps': complete.get('timesteps'),
        'training_sha256': sha(training_path), 'episodes_sha256': sha(episodes_path),
        'episode_rows': count, 'episode_fields': sorted(fields), 'rollout_rows': rollouts,
        'training_fields': sorted(last or {}), 'last_rollout': last,
        'mean_reported_episode_return': rewards / return_count if return_count else None,
        'success_count_if_reported': success_count if 'success' in fields else None,
        'episode_start_roles': dict(roles), 'episode_start_sources': dict(sources),
        'mean_episode_steps_by_start_role': {role: role_steps[role] / n for role, n in roles.items()},
        'mean_episode_return_by_start_role': {role: role_return_totals[role] / n for role, n in roles.items()},
        'episode_start_map_counts': dict(starts), 'episode_end_map_counts': dict(ends),
        'episode_termination_counts': dict(termination), 'raw_event_bits_gained_sum': gained_bits if 'progress' in fields else None,
        'raw_event_bits_lost_sum': lost_bits if 'progress' in fields else None,
        'badge_count_delta_sum': badge_delta if 'progress' in fields else None,
        'limits': ['Start/end maps and positions cannot reconstruct a path or total distinct tiles.',
                   'Raw event-bit counts are not verified story milestones.',
                   'Cumulative training counters must be read at the final row, not summed across rows.',
                   'Partial or in-flight runs are deliberately excluded.']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('pokemon_game/data'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--minimum-steps', type=int, default=100000)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    paths = []
    for complete in args.root.rglob('complete.json'):
        parent = complete.parent
        if not (parent / 'training.jsonl').is_file() or not (parent / 'episodes.jsonl').is_file():
            continue
        data = json.loads(complete.read_text())
        if isinstance(data.get('timesteps'), int) and data['timesteps'] >= args.minimum_steps:
            paths.append(parent)
    runs = []
    for path in sorted(paths):
        print(f'[History] Reading {path}', flush=True)
        runs.append(inspect_run(path))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        json.dump({'minimum_timesteps': args.minimum_steps, 'runs': runs,
                   'interpretation': 'Descriptive historical telemetry, not matched causal comparisons.'}, stream, indent=2)
        stream.write('\n')
    print(f'[History] Audited {len(runs)} completed runs.', flush=True)


if __name__ == '__main__':
    main()
