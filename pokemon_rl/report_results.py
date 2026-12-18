"""Summarize a completed controlled run's common fixed-start scorecards."""
import argparse
import json
from pathlib import Path

from pokemon_game.report_experiments import STATES, digest, read_json


def read_jsonl(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def summarize(run, states_path=STATES):
    protocol = read_json(run / 'protocol.json')
    complete = read_json(run / 'complete.json')
    states = read_json(states_path)
    state_hash = digest(states_path)
    if complete['timesteps'] != protocol['total_timesteps']:
        raise ValueError('Run did not complete its stated transition budget')
    if not protocol.get('scorecard', {}).get('common_enabled'):
        raise ValueError('Run has no common scorecard protocol')
    if protocol['scorecard']['manifest_sha256'] != state_hash:
        raise ValueError('Scorecard state manifest differs from the requested manifest')
    checkpoint = run / 'final_model.zip'
    if not checkpoint.is_file():
        raise ValueError('Final checkpoint is missing')
    rows = [row for row in read_jsonl(run / 'scorecard.jsonl')
            if row.get('phase') == 'final' and row.get('evaluation_mode') == 'common']
    expected = {s['id']: s['sha256'] for s in states['states']}
    if len(rows) != len(expected) or {r.get('save_id') for r in rows} != set(expected):
        raise ValueError('Expected exactly one final common scorecard per fixed start')
    evaluations = []
    for row in rows:
        if (row.get('save_sha256') != expected[row['save_id']]
                or row.get('manifest_sha256') != state_hash
                or row.get('timesteps') != complete['timesteps']
                or row.get('checkpoint') != 'final_model.zip' or row.get('error', 'missing') is not None):
            raise ValueError(f"Invalid final scorecard for {row['save_id']}")
        battles = row['battle_records']
        # Unknown battle records prevent an overall battle win rate.
        victories = [b.get('verified_victory') for b in battles]
        win_rate = sum(v is True for v in victories) / len(victories) if victories and all(v is not None for v in victories) else None
        evaluations.append({'save_id': row['save_id'], 'save_sha256': row['save_sha256'],
                            'verified_story_milestones': row['verified_story_milestones'],
                            'badge_count_delta': row['badge_count_delta'],
                            'visited_map_ids': row['visited_map_ids'],
                            'unique_map_count': len(set(row['visited_map_ids'])),
                            'party_experience_deltas': row['party_experience_deltas'],
                            'battle_outcome_counts': row['battle_outcome_counts'],
                            'battle_records': battles, 'verified_battle_win_rate': win_rate,
                            'evaluation_world_transitions': row['world_policy_transitions'],
                            'evaluation_accounted_emulator_frames': row['accounted_emulator_frames'],
                            'truncated': row['truncated'], 'truncation_reason': row['truncation_reason']})
    training_rows = read_jsonl(run / 'training.jsonl')
    last = training_rows[-1] if training_rows else {}
    frames = last.get('accounted_emulator_frames') if last.get('timesteps') == complete['timesteps'] else None
    return {'run_directory': str(run.resolve()), 'seed': protocol['seed'],
            'training_transitions': complete['timesteps'], 'training_wall_seconds': complete['wall_seconds'],
            'training_accounted_emulator_frames': frames,
            'final_checkpoint_sha256': digest(checkpoint), 'state_manifest_sha256': state_hash,
            'fixed_start_evaluations': evaluations,
            'limitations': ['Frames exclude reset frames; training and evaluation frame counts are separate.',
                            'Battle ended is not a verified victory; unknown outcomes prevent a win rate.',
                            'A save is a fixed-start evaluation, not an independent training seed.',
                            'Map IDs are not an ordered measure of geographical progression.',
                            'Completion and matching hashes do not establish clean-code or thermal provenance.']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(summarize(args.run), indent=2))
    except (ValueError, OSError, KeyError, json.JSONDecodeError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
