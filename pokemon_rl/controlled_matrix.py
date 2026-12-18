"""Render candidate B0–B7 runner commands; never launch an experiment."""
import argparse
import json
import shlex
import sys
from pathlib import Path

from pokemon_game.curriculum_experiment import ROOT


def command_for(manifest, condition_id, output, smoke=False):
    train, common = manifest['training'], manifest['common']
    conditions = {item['id']: item for item in manifest['conditions']}
    if len(conditions) != len(manifest['conditions']) or condition_id not in conditions:
        raise ValueError('Unknown or duplicated condition')
    condition = conditions[condition_id]
    if train['workers'] * train['n_steps'] * train['rollouts'] != train['total_transitions']:
        raise ValueError('Transition budget does not match runner schedule')
    if condition['coordinate_explore_weight'] != (0.0 if condition['reward_package'] else 0.25):
        raise ValueError('Runner cannot express the specified coordinate-exploration weight')
    if condition['reward_package'] and not condition['wild_battle_handoff']:
        raise ValueError('Current runner requires wild-battle handoff for reward features')
    start = next(x for x in json.loads((ROOT / 'research/controlled_experiments/states-v1.json').read_text())['states']
                 if x['id'] == train['training_start'])
    rollouts = 4 if smoke else train['rollouts']
    frequency = 1 if smoke else common['evaluation_frequency_rollouts']
    horizon = 16 if smoke else common['evaluation_max_world_steps']
    cmd = [sys.executable, '-u', '-m', 'pokemon_game.curriculum_experiment', '--output', str(output),
           '--condition', condition['curriculum'], '--start-state', start['path'],
           '--eval-state', 'init.state', '--eval-state', 'has_pokedex.state',
           '--seed', str(train['seed']), '--workers', str(train['workers']), '--n-steps', str(train['n_steps']),
           '--batch-size', str(train['batch_size']), '--rollouts', str(rollouts),
           '--max-steps', str(train['max_episode_steps']), '--eval-every', str(frequency),
           '--checkpoint-every', str(1 if smoke else train['checkpoint_every_rollouts']),
           '--scorecard-manifest', 'research/controlled_experiments/states-v1.json',
           '--scorecard-max-steps', str(horizon), '--scorecard-common']
    if condition['wild_battle_handoff']:
        cmd.append('--battle-handoff')
    if condition['reward_package']:
        cmd.append('--reward-features')
    if condition['teacher_initialization'] or condition['teacher_distillation']:
        cmd.extend(['--teacher-checkpoint', train['teacher_checkpoint']])
        if condition['teacher_initialization']:
            cmd.append('--teacher-initialize')
        if not condition['teacher_distillation']:
            cmd.append('--teacher-no-imitation')
        else:
            cmd.extend(['--teacher-interval', str(1 if smoke else train['teacher_interval_rollouts']),
                        '--teacher-samples', str(train['teacher_samples']),
                        '--teacher-batch-size', str(train['teacher_batch_size']),
                        '--teacher-learning-rate', str(train['teacher_learning_rate'])])
    return cmd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--condition', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, default=ROOT / 'research/controlled_experiments/ppo-matrix-v1.json')
    parser.add_argument('--smoke', action='store_true', help='4 rollouts and 16-step smoke scorecards')
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    print('Candidate only: reviewed clean revision and thermal launch gate are still required.')
    print(shlex.join(command_for(manifest, args.condition, args.output, smoke=args.smoke)))


if __name__ == '__main__':
    main()
