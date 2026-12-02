"""Prepare a new upstream PPO bundle using the shared comparison limits.

This command prepares files only; it never launches smoke tests or training.
"""
import argparse
import json
from pathlib import Path

from research.original_ppo import baseline
from pokemon_game.matched_comparison_plan import MATRIX


def matched_spec(spec, manifest, state):
    train = manifest['training']
    quantum = train['workers'] * train['n_steps']
    if train['total_transitions'] != quantum * train['rollouts']:
        raise ValueError('Transition schedule mismatch')
    if state['id'] != train['training_start']:
        raise ValueError('Training state mismatch')
    path = (baseline.ROOT / state['path']).resolve(strict=True)
    if baseline.sha(path) != state['sha256']:
        raise ValueError('Training state hash mismatch')
    spec.update({'workers': train['workers'], 'n_steps': train['n_steps'],
                 'requested_transitions': train['total_transitions'],
                 'actual_transitions': train['total_transitions'],
                 'episode_limit': train['max_episode_steps'],
                 'start_state': str(path), 'start_state_sha256': state['sha256'],
                 'batch_size': train['batch_size'], 'n_epochs': train['ppo_epochs'],
                 'gamma': train['gamma'], 'ent_coef': train['entropy_coefficient'],
                 'learning_rate': train['learning_rate'], 'seed': train['seed'],
                 'device': 'cpu', 'matched_comparison_manifest': str(MATRIX)})
    spec['differences_from_upstream_launcher'].append(
        'Matched comparison uses the shared post-starter save, PPO rollout and 5000-action episode limit.')
    return spec


def prepare(bundle, manifest_path=MATRIX):
    manifest = json.loads(Path(manifest_path).read_text())
    states = json.loads((baseline.ROOT / 'research/controlled_experiments/states-v1.json').read_text())['states']
    state = next(s for s in states if s['id'] == manifest['training']['training_start'])
    # Validate before creating a bundle and again against the actual frozen spec.
    matched_spec({'differences_from_upstream_launcher': []}, manifest, state)
    spec = baseline.prepare(bundle, manifest['training']['total_transitions'],
                            manifest['training']['workers'], 'cpu')
    matched_spec(spec, manifest, state)
    spec['matched_comparison_manifest'] = str(Path(manifest_path).resolve())
    baseline.write_json(Path(bundle) / 'protocol.json', spec)
    baseline.validate(Path(bundle))
    return spec


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, default=MATRIX)
    args = parser.parse_args()
    print(json.dumps(prepare(args.bundle, args.manifest), indent=2))
    print('Bundle prepared; no training or queue was started.')


if __name__ == '__main__':
    main()
