"""Generate a seed-0 interim comparison from the registry and common scorecards."""
import argparse
import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONDITIONS = ('G0', 'B0', 'B1', 'B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'S')
LABELS = ('Upstream PPO baseline', 'Local PPO control', 'B0 + adaptive starts',
          'B0 + wild-battle handoff', 'B2 + adaptive starts', 'B3 + revised reward package',
          'B4 + pretrained initialization', 'B5 + continued teacher imitation',
          'B4 + teacher imitation from scratch', 'Exploratory spatial variant of B5')
OBJECTIVES = (('original', 'T1_leave_house'), ('oaks_lab', 'T3_exit_oaks_lab'),
              ('pallet_post_starter', 'T4_pallet_to_viridian'))


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def load_scorecard(root, registry, run_id, manifest):
    """Use only the registry's current checkpoint, never progress logs or old attempts."""
    run = registry['runs'][run_id]
    checkpoint_ref = run.get('checkpoint')
    if not checkpoint_ref:
        raise ValueError('no current checkpoint')
    checkpoint_name = Path(checkpoint_ref).name
    if not checkpoint_name.startswith('step-') or not checkpoint_name[5:].isdigit():
        raise ValueError('invalid checkpoint name')
    step = int(checkpoint_name[5:])
    if run.get('timesteps', -1) < step:
        raise ValueError('registry progress is behind its checkpoint')
    checkpoint = root / 'runs' / run_id / 'checkpoints' / checkpoint_name
    card_path = root / 'runs' / run_id / 'evaluations' / checkpoint_name / 'scorecard.json'
    if not card_path.is_file():
        raise ValueError(f'current checkpoint {step:,} has no completed scorecard')
    card = read_json(card_path)
    checkpoint_manifest = read_json(checkpoint / 'manifest.json')
    if (checkpoint_manifest.get('run_id') != run_id or checkpoint_manifest.get('condition') != run['condition']
            or checkpoint_manifest.get('seed') != 0 or checkpoint_manifest.get('timesteps') != step):
        raise ValueError('checkpoint identity mismatch')
    model_hash = sha(checkpoint / 'model.zip')
    if checkpoint_manifest.get('files', {}).get('model.zip') != model_hash or card.get('checkpoint_sha256') != model_hash:
        raise ValueError('scorecard does not match the current checkpoint')
    if (card.get('version') != 'common-scorecard-v4.1' or card.get('condition') != run['condition']
            or card.get('training_seed') != 0 or card.get('training_transitions') != step):
        raise ValueError('scorecard identity/version mismatch')
    if card.get('state_manifest_sha256') != registry['inputs']['state_manifest_sha256'] or card.get('rom_sha256') != manifest['rom_sha256']:
        raise ValueError('scorecard input hashes mismatch')
    # Compare all pinned evaluator components that are present in the registry.
    sources = card.get('source_sha256', {})
    pinned = registry['source_sha256']
    for name, expected in pinned.items():
        if name in sources and sources[name] != expected:
            raise ValueError(f'evaluator source mismatch: {name}')
    if sources.get('pokemon_game/common_scorecard_v4.py') != pinned.get('pokemon_game/common_scorecard_v4.py'):
        raise ValueError('evaluator source hash missing or mismatched')
    states = {s['id']: s['sha256'] for s in manifest['states']}
    evaluation = registry['evaluation']
    expected = {(state, horizon, mode, seed) for state in states for horizon in evaluation['horizons']
                for mode, seed in [('deterministic', 0)] + [('stochastic', s) for s in evaluation['stochastic_seeds']]}
    rows = card.get('results')
    if not isinstance(rows, list):
        raise ValueError('missing scorecard results')
    actual = set()
    for row in rows:
        key = (row.get('save_id'), row.get('horizon'), row.get('policy_mode'), row.get('evaluation_seed'))
        if key in actual or key not in expected or row.get('save_sha256') != states.get(key[0]) or row.get('error') is not None:
            raise ValueError('invalid, duplicated, or failed evaluation episode')
        actual.add(key)
    if actual != expected:
        raise ValueError(f'incomplete evaluation: {len(actual)}/{len(expected)} episodes')
    return step, card, card_path


def render(root):
    registry_path = root / 'registry.json'
    before = registry_path.read_bytes()
    registry = json.loads(before)
    manifest_path = root / 'source/research/controlled_experiments/states-v1.json'
    if sha(manifest_path) != registry['inputs']['state_manifest_sha256']:
        raise ValueError('frozen state manifest hash mismatch')
    manifest = read_json(manifest_path)
    cards, excluded = {}, {}
    for condition in CONDITIONS:
        run_id = condition + '-seed-0'
        try:
            cards[condition] = load_scorecard(root, registry, run_id, manifest)
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
            excluded[condition] = str(exc)
    # Do not mix scorecards produced with different evaluator environments.
    signatures = {}
    for condition, (_, card, _) in cards.items():
        signature = json.dumps({k: card.get(k) for k in ('version', 'source_sha256', 'dependencies', 'state_manifest_sha256', 'rom_sha256')}, sort_keys=True)
        signatures.setdefault(signature, []).append(condition)
    if len(signatures) > 1:
        raise ValueError('completed scorecards have different evaluation provenance; resolve before comparison')
    if registry_path.read_bytes() != before:
        raise RuntimeError('registry changed while generating report; retry')
    now = datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')
    lines = ['# Controlled 5M comparison — seed-0 preliminary evidence', '',
             f'Snapshot generated {now}. Queue state: **{registry["queue"]["state"]}**. '
             f'{len(cards)}/{len(CONDITIONS)} seed-0 current checkpoints have complete, verified common evaluations. '
             'This report intentionally uses one training seed per condition even if further seeds have finished. '
             'It is preliminary descriptive evidence, not a multi-seed estimate or a definitive ranking.', '',
             'The table reports the 1,000-action horizon. Deterministic cells show whether the local objective was completed; '
             'stochastic cells count completions over five action seeds for the same trained model and save. '
             'The three fixed saves are not independent training runs, and emulator RNG is loaded from each save. '
             'Different checkpoint steps indicate unequal training budgets.', '',
             '| Condition | Configuration | Checkpoint transitions | House det.; stochastic | Lab det.; stochastic | Pallet → Viridian det.; stochastic |',
             '| --- | --- | ---: | --- | --- | --- |']
    for condition, label in zip(CONDITIONS, LABELS):
        if condition not in cards:
            lines.append(f'| {condition} | {label} | — | Not available | Not available | Not available |')
            continue
        step, card, _ = cards[condition]
        cells=[]
        for save, objective in OBJECTIVES:
            rows=[r for r in card['results'] if r['save_id']==save and r['horizon']==1000]
            def completed(row):
                obj=row['local_objectives'][objective]
                if obj['applicable'] is not True or not isinstance(obj['completed'], bool):
                    raise ValueError(f'{condition}: missing applicable {objective} result')
                return obj['completed']
            det=[r for r in rows if r['policy_mode']=='deterministic']
            stoch=[r for r in rows if r['policy_mode']=='stochastic']
            cells.append(f'{"Yes" if completed(det[0]) else "No"}; {sum(completed(r) for r in stoch)}/{len(stoch)}')
        lines.append(f'| {condition} | {label} | {step:,} | ' + ' | '.join(cells) + ' |')
    lines += ['', 'House means leaving Red’s house; lab means exiting Oak’s Lab; Pallet means reaching Viridian from the post-starter save. '
              'A failure within the horizon does not establish that the objective is impossible. '
              'Episodes may terminate early, including after unsupported battles.', '',
              'B3–B4 changes the reward package and coordinate-exploration weight together. B5, B6 and S start from a pretrained teacher, '
              'so their total prior training exceeds the 5M stage. S is exploratory. The common evaluation uses wild-battle handoff '
              'and reward features for every condition. Verified wild victories require corroborating evidence; an `ended` handoff alone is not a win. '
              'CPU/GPU changes, concurrent load and resumed emulator episodes prevent meaningful speed comparisons.', '',
              '## Coverage and provenance', '',
              'Only a complete scorecard for the **registry’s current checkpoint** is used. The generator verifies the checkpoint model hash, '
              'scorecard identity, evaluator provenance, input hashes and the complete save × horizon × policy-seed episode matrix. '
              'A missing or failed evaluation is unavailable, not zero. No progress-log records or superseded checkpoint evaluations are used. '
              'During training a newer checkpoint without an evaluation can temporarily make a condition unavailable.']
    if excluded:
        lines += ['', 'Unavailable conditions:'] + [f'- {k}: {v}.' for k,v in excluded.items()]
    lines += ['', 'Included scorecards:', '']
    for condition in CONDITIONS:
        if condition in cards:
            step, card, path = cards[condition]
            lines.append(f'- {condition}: `runs/{condition}-seed-0/evaluations/step-{step:09d}/scorecard.json`; checkpoint SHA-256 `{card["checkpoint_sha256"]}`.')
    counts={seed: sum(1 for c in CONDITIONS if registry['runs'].get(f'{c}-seed-{seed}',{}).get('state')=='completed') for seed in (0,1,2)}
    lines += ['', f'Registry reports completed training runs: seed 0 {counts[0]}/10, seed 1 {counts[1]}/10, seed 2 {counts[2]}/10. '
              'These are registry states, not additional results in this table. The broader completed-suite analysis is in `final-analysis-20261202.md`.', '',
              'Regenerate from the repository root after the queue advances:', '', '```bash',
              'python3 -m pokemon_game.interim_comparison_5m --output research/controlled_experiments/5m-seed0-interim.md',
              '```', '', 'The suite directory defaults to `pokemon_game/data/controlled-5m-20261130`; use `--root` to select another copy.']
    return '\n'.join(lines)+'\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT/'pokemon_game/data/controlled-5m-20261130')
    parser.add_argument('--output', type=Path, help='Markdown path; default stdout')
    args = parser.parse_args()
    report = render(args.root.resolve(strict=True))
    if args.output:
        # Keep the previous report intact if generation or writing fails.
        temp_name = None
        try:
            with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=args.output.parent,
                                             prefix=f'.{args.output.name}.', delete=False) as output:
                temp_name = output.name
                output.write(report)
            os.replace(temp_name, args.output)
        finally:
            if temp_name and os.path.exists(temp_name):
                os.unlink(temp_name)
    else:
        print(report, end='')


if __name__ == '__main__':
    main()
