"""Read-only interim or final analysis of a milestone evaluation directory."""
import argparse
from collections import Counter
import json
from pathlib import Path

from pokemon_game.evaluation_aggregation import (
    null_arrivals as _null_arrivals,
    outcome_summary as _outcome_summary,
    paired_milestones as _paired_milestones,
)


def validate_episodes(spec, rows):
    """Require one row per protocol combination, with matching horizons.

    Partial runs are valid; duplicates and rows outside the protocol are not.
    """
    snapshots = [snapshot['id'] for snapshot in spec['snapshots']]
    conditions = spec['conditions']
    modes = []
    for item in spec['action_modes']:
        if item == 'deterministic':
            modes.append(('deterministic', 0))
        elif item.startswith('stochastic:'):
            modes.append(('stochastic', int(item.split(':', 1)[1])))
        else:
            raise ValueError(f'Unsupported protocol action mode: {item}')
    expected = {(state, mode, seed, condition) for state in snapshots
                for mode, seed in modes for condition in conditions}
    if len(expected) != len(snapshots) * len(modes) * len(conditions):
        raise ValueError('Duplicate evaluation combinations in protocol')
    seen = set()
    for row in rows:
        key = (row['state_id'], row['mode'], row['seed'], row['condition'])
        if key not in expected:
            raise ValueError(f'Evaluation episode outside frozen protocol: {key}')
        if key in seen:
            raise ValueError(f'Duplicate evaluation episode: {key}')
        if sorted(x['horizon'] for x in row['boundaries']) != sorted(spec['horizons']):
            raise ValueError(f'Evaluation episode horizons differ from protocol: {key}')
        seen.add(key)
    return len(expected), len(expected - seen)


def location_summary(rows,horizon):
    """Count first observed maps within a rollout, not lifetime discoveries."""
    groups={};null={(r['state_id'],r['mode'],r['seed']):r for r in rows if r['condition']=='null'}
    def observed(row):
        return {s['map_id'] for s in row['states'][:horizon]}-{row['initial_state']['map_id']}
    for row in rows:
        arm=row['condition'];item=groups.setdefault(arm,{'episodes':0,'observed_map_counts':Counter(),
                                                        'pairs':[]})
        maps=observed(row);item['episodes']+=1;item['observed_map_counts'].update(maps)
        if arm!='null':
            baseline=null.get((row['state_id'],row['mode'],row['seed']))
            if baseline:
                b=observed(baseline)
                item['pairs'].append({'state_id':row['state_id'],'mode':row['mode'],'seed':row['seed'],
                    'arm_only_map_ids':sorted(maps-b),'null_only_map_ids':sorted(b-maps)})
    return {arm:{'episodes':v['episodes'],'observed_map_counts':dict(v['observed_map_counts']),
                 'pairs':v['pairs']} for arm,v in groups.items()}


def confirmed_battles(rows,horizon):
    """Resolve deferred trainer confirmations without double-counting fights."""
    groups={}
    for row in rows:
        condition=row['condition'];counts=Counter()
        resolutions={x['battle_id']:x for x in row['trainer_verifications']
                     if x['step']<=horizon and x['classification']=='verified_victory'}
        for battle in row['battle_outcomes']:
            if battle['step']>horizon:continue
            outcome=battle['outcome']
            if battle.get('mode')=='trainer' and battle.get('id') in resolutions:
                outcome='verified_victory'
            counts[f"{battle.get('mode','unknown')}:{outcome}"]+=1
        groups.setdefault(condition,Counter()).update(counts)
    return {k:dict(v) for k,v in groups.items()}


def analyze(root):
    root=Path(root).resolve(strict=True);spec=json.loads((root/'protocol.json').read_text())
    path=root/'episodes.jsonl';rows=[];incomplete_line=False
    if path.exists():
        with path.open('rb') as stream:
            for number, line in enumerate(stream, 1):
                if not line.endswith(b'\n'):
                    incomplete_line=True;break
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f'Malformed complete episode at {path}:{number}') from exc
    intended, missing=validate_episodes(spec, rows)
    return {'version':'milestone-analysis-v1','complete_episodes':len(rows),'planned_episodes':intended,
        'complete':missing==0 and not incomplete_line,'missing_episodes':missing,
        'incomplete_last_line_ignored':incomplete_line,
        'checkpoint_step':spec['policy_timesteps'],
        'horizons':{str(h):_outcome_summary(rows,h) for h in spec['horizons']},
        'confirmed_battle_outcomes':{str(h):confirmed_battles(rows,h) for h in spec['horizons']},
        'newly_observed_locations':{str(h):location_summary(rows,h) for h in spec['horizons']},
        'paired_new_milestones':{str(h):_paired_milestones(rows,h) for h in spec['horizons']},
        'null_goal_arrivals':_null_arrivals(rows),
        'limitations':spec['limitations']+['Partial results may be unbalanced; do not rank arms before paired runs complete.']}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();print(json.dumps(analyze(args.output),indent=2,allow_nan=False))


if __name__=='__main__':main()
