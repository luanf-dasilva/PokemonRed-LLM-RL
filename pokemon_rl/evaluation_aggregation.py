"""Reporting helpers for the frozen milestone evaluation protocol.

These functions are intentionally independent of the evaluation runner: reports
must not import the PPO, PyBoy, or inference machinery just to read results.
The original runner remains frozen for checkpoint and experiment provenance.
"""

from collections import Counter

from pokemon_game.executive_goals import goal_completed


def outcome_summary(rows, horizon):
    result = {}
    for condition in sorted({row['condition'] for row in rows}):
        items = [row for row in rows if row['condition'] == condition]
        milestones, termination, battle = Counter(), Counter(), Counter()
        for row in items:
            boundary = next(x for x in row['boundaries'] if x['horizon'] == horizon)
            milestones.update(boundary['new_milestones'])
            termination[boundary['termination']] += 1
            battle.update(x['outcome'] for x in row['battle_outcomes'] if x['step'] <= horizon)
        result[condition] = {
            'episodes': len(items), 'new_milestones': dict(milestones),
            'termination': dict(termination), 'battle_outcomes': dict(battle),
            'goal_completions': sum(sum(x['step'] <= horizon for x in row['goal_completions']) for row in items),
            'rejected_selections': sum(sum(x['step'] <= horizon and x['rejected'] for x in row['selections']) for row in items),
        }
    return result


def paired_milestones(rows, horizon):
    null = {(r['state_id'], r['mode'], r['seed']): r for r in rows if r['condition'] == 'null'}
    result = {}
    for arm in sorted({r['condition'] for r in rows} - {'null'}):
        counts, pairs = Counter(), []
        for row in (r for r in rows if r['condition'] == arm):
            other = null.get((row['state_id'], row['mode'], row['seed']))
            if other is None:
                continue
            if row['initial_observation_sha256'] != other['initial_observation_sha256']:
                raise ValueError('Paired initial observations differ')
            guided = set(next(b for b in row['boundaries'] if b['horizon'] == horizon)['new_milestones'])
            baseline = set(next(b for b in other['boundaries'] if b['horizon'] == horizon)['new_milestones'])
            counts['pairs'] += 1
            counts['guided_only_milestone_pairs'] += bool(guided - baseline)
            counts['null_only_milestone_pairs'] += bool(baseline - guided)
            counts['same_new_milestones'] += guided == baseline
            pairs.append({'state_id': row['state_id'], 'mode': row['mode'], 'seed': row['seed'],
                          'guided_new': sorted(guided), 'null_new': sorted(baseline)})
        result[arm] = {**counts, 'pairs_detail': pairs}
    return result


def null_arrivals(rows):
    null = {(r['state_id'], r['mode'], r['seed']): r for r in rows if r['condition'] == 'null'}
    result = []
    for row in rows:
        if row['condition'] == 'null':
            continue
        paired = null.get((row['state_id'], row['mode'], row['seed']))
        if paired is None:
            continue
        if row['initial_observation_sha256'] != paired['initial_observation_sha256']:
            raise ValueError('Paired initial non-goal observations differ')
        requested = []
        for choice in row['selections']:
            goal = choice['goal']
            if goal.get('kind') != 'null' and goal not in requested:
                requested.append(goal)
        arrivals = []
        for goal in requested:
            first = next((step for step, state in enumerate(paired['states'], 1)
                          if goal_completed(goal, {'map_id': state['map_id'],
                                                   'completed_events': state['events']}, False)), None)
            arrivals.append({'goal': goal, 'first_null_arrival': first})
        result.append({'state_id': row['state_id'], 'condition': row['condition'],
                       'mode': row['mode'], 'seed': row['seed'], 'arrivals': arrivals})
    return result
