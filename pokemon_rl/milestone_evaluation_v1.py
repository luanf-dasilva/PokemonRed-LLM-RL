"""Pinned fixed-start comparison of null, old L2 and milestone-aware goals."""
import argparse
from collections import Counter
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import sys
import time

import numpy as np
import torch
from stable_baselines3 import PPO
from pyboy import PyBoy

from pokemon_game import l2_full_capacity_v1 as checkpoint_tools
from pokemon_game.adaptive_curriculum import AdaptiveStarts
from pokemon_game.emulator_simulator import BATTLE_FLAG
from pokemon_game.evaluate_oracle_causality import observation_hash
from pokemon_game.executive_goals import GOAL_KEY, goal_completed
from pokemon_game.milestone_executive_v1 import LLMOnlyFixedSelector, MilestoneSelector, MilestoneTracker, read_state
from pokemon_game.oracle_navigation_v2 import digest
from pokemon_game.resilient_executive_v1 import ResilientExecutive
from pokemon_game.state_encoder import load_lookups
from pokemon_game.strict_goal_executive_v1 import StrictGoalSelector
from pokemon_game.trainer_verification_v1 import TrainerEvidenceHandoff

ROOT=Path(__file__).resolve().parents[1]
PARENT=ROOT/'pokemon_game/data/l2-resilient-50m-32w-cuda-20261203'
ROM=ROOT/'PokemonRed.gb'
SOURCE_FILES=('pokemon_game/milestone_evaluation_v1.py','pokemon_game/milestone_executive_v1.py',
    'pokemon_game/trainer_verification_v1.py','pokemon_game/strict_citation_executive_v2.py',
    'pokemon_game/strict_goal_executive_v1.py','pokemon_game/executive_goals.py',
    'pokemon_game/resilient_executive_v1.py','pokemon_game/battle_recovery_handoff_v1.py',
    'pokemon_game/strategic_battle_v1.py','pokemon_game/adaptive_curriculum.py','pokemon_game/state_encoder.py',
    'v2/red_gym_env_v2.py','v2/global_map.py','v2/map_data.json','v2/events.json',
    'pokemon_rag/data/pret-pokered/processed/lookups.json')


def validate_snapshot(pyboy,path,lookups,expected):
    data=Path(path).read_bytes()
    def load():
        with open(path,'rb') as stream:pyboy.load_state(stream)
    load(); initial=read_state(pyboy.memory,lookups)
    if pyboy.memory[BATTLE_FLAG] != 0:raise ValueError('Starting snapshot is in battle')
    if not expected(initial):raise ValueError('Starting snapshot does not satisfy stage predicate')
    pos=lambda s:(s['map_id'],s['x'],s['y'])
    initial_pos=pos(initial);pyboy.tick(24,False)
    stable=read_state(pyboy.memory,lookups)
    if (pyboy.memory[BATTLE_FLAG] != 0 or pos(stable)!=initial_pos or
        stable['badge_mask']!=initial['badge_mask'] or stable['completed_events']!=initial['completed_events']):
        raise ValueError('Idle probe changed position, battle, badge, or story events')
    movements=[]
    for button in ('up','down','left','right'):
        load();pyboy.button_press(button);pyboy.tick(8,False);pyboy.button_release(button);pyboy.tick(16,False)
        try: s=read_state(pyboy.memory,lookups)
        except ValueError:continue
        if pyboy.memory[BATTLE_FLAG]==0 and pos(s)!=initial_pos:movements.append(button)
    if not movements:raise ValueError('No normal movement observed in four single-action probes')
    return {'sha256':hashlib.sha256(data).hexdigest(),'initial_state':initial,
            'idle_frames':24,'idle_position_and_story_stable':True,'single_action_movement':movements}


def prepare(output):
    output=Path(output).resolve();output.mkdir(parents=True,exist_ok=False)
    (output/'snapshots').mkdir();(output/'sessions').mkdir();(output/'source').mkdir()
    protocol=json.loads((PARENT/'protocol.json').read_text())
    if digest(PARENT/'protocol.json')!=(PARENT/'protocol.sha256').read_text().strip():raise ValueError('Parent protocol checksum mismatch')
    checkpoint=sorted((PARENT/'checkpoints').glob('step-*'))[-1]
    manifest=checkpoint_tools.validate_checkpoint(checkpoint,protocol['identity'])
    shutil.copy2(checkpoint/'model.zip',output/'model.zip')
    if digest(output/'model.zip')!=manifest['files']['model.zip']:raise ValueError('Policy copy checksum mismatch')
    rows=json.loads((checkpoint/'samplers.json').read_text())
    candidates=[(r['worker_id'],Path(r['resume_world']['path'])) for r in rows if r.get('resume_world')]
    lookups=load_lookups(ROOT/'pokemon_rag/data/pret-pokered/processed/lookups.json')
    common=lambda s:s['delivered_oaks_parcel'] and 'EVENT_GOT_POKEDEX' in s['completed_events']
    stages=[('original',[(None,ROOT/'init.state')],lambda s:s['map_id']==38 and not s['has_starter']),
        ('post_starter',[(None,ROOT/'pokemon_game/data/cache-benchmark-20261127/pallet-post-starter.state')],
         lambda s:s['map_id']==0 and s['has_starter'] and not s['badge_mask']),
        ('pre_brock',candidates,lambda s:s['map_id'] in (2,54) and common(s) and not s['badge_mask']&1
         and 'EVENT_BEAT_BROCK' not in s['completed_events']),
        ('post_brock',candidates,lambda s:s['map_id'] in (2,14) and common(s) and s['badge_mask']&1
         and 'EVENT_BEAT_BROCK' in s['completed_events']),
        ('mt_moon',candidates,lambda s:s['map_id'] in (59,60,61) and common(s) and s['badge_mask']&1
         and 'EVENT_BEAT_BROCK' in s['completed_events'])]
    pyboy=PyBoy(str(ROM),window='null');prepared=[]
    try:
        for name,choices,predicate in stages:
            errors=[]
            for worker,path in choices:
                try:validation=validate_snapshot(pyboy,path,lookups,predicate)
                except (ValueError,OSError) as exc:errors.append(f'{worker}: {exc}');continue
                dest=output/'snapshots'/f'{name}.state';shutil.copy2(path,dest)
                if digest(dest)!=validation['sha256']:raise ValueError('Snapshot copy mismatch')
                prepared.append({'id':name,'file':str(dest.relative_to(output)),
                    'source':str(path),'source_worker':worker,**validation});break
            else:raise ValueError(f'No validated {name} snapshot: {errors}')
    finally:pyboy.stop(save=False)
    source_hashes={n:digest(ROOT/n) for n in SOURCE_FILES}
    for name in SOURCE_FILES:
        dst=output/'source'/name;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/name,dst)
        if digest(dst)!=source_hashes[name]:raise ValueError(f'Source copy mismatch: {name}')
    spec={'version':'milestone-evaluation-v1','parent_protocol_sha256':digest(PARENT/'protocol.json'),
        'checkpoint':str(checkpoint),'checkpoint_manifest_sha256':digest(checkpoint/'manifest.json'),
        'policy_sha256':digest(output/'model.zip'),'policy_timesteps':manifest['timesteps'],
        'rom_sha256':digest(ROM),'sources':source_hashes,
        'executive_model':protocol['spec']['executive_name'],'executive_digest':protocol['spec']['executive_digest'],
        'snapshots':prepared,'conditions':['null','existing','milestone'],
        'horizons':[300,1000],'action_modes':['deterministic','stochastic:0','stochastic:1','stochastic:2',
            'stochastic:3','stochastic:4'],
        'limitations':['Advanced states are correlated training-derived checkpoints, not independent playthroughs.',
            'Existing and milestone arms differ in both strategic logic and LLM-only citation handling.',
            'No causal attribution without matched control results and replicated model seeds.',
            'Trainer verification and all executive modes use the same evaluation battle environment.',
            'Starting saves were probed for idle stability and at least one direction of normal movement; scripts may still be unverified.']}
    (output/'protocol.json').write_text(json.dumps(spec,indent=2,allow_nan=False)+'\n')
    (output/'protocol.sha256').write_text(digest(output/'protocol.json')+'\n')
    print(json.dumps({'prepared':str(output),'checkpoint_step':manifest['timesteps'],
                      'starts':[(s['id'],s['initial_state']['location'],s['source_worker']) for s in prepared]}),flush=True)


def verify(output):
    if digest(output/'protocol.json')!=(output/'protocol.sha256').read_text().strip():raise ValueError('Evaluation protocol changed')
    spec=json.loads((output/'protocol.json').read_text())
    if digest(output/'model.zip')!=spec['policy_sha256'] or digest(ROM)!=spec['rom_sha256']:
        raise ValueError('Frozen model or ROM changed')
    for n,h in spec['sources'].items():
        if digest(ROOT/n)!=h or digest(output/'source'/n)!=h:raise ValueError(f'Frozen evaluation source changed: {n}')
    for s in spec['snapshots']:
        if digest(output/s['file'])!=s['sha256']:raise ValueError(f'Starting snapshot changed: {s["id"]}')
    return spec


def _append(path,row):
    with path.open('a',encoding='utf-8') as stream:
        stream.write(json.dumps(row,allow_nan=False,ensure_ascii=False)+'\n');stream.flush()


def _initial_state_dict(info):
    result=info.get('executive') or {}
    goal=result.get('goal',{'kind':'null'})
    return {'goal':goal,'reason':result.get('reason'),'rejected':bool(result.get('rejected')),
            'error':result.get('error')}


def episode(model, spec, output, start, condition, mode, seed, lookups):
    from red_gym_env_v2 import RedGymEnv
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    initial=start['initial_state'];tracker=MilestoneTracker(initial)
    config={'headless':True,'save_final_state':False,'early_stop':False,'action_freq':24,
        'init_state':str(output/start['file']),'max_steps':5000,'print_rewards':False,
        'save_video':False,'fast_video':True,'session_path':output/'sessions','gb_path':str(ROM),
        'debug':False,'reward_scale':.5,'explore_weight':.25,
        'rewards':{'level':True,'opponent_level':True,'death_penalty':True}}
    base=RedGymEnv(config);base.pyboy.set_emulation_speed(0)
    battle=TrainerEvidenceHandoff(base,lookups)
    starts=AdaptiveStarts(battle,output/start['file'],output/'archive','initial')
    trace=output/'executive'/f'{start["id"]}-{mode}-{seed}-{condition}.jsonl'
    if condition=='null':selector=lambda s,r:{'kind':'null'}
    elif condition=='existing':selector=StrictGoalSelector('Obtain the Boulder Badge',
            model=spec['executive_model'],trace_path=trace)
    elif condition=='milestone':selector=MilestoneSelector(tracker,model=spec['executive_model'],trace_path=trace)
    elif condition=='citation_fixed':selector=LLMOnlyFixedSelector('Obtain the Boulder Badge',
            model=spec['executive_model'],trace_path=trace)
    else:raise ValueError('Unknown condition')
    holder={'env':None,'state':initial}
    def state_reader(memory,lookup):
        state=read_state(memory,lookup);prior=tracker.objective(state)['id'];current=tracker.observe(state)['id']
        if condition=='milestone' and prior!=current and holder['env'] is not None and holder['env'].goal is not None:
            holder['env'].invalidate_goal(f'milestone advanced from {prior} to {current}')
        holder['state']=state;return state
    env=ResilientExecutive(starts,lookups,selector,timeout_steps=256,state_reader=state_reader,
        diagnostic_dir=output/'invalid-states'/f'{start["id"]}-{mode}-{seed}-{condition}',worker_id=0)
    holder['env']=env;begin=time.perf_counter();frames0=base.pyboy.frame_count
    actions=[];states=[];selected=[];battles=[];verifications=[];goals_completed=[];reward_total=0.;snapshots=[]
    termination='horizon';step=0
    try:
        obs,info=env.reset(seed=seed);frame_begin=base.pyboy.frame_count
        initial_hash=observation_hash(obs);selected.append({'step':0,**_initial_state_dict(info)})
        for step in range(1,max(spec['horizons'])+1):
            goal_before=dict(env.goal)
            action,_=model.predict(obs,deterministic=mode=='deterministic')
            obs,reward,terminated,truncated,info=env.step(int(action));reward_total+=float(reward)
            state=holder['state'];actions.append(int(action))
            states.append({'map_id':state['map_id'],'x':state['x'],'y':state['y'],
                           'events':state['completed_events'],'badges':state['badges']})
            if info.get('executive_goal_completed'):goals_completed.append({'step':step,'goal':goal_before})
            if info.get('executive'):selected.append({'step':step,**_initial_state_dict(info)})
            if info.get('battle_handoff'):battles.append({'step':step,**info['battle_handoff']})
            if info.get('trainer_verification'):verifications.append({'step':step,**info['trainer_verification']})
            if info.get('invalid_executive_state'):termination='invalid_executive_state'
            elif terminated:termination='terminated'
            elif truncated:termination='truncated'
            if step in spec['horizons'] or terminated or truncated:
                snapshots.append({'at_step':step,'final_state':state,'new_milestones':sorted(tracker.new),
                    'achieved_milestones':sorted(tracker.achieved),'reward':reward_total,
                    'emulator_frames':int(base.pyboy.frame_count-frame_begin),
                    'wall_seconds':time.perf_counter()-begin,'termination':termination})
            if terminated or truncated:break
        # Early failures remain failures at each longer horizon; no fake steps.
        by_horizon=[]
        for horizon in spec['horizons']:
            choices=[x for x in snapshots if x['at_step']<=horizon]
            if not choices:raise RuntimeError('Missing horizon snapshot')
            boundary=choices[-1]
            by_horizon.append({'horizon':horizon,**boundary})
        return {'state_id':start['id'],'state_sha256':start['sha256'],'condition':condition,
            'mode':mode,'seed':seed,'initial_observation_sha256':initial_hash,
            'inherited_milestones':sorted(tracker.inherited),'initial_state':initial,
            'boundaries':by_horizon,'actions':actions,'states':states,'selections':selected,
            'goal_completions':goals_completed,'battle_outcomes':battles,'trainer_verifications':verifications,
            'total_wall_seconds':time.perf_counter()-begin,
            'reset_frames':int(frame_begin-frames0)}
    finally:base.pyboy.stop(save=False)


def _outcome_summary(rows,horizon):
    result={}
    for condition in sorted({r['condition'] for r in rows}):
        items=[r for r in rows if r['condition']==condition];milestones=Counter();termination=Counter();battle=Counter()
        for r in items:
            b=next(x for x in r['boundaries'] if x['horizon']==horizon)
            milestones.update(b['new_milestones']);termination[b['termination']]+=1
            battle.update(x['outcome'] for x in r['battle_outcomes'] if x['step']<=horizon)
        result[condition]={'episodes':len(items),'new_milestones':dict(milestones),
            'termination':dict(termination),'battle_outcomes':dict(battle),
            'goal_completions':sum(sum(x['step']<=horizon for x in r['goal_completions']) for r in items),
            'rejected_selections':sum(sum(x['step']<=horizon and x['rejected'] for x in r['selections']) for r in items)}
    return result


def _null_arrivals(rows):
    result=[];null={(r['state_id'],r['mode'],r['seed']):r for r in rows if r['condition']=='null'}
    for row in rows:
        if row['condition']=='null':continue
        paired=null.get((row['state_id'],row['mode'],row['seed']))
        if not paired:continue
        if row['initial_observation_sha256']!=paired['initial_observation_sha256']:
            raise ValueError('Paired initial non-goal observations differ')
        requested=[]
        for choice in row['selections']:
            goal=choice['goal']
            if goal.get('kind')=='null' or goal in requested:continue
            requested.append(goal)
        arrivals=[]
        for goal in requested:
            matching=[]
            for step,s in enumerate(paired['states'],1):
                if goal_completed(goal,{'map_id':s['map_id'],'completed_events':s['events']},False):
                    matching.append(step);break
            arrivals.append({'goal':goal,'first_null_arrival':matching[0] if matching else None})
        result.append({'state_id':row['state_id'],'condition':row['condition'],'mode':row['mode'],
                       'seed':row['seed'],'arrivals':arrivals})
    return result


def _paired_milestones(rows,horizon):
    null={(r['state_id'],r['mode'],r['seed']):r for r in rows if r['condition']=='null'}
    out={}
    for arm in sorted({r['condition'] for r in rows}-{'null'}):
        counts=Counter();pairs=[]
        for row in (r for r in rows if r['condition']==arm):
            other=null.get((row['state_id'],row['mode'],row['seed']))
            if other is None:continue
            if row['initial_observation_sha256']!=other['initial_observation_sha256']:
                raise ValueError('Paired initial observations differ')
            a=set(next(b for b in row['boundaries'] if b['horizon']==horizon)['new_milestones'])
            b=set(next(b for b in other['boundaries'] if b['horizon']==horizon)['new_milestones'])
            counts['pairs']+=1
            counts['guided_only_milestone_pairs']+=bool(a-b)
            counts['null_only_milestone_pairs']+=bool(b-a)
            counts['same_new_milestones']+=a==b
            pairs.append({'state_id':row['state_id'],'mode':row['mode'],'seed':row['seed'],
                          'guided_new':sorted(a),'null_new':sorted(b)})
        out[arm]={**counts,'pairs_detail':pairs}
    return out


def _run_locked(output, *, smoke=False):
    spec=verify(output)
    # Confirm the same local executive model as the parent experiment.
    import requests
    response=requests.get('http://127.0.0.1:11434/api/tags',timeout=10);response.raise_for_status()
    matches=[x for x in response.json().get('models',[]) if x.get('name')==spec['executive_model']]
    if not matches or matches[0].get('digest')!=spec['executive_digest']:raise ValueError('Executive model digest mismatch')
    target=output/('smoke-episodes.jsonl' if smoke else 'episodes.jsonl')
    sys.path.insert(0,str(ROOT/'v2'));os.chdir(ROOT/'v2');torch.set_num_threads(1)
    lookups=load_lookups(ROOT/'pokemon_rag/data/pret-pokered/processed/lookups.json')
    model=PPO.load(str(output/'model.zip'),device='cpu')
    if GOAL_KEY not in model.observation_space.spaces:raise ValueError('Checkpoint lacks goal input')
    modes=[('deterministic',0)] if smoke else [('deterministic',0)]+[('stochastic',i) for i in range(5)]
    if smoke:spec={**spec,'horizons':[64]}
    rows=[];seen=set();begin=time.monotonic()
    if target.exists():
        for line in target.read_text().splitlines():
            row=json.loads(line)
            key=(row['state_id'],row['mode'],row['seed'],row['condition'])
            if key in seen:raise ValueError(f'Duplicate evaluation episode: {key}')
            if row['condition'] not in spec['conditions'] or row['state_id'] not in {s['id'] for s in spec['snapshots']}:
                raise ValueError('Existing episode is outside the frozen protocol')
            if sorted(x['horizon'] for x in row['boundaries']) != sorted(spec['horizons']):
                raise ValueError('Existing episode horizons do not match the frozen protocol')
            seen.add(key);rows.append(row)
    try:
        for mode,seed in modes:
            for start in spec['snapshots']:
                for condition in spec['conditions']:
                    key=(start['id'],mode,seed,condition)
                    if key in seen:continue
                    r=episode(model,spec,output,start,condition,mode,seed,lookups)
                    _append(target,r);rows.append(r);seen.add(key)
                    paired=[x for x in rows if (x['state_id'],x['mode'],x['seed'])==(start['id'],mode,seed)]
                    if len({x['initial_observation_sha256'] for x in paired})!=1:
                        raise ValueError('Paired initial non-goal observations differ')
                    print(json.dumps({'state':start['id'],'mode':mode,'seed':seed,'condition':condition,
                        'steps':len(r['actions']),'termination':r['boundaries'][-1]['termination'],
                        'new_milestones':r['boundaries'][-1]['new_milestones']}),flush=True)
    except BaseException as exc:
        (output/('smoke-failure.json' if smoke else 'failure.json')).write_text(json.dumps(
            {'error':f'{type(exc).__name__}: {exc}','completed_episodes':len(rows)},indent=2)+'\n')
        raise
    summary={'protocol_sha256':digest(output/'protocol.json'),'smoke':smoke,
        'horizons':{str(h):_outcome_summary(rows,h) for h in spec['horizons']},
        'paired_new_milestones':{str(h):_paired_milestones(rows,h) for h in spec['horizons']},
        'null_goal_arrivals':_null_arrivals(rows),'wall_seconds':time.monotonic()-begin}
    (output/('smoke-summary.json' if smoke else 'summary.json')).write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'complete':len(rows),'wall_seconds':summary['wall_seconds']}),flush=True)


def run(output, *, smoke=False):
    output=Path(output).resolve(strict=True)
    lock_name='.smoke.lock' if smoke else '.evaluation.lock'
    with (output/lock_name).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        return _run_locked(output,smoke=smoke)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=('prepare','run','smoke'))
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.command=='prepare':prepare(a.output)
    else:run(a.output,smoke=a.command=='smoke')


if __name__=='__main__':main()
