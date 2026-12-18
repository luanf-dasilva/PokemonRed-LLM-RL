"""Run a small, sequential exploratory screen of the existing B matrix plus upstream G0."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from pokemon_game.matched_upstream import prepare as prepare_upstream

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / 'pokemon_game/data/teacher-student-50m-gpu-concurrent-20261130/source'
MATRIX = ROOT / 'research/controlled_experiments/ppo-matrix-20m-5k-v2.json'
STATES = SOURCE / 'research/controlled_experiments/states-v1.json'
TEACHER = ROOT / 'v2/runs/poke_125829120_steps.zip'
PYTHON = str(ROOT / '.venv/bin/python')  # Preserve the venv entry point; resolving the symlink exits the venv.


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''): h.update(chunk)
    return h.hexdigest()


def write_json(path, data):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    os.replace(temp, path)


def source_hashes():
    files = [p for folder in ('pokemon_game', 'v2', 'pokemon_rag') for p in (SOURCE/folder).rglob('*.py')]
    files += [SOURCE/'v2/events.json', SOURCE/'v2/map_data.json',
              SOURCE/'pokemon_rag/data/pret-pokered/processed/lookups.json', STATES]
    return {str(p.relative_to(SOURCE)): sha(p) for p in sorted(files)}


def checked_inputs(matrix):
    for name, digest in matrix['candidate_environment_sha256'].items():
        if sha(SOURCE/name) != digest:
            raise ValueError(f'Frozen source differs from candidate matrix: {name}')
    spec = json.loads(STATES.read_text())
    if sha(SOURCE/'PokemonRed.gb') != spec['rom_sha256']: raise ValueError('ROM hash mismatch')
    for state in spec['states']:
        if sha(SOURCE/state['path']) != state['sha256']: raise ValueError(f"State hash mismatch: {state['id']}")
    if sha(TEACHER) != matrix['training']['teacher_sha256']: raise ValueError('Teacher hash mismatch')


def condition_command(condition, out):
    cmd = [PYTHON, '-u', '-m', 'pokemon_game.curriculum_experiment', '--output', str(out),
           '--condition', condition['curriculum'], '--start-state', str(SOURCE/'pokemon_game/data/cache-benchmark-20261127/pallet-post-starter.state'),
           '--eval-state', str(SOURCE/'init.state'), '--eval-state', str(SOURCE/'has_pokedex.state'),
           '--rom', str(SOURCE/'PokemonRed.gb'), '--seed','0', '--workers','4','--n-steps','64',
           '--batch-size','64','--rollouts','5','--max-steps','96','--eval-every','100',
           '--scorecard-manifest',str(STATES),'--scorecard-max-steps','64','--scorecard-common']
    if condition['wild_battle_handoff']: cmd.append('--battle-handoff')
    if condition['reward_package']: cmd.append('--reward-features')
    if condition['teacher_initialization'] or condition['teacher_distillation']:
        cmd += ['--teacher-checkpoint', str(TEACHER)]
        if condition['teacher_initialization']: cmd.append('--teacher-initialize')
        if condition['teacher_distillation']:
            cmd += ['--teacher-interval','5','--teacher-samples','256','--teacher-batch-size','64','--teacher-learning-rate','0.00003']
        else: cmd.append('--teacher-no-imitation')
    return cmd


def run_command(command, cwd, log, env):
    with Path(log).open('w', buffering=1) as stream:
        result = subprocess.run(command, cwd=cwd, env=env, stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f'Command exited {result.returncode}; see {log}')


def score_row(row):
    return {'save_id': row['save_id'], 'phase': row.get('phase', 'final'),
            'visited_map_ids': row['visited_map_ids'], 'final_location': row['final_state']['location'],
            'unique_positions': row['unique_map_positions'], 'transitions': row['world_policy_transitions'],
            'stationary': row['stationary_world_transitions'], 'verified_new_milestones': row['verified_story_milestones'],
            'badges': row['badge_count_final'], 'battle_outcomes': row['battle_outcome_counts'],
            'truncation_reason': row['truncation_reason'], 'error': row['error']}


def summarize(out, name):
    folder = out/name
    if name == 'G0':
        scorecard = json.loads((folder/'common-eval/scorecard.json').read_text())
        scores = [score_row(row) for row in scorecard['results']]
        done = json.loads((folder/'run/complete.json').read_text())
        return {'condition':name, 'training_transitions': done['timesteps'], 'scorecards': scores,
                'note':'Separate pinned upstream environment; no integrated pre-training scorecard.'}
    rows = [json.loads(s) for s in (folder/'scorecard.jsonl').read_text().splitlines()]
    scores = [score_row(r) for r in rows if r['evaluation_mode'] == 'common' and r['phase'] in ('initial','final')]
    if len(scores) != 6 or any(s['error'] for s in scores): raise ValueError('Incomplete common scorecard')
    done = json.loads((folder/'complete.json').read_text())
    training = [json.loads(s) for s in (folder/'training.jsonl').read_text().splitlines()]
    imitation = folder/'teacher_updates.jsonl'
    return {'condition':name,'training_transitions':done['timesteps'], 'training_wall_seconds':done['wall_seconds'],
            'completed_episodes':training[-1]['completed_episodes'],'battle_outcomes':training[-1]['battle_outcomes'],
            'teacher_updates': len(imitation.read_text().splitlines()) if imitation.exists() else 0,'scorecards':scores}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve(); out.mkdir(parents=True, exist_ok=False)
    started = time.time(); matrix = json.loads(MATRIX.read_text())
    env = os.environ.copy()
    env.update({'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','MPLCONFIGDIR':'/tmp/pokemon-micro-mpl','PYTHONPATH':str(SOURCE)})
    status = {'stage':'preflight','conditions':['G0']+[f'B{i}' for i in range(8)],'completed':[], 'started_unix':started}
    write_json(out/'status.json', status)
    try:
        checked_inputs(matrix)
        hashes = source_hashes()
        micro = dict(matrix); micro['version'] = 'exploratory-micro-b-matrix-v1'
        micro['training'] = {**matrix['training'], 'workers':4,'n_steps':64,'rollouts':5,'total_transitions':1280,
                             'batch_size':64,'max_episode_steps':96,'checkpoint_every_rollouts':0}
        micro['common'] = {**matrix['common'], 'evaluation_max_world_steps':64,'evaluation_frequency_rollouts':100}
        micro['status'] = 'Exploratory micro run; one seed; preserve original B0-B7 definitions'
        write_json(out/'manifest.json', micro)
        write_json(out/'provenance.json', {'frozen_source':str(SOURCE),'frozen_source_sha256':hashes,
            'matrix_sha256':sha(MATRIX),'states_sha256':sha(STATES),'teacher_sha256':sha(TEACHER),
            'rom_sha256':sha(SOURCE/'PokemonRed.gb'),'script_sha256':sha(__file__),
            'limitations':['One seed and five small updates are a pipeline screen, not evidence of superiority.',
              'G0 uses a separate upstream environment, not a matched single-factor baseline.',
              'Pretrained conditions inherit a much larger prior training history.',
              'Guidance, MeMo, and the spatial prototype are not included in the B-matrix screen.',
              'A 64-action fixed-start scorecard cannot establish long-term game progression.']})
        bundle = out/'G0'; prepare_upstream(bundle, out/'manifest.json')
        command = [PYTHON,'-u',str(bundle/'launcher.py'),'run','--bundle',str(bundle)]
        write_json(out/'G0-command.json',{'command':command,'cwd':str(ROOT)})
        status['stage']='running'; status['current']='G0'; write_json(out/'status.json', status)
        print('[micro] Starting G0, 1,280 transitions', flush=True)
        run_command(command, ROOT, out/'G0-train.log', env)
        score = [PYTHON,'-u','-m','pokemon_game.controlled_scorecard','--checkpoint',str(bundle/'run/final_model.zip'),
                 '--output',str(bundle/'common-eval'),'--manifest',str(STATES),'--rom',str(SOURCE/'PokemonRed.gb'),
                 '--max-steps','64','--seed','0','--battle-handoff','--reward-features']
        run_command(score, SOURCE, out/'G0-eval.log', env)
        results=[summarize(out,'G0')]; status['completed'].append('G0'); write_json(out/'results.json',results); write_json(out/'status.json',status)
        for condition in matrix['conditions']:
            name=condition['id']; status['current']=name; write_json(out/'status.json', status)
            checked_inputs(matrix)
            if source_hashes() != hashes: raise ValueError('Frozen source changed during screen')
            command=condition_command(condition, out/name)
            write_json(out/f'{name}-command.json',{'command':command,'cwd':str(SOURCE)})
            print(f'[micro] Starting {name}, 1,280 transitions',flush=True)
            run_command(command, SOURCE, out/f'{name}.log', env)
            results.append(summarize(out,name)); status['completed'].append(name)
            write_json(out/'results.json',results); write_json(out/'status.json',status)
            print(f'[micro] Finished {name}',flush=True)
        if source_hashes() != hashes: raise ValueError('Frozen source changed during screen')
        status.update({'stage':'complete','current':None,'finished_unix':time.time()})
        write_json(out/'status.json',status)
        print('[micro] Complete; results saved',flush=True)
    except Exception as exc:
        status.update({'stage':'failed','error':f'{type(exc).__name__}: {exc}','finished_unix':time.time()})
        write_json(out/'status.json',status)
        raise


if __name__=='__main__': main()
