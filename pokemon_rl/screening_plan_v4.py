"""Prepare a 100K-class, three-seed B0-B7 screen and offline v4 evaluations; never execute jobs."""
import argparse
import copy
import hashlib
import importlib.metadata
import json
from pathlib import Path
import shlex
import sys

from pokemon_game.controlled_matrix import command_for
from pokemon_game.curriculum_experiment import ROOT

MATRIX=ROOT/'research/controlled_experiments/ppo-matrix-20m-5k-v2.json'
PYTHON=str(ROOT/'.venv/bin/python')


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def commands_for(condition, seed, manifest, output_root):
    train=copy.deepcopy(manifest)
    train['training'].update({'seed':seed,'rollouts':25,'total_transitions':102400,'checkpoint_every_rollouts':25})
    train['common'].update({'evaluation_frequency_rollouts':25,'evaluation_max_world_steps':300})
    folder=output_root/f'seed-{seed}'/condition
    cmd=command_for(train,condition,folder)
    cmd[cmd.index('pokemon_game.curriculum_experiment')]='pokemon_game.screen_capture_initial'
    evals=[]
    for phase,ckpt,timesteps in [('initial','initial_model.zip',0),('final','final_model.zip',102400)]:
        evals.append([PYTHON,'-m','pokemon_game.common_scorecard_v4','--checkpoint',str(folder/ckpt),
             '--output',str(output_root/f'seed-{seed}'/f'{condition}-{phase}-common-v4'),
             '--condition',condition,'--training-seed',str(seed),'--training-transitions',str(timesteps),
             '--horizons','300','1000','--stochastic-seeds','0','1','2','3','4'])
    return {'condition':condition,'seed':seed,'train':cmd,'evaluate':evals}


def build(output_root, plan_path=None):
    matrix=json.loads(MATRIX.read_text())
    if [c['id'] for c in matrix['conditions']] != [f'B{i}' for i in range(8)]:
        raise ValueError('Expected frozen B0-B7 definitions')
    for name,expected in matrix['candidate_environment_sha256'].items():
        if sha(ROOT/name) != expected: raise ValueError(f'Candidate source changed: {name}')
    if sha(ROOT/matrix['training']['teacher_checkpoint']) != matrix['training']['teacher_sha256']:
        raise ValueError('Teacher checkpoint hash mismatch')
    output_root=Path(output_root).resolve()
    runs=[commands_for(f'B{i}',seed,matrix,output_root) for seed in (0,1,2) for i in range(8)]
    plan_path=Path(plan_path).resolve() if plan_path else ROOT/'research/controlled_experiments/b-screen-100k-common-v4.json'
    upstream=[]
    for seed in (0,1,2):
        manifest=copy.deepcopy(matrix)
        manifest['version']=f'upstream-100k-seed-{seed}-candidate'
        manifest['training'].update({'seed':seed,'rollouts':25,'total_transitions':102400,'checkpoint_every_rollouts':25})
        path=plan_path.with_name(f'{plan_path.stem}-g0-seed-{seed}.json')
        payload=json.dumps(manifest,indent=2)+'\n'
        folder=output_root/f'seed-{seed}'/'G0'
        prepare=[PYTHON,'-m','pokemon_game.matched_upstream','--bundle',str(folder),'--manifest',str(path)]
        train=[PYTHON,'-m','pokemon_game.upstream_capture_initial','--bundle',str(folder),'--interval','102400']
        evals=[]
        for phase,ckpt,timesteps in [('initial','initial_model.zip',0),('final','final_model.zip',102400)]:
            evals.append([PYTHON,'-m','pokemon_game.common_scorecard_v4','--checkpoint',str(folder/'run'/ckpt),
                 '--output',str(output_root/f'seed-{seed}'/f'G0-{phase}-common-v4'),
                 '--condition','G0','--training-seed',str(seed),'--training-transitions',str(timesteps),
                 '--horizons','300','1000','--stochastic-seeds','0','1','2','3','4'])
        upstream.append({'condition':'G0','seed':seed,'manifest_path':str(path),
                         'manifest_sha256':hashlib.sha256(payload.encode()).hexdigest(),
                         'prepare':prepare,'train':train,'evaluate':evals,'manifest_payload':manifest})
    return {'version':'b-screen-100k-common-v4-1', 'status':'prepared, no training or evaluation launched',
        'frozen_matrix_sha256':sha(MATRIX),'state_manifest_sha256':sha(ROOT/'research/controlled_experiments/states-v1.json'),
        'source_sha256':{str(p.relative_to(ROOT)):sha(p) for p in (Path(__file__).resolve(), ROOT/'pokemon_game/run_screening_plan_v4.py',ROOT/'pokemon_game/screen_capture_initial.py',ROOT/'pokemon_game/common_scorecard_v4.py',ROOT/'pokemon_game/controlled_scorecard.py',ROOT/'pokemon_game/controlled_milestones.py',ROOT/'pokemon_game/controlled_matrix.py',ROOT/'pokemon_game/state_encoder.py',ROOT/'pokemon_game/emulator_simulator.py',ROOT/'pokemon_game/demonstrations/teacher_training.py',ROOT/'pokemon_game/upstream_capture_initial.py',ROOT/'pokemon_game/matched_upstream.py',ROOT/'research/original_ppo/baseline.py',ROOT/'v2/global_map.py',ROOT/'v2/map_data.json',ROOT/'v2/events.json',ROOT/'pokemon_rag/data/pret-pokered/processed/lookups.json')},
        'software_versions':{'python':sys.version,'packages':{name:importlib.metadata.version(name) for name in ('stable-baselines3','gymnasium','torch','pyboy','numpy')}},
        'budget':{'training_seeds':[0,1,2],'conditions':8,'runs':24,'transitions_per_run':102400,'total_transitions':2457600,
                  'rollout_steps':4096,'rollouts':25,'evaluation_interval':102400,'evaluation_points':[0,102400]},
        'common_evaluation':{'horizons':[300,1000],'deterministic':True,'deterministic_seed':0,'stochastic_seeds':[0,1,2,3,4],
                             'states':'research/controlled_experiments/states-v1.json','episodes_per_checkpoint':36},
        'scheduling':{'cpu_affinity':[24,25,26,27],'cpu_type':'lower-frequency cores as observed on this host','device':'cpu',
                      'hot_c':95,'cool_c':85,'stable_seconds':3,'on_seconds':30,'off_seconds':1,
                      'supervisor':'/home/lderahdo/sys-adm/monitors/amonitor/thermal_supervisor.py',
                      'note':'Run sequentially with identical supervisor settings; sampled temperature cannot prevent every spike.'},
        'limitations':['A 102400-transition screen has only initial and final evaluation points; meaningful curve shape needs more checkpoints and/or budget.',
             'Three training seeds are independent runs; deterministic and seeded stochastic episodes are not independent training seeds.',
             'The pretrained checkpoint includes prior experience; report it separately.',
             'Common battle handoff is wild-only; trainer battles remain unsupported.',
             'Timing must include the same scheduling and separately report evaluation overhead.',
             'G0 uses a distinct upstream environment and is supplementary, not a single-factor B control.',
             'Commands are candidates; no job was started.'], 'runs':runs,
        'supplementary_upstream':{'enabled_by_default':False,'runs':upstream,'additional_transitions':307200}}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-root',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(); plan=build(args.output_root,args.output)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    for run in plan['supplementary_upstream']['runs']:
        path=Path(run['manifest_path'])
        if path.exists(): raise FileExistsError(path)
    if args.output.exists(): raise FileExistsError(args.output)
    for run in plan['supplementary_upstream']['runs']:
        with Path(run['manifest_path']).open('x') as f: json.dump(run.pop('manifest_payload'),f,indent=2); f.write('\n')
    with args.output.open('x') as f: json.dump(plan,f,indent=2); f.write('\n')
    print(f'Prepared {len(plan["runs"])} B-matrix commands at {args.output}; no jobs started.')
    print('First command:',shlex.join(plan['runs'][0]['train']))


if __name__=='__main__': main()
