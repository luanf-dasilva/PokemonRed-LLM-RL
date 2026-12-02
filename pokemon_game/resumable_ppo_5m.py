"""Train one pinned B/G condition with resumable post-update checkpoints."""
import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import SubprocVecEnv

from pokemon_game.adaptive_curriculum import SnapshotArchive, role_for_worker
from pokemon_game.curriculum_experiment import make_env
from pokemon_game.demonstrations.teacher_training import TeacherDistiller, TeacherGuidedPPO, validate_policy_spaces
from pokemon_game.experiment_registry_5m import update

ROOT=Path(__file__).resolve().parent.parent


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
    return h.hexdigest()


def save_json(path,value):
    temp=path.with_suffix(path.suffix+'.tmp'); temp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');os.replace(temp,path)


def selected_archive(archive):
    current=archive.directory/'current.json'
    if not current.exists(): return []
    data=json.loads(current.read_text()); names=[]
    for role in ('best','worst'):
        item=data['states'][role]; name=item['filename']
        if not isinstance(name,str) or Path(name).name!=name or sha(archive.directory/name)!=item['sha256']:
            raise ValueError('Adaptive archive checksum or filename mismatch')
        names.append(name)
    return ['current.json',*sorted(set(names))]


def checkpoint(model,env,archive,run_dir,spec,rollouts):
    step=int(model.num_timesteps); dest=run_dir/'checkpoints'/f'step-{step:09d}'
    if dest.exists():
        validate_checkpoint(dest,spec)
        return dest
    tmp=run_dir/'checkpoints'/f'.step-{step:09d}.tmp'
    if tmp.exists(): raise FileExistsError(f'Incomplete checkpoint needs inspection: {tmp}')
    tmp.mkdir(parents=True)
    model.save(str(tmp/'model.zip'))
    teacher=getattr(model,'teacher_distiller',None)
    if teacher is not None:
        teacher.save_state(tmp/'teacher.pt',spec['teacher_sha256'])
    if spec.get('spatial_condition'):
        memories=env.env_method('export_worker_memory')
        if len(memories)!=spec['workers']:raise ValueError('Spatial worker count mismatch')
        for i,memory in enumerate(memories):
            if memory['memory']['worker_id']!=i:raise ValueError('Spatial worker identity mismatch')
            (tmp/f'worker-{i:03d}.json').write_text(json.dumps(memory,sort_keys=True,allow_nan=False)+'\n')
    torch.save({'python':random.getstate(),'numpy':np.random.get_state(),'torch':torch.get_rng_state(),
                'cuda':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None},tmp/'rng.pt')
    names=selected_archive(archive); (tmp/'archive').mkdir()
    for name in names: shutil.copyfile(archive.directory/name,tmp/'archive'/name)
    files=[p for p in tmp.rglob('*') if p.is_file()]
    manifest={'version':1,'run_id':spec['run_id'],'condition':spec['condition'],'seed':spec['seed'],
        'identity_sha256':spec['identity_sha256'],'timesteps':step,'rollouts':rollouts,
        'execution_device':str(model.device),
        'teacher_required':bool(spec['teacher_distillation']),
        'files':{str(p.relative_to(tmp)):sha(p) for p in files},
        'restart_limitation':'Model, PPO optimizer, optional imitation optimizer, learner RNG and adaptive archive restored; emulator worker states, worker RNG, episode histories and partial rollouts restart.'}
    (tmp/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');os.replace(tmp,dest)
    return dest


def validate_checkpoint(path,spec):
    path=Path(path); m=json.loads((path/'manifest.json').read_text())
    if m.get('version')!=1 or m.get('run_id')!=spec['run_id'] or m.get('identity_sha256')!=spec['identity_sha256']:
        raise ValueError('Checkpoint does not belong to this experiment')
    files=m.get('files',{}); required={'model.zip','rng.pt'} | ({'teacher.pt'} if spec['teacher_distillation'] else set())
    if spec.get('spatial_condition'):required.update(f'worker-{i:03d}.json' for i in range(spec['workers']))
    if not required.issubset(files):raise ValueError('Checkpoint is incomplete')
    for name,digest in files.items():
        p=Path(name)
        if p.is_absolute() or '..' in p.parts or sha(path/p)!=digest:raise ValueError(f'Checkpoint checksum mismatch: {name}')
    if any(k.startswith('archive/') for k in files) and 'archive/current.json' not in files:raise ValueError('Incomplete adaptive archive')
    return m


def restore_archive(path,archive):
    m=json.loads((Path(path)/'manifest.json').read_text())
    for name in m['files']:
        if name.startswith('archive/'):
            p=Path(name)
            if len(p.parts)!=2:raise ValueError('Invalid archive path')
            shutil.copyfile(Path(path)/p,archive.directory/p.name)
    selected_archive(archive)


def restore_rng(path):
    obj=torch.load(Path(path)/'rng.pt',map_location='cpu',weights_only=False)
    random.setstate(obj['python']);np.random.set_state(obj['numpy']);torch.set_rng_state(obj['torch'])
    if obj['cuda'] is not None and torch.cuda.is_available():torch.cuda.set_rng_state_all(obj['cuda'])


def restore_teacher(model,teacher,spec,path,run_dir):
    d=TeacherDistiller(teacher,model,run_dir,interval=spec['teacher_interval'],samples=spec['teacher_samples'],
                       batch_size=spec['teacher_batch_size'],learning_rate=spec['teacher_learning_rate'])
    if path:
        saved=torch.load(Path(path)/'teacher.pt',map_location='cpu',weights_only=False)
        expected={'teacher_sha256':spec['teacher_sha256'],'student_timesteps':model.num_timesteps,
                  'interval':spec['teacher_interval'],'samples':spec['teacher_samples'],'batch_size':spec['teacher_batch_size']}
        if any(saved.get(k)!=v for k,v in expected.items()):raise ValueError('Teacher optimizer checkpoint mismatch')
        d.rollouts=int(saved['rollouts']);d.updates=int(saved['updates']);d.optimizer.load_state_dict(saved['optimizer'])
        if d.rollouts!=model.num_timesteps//(spec['workers']*spec['n_steps']):raise ValueError('Teacher rollout count mismatch')
    model.teacher_distiller=d


def make_upstream(config):
    def create():
        from red_gym_env_v2 import RedGymEnv
        env=RedGymEnv(config);env.pyboy.set_emulation_speed(0);return env
    return create


def make_spatial(config,archive_dir,role,worker):
    def create():
        from red_gym_env_v2 import RedGymEnv
        from pokemon_game.battle_handoff import WildBattleHandoff
        from pokemon_game.exploration_experiment_v2 import ExperienceOnly
        from pokemon_game.spatial_exploration_v4 import PersistentSpatialReward, SnapshotBoundSpatialStarts, SpatialConfig
        env=RedGymEnv(config);env.pyboy.set_emulation_speed(0)
        env=ExperienceOnly(WildBattleHandoff(env))
        env=PersistentSpatialReward(env,SpatialConfig(),worker_id=worker)
        return SnapshotBoundSpatialStarts(env,config['init_state'],archive_dir,role)
    return create


def evaluate_checkpoint(root, run_dir, spec, path, step):
    target=run_dir/'evaluations'/f'step-{step:09d}'
    if not (target/'scorecard.json').exists():
        if target.exists():raise FileExistsError(f'Incomplete evaluation needs inspection: {target}')
        update(root,spec['run_id'],phase='evaluating',evaluation_step=step)
        cmd=[sys.executable,'-u','-m','pokemon_game.common_scorecard_v4','--checkpoint',str(path/'model.zip'),
             '--output',str(target),'--condition',spec['condition'],'--training-seed',str(spec['seed']),
             '--training-transitions',str(step),'--horizons','300','1000',
             '--stochastic-seeds','0','1','2','3','4']
        with (run_dir/'evaluation.log').open('a',buffering=1) as stream:
            result=subprocess.run(cmd,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
        if result.returncode:raise RuntimeError(f'Evaluation failed; see {run_dir / "evaluation.log"}')


class Recorder(BaseCallback):
    def __init__(self,root,run_dir,spec,archive,start_step):
        super().__init__();self.root=root;self.run_dir=run_dir;self.spec=spec;self.archive=archive
        self.rollouts=start_step//(spec['workers']*spec['n_steps']);self.candidates=[];self.battles=Counter()
        self.segment_started=time.time();self.last_saved=None

    def _capture(self,force_evaluate=False):
        path=checkpoint(self.model,self.training_env,self.archive,self.run_dir,self.spec,self.rollouts)
        update(self.root,self.spec['run_id'],state='running',phase='checkpoint',timesteps=self.num_timesteps,
               completed_rollouts=self.rollouts,checkpoint=str(path),teacher_updates=getattr(getattr(self.model,'teacher_distiller',None),'updates',0))
        do_eval=self.spec.get('evaluation_enabled',True) and (force_evaluate or self.num_timesteps in self.spec['evaluation_points'])
        if do_eval:
            evaluate_checkpoint(self.root,self.run_dir,self.spec,path,self.num_timesteps)
            update(self.root,self.spec['run_id'],phase='training',evaluation_step=self.num_timesteps)
        self.last_saved=self.num_timesteps

    def _on_training_start(self):
        if self.num_timesteps==0:self._capture(force_evaluate=True)

    def _on_rollout_start(self):
        interval=self.spec['checkpoint_interval']
        if self.num_timesteps and self.num_timesteps % interval==0 and self.last_saved!=self.num_timesteps:
            self._capture()

    def _on_step(self):
        for info in self.locals['infos']:
            candidate=info.get('curriculum_episode')
            if candidate:self.candidates.append(candidate)
            battle=info.get('battle_handoff')
            if battle:self.battles[str(battle.get('outcome'))]+=1
        return True

    def _on_rollout_end(self):
        self.rollouts+=1
        if self.spec['curriculum']=='adaptive':self.archive.publish(self.candidates,self.rollouts)
        self.candidates=[]
        row={'timesteps':self.num_timesteps,'rollouts':self.rollouts,'segment_wall_seconds':time.time()-self.segment_started,
             'battle_outcomes_segment':dict(self.battles),'teacher_updates':getattr(getattr(self.model,'teacher_distiller',None),'updates',0)}
        with (self.run_dir/'progress.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        update(self.root,self.spec['run_id'],state='running',phase='training',**row)

    def _on_training_end(self):
        self._capture(force_evaluate=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--suite',type=Path,required=True);p.add_argument('--spec',type=Path,required=True)
    p.add_argument('--target',type=int,required=True);p.add_argument('--resume',type=Path)
    p.add_argument('--device',choices=('cpu','cuda'));args=p.parse_args()
    suite=args.suite.resolve(strict=True);spec=json.loads(args.spec.read_text());run_dir=suite/'runs'/spec['run_id'];run_dir.mkdir(parents=True,exist_ok=True)
    device=args.device or spec['device']
    if device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA requested but unavailable; refusing CPU fallback')
    quantum=spec['workers']*spec['n_steps']
    if args.target<=0 or args.target%quantum:p.error('Target must be a positive full rollout boundary')
    resume=args.resume.resolve(strict=True) if args.resume else None
    saved=validate_checkpoint(resume,spec) if resume else None
    start=saved['timesteps'] if saved else 0
    if start>args.target:p.error('Checkpoint exceeds the target')
    if start==args.target:
        update(suite,spec['run_id'],state='running',phase='evaluating',pid=os.getpid(),timesteps=start,checkpoint=str(resume),error=None)
        try:
            if spec.get('evaluation_enabled',True):evaluate_checkpoint(suite,run_dir,spec,resume,start)
            update(suite,spec['run_id'],state='completed',phase='complete',timesteps=start,pid=None)
        except Exception as exc:
            update(suite,spec['run_id'],state='failed',phase='failed',error=f'{type(exc).__name__}: {exc}',pid=None)
            raise
        return
    segment=run_dir/'segments'/f'{time.time_ns()}';segment.mkdir(parents=True)
    archive=SnapshotArchive(segment/'archive',overworld_only=spec['battle_handoff'])
    if resume:restore_archive(resume,archive)
    config={'headless':True,'save_final_state':False,'early_stop':False,'action_freq':24,
       'init_state':str(ROOT/spec['start_state']),'max_steps':spec['max_episode_steps'],'print_rewards':False,
       'save_video':False,'fast_video':True,'session_path':segment/'sessions','gb_path':str(ROOT/'PokemonRed.gb'),
       'debug':False,'reward_scale':.5,'explore_weight':0 if spec['reward_package'] else .25,
       'rewards':{'level':True,'opponent_level':True,'death_penalty':True}}
    config['session_path'].mkdir();torch.set_num_threads(1)
    sys.path.insert(0,str(ROOT/('upstream-v2' if spec['condition']=='G0' else 'v2')))
    os.chdir(ROOT/('upstream-v2' if spec['condition']=='G0' else 'v2'))
    roles=[role_for_worker(i,spec['workers']) if spec['curriculum']=='adaptive' else 'initial' for i in range(spec['workers'])]
    if spec['condition']=='G0':factories=[make_upstream(config) for _ in roles]
    elif spec.get('spatial_condition'):factories=[make_spatial(config,archive.directory,role,i) for i,role in enumerate(roles)]
    else:factories=[make_env(config,archive.directory,role,battle_handoff=spec['battle_handoff'],reward_features=spec['reward_package']) for role in roles]
    env=SubprocVecEnv(factories,start_method='forkserver')
    try:
        cls=TeacherGuidedPPO if spec['teacher_distillation'] else PPO
        if resume:
            if spec.get('spatial_condition'):
                for i in range(spec['workers']):
                    env.env_method('import_worker_memory',json.loads((resume/f'worker-{i:03d}.json').read_text()),indices=i)
            model=cls.load(str(resume/'model.zip'),env=env,device=device)
            if model.num_timesteps!=start or model.n_steps!=spec['n_steps'] or model.n_envs!=spec['workers']:
                raise ValueError('PPO state does not match checkpoint')
        else:
            model=cls('MultiInputPolicy',env,n_steps=spec['n_steps'],batch_size=spec['batch_size'],n_epochs=spec['epochs'],
                gamma=spec['gamma'],learning_rate=spec['learning_rate'],ent_coef=spec['ent_coef'],seed=spec['seed'],device=device,verbose=1,
                tensorboard_log=str(run_dir/'tensorboard'))
        if spec['teacher_initialization'] or spec['teacher_distillation']:
            teacher_path=ROOT/spec['teacher_checkpoint']
            if sha(teacher_path)!=spec['teacher_sha256']:raise ValueError('Teacher checkpoint hash mismatch')
            teacher=PPO.load(str(teacher_path),device=device);validate_policy_spaces(teacher,model)
            if spec['teacher_initialization'] and not resume:model.policy.load_state_dict(teacher.policy.state_dict(),strict=True)
            if spec['teacher_distillation']:restore_teacher(model,teacher,spec,resume,run_dir)
        if resume:restore_rng(resume)
        if model.device.type != device:raise RuntimeError(f'Policy loaded on {model.device}, expected {device}')
        print(f'[suite] Training policy on {model.device}; emulator workers remain on CPU.',flush=True)
        update(suite,spec['run_id'],state='running',phase='initializing',pid=os.getpid(),timesteps=start,target=args.target,
               execution_device=str(model.device),
               restart_note='Checkpoint continuation resets emulator workers and episode histories' if resume else None)
        recorder=Recorder(suite,run_dir,spec,archive,start)
        model.learn(total_timesteps=args.target-start,callback=recorder,reset_num_timesteps=not bool(resume))
        update(suite,spec['run_id'],state='completed',phase='complete',timesteps=model.num_timesteps,pid=None)
    except Exception as exc:
        update(suite,spec['run_id'],state='failed',phase='failed',error=f'{type(exc).__name__}: {exc}',pid=None)
        raise
    finally:env.close()


if __name__=='__main__':main()
