"""Staged, resumable L0–L5 integration runner; no 5M launch path.

This is a wiring/screening runner. Valid plans and goal-dependent behavior must
be independently evaluated before interpreting an L0–L5 performance comparison.
"""
import argparse
from collections import Counter
import json
import multiprocessing as mp
import os
from pathlib import Path
import queue
import sys
import time

os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1'
import gymnasium as gym
import numpy as np
import requests
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import SubprocVecEnv

from pokemon_game.adaptive_curriculum import AdaptiveStarts
from pokemon_game.battle_handoff import WildBattleHandoff
from pokemon_game.bootstrap_b2_goal_policy import initialize_from_b2
from pokemon_game.executive_goals import ExecutiveGoalWrapper, goal_completed, planner_goal
from pokemon_game.oracle_navigation_v2 import OracleDataset, digest
from pokemon_game.state_encoder import load_lookups
from pokemon_game.train_oracle_investigation_v2 import save_checkpoint, validate_checkpoint, hash_obj

ROOT=Path(__file__).resolve().parents[1]
STAGES=(16384,102400,1003520);WORKERS=8;MODEL='qwen3.5:4b-q4_K_M'
FILES=('pokemon_game/l_guidance_runner_v2.py','pokemon_game/strict_goal_executive_v1.py',
       'pokemon_game/executive_goals.py','pokemon_game/bootstrap_b2_goal_policy.py',
       'pokemon_game/heuristic_executive.py','pokemon_game/goal_resolver.py','pokemon_game/state_encoder.py',
       'pokemon_game/oracle_navigation_v2.py','pokemon_game/build_oracle_states.py',
       'pokemon_game/train_oracle_investigation_v2.py','pokemon_game/battle_handoff.py',
       'pokemon_game/battle_env.py','pokemon_game/adaptive_curriculum.py','pokemon_game/emulator_simulator.py',
       'pokemon_game/value_function.py','pokemon_rag/build_index.py','pokemon_rag/schemas.py',
       'pokemon_rag/retrieval_experiments.py','pokemon_rag/retriever.py','pokemon_rag/memo.py',
       'pokemon_rag/memo_train.py','pokemon_rag/planner.py','v2/red_gym_env_v2.py','v2/global_map.py',
       'v2/events.json','v2/map_data.json')


class SampledStarts(gym.Wrapper):
    """Sample only training snapshots and persist each worker's sampler RNG."""
    def __init__(self,env,dataset,worker_id):
        super().__init__(env);self.dataset=dataset;self.worker_id=worker_id
        self.rows=[r for r in dataset.states.values() if r['split']=='train']
        self.rng=np.random.default_rng();self.episodes=0;self.restored=False;self.null_episode=False
    def reset(self,*,seed=None,options=None):
        if seed is not None and not self.restored:self.rng=np.random.default_rng(seed)
        self.restored=False;row=self.rows[int(self.rng.integers(len(self.rows)))]
        self.null_episode=(self.worker_id==0 and self.episodes==0) or self.rng.random()<0.2
        self.env.initial_state=self.dataset.root/row['file']
        obs,info=self.env.reset(seed=seed);self.episodes+=1
        return obs,{**info,'guidance_start':row['id'],'sampled_null_episode':self.null_episode}
    def export_sampler(self):return {'worker_id':self.worker_id,'episodes':self.episodes,'rng':self.rng.bit_generator.state}
    def restore_sampler(self,state):
        if state.get('worker_id')!=self.worker_id or type(state.get('episodes')) is not int or state['episodes']<0:
            raise ValueError('Sampler identity mismatch')
        self.rng.bit_generator.state=state['rng'];self.episodes=state['episodes'];self.restored=True


class SafeExecutive(ExecutiveGoalWrapper):
    """Record failed selection and explicitly use a null goal until next retry."""
    def __init__(self,*args,trace_path=None,**kwargs):
        super().__init__(*args,**kwargs);self.trace_path=Path(trace_path) if trace_path is not None else None
    def _choose(self,state,reason):
        if getattr(self.env,'null_episode',False):
            self.goal={'kind':'null'};self.age=0;self.invalid_reason=None
            result={'reason':reason,'goal':dict(self.goal),'sampled_null_episode':True}
        else:
            try:result=super()._choose(state,reason)
            except Exception as exc:
                self.goal={'kind':'null'};self.age=0;self.invalid_reason=None
                result={'reason':reason,'goal':dict(self.goal),'rejected':True,
                        'error':f'{type(exc).__name__}: {exc}','fallback':'explicit_null_goal'}
        if self.trace_path is not None:
            self.trace_path.parent.mkdir(parents=True,exist_ok=True)
            with self.trace_path.open('a') as f:f.write(json.dumps({'state':state,**result},allow_nan=False)+'\n')
        return result
    def export_sampler(self):return self.env.export_sampler()
    def restore_sampler(self,state):return self.env.restore_sampler(state)


class BrokerSelector:
    def __init__(self,requests_queue,responses,worker,timeout):
        self.requests,self.responses,self.worker,self.timeout=requests_queue,responses,worker,timeout;self.sequence=0
    def __call__(self,state,reason):
        self.sequence+=1;request_id=self.sequence
        self.requests.put({'worker':self.worker,'request_id':request_id,'state':state,'reason':reason})
        deadline=time.monotonic()+self.timeout
        while True:
            remaining=deadline-time.monotonic()
            if remaining<=0:raise TimeoutError('Executive broker did not respond')
            try:response=self.responses.get(timeout=remaining)
            except queue.Empty:raise TimeoutError('Executive broker did not respond')
            if response.get('request_id')==request_id:break  # discard stale responses after timeout
        if response.get('error'):raise ValueError(response['error'])
        return response['goal']


def heuristic_selector(lookups):
    from pokemon_game.heuristic_executive import heuristic_goal
    from pokemon_game.strict_goal_executive_v1 import StrictExecutiveResponse,compile_response
    def select(state,reason):
        proposed=heuristic_goal(state,'Obtain the Boulder Badge')
        if proposed['goal_type']=='INSUFFICIENT_CONTEXT':raise ValueError('Heuristic abstained')
        goal=planner_goal(proposed,lookups)
        raw=StrictExecutiveResponse(kind=goal['kind'],map_id=goal.get('map_id'),event=goal.get('event'),
                                    reason=proposed['reason'],evidence=[]).model_dump()
        return compile_response(raw,state)
    return select


def run_broker(condition,request_queue,response_queues,ready,output,index,memory,model_digest):
    """One shared model/retriever/memory per run, serial event-triggered calls."""
    try:
        from pokemon_game.strict_goal_executive_v1 import StrictGoalSelector
        retriever=None;memory_model=None
        if condition in ('L3','L5'):
            from pokemon_rag.retriever import PokemonRetriever
            retriever=PokemonRetriever(index)
        if condition in ('L4','L5'):
            from pokemon_rag.memo import MemoryModel
            memory_model=MemoryModel(memory,device='cpu',max_new_tokens=96)
        info=requests.get('http://127.0.0.1:11434/api/tags',timeout=10);info.raise_for_status()
        current=next((x for x in info.json().get('models',[]) if x.get('name')==MODEL or x.get('model')==MODEL),None)
        if not current or current.get('digest')!=model_digest:raise ValueError('Executive model digest mismatch')
        def context(state,objective):
            docs=[]
            if retriever is not None:
                from pokemon_rag.retrieval_experiments import retrieve_context
                docs=list(retrieve_context(retriever,state,objective,'top4'))
                if not docs:raise ValueError('No eligible RAG documents')
            if memory_model is not None:
                # L4 and L5 use identical deterministic, state-based questions.
                state_text=json.dumps(state,sort_keys=True,ensure_ascii=False)
                questions=[f'In Pokemon Red, what is the immediate story prerequisite given this state: {state_text}?',
                           f'Which location should the player visit next from this state: {state_text}?']
                for i,question in enumerate(questions,1):
                    answer=memory_model.answer(question).strip()
                    if answer:docs.append({'id':f'memory_{i}','section':'Unverified generated memory answer',
                                           'text':f'Question: {question}\nAnswer: {answer}'})
                if not any(d['id'].startswith('memory_') for d in docs):raise ValueError('Memory produced no usable answers')
            return docs
        selectors={i:StrictGoalSelector('Obtain the Boulder Badge',documents_for=context if condition!='L2' else None,
            require_retrieved_evidence=condition in ('L3','L5'),trace_path=Path(output)/'traces'/f'worker-{i}.jsonl') for i in range(WORKERS)}
        ready.put({'ok':True})
    except BaseException as exc:
        ready.put({'ok':False,'error':f'{type(exc).__name__}: {exc}'});return
    while True:
        request=request_queue.get()
        if request is None:return
        worker=request['worker']
        try:response={'goal':selectors[worker](request['state'],request['reason'])}
        except Exception as exc:response={'error':f'{type(exc).__name__}: {exc}'}
        response['request_id']=request['request_id'];response_queues[worker].put(response)


def factory(config,dataset_path,worker,condition,request_queue,responses,timeout,output):
    def create():
        from red_gym_env_v2 import RedGymEnv
        dataset=OracleDataset(dataset_path,config['gb_path'])
        base=RedGymEnv(config);base.pyboy.set_emulation_speed(0)
        starts=SampledStarts(AdaptiveStarts(WildBattleHandoff(base),config['init_state'],Path(output)/'archive','initial'),dataset,worker)
        lookups=load_lookups(ROOT/'pokemon_rag/data/pret-pokered/processed/lookups.json')
        selector=None if condition=='L0' else (heuristic_selector(lookups) if condition=='L1'
            else BrokerSelector(request_queue,responses,worker,timeout))
        return SafeExecutive(starts,lookups,selector,timeout_steps=256,
                             trace_path=Path(output)/'selection'/f'worker-{worker}.jsonl')
    return create


class Recorder(BaseCallback):
    def __init__(self,output,identity):
        super().__init__();self.output=output;self.identity=identity;self.counts=Counter();self.started=time.monotonic()
    def _on_rollout_start(self):
        if self.num_timesteps and self.num_timesteps%102400==0:save_checkpoint(self.model,self.training_env,self.output,self.identity)
    def _on_step(self):
        for info in self.locals['infos']:
            self.counts['transitions']+=1
            self.counts['goal_completions']+=int(info.get('executive_goal_completed',False))
            plan=info.get('executive') or (info.get('reset_info') or {}).get('executive')
            if plan:
                self.counts['goal_requests']+=1;self.counts['rejected_goals']+=int(bool(plan.get('rejected')))
            if info.get('battle_handoff'):
                self.counts['battle_'+str(info['battle_handoff']['outcome'])]+=1
        return True
    def _on_rollout_end(self):
        with (self.output/'progress.jsonl').open('a') as f:
            f.write(json.dumps({'timesteps':self.num_timesteps,'counts_segment':dict(self.counts),
                                'wall_seconds_segment':time.monotonic()-self.started})+'\n')
    def _on_training_end(self):save_checkpoint(self.model,self.training_env,self.output,self.identity)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--condition',choices=('L0','L1','L2','L3','L4','L5'),required=True)
    p.add_argument('--dataset',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--index',type=Path,default=ROOT/'pokemon_rag/data/canonical-red-v1')
    p.add_argument('--memory',type=Path,default=ROOT/'pokemon_rag/data/memo/full-preparation-20261128/memory')
    p.add_argument('--seed',type=int,choices=(0,1,2),default=0);p.add_argument('--target',type=int,choices=STAGES,default=16384)
    p.add_argument('--resume',type=Path);p.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    p.add_argument('--broker-timeout',type=int,default=360);args=p.parse_args()
    if args.broker_timeout<1:p.error('broker timeout must be positive')
    if args.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    data_path=args.dataset.resolve(strict=True);data=OracleDataset(data_path,ROOT/'PokemonRed.gb')
    foundation_path=ROOT/'research/controlled_experiments/llm-b2-foundation-v1.json';foundation=json.loads(foundation_path.read_text())
    for name,expected in foundation['source_sha256'].items():
        if digest(ROOT/name)!=expected:raise ValueError(f'B2 foundation source changed: {name}')
    selected=next(x for x in foundation['historical_checkpoints'] if x['seed']==args.seed);source=Path(selected['checkpoint'])/'model.zip'
    if digest(source)!=selected['model_sha256']:raise ValueError('B2 source checkpoint mismatch')
    llm=args.condition in ('L2','L3','L4','L5');model_info=None
    if llm:
        r=requests.get('http://127.0.0.1:11434/api/tags',timeout=10);r.raise_for_status()
        model_info=next((m for m in r.json().get('models',[]) if m.get('name')==MODEL or m.get('model')==MODEL),None)
        if not model_info or not model_info.get('digest'):raise ValueError('Pinned executive unavailable')
    index_files={};memory_files={};embedding_files={};embedding_snapshot=None
    if args.condition in ('L3','L5'):
        index_files={name:digest(args.index/name) for name in ('chunks.json','pokemon.index','index_metadata.json')}
        from huggingface_hub import snapshot_download
        embedding_snapshot=Path(snapshot_download('sentence-transformers/all-MiniLM-L6-v2',local_files_only=True)).resolve()
        embedding_files={str(f.relative_to(embedding_snapshot)):digest(f) for f in sorted(embedding_snapshot.rglob('*')) if f.is_file()}
    if args.condition in ('L4','L5'):
        memory_files={f.name:digest(f) for f in sorted(args.memory.iterdir()) if f.is_file()}
    spec={'version':'l-guidance-runner-v2','condition':args.condition,'seed':args.seed,'device':args.device,
        'dataset_sha256':digest(data_path/'manifest.json'),'foundation_sha256':digest(foundation_path),
        'b2_checkpoint_sha256':digest(source),'model_info':model_info,'index_files':index_files,'memory_files':memory_files,
        'embedding_snapshot':str(embedding_snapshot) if embedding_snapshot else None,'embedding_files':embedding_files,
        'source_sha256':{name:digest(ROOT/name) for name in FILES},'workers':WORKERS,'n_steps':512,
        'batch_size':512,'epochs':1,'gamma':.997,'learning_rate':.0003,'entropy_coefficient':.01,
        'max_episode_steps':5000,'goal_timeout':256,'broker_timeout':args.broker_timeout,'null_episode_probability':.2,
        'failure_policy':'log rejected selection and use null goal until next timeout or story change',
        'reward':'original B2; no goal bonus or shaping','initialization':'B2 weights; fresh optimizer'}
    identity=hash_obj(spec);output=args.output.resolve();resume=None;start=0
    if args.resume:
        old=json.loads((output/'protocol.json').read_text())
        if old['identity']!=identity or old['spec']!=spec:raise ValueError('Run protocol changed')
        resume=args.resume.resolve(strict=True);saved=validate_checkpoint(resume,identity);start=saved['timesteps']
        if resume.parent!=(output/'checkpoints').resolve():raise ValueError('Checkpoint must belong to output')
    else:
        output.mkdir(parents=True,exist_ok=False);(output/'checkpoints').mkdir();(output/'sessions').mkdir()
        (output/'protocol.json').write_text(json.dumps({'identity':identity,'spec':spec,
            'limitations':['Unvalidated goal conditioning; smoke results are not an L0–L5 effectiveness comparison.',
                'Sampled training starts share one game history; held-out evaluation required.',
                'Checkpoint restart restores PPO and worker sampler RNG but starts new emulator episodes.',
                'Trainer battles unsupported; handoff ended is not a verified victory.']},indent=2)+'\n')
    if args.target<=start:raise ValueError('Target must exceed checkpoint')
    config={'headless':True,'save_final_state':False,'early_stop':False,'action_freq':24,
        'init_state':str(data.root/next(x['file'] for x in data.states.values() if x['split']=='train')),
        'max_steps':5000,'print_rewards':False,'save_video':False,'fast_video':True,'session_path':output/'sessions',
        'gb_path':str(ROOT/'PokemonRed.gb'),'debug':False,'reward_scale':.5,'explore_weight':.25,
        'rewards':{'level':True,'opponent_level':True,'death_penalty':True}}
    torch.set_num_threads(1);ctx=mp.get_context('forkserver');broker=None;manager=None;requests_queue=None;responses=[None]*WORKERS
    if llm:
        manager=ctx.Manager();requests_queue=manager.Queue();responses=[manager.Queue() for _ in range(WORKERS)];ready=manager.Queue()
        broker=ctx.Process(target=run_broker,args=(args.condition,requests_queue,responses,ready,output,args.index,args.memory,model_info['digest']))
        broker.start()
        try:status=ready.get(timeout=args.broker_timeout)
        except queue.Empty:
            broker.terminate();broker.join();manager.shutdown();raise TimeoutError('Executive broker startup timed out')
        if not status['ok']:
            broker.join();manager.shutdown();raise RuntimeError('Executive broker failed: '+status['error'])
    sys.path.insert(0,str(ROOT/'v2'));os.chdir(ROOT/'v2')
    env=None
    try:
        env=SubprocVecEnv([factory(config,data_path,i,args.condition,requests_queue,responses[i],args.broker_timeout,output)
                           for i in range(WORKERS)],start_method='forkserver')
        if resume:
            model=PPO.load(str(resume/'model.zip'),env=env,device=args.device)
            if model.num_timesteps!=start:raise ValueError('Model/checkpoint timesteps differ')
            samplers=json.loads((resume/'samplers.json').read_text())
            for i,s in enumerate(samplers):env.env_method('restore_sampler',s,indices=i)
            rng=torch.load(resume/'rng.pt',map_location='cpu',weights_only=False)
            import random
            random.setstate(rng['python']);np.random.set_state(rng['numpy']);torch.set_rng_state(rng['torch'])
            if rng['cuda'] is not None and torch.cuda.is_available():torch.cuda.set_rng_state_all(rng['cuda'])
        else:
            model=PPO('MultiInputPolicy',env,n_steps=512,batch_size=512,n_epochs=1,gamma=.997,
                      learning_rate=.0003,ent_coef=.01,seed=args.seed,device=args.device,verbose=1)
            initialize_from_b2(PPO.load(str(source),device='cpu'),model)
            model.save(str(output/'initial_model.zip'))
            (output/'initial_model.json').write_text(json.dumps({'sha256':digest(output/'initial_model.zip'),'identity':identity})+'\n')
        recorder=Recorder(output,identity);model.learn(total_timesteps=args.target-start,callback=recorder,reset_num_timesteps=resume is None)
        result={'status':'completed','timesteps':model.num_timesteps,'target':args.target,'counts_segment':dict(recorder.counts)}
        (output/'status.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
    finally:
        if env is not None:env.close()
        if broker is not None:
            requests_queue.put(None);broker.join(timeout=10)
            if broker.is_alive():broker.terminate();broker.join()
        if manager is not None:manager.shutdown()


if __name__=='__main__':main()
