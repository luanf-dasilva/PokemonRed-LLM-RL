"""Capture a stochastic L2 gameplay window with real executive and battles."""
import argparse
from collections import Counter, OrderedDict
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time
import types

import numpy as np
from PIL import Image
import requests
import torch
from stable_baselines3 import PPO

from pokemon_game.adaptive_curriculum import AdaptiveStarts
from pokemon_game.battle_env import BattleController
from pokemon_game import battle_recovery_handoff_v1 as battle_module
from pokemon_game.battle_recovery_handoff_v1 import BattleRecoveryHandoff
from pokemon_game.l2_full_capacity_v1 import validate_checkpoint
from pokemon_game.l2_recovery_50m_v1 import CachedSelector
from pokemon_game.oracle_navigation_v2 import OracleDataset
from pokemon_game.persistent_world_v1 import PersistentWorldStarts
from pokemon_game.resilient_executive_v1 import ResilientExecutive
from pokemon_game.state_encoder import load_lookups, encode_state
from pokemon_game.strict_goal_executive_v1 import StrictGoalSelector

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'pokemon_game/data/l2-resilient-50m-32w-cuda-20261203'
START=ROOT/'pokemon_game/data/cache-benchmark-20261127/pallet-post-starter.state'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,help='Checkpoint directory; defaults to latest completed L2 checkpoint')
    p.add_argument('--start-state',type=Path,default=START)
    p.add_argument('--warmup-seconds',type=int,default=60)
    p.add_argument('--gameplay-seconds',type=int,default=300)
    p.add_argument('--speed',type=int,default=10)
    p.add_argument('--frame-stride',type=int,default=12)
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--max-resets',type=int,default=4)
    args=p.parse_args()
    if args.warmup_seconds<0 or min(args.gameplay_seconds,args.speed,args.frame_stride)<1 or args.seed<0 or args.max_resets<0:
        p.error('Invalid duration, playback rate, frame stride, seed or reset limit')
    if args.frame_stride*100/(60*args.speed)<1:p.error('Frame stride is too small for GIF timing precision')
    protocol=json.loads((RUN/'protocol.json').read_text())
    ckpt=args.checkpoint.resolve(strict=True) if args.checkpoint else sorted((RUN/'checkpoints').glob('step-*'))[-1]
    ckpt=ckpt.resolve(strict=True)
    if ckpt.parent!=(RUN/'checkpoints').resolve():raise ValueError('Checkpoint must belong to the resilient L2 run')
    saved=validate_checkpoint(ckpt,protocol['identity']);start=args.start_state.resolve(strict=True)
    response=requests.get('http://127.0.0.1:11434/api/tags',timeout=10);response.raise_for_status()
    selected=next((m for m in response.json().get('models',[]) if m.get('name')==protocol['spec']['executive_name']),None)
    if not selected or selected.get('digest')!=protocol['spec']['executive_digest']:raise ValueError('Executive model digest mismatch')
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=False);(out/'sessions').mkdir()
    dataset=OracleDataset(Path(protocol['spec']['dataset']),ROOT/'PokemonRed.gb')
    sys.path.insert(0,str(ROOT/'v2'));os.chdir(ROOT/'v2');torch.set_num_threads(1)
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
    from red_gym_env_v2 import RedGymEnv
    config={'headless':True,'save_final_state':False,'early_stop':False,'action_freq':24,
        'init_state':str(start),'max_steps':5000,'print_rewards':False,'save_video':False,
        'fast_video':True,'session_path':out/'sessions','gb_path':str(ROOT/'PokemonRed.gb'),
        'debug':False,'reward_scale':.5,'explore_weight':.25,
        'rewards':{'level':True,'opponent_level':True,'death_penalty':True}}
    base=RedGymEnv(config);base.pyboy.set_emulation_speed(0)
    starts=PersistentWorldStarts(AdaptiveStarts(BattleRecoveryHandoff(base,record_details=False),start,
        out/'archive','initial'),dataset,0,out)
    data=start.read_bytes();start_hash=hashlib.sha256(data).hexdigest();saved_start=starts.snapshot_dir/f'{start_hash}.state'
    saved_start.write_bytes(data);starts.pending={'path':str(saved_start),'sha256':start_hash}
    starts.episodes=1;starts.rng=np.random.default_rng(args.seed)
    lookups=load_lookups(ROOT/'pokemon_rag/data/pret-pokered/processed/lookups.json')
    selector=CachedSelector(StrictGoalSelector('Obtain the Boulder Badge',model=protocol['spec']['executive_name'],
        trace_path=out/'executive.jsonl'),OrderedDict())
    env=ResilientExecutive(starts,lookups,selector,timeout_steps=256,
        trace_path=out/'selection.jsonl',diagnostic_dir=out/'invalid-states',worker_id=0)
    model=PPO.load(str(ckpt/'model.zip'),device='cpu')
    warmup=args.warmup_seconds*60;end=warmup+args.gameplay_seconds*60;stride=args.frame_stride
    count=0;frames=[];steps=0;resets=[];battles=Counter();map_counts=Counter();last_state=None;started=time.monotonic()
    old_tick=BattleController.tick;old_recover=battle_module.recover_blackout

    def tick(n):
        nonlocal count
        while n:
            if count<warmup:step=min(n,warmup-count)
            elif count<end:step=min(n,stride-((count-warmup)%stride))
            else:step=n
            base.pyboy.tick(step,True);count+=step;n-=step
            if warmup<count<=end and (count-warmup)%stride==0:
                image=Image.fromarray(base.pyboy.screen.ndarray[:,:,:3].copy())
                frames.append(image.resize((320,288),Image.Resampling.NEAREST).convert('P',palette=Image.Palette.ADAPTIVE))

    def recorded_action(self,action):
        self.pyboy.send_input(self.valid_actions[action]);tick(8)
        self.pyboy.send_input(self.release_actions[action]);tick(self.act_freq-9);tick(1)

    def recorded_battle_tick(controller,n):
        if controller.pyboy is not base.pyboy:return old_tick(controller,n)
        tick(n);controller.frames+=n

    class RecorderProxy:
        def __getattr__(self,name):return getattr(base.pyboy,name)
        def tick(self,n,*args,**kwargs):return tick(n)

    def recorded_recovery(pyboy,**kwargs):
        return old_recover(RecorderProxy() if pyboy is base.pyboy else pyboy,**kwargs)

    base.run_action_on_emulator=types.MethodType(recorded_action,base)
    BattleController.tick=recorded_battle_tick;battle_module.recover_blackout=recorded_recovery
    ending='requested_duration';print(f'Capturing L2 checkpoint {saved["timesteps"]:,}; 60-second warmup; {args.gameplay_seconds} game seconds at {args.speed}x.',flush=True)
    try:
        obs,info=env.reset(seed=args.seed)
        while count<end:
            action,_=model.predict(obs,deterministic=False)
            obs,_,terminated,truncated,info=env.step(int(action));steps+=1
            if info.get('battle_handoff'):battles[str(info['battle_handoff'].get('outcome'))]+=1
            try:
                s=encode_state(base.pyboy.memory,lookups);last_state=s;map_counts[s['location']]+=1
            except ValueError:pass
            if terminated or truncated:
                resets.append({'at_emulator_frame':count,'terminated':bool(terminated),'truncated':bool(truncated),
                    'battle':info.get('battle_handoff'),'invalid_state':bool(info.get('invalid_executive_state'))})
                if len(resets)>args.max_resets:
                    ending='reset_limit';break
                obs,info=env.reset()
        if not frames:raise RuntimeError('No frames captured before the episode ended')
    finally:
        BattleController.tick=old_tick;battle_module.recover_blackout=old_recover;base.pyboy.stop(save=False)
    per_frame_centiseconds=stride*100/(60*args.speed)
    durations=[10*(round((i+1)*per_frame_centiseconds)-round(i*per_frame_centiseconds)) for i in range(len(frames))]
    target=out/'L2.gif'
    frames[0].save(target,save_all=True,append_images=frames[1:],duration=durations,loop=0,optimize=True)
    result={'checkpoint':str(ckpt),'checkpoint_sha256':sha(ckpt/'model.zip'),'training_transitions':saved['timesteps'],
        'start_state':str(start),'start_sha256':start_hash,'action_sampling':'stochastic','action_seed':args.seed,
        'executive':protocol['spec']['executive_name'],'executive_digest':protocol['spec']['executive_digest'],
        'battle_controller':'L2 C1 wild/trainer with natural blackout recovery',
        'warmup_game_seconds':args.warmup_seconds,'requested_gameplay_seconds':args.gameplay_seconds,
        'playback_speed':args.speed,'frame_stride':stride,'captured_frames':len(frames),
        'captured_gameplay_seconds':len(frames)*stride/60,'captured_playback_seconds':sum(durations)/1000,
        'emulator_frames_elapsed':count,'policy_actions':steps,'battle_outcomes':dict(battles),
        'episode_resets':resets,'ending':ending,'locations_sampled':dict(map_counts),
        'final_state':last_state,'wall_seconds':time.monotonic()-started,'gif_sha256':sha(target)}
    (out/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'gif':str(target),'captured_frames':len(frames),'playback_seconds':result['captured_playback_seconds'],
        'gameplay_seconds':result['captured_gameplay_seconds'],'resets':len(resets),'ending':ending}),flush=True)


if __name__=='__main__':main()
