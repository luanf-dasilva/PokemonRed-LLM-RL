"""Watch a frozen resilient L2 checkpoint without changing its training run."""
import argparse
from collections import OrderedDict
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import uuid

import numpy as np
import requests
import torch
from stable_baselines3 import PPO

from pokemon_game.adaptive_curriculum import AdaptiveStarts
from pokemon_game.battle_recovery_handoff_v1 import BattleRecoveryHandoff
from pokemon_game.l2_full_capacity_v1 import validate_checkpoint
from pokemon_game.l2_recovery_50m_v1 import CachedSelector
from pokemon_game.oracle_navigation_v2 import OracleDataset
from pokemon_game.persistent_world_v1 import PersistentWorldStarts
from pokemon_game.resilient_executive_v1 import ResilientExecutive
from pokemon_game.state_encoder import load_lookups
from pokemon_game.strict_goal_executive_v1 import StrictGoalSelector

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'pokemon_game/data/l2-resilient-50m-32w-cuda-20261203'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,help='Checkpoint directory; defaults to latest completed L2 checkpoint')
    parser.add_argument('--start-state',type=Path,default=ROOT/'pokemon_game/data/cache-benchmark-20261127/pallet-post-starter.state')
    parser.add_argument('--speed',type=int,default=3,help='Emulator display multiplier; 0 is unlimited')
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--deterministic',action='store_true',help='Use deterministic rather than sampled policy actions')
    args=parser.parse_args()
    if args.speed<0 or args.seed<0:parser.error('Speed and seed must be nonnegative')
    spec=json.loads((RUN/'protocol.json').read_text())
    checkpoint=args.checkpoint.resolve(strict=True) if args.checkpoint else sorted((RUN/'checkpoints').glob('step-*'))[-1]
    checkpoint=checkpoint.resolve(strict=True)
    if checkpoint.parent!=(RUN/'checkpoints').resolve():raise ValueError('Checkpoint must belong to the resilient L2 run')
    manifest=validate_checkpoint(checkpoint,spec['identity']);start=args.start_state.resolve(strict=True)
    response=requests.get('http://127.0.0.1:11434/api/tags',timeout=10);response.raise_for_status()
    entry=next((m for m in response.json().get('models',[]) if m.get('name')==spec['spec']['executive_name']),None)
    if not entry or entry.get('digest')!=spec['spec']['executive_digest']:raise ValueError('L2 executive model digest mismatch')
    session=ROOT/'pokemon_game/data'/f'l2-viewer-{uuid.uuid4().hex[:8]}'
    session.mkdir();(session/'sessions').mkdir()
    data=OracleDataset(Path(spec['spec']['dataset']),ROOT/'PokemonRed.gb')
    sys.path.insert(0,str(ROOT/'v2'));os.chdir(ROOT/'v2');torch.set_num_threads(1)
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
    from red_gym_env_v2 import RedGymEnv
    config={'headless':False,'save_final_state':False,'early_stop':False,'action_freq':24,
        'init_state':str(start),'max_steps':5000,'print_rewards':False,'save_video':False,
        'fast_video':True,'session_path':session/'sessions','gb_path':str(ROOT/'PokemonRed.gb'),
        'debug':False,'reward_scale':.5,'explore_weight':.25,
        'rewards':{'level':True,'opponent_level':True,'death_penalty':True}}
    base=RedGymEnv(config);base.pyboy.set_emulation_speed(args.speed)
    battle=BattleRecoveryHandoff(base,record_details=False)
    starts=PersistentWorldStarts(AdaptiveStarts(battle,start,session/'archive','initial'),data,0,session)
    raw=start.read_bytes();sha=hashlib.sha256(raw).hexdigest();copy=starts.snapshot_dir/f'{sha}.state'
    copy.write_bytes(raw);starts.pending={'path':str(copy),'sha256':sha}
    # Do not force worker zero's first episode to be null: use the same 20%
    # random choice as any later training episode.
    starts.episodes=1;starts.rng=np.random.default_rng(args.seed)
    lookups=load_lookups(ROOT/'pokemon_rag/data/pret-pokered/processed/lookups.json')
    selector=CachedSelector(StrictGoalSelector('Obtain the Boulder Badge',
        model=spec['spec']['executive_name'],trace_path=session/'executive.jsonl'),OrderedDict())
    env=ResilientExecutive(starts,lookups,selector,timeout_steps=256,
        trace_path=session/'selection.jsonl',diagnostic_dir=session/'invalid-states',worker_id=0)
    print(f"L2 interactive: checkpoint {manifest['timesteps']:,}; start {start}; speed {args.speed}x",flush=True)
    print(f"Policy: {'deterministic' if args.deterministic else 'stochastic'}, seed {args.seed}; L2 executive and battle recovery enabled.",flush=True)
    print(f'Session logs: {session}',flush=True)
    print('Opening game window. Close the window or stop the viewer service to exit.',flush=True)
    try:
        model=PPO.load(str(checkpoint/'model.zip'),device='cpu')
        obs,info=env.reset(seed=args.seed);print('Initial executive:',json.dumps(info.get('executive')),flush=True)
        while True:
            action,_=model.predict(obs,deterministic=args.deterministic)
            obs,_,terminated,truncated,info=env.step(int(action))
            if info.get('executive'):print('Executive:',json.dumps(info['executive']),flush=True)
            if info.get('battle_handoff'):print('Battle:',json.dumps(info['battle_handoff']),flush=True)
            if info.get('invalid_executive_state'):print('Invalid state captured:',json.dumps(info['invalid_executive_state']),flush=True)
            if terminated or truncated:
                print(f'Episode ended after {base.step_count} actions; resuming from the latest safe worker world.',flush=True)
                obs,info=env.reset();print('Executive:',json.dumps(info.get('executive')),flush=True)
    finally:base.pyboy.stop(save=False)


if __name__=='__main__':main()
