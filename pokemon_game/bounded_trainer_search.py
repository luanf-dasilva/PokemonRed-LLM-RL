"""Bounded exhaustive search of natural trainer snapshots using emulator RNG."""
import argparse
from io import BytesIO
import json
from pathlib import Path
import time

from pyboy import PyBoy
from pokemon_game.battle_env import BattleAction
from pokemon_game.oracle_navigation_v2 import digest
from pokemon_game.strategic_battle_v1 import BattleDriver, ROOT, event, legal_moves, snapshot


def search(path,depth,branches_limit,frame_budget):
    boy=PyBoy(str(ROOT/'PokemonRed.gb'),window='null');boy.set_emulation_speed(0)
    start=time.perf_counter();count=0;frames=0;leaves={};wins=[];exhausted=False
    try:
        with path.open('rb') as f:boy.load_state(f)
        before=event(boy.memory,1317);driver=BattleDriver(boy,2)
        result=driver.advance();frames+=driver.frames
        if result!='decision':return {'error':'entry_'+result,'frames':frames}
        root=snapshot(boy)
        def visit(data,remaining,actions):
            nonlocal count,frames,exhausted
            boy.load_state(BytesIO(data));driver=BattleDriver(boy,2)
            try: choices=legal_moves(boy.memory,driver)
            except ValueError:
                leaves['unsupported']=leaves.get('unsupported',0)+1;return
            for action in choices:
                if count>=branches_limit or frames>=frame_budget:exhausted=True;return
                count+=1;boy.load_state(BytesIO(data));driver=BattleDriver(boy,2)
                try:outcome=driver.command(BattleAction(action))
                except (ValueError,RuntimeError):outcome='controller_error'
                frames+=driver.frames;path_actions=actions+[action]
                if outcome=='ended_unverified':
                    for _ in range(10):driver.advance_text()
                    frames+=320
                    if before is False and event(boy.memory,1317):
                        leaves['verified_victory']=leaves.get('verified_victory',0)+1;wins.append(path_actions)
                    else:leaves['unverified_exit']=leaves.get('unverified_exit',0)+1
                elif outcome=='decision' and remaining>1:visit(snapshot(boy),remaining-1,path_actions)
                elif outcome=='decision':leaves['depth_limit']=leaves.get('depth_limit',0)+1
                else:leaves[outcome]=leaves.get(outcome,0)+1
                if exhausted:return
        visit(root,depth,[])
        return {'snapshot_sha256':digest(path),'depth':depth,'branches':count,'branch_budget':branches_limit,
            'simulated_frames':frames,'frame_budget':frame_budget,'budget_exhausted':exhausted,
            'leaves':leaves,'verified_winning_sequences':wins,'wall_seconds':time.perf_counter()-start,
            'limitations':['Exact internal RNG state is privileged.',
                'Depth and branch/frame budgets bound the tested sequences; failure is not impossibility.',
                'Frame budget is checked between commands; a command can overshoot it.']}
    finally:boy.stop(save=False)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--depth',type=int,default=6);p.add_argument('--branches',type=int,default=256)
    p.add_argument('--frames',type=int,default=200000);args=p.parse_args()
    if min(args.depth,args.branches,args.frames)<1:p.error('Budgets must be positive')
    root=ROOT/'pokemon_game/data/trainer-battle-investigation-20261202'
    results={}
    for name in ('o2','o3'):
        folder=root/f'capture-{name}-seed0';manifest=json.loads((folder/'capture.json').read_text());path=folder/'unsupported-battle.state'
        if digest(path)!=manifest['snapshots'][path.name] or digest(ROOT/'PokemonRed.gb')!=manifest['rom_sha256']:
            raise ValueError('Capture or ROM hash mismatch')
        results[name]=search(path,args.depth,args.branches,args.frames)
        print(json.dumps({name:results[name]}),flush=True)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x') as f:json.dump(results,f,indent=2);f.write('\n')


if __name__=='__main__':main()
