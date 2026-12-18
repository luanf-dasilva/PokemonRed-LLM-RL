"""Capture natural encounters from existing higher-level training snapshots."""
import argparse
import json
from pathlib import Path
import random

from pyboy import PyBoy
from pokemon_game.battle_env import ENEMY, PLAYER, mon
from pokemon_game.emulator_simulator import BATTLE_FLAG, EmulatorSimulator
from pokemon_game.oracle_navigation_v2 import digest
from pokemon_game.state_encoder import MAP_ID, PARTY_COUNT
from pokemon_game.strategic_battle_v1 import BattleDriver, ROOT, sha, snapshot


def candidates(root):
    seen=set();results=[]
    for path in root.glob('*/checkpoints/*/archive/current.json'):
        try:data=json.loads(path.read_text())
        except (ValueError,OSError):continue
        for row in data.get('states',{}).values():
            if not isinstance(row,dict):continue
            pos=row.get('state') or {}; levels=(row.get('progress') or {}).get('end_party_levels') or []
            if pos.get('mode')!='overworld' or pos.get('party_size')!=1 or pos.get('map_id') not in (12,13,33,51):continue
            if not levels or not 8<=levels[0]<=16:continue
            file=path.parent/row.get('filename',''); h=row.get('sha256')
            if not file.is_file() or not h or h in seen:continue
            seen.add(h);results.append((levels[0],file,h,path))
    return sorted(results,key=lambda x:(-x[0],str(x[1])))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--suite',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--max-candidates',type=int,default=25)
    p.add_argument('--max-actions',type=int,default=500);p.add_argument('--count',type=int,default=3)
    args=p.parse_args()
    if min(args.max_candidates,args.max_actions,args.count)<1:p.error('Budgets must be positive')
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=False);rom=ROOT/'PokemonRed.gb'
    boy=PyBoy(str(rom),window='null');boy.set_emulation_speed(0);sim=EmulatorSimulator(boy)
    rows=[];attempts=[]
    try:
        for index,(level,path,expected,manifest) in enumerate(candidates(args.suite.resolve())[:args.max_candidates]):
            if digest(path)!=expected:raise ValueError('Archive snapshot hash mismatch')
            sim.restore(path.read_bytes());m=boy.memory
            if m[BATTLE_FLAG] or m[PARTY_COUNT]!=1:continue
            rng=random.Random(index);actions=[];start_map=int(m[MAP_ID]);result='none'
            for _ in range(args.max_actions):
                action=rng.randrange(4);actions.append(action);sim.step(action,simulated=True)
                flag=int(m[BATTLE_FLAG])
                if flag in (1,2):
                    driver=BattleDriver(boy,flag);result=driver.advance()
                    if result=='decision':
                        data=snapshot(boy);name=f'prepared-{len(rows)+1:02d}.state';(out/name).write_bytes(data)
                        rows.append({'id':name[:-6],'file':name,'sha256':sha(data),'mode':'wild' if flag==1 else 'trainer',
                            'player':mon(m,PLAYER),'opponent':mon(m,ENEMY),'parent_snapshot':str(path),
                            'parent_sha256':expected,'parent_manifest_sha256':digest(manifest),
                            'start_map':start_map,'actions':actions,'rng_seed':index,'advance_frames':driver.frames})
                    break
                if flag not in (0,):result='unexpected_flag';break
            attempts.append({'parent_sha256':expected,'level':level,'actions':len(actions),'result':result})
            print(json.dumps({'candidate':index,'level':level,'result':result,'captures':len(rows)}),flush=True)
            if len(rows)>=args.count:break
    finally:boy.stop(save=False)
    report={'version':'prepared-battle-captures-v1','rom_sha256':digest(rom),'scenarios':rows,'attempts':attempts,
        'limitations':['Natural archived player states followed by recorded exploratory actions; no HP or stats altered.',
                       'States inherit previous training histories; they are not independent trained policies.']}
    (out/'manifest.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'captures':len(rows),'attempts':len(attempts)}),flush=True)


if __name__=='__main__':main()
