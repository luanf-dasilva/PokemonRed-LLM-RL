"""Bounded navigation from a naturally trained archive to a trainer battle."""
import argparse
from collections import deque
from io import BytesIO
import json
from pathlib import Path
import zlib

from pyboy import PyBoy
from pokemon_game.battle_env import BattleController
from pokemon_game.emulator_simulator import BATTLE_FLAG
from pokemon_game.oracle_navigation_v2 import digest
from pokemon_game.state_encoder import MAP_ID,X_COORD,Y_COORD
from pokemon_game.strategic_battle_v1 import ROOT,event,sha,snapshot


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--max-nodes',type=int,default=1500)
    args=p.parse_args()
    if args.max_nodes<1:p.error('max-nodes must be positive')
    source=args.source.resolve(strict=True);out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    boy=PyBoy(str(ROOT/'PokemonRed.gb'),window='null');boy.set_emulation_speed(0);found=None;visited=set();nodes=0
    try:
        with source.open('rb') as f:boy.load_state(f)
        if boy.memory[BATTLE_FLAG] or boy.memory[MAP_ID]!=33 or event(boy.memory,1317):
            raise ValueError('Expected Route 22 overworld state before first rival victory')
        root=snapshot(boy);queue=deque([(zlib.compress(root),[])])
        while queue and nodes<args.max_nodes and found is None:
            data,path=queue.popleft();boy.load_state(BytesIO(zlib.decompress(data)));nodes+=1
            x,y=boy.memory[X_COORD],boy.memory[Y_COORD]
            if 25<=x<=34 and y<=10:
                branch=snapshot(boy);driver=BattleController(boy)
                for n in range(60):
                    driver.press('a');flag=boy.memory[BATTLE_FLAG]
                    if flag==2:
                        found={'snapshot':snapshot(boy),'actions':path+['a']*(n+1)};break
                    if flag!=0:break
                boy.load_state(BytesIO(branch))
                if found:break
            node=snapshot(boy)
            for action in ('down','left','right','up'):
                boy.load_state(BytesIO(node));BattleController(boy).press(action)
                flag=boy.memory[BATTLE_FLAG]
                if flag==2:
                    found={'snapshot':snapshot(boy),'actions':path+[action]};break
                if flag!=0 or boy.memory[MAP_ID]!=33:continue
                key=(boy.memory[X_COORD],boy.memory[Y_COORD],action)
                if key in visited:continue
                visited.add(key);queue.append((zlib.compress(snapshot(boy)),path+[action]))
        report={'version':'prepared-trainer-capture-v1','source':str(source),'source_sha256':digest(source),
            'rom_sha256':digest(ROOT/'PokemonRed.gb'),'nodes':nodes,'node_limit':args.max_nodes,
            'result':'trainer_encounter' if found else 'not_found_within_budget',
            'limitations':['Exploratory BFS discards wild-encounter branches and merges positions/facing; not a reachability proof.',
                           'No Pokémon HP or statistics were modified.']}
        if found:
            (out/'trainer.state').write_bytes(found['snapshot']);report.update(snapshot_sha256=sha(found['snapshot']),actions=found['actions'])
        (out/'manifest.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)
    finally:boy.stop(save=False)


if __name__=='__main__':main()
