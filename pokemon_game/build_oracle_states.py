"""Replay recorded directed routes and create verified oracle goal states."""
import argparse
from collections import deque
import hashlib
import json
from pathlib import Path

from pyboy import PyBoy
from pokemon_game.emulator_simulator import EmulatorSimulator

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'pokemon_game/data/demonstrations/greedy-mart-v2/snapshots/000000-episode-start.state'
GRAPHS={'center':ROOT/'pokemon_game/data/viridian-center-20261127/model_greedy-graph-0.json',
        'mart':ROOT/'pokemon_game/data/viridian-mart-20261127/model_greedy-graph-0.json',
        'pallet':ROOT/'pokemon_game/data/reverse-route-20261127/model_greedy-graph-0.json'}
DEPTHS={0:'train',1:'train',3:'train',8:'heldout',12:'heldout'}


def sha(data):return hashlib.sha256(data).hexdigest()


def read_graph(path):
    data=json.loads(Path(path).read_text())
    edges={}
    for row in data['edges']:
        node=tuple(row['from'])
        if node in edges:raise ValueError('Duplicate graph node')
        edges[node]={int(a):tuple(target) for a,target in row['actions'].items()}
        if any(a not in range(4) for a in edges[node]):raise ValueError('Invalid direction')
    return tuple(data['start']),tuple(data['target']),edges


def shortest(edges,start,target):
    queue=deque([start]);previous={start:None}
    while queue:
        current=queue.popleft()
        if current==target:
            route=[]
            while previous[current] is not None:
                before,action=previous[current];route.append(action);current=before
            return list(reversed(route))
        for action,nxt in edges.get(current,{}).items():
            if nxt not in previous:previous[nxt]=(current,action);queue.append(nxt)
    return None


def position(sim):
    p=sim.observe()
    if p.in_battle:raise ValueError('Battle encountered during navigation validation')
    return (p.map_id,p.x,p.y)


def replay(sim,edges,start,actions):
    current=position(sim)
    if current!=start:raise ValueError(f'Unexpected starting position: {current} != {start}')
    for action in actions:
        expected=edges.get(current,{}).get(action)
        if expected is None:raise ValueError('Missing sampled edge')
        sim.step(action,simulated=True);actual=position(sim)
        if actual!=expected:raise ValueError(f'Edge mismatch: {current} action {action}: {actual} != {expected}')
        current=actual
    return current


def build(output):
    output=Path(output).resolve();output.mkdir(parents=True,exist_ok=False)
    rom=ROOT/'PokemonRed.gb';source=SOURCE.read_bytes()
    graphs={name:read_graph(path) for name,path in GRAPHS.items()}
    graph_files={}
    for name,path in GRAPHS.items():
        filename=f'graph-{name}.json';content=path.read_bytes();(output/filename).write_bytes(content)
        graph_files[name]={'file':filename,'sha256':sha(content)}
    starts={row[0] for row in graphs.values()}
    if len(starts)!=1:raise ValueError('Input graphs do not share the same start')
    start=next(iter(starts));center_start,center_target,center_edges=graphs['center']
    prefix=shortest(center_edges,center_start,center_target)
    if prefix is None or len(prefix)<max(DEPTHS):raise ValueError('Center route does not cover chosen starts')
    pyboy=PyBoy(str(rom),window='null');pyboy.set_emulation_speed(0);sim=EmulatorSimulator(pyboy)
    states=[]
    try:
        for depth,split in DEPTHS.items():
            sim.restore(source);pos=replay(sim,center_edges,start,prefix[:depth]);snapshot=sim.snapshot()
            paths={}
            for name,(_,target,edges) in graphs.items():
                actions=shortest(edges,pos,target)
                if not actions:raise ValueError(f'{name}: no nonempty recorded path from {pos}')
                sim.restore(snapshot);actual=replay(sim,edges,pos,actions)
                if actual!=target:raise ValueError('Goal endpoint mismatch')
                paths[name]={'target':list(target),'distance_actions':len(actions),'actions':actions,
                             'graph_sha256':sha(GRAPHS[name].read_bytes())}
            if paths['center']['actions'][0]==paths['pallet']['actions'][0]:
                raise ValueError('Selected objectives do not have conflicting first actions')
            filename=f'{split}-prefix-{depth:02d}.state';(output/filename).write_bytes(snapshot)
            states.append({'id':f'{split}-{depth:02d}','split':split,'file':filename,'sha256':sha(snapshot),
                'position':list(pos),'prefix_actions':prefix[:depth],'verified_paths':paths,
                'training_goals':['center','pallet'] if split=='train' else [],
                'heldout_goals':['mart'] if split=='train' else ['center','pallet','mart']})
    finally:pyboy.stop(save=False)
    manifest={'version':'oracle-states-v1','rom_sha256':sha(rom.read_bytes()),
        'source_snapshot':str(SOURCE),'source_snapshot_sha256':sha(source),
        'frame_timing':'8 pressed + 16 released; each edge replayed against recorded graph',
        'goals':{'center':41,'mart':42,'pallet':0},'graphs':graph_files,'states':states,
        'limitations':['All states descend from the same Viridian save and are not independent game histories.',
            'Verified paths apply to these exact snapshots; NPC movement, RNG and encounters can invalidate them.',
            'A missing graph path is unknown, not proof of an unreachable destination.',
            'Held-out positions and goal combinations are not geographically independent maps.']}
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return manifest


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    result=build(args.output);print(json.dumps({'states':len(result['states']),'output':str(args.output)}))


if __name__=='__main__':main()
