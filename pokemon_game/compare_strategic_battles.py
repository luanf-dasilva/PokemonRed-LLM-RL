"""Matched, bounded, natural-snapshot comparison of four isolated combat strategies."""
import argparse
import json
from pathlib import Path
import time

from pyboy import PyBoy

from pokemon_game.oracle_navigation_v2 import digest
from pokemon_game.strategic_battle_v1 import Knowledge, ROOT, run_battle


def scenarios(prepared=None,prepared_trainer=None):
    base=ROOT/'pokemon_game/data'
    trainer=base/'trainer-battle-investigation-20261202'
    result=[]
    for ident in ('o2','o3'):
        directory=trainer/f'capture-{ident}-seed0';meta=json.loads((directory/'capture.json').read_text())
        path=directory/'unsupported-battle.state'
        result.append({'id':f'route22-{ident}', 'snapshot':path, 'sha256':meta['snapshots'][path.name],
                       'rom_sha256':meta['rom_sha256'], 'provenance':str(directory/'capture.json')})
    for ident,filename in [('wild-pidgey-full','battle_0001.state'),('wild-pidgey-injured','battle_0002.state')]:
        directory=base/'battle-v2-0';meta=json.loads((directory/'manifest.json').read_text())
        row=next(x for x in meta['scenarios'] if x['snapshot']==filename)
        result.append({'id':ident,'snapshot':directory/filename,'sha256':row['snapshot_sha256'],
                       'rom_sha256':meta['rom_sha256'],'provenance':str(directory/'manifest.json')})
    for ident,archive in [('wild-rattata','battle-v2-11'),('wild-pidgey-level2','battle-v2-8')]:
        directory=base/archive;meta=json.loads((directory/'manifest.json').read_text());row=meta['scenarios'][0]
        result.append({'id':ident,'snapshot':directory/row['snapshot'],'sha256':row['snapshot_sha256'],
                       'rom_sha256':meta['rom_sha256'],'provenance':str(directory/'manifest.json')})
    if prepared:
        prepared=Path(prepared).resolve(strict=True);meta=json.loads((prepared/'manifest.json').read_text())
        for row in meta['scenarios']:
            result.append({'id':row['id'],'snapshot':prepared/row['file'],'sha256':row['sha256'],
                           'rom_sha256':meta['rom_sha256'],'provenance':str(prepared/'manifest.json')})
    if prepared_trainer:
        prepared_trainer=Path(prepared_trainer).resolve(strict=True)
        meta=json.loads((prepared_trainer/'manifest.json').read_text())
        if meta['result']!='trainer_encounter':raise ValueError('Prepared trainer encounter unavailable')
        result.append({'id':'prepared-trainer','snapshot':prepared_trainer/'trainer.state',
                       'sha256':meta['snapshot_sha256'],'rom_sha256':meta['rom_sha256'],
                       'provenance':str(prepared_trainer/'manifest.json')})
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--prepared',type=Path)
    p.add_argument('--prepared-trainer',type=Path)
    p.add_argument('--max-decisions',type=int,default=30);p.add_argument('--frame-limit',type=int,default=6000)
    p.add_argument('--max-branches',type=int,default=32);args=p.parse_args()
    if min(args.max_decisions,args.frame_limit,args.max_branches)<1:p.error('Budgets must be positive')
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    rom=ROOT/'PokemonRed.gb';rom_hash=digest(rom);items=scenarios(args.prepared,args.prepared_trainer);knowledge=Knowledge()
    for row in items:
        if row['rom_sha256']!=rom_hash or digest(row['snapshot'])!=row['sha256']:
            raise ValueError(f"Snapshot or ROM hash mismatch: {row['id']}")
    protocol={'version':'strategic-battle-comparison-v1','rom_sha256':rom_hash,
        'scenarios':[{**row,'snapshot':str(row['snapshot'])} for row in items],
        'conditions':{'C0':'first legal move','C1':'expected ordinary damage','C2':'one-step exact-state search',
                      'C3':'two-step exact-state search'},
        'limits':{'max_decisions':args.max_decisions,'frame_limit_per_advance':args.frame_limit,'max_branches_per_decision':args.max_branches},
        'source_sha256':{p:digest(ROOT/p) for p in ('pokemon_game/strategic_battle_v1.py','pokemon_game/compare_strategic_battles.py',
            'pokemon_game/experimental_trainer_battle.py','pokemon_game/battle_env.py','pokemon_game/battle_handoff.py')},
        'knowledge_sha256':knowledge.source_sha256,
        'limitations':['Snapshots share game lineage and several come from the same encounter.',
            'The search uses privileged exact game RNG; speculative frames do not affect the live emulator.',
            'One-player-Pokemon, ordinary-menu battles only; statuses and special moves are limited.',
            'An ended battle is not automatically a verified victory; bounded search failure is not impossibility.']}
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    live=PyBoy(str(rom),window='null');sim=PyBoy(str(rom),window='null');live.set_emulation_speed(0);sim.set_emulation_speed(0)
    results=[]
    try:
        for row in items:
            for condition in ('C0','C1','C2','C3'):
                with row['snapshot'].open('rb') as f:live.load_state(f)
                result=run_battle(live,sim,condition,knowledge,args.max_decisions,args.frame_limit,args.max_branches)
                result.update(scenario=row['id'],snapshot_sha256=row['sha256'])
                results.append(result)
                with (out/'results.jsonl').open('a') as f:f.write(json.dumps(result,allow_nan=False)+'\n')
                print(json.dumps({'scenario':row['id'],'condition':condition,'outcome':result['outcome'],
                    'decisions':len(result['decisions']),'actual_frames':result['actual_frames'],
                    'simulated_frames':result['simulated_frames'],'wall_seconds':result['wall_seconds']}),flush=True)
    finally:live.stop(save=False);sim.stop(save=False)
    summary={'conditions':{},'scenarios':len(items),'battles':len(results)}
    for c in ('C0','C1','C2','C3'):
        rows=[r for r in results if r['strategy']==c];outcomes={}
        for row in rows:outcomes[row['outcome']]=outcomes.get(row['outcome'],0)+1
        summary['conditions'][c]={'outcomes':outcomes,'actual_frames':sum(r['actual_frames'] for r in rows),
            'simulated_frames':sum(r['simulated_frames'] for r in rows),'wall_seconds':sum(r['wall_seconds'] for r in rows)}
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')


if __name__=='__main__':main()
