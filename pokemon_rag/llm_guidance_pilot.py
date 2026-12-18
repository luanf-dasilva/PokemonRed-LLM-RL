"""Small, explicitly unreviewed executive-only L1–L5 wiring pilot.

This is not L0–L5 PPO training, an effectiveness comparison, or a substitute for
the independently reviewed case gate in controlled_knowledge.main.
"""
import argparse
import json
from pathlib import Path
import random
import time

import requests
import torch

from pokemon_rag.controlled_knowledge import sha, trial
from pokemon_rag.memo import MemoryModel
from pokemon_rag.planner import MODEL, PokemonPlanner

ROOT=Path(__file__).resolve().parents[1]
ARMS={'L1':'heuristic','L2':'no_context','L3':'rag_top4',
      'L4':'trained_memory','L5':'trained_memory_rag'}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cases',type=Path,default=ROOT/'research/controlled_experiments/llm-guidance-draft-cases.json')
    p.add_argument('--case-ids',nargs='+',default=['P02','P03'])
    p.add_argument('--index',type=Path,default=ROOT/'pokemon_rag/data/canonical-red-v1')
    p.add_argument('--memory',type=Path,default=ROOT/'pokemon_rag/data/memo/full-preparation-20261128/memory')
    p.add_argument('--output',type=Path,required=True);p.add_argument('--seed',type=int,default=0)
    p.add_argument('--memory-max-tokens',type=int,default=96)
    args=p.parse_args()
    if len(set(args.case_ids))!=len(args.case_ids) or args.seed<0 or args.memory_max_tokens<1:p.error('Invalid pilot settings')
    cases_path=args.cases.resolve(strict=True);all_cases=json.loads(cases_path.read_text())
    cases=[case for case in all_cases if case.get('id') in args.case_ids]
    if len(cases)!=len(args.case_ids):raise ValueError('Missing or duplicated draft case')
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    from pokemon_rag.retriever import PokemonRetriever
    retriever=PokemonRetriever(args.index.resolve(strict=True))
    trained=MemoryModel(args.memory.resolve(strict=True),device='cpu',max_new_tokens=args.memory_max_tokens)
    executive=PokemonPlanner(model=MODEL)
    tags=requests.get(executive.url.rsplit('/',2)[0]+'/api/tags',timeout=10);tags.raise_for_status()
    model_info=next((x for x in tags.json().get('models',[]) if x.get('name')==MODEL or x.get('model')==MODEL),None)
    if not model_info or not model_info.get('digest'):raise ValueError('Executive model not available or unpinned')
    manifest=json.loads((args.memory/'memo_manifest.json').read_text())
    protocol={'version':'l-guidance-executive-pilot-v1','conditions':ARMS,
        'l0':'no executive; excluded from executive-only pilot', 'case_ids':args.case_ids,
        'cases_sha256':sha(cases_path),'independently_reviewed':False,'training_overlap_checked':False,
        'executive_model':model_info,'memory_manifest':manifest,'memory_max_new_tokens':args.memory_max_tokens,
        'memory_files':{x:sha(args.memory/x) for x in ('memo_manifest.json','model.safetensors','tokenizer.json')},
        'index_files':{x:sha(args.index/x) for x in ('chunks.json','pokemon.index','index_metadata.json')},
        'source_sha256':{name:sha(ROOT/name) for name in ('pokemon_rag/llm_guidance_pilot.py',
            'pokemon_rag/controlled_knowledge.py','pokemon_rag/planner.py','pokemon_rag/memo.py',
            'pokemon_rag/retrieval_experiments.py','pokemon_game/heuristic_executive.py')},
        'limitations':['Executive-only draft-case wiring test; no PPO agent, no gameplay or training.',
            'Cases and outputs have no independent factual or training-overlap review.',
            'Generated memory answers are unverified and memory IDs are not source citations.',
            'No L0 executive exists; these are not the prespecified matched L0–L5 runs.']}
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2,ensure_ascii=False)+'\n')
    rows=[];rng=random.Random(args.seed);started=time.monotonic()
    for case in cases:
        order=list(ARMS.items());rng.shuffle(order)
        for label,condition in order:
            try:row=trial(case,condition,executive,retriever,None,trained)
            except Exception as exc:
                row={'case_id':case['id'],'condition':condition,'error':f'{type(exc).__name__}: {exc}','schema_valid':False}
            row['pilot_arm']=label;rows.append(row)
            with (out/'results.jsonl').open('a') as f:f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
            print(json.dumps({'case':case['id'],'arm':label,'schema_valid':row.get('schema_valid'),
                              'error':row.get('error'),'goal':row.get('goal')},ensure_ascii=False),flush=True)
    summary={'version':'l-guidance-executive-pilot-v1','case_count':len(cases),'trial_count':len(rows),
        'wall_seconds_excluding_model_load':time.monotonic()-started,'arms':{},
        'note':'Unreviewed draft cases; schema-valid does not mean factually correct or executable.'}
    for label in ARMS:
        trials=[row for row in rows if row['pilot_arm']==label]
        summary['arms'][label]={'trials':len(trials),'schema_valid':sum(bool(x.get('schema_valid')) for x in trials),
                               'errors':sum(bool(x.get('error')) for x in trials)}
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')


if __name__=='__main__':main()
