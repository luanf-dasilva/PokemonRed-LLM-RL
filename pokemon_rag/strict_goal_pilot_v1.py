"""Paired strict-interface LLM-only/top-4 wiring test on unreviewed draft cases."""
import argparse
import json
from pathlib import Path

import requests

from pokemon_game.goal_resolver import resolve_goal
from pokemon_game.state_encoder import load_lookups
from pokemon_game.strict_goal_executive_v1 import StrictGoalSelector
from pokemon_rag.controlled_knowledge import sha
from pokemon_rag.planner import MODEL
from pokemon_rag.retrieval_experiments import retrieve_context

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True,type=Path)
    p.add_argument('--cases',type=Path,default=ROOT/'research/controlled_experiments/llm-guidance-draft-cases.json')
    p.add_argument('--index',type=Path,default=ROOT/'pokemon_rag/data/canonical-red-v1')
    p.add_argument('--case-ids',nargs='+',default=['P02','P03']);args=p.parse_args()
    if len(set(args.case_ids))!=len(args.case_ids):p.error('Duplicate case IDs')
    cases=json.loads(args.cases.read_text());cases=[x for x in cases if x['id'] in args.case_ids]
    if len(cases)!=len(args.case_ids):raise ValueError('Missing or duplicated case')
    tags=requests.get('http://127.0.0.1:11434/api/tags',timeout=10);tags.raise_for_status()
    model=next((x for x in tags.json()['models'] if x.get('name')==MODEL or x.get('model')==MODEL),None)
    if not model or not model.get('digest'):raise ValueError('Executive model unavailable')
    from pokemon_rag.retriever import PokemonRetriever
    retriever=PokemonRetriever(args.index);lookups=load_lookups(ROOT/'pokemon_rag/data/pret-pokered/processed/lookups.json')
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    protocol={'version':'strict-goal-pilot-v1','cases_sha256':sha(args.cases),'cases':args.case_ids,'model':model,
        'index_sha256':{x:sha(args.index/x) for x in ('chunks.json','pokemon.index','index_metadata.json')},
        'source_sha256':{x:sha(ROOT/x) for x in ('pokemon_rag/strict_goal_pilot_v1.py','pokemon_game/strict_goal_executive_v1.py',
                         'pokemon_game/executive_goals.py','pokemon_rag/retrieval_experiments.py')},
        'limitations':['Unreviewed draft cases, not independent evaluation or gameplay.',
          'Canonical format and citations do not prove factual correctness or reachability.',
          'Draft boolean fields are mapped to corresponding event flags for this synthetic state test.']}
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n');rows=[]
    for case in cases:
        state=dict(case['state']);state['map_id']=resolve_goal({'goal_type':'REACH_LOCATION','target':state['location']},lookups)
        state['completed_events']=[name for field,name in [('has_starter','EVENT_GOT_STARTER'),
            ('has_oaks_parcel','EVENT_GOT_OAKS_PARCEL'),('delivered_oaks_parcel','EVENT_OAK_GOT_PARCEL')] if state[field]]
        for mode in ('llm_only','rag_top4'):
            docs=(lambda s,o:retrieve_context(retriever,s,o,'top4')) if mode=='rag_top4' else None
            selector=StrictGoalSelector(case['objective'],documents_for=docs,require_retrieved_evidence=mode=='rag_top4',
                                        trace_path=out/'plans.jsonl')
            try:goal=selector(state,'pilot');error=None
            except Exception as exc:goal=None;error=f'{type(exc).__name__}: {exc}'
            row={'case_id':case['id'],'mode':mode,'goal':goal,'error':error};rows.append(row)
            print(json.dumps(row,ensure_ascii=False),flush=True)
    summary={'trials':len(rows),'accepted':sum(x['goal'] is not None for x in rows),
             'rejected':sum(x['goal'] is None for x in rows),'results':rows,
             'note':'Not independently reviewed; acceptance is not factual correctness.'}
    (out/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False)+'\n')


if __name__=='__main__':main()
