"""Small unreviewed live test of the opt-in citation-constrained executive."""
import argparse
import json
from pathlib import Path

import requests

from pokemon_game.goal_resolver import resolve_goal
from pokemon_game.state_encoder import load_lookups
from pokemon_game.strict_citation_executive_v2 import StrictCitationSelector
from pokemon_rag.controlled_knowledge import sha
from pokemon_rag.planner import MODEL
from pokemon_rag.retrieval_experiments import retrieve_context

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--cases',type=Path,default=ROOT/'research/controlled_experiments/llm-guidance-draft-cases.json')
    p.add_argument('--index',type=Path,default=ROOT/'pokemon_rag/data/canonical-red-v1');a=p.parse_args()
    cases_path=a.cases.resolve(strict=True);index=a.index.resolve(strict=True)
    cases=[x for x in json.loads(cases_path.read_text()) if x['id'] in ('P02','P03')]
    if len(cases)!=2:raise ValueError('Expected both draft cases')
    tags=requests.get('http://127.0.0.1:11434/api/tags',timeout=10);tags.raise_for_status()
    model=next((m for m in tags.json().get('models',[]) if m.get('name')==MODEL),None)
    if not model or not model.get('digest'):raise ValueError('Executive unavailable')
    from pokemon_rag.retriever import PokemonRetriever
    retriever=PokemonRetriever(index);lookups=load_lookups(ROOT/'pokemon_rag/data/pret-pokered/processed/lookups.json')
    output=a.output.resolve();output.mkdir(parents=True,exist_ok=False)
    protocol={'version':'citation-pilot-v2','cases_sha256':sha(cases_path),'model':model,
        'index_sha256':{n:sha(index/n) for n in ('chunks.json','pokemon.index','index_metadata.json')},
        'source_sha256':{n:sha(ROOT/n) for n in ('pokemon_rag/citation_pilot_v2.py',
            'pokemon_game/strict_citation_executive_v2.py','pokemon_game/strict_goal_executive_v1.py',
            'pokemon_rag/retriever.py','pokemon_rag/retrieval_experiments.py')},
        'limitations':['Two synthetic draft states only; no independent factual review or gameplay.',
            'Citation-ID validity does not establish factual support or goal reachability.']}
    (output/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n');rows=[]
    for case in cases:
        state=dict(case['state']);state['map_id']=resolve_goal({'goal_type':'REACH_LOCATION','target':state['location']},lookups)
        state['completed_events']=[name for field,name in [('has_starter','EVENT_GOT_STARTER'),
            ('has_oaks_parcel','EVENT_GOT_OAKS_PARCEL'),('delivered_oaks_parcel','EVENT_OAK_GOT_PARCEL')] if state[field]]
        selector=StrictCitationSelector(case['objective'],model=MODEL,
            documents_for=lambda s,o:retrieve_context(retriever,s,o,'top4'),
            require_retrieved_evidence=True,trace_path=output/'plans.jsonl')
        try:goal=selector(state,'pilot');error=None
        except Exception as exc:goal=None;error=f'{type(exc).__name__}: {exc}'
        rows.append({'case_id':case['id'],'goal':goal,'error':error})
        print(json.dumps(rows[-1]),flush=True)
    (output/'summary.json').write_text(json.dumps({'results':rows,'accepted':sum(x['goal'] is not None for x in rows),
        'note':'Unreviewed pilot; accepted citations are not evidence of factual correctness.'},indent=2)+'\n')


if __name__=='__main__':main()
