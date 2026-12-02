"""Compare three navigation retrieval variants on a labelled development set."""
import argparse
import hashlib
import json
from pathlib import Path
import time

from pokemon_rag.retrieval_experiments import retrieve_context

MODES=('top4','multi','metadata_nav')


def evaluate(cases, retriever, k=4):
    if not cases or type(k) is not int or k<1:raise ValueError('Cases and positive k required')
    rows=[]
    for case in cases:
        relevant=set(case['relevant_record_ids'])
        if not relevant:raise ValueError('Each case requires record-level labels')
        for mode in MODES:
            started=time.perf_counter();docs=retrieve_context(retriever,case['state'],case['objective'],mode)
            elapsed=time.perf_counter()-started;selected=docs[:k]
            rank=next((i for i,doc in enumerate(selected,1) if doc.get('record_id') in relevant),None)
            rows.append({'id':case['id'],'mode':mode,'rank':rank,'seconds':elapsed,
                'returned':len(docs),'documents':[{key:doc.get(key) for key in
                    ('id','record_id','section','category','score','source')} for doc in docs]})
    summary={}
    for mode in MODES:
        subset=[row for row in rows if row['mode']==mode]
        summary[mode]={'queries':len(subset),'hits':sum(row['rank'] is not None for row in subset),
            'hit_rate_at_k':sum(row['rank'] is not None for row in subset)/len(subset),
            'mrr_at_k':sum(1/row['rank'] if row['rank'] else 0 for row in subset)/len(subset),
            'mean_retrieval_seconds':sum(row['seconds'] for row in subset)/len(subset)}
    return {'k':k,'summary':summary,'results':rows}


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--index',type=Path,required=True);p.add_argument('--cases',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('-k',type=int,default=4)
    args=p.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    from pokemon_rag.retriever import PokemonRetriever
    cases=json.loads(args.cases.read_text());retriever=PokemonRetriever(args.index)
    report=evaluate(cases,retriever,args.k)
    report.update({'cases_sha256':sha(args.cases),'index_sha256':{x:sha(args.index/x) for x in
        ('chunks.json','pokemon.index','index_metadata.json')},'source_sha256':{x:sha(x) for x in
        ('pokemon_rag/evaluate_navigation_metadata.py','pokemon_rag/retrieval_experiments.py','pokemon_rag/retriever.py','pokemon_rag/planner.py')},
        'limitations':['Development labels are manually selected and not independently reviewed or exhaustive.',
          'Multi-query returns up to eight passages; all methods are scored at the same cutoff.',
          'A category filter excludes valid combat content and is not a general-purpose retriever.',
          'Retrieval scores do not evaluate factual accuracy, executive quality or gameplay.',
          'Timing excludes model and index loading and is not a controlled hardware benchmark.']})
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x') as f:json.dump(report,f,indent=2,ensure_ascii=False);f.write('\n')
    print(json.dumps(report['summary'],indent=2))


if __name__=='__main__':main()
