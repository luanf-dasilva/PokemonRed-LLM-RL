"""Opt-in strict executive with citations constrained to supplied IDs."""
import json
import time

import requests

from pokemon_game.strict_goal_executive_v1 import (MAP_NAMES, SYSTEM, StrictExecutiveResponse,
    StrictGoalSelector, available_events, available_maps, compile_response)


def citation_schema(schema,documents,require_retrieved_evidence):
    ids=[doc['id'] for doc in documents]
    if any(not isinstance(x,str) or not x for x in ids) or len(ids)!=len(set(ids)):
        raise ValueError('Document IDs must be nonempty and unique')
    allowed=[x for x in ids if not x.startswith('memory_')] if require_retrieved_evidence else ids
    if require_retrieved_evidence and not allowed:raise ValueError('Retrieved evidence required')
    field={'type':'array','items':{'type':'string','enum':allowed} if allowed else {'type':'string'},
           'maxItems':len(allowed)}
    schema['properties']['evidence']=field
    return schema


class StrictCitationSelector(StrictGoalSelector):
    """Generate with a fixed citation vocabulary; verify claims separately."""
    def __call__(self,state,reason):
        start=time.perf_counter();row={'state':state,'trigger':reason,'objective':self.objective}
        try:
            docs=list(self.documents_for(state,self.objective)) if self.documents_for else []
            maps=available_maps(state);events=available_events(state)
            prompt={'state':state,'objective':self.objective,'available_maps':{i:MAP_NAMES[i] for i in maps},
                    'available_events':events,'context':[{'id':d['id'],'section':d.get('section'),'text':d['text']} for d in docs]}
            schema=StrictExecutiveResponse.model_json_schema()
            schema['properties']['kind']['enum']=['reach_map','abstain']+(['event'] if events else [])
            schema['properties']['map_id']={'anyOf':[{'type':'integer','enum':maps},{'type':'null'}]}
            schema['properties']['event']=({'anyOf':[{'type':'string','enum':events},{'type':'null'}]} if events else {'type':'null'})
            schema=citation_schema(schema,docs,self.require_retrieved_evidence)
            payload={'model':self.model,'messages':[{'role':'system','content':SYSTEM},
                {'role':'user','content':json.dumps(prompt,ensure_ascii=False)}],
                'format':schema,'stream':False,'think':False,'options':{'temperature':0}}
            response=requests.post(self.url,json=payload,timeout=self.timeout);response.raise_for_status()
            raw=response.json()['message']['content'];row['raw']=raw;row['documents']=docs
            parsed=StrictExecutiveResponse.model_validate_json(raw)
            allowed=set(schema['properties']['evidence']['items'].get('enum',[]))
            if any(x not in allowed for x in parsed.evidence):raise ValueError('Citation is outside constrained vocabulary')
            goal=compile_response(parsed.model_dump(),state,docs,require_retrieved_evidence=self.require_retrieved_evidence)
            row['accepted']=goal is not None;row['goal']=goal
            if goal is None:raise ValueError('Executive abstained')
            return goal
        except Exception as exc:
            row.update(accepted=False,error=f'{type(exc).__name__}: {exc}');raise
        finally:
            row['wall_seconds']=time.perf_counter()-start
            if self.trace_path is not None:
                self.trace_path.parent.mkdir(parents=True,exist_ok=True)
                with self.trace_path.open('a',encoding='utf-8') as f:f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
