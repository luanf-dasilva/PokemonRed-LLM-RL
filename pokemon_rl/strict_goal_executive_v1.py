"""Canonical, explicitly validated executive goals for a new experiment.

This module does not alter the frozen L0–L5 or oracle environments. A valid
identifier does not establish factual correctness or actual reachability.
"""
import json
from pathlib import Path
import time
from typing import Literal

from pydantic import BaseModel, ConfigDict, model_validator
import requests

from pokemon_game.executive_goals import goal_completed, validate_goal

MAP_NAMES={0:'PALLET_TOWN',1:'VIRIDIAN_CITY',2:'PEWTER_CITY',12:'ROUTE_1',13:'ROUTE_2',33:'ROUTE_22',
           37:'REDS_HOUSE_1F',38:'REDS_HOUSE_2F',40:'OAKS_LAB',41:'VIRIDIAN_POKECENTER',
           42:'VIRIDIAN_MART',47:'VIRIDIAN_FOREST_NORTH_GATE',50:'VIRIDIAN_FOREST_SOUTH_GATE',
           51:'VIRIDIAN_FOREST',54:'PEWTER_GYM',58:'PEWTER_POKECENTER'}
EVENTS=('EVENT_GOT_STARTER','EVENT_GOT_OAKS_PARCEL','EVENT_OAK_GOT_PARCEL','EVENT_GOT_POKEDEX','EVENT_BEAT_BROCK')
EVENT_PREREQUISITES={
    'EVENT_GOT_STARTER':(40,()), 'EVENT_GOT_OAKS_PARCEL':(42,('has_starter',)),
    'EVENT_OAK_GOT_PARCEL':(40,('has_oaks_parcel',)),
    'EVENT_GOT_POKEDEX':(40,('delivered_oaks_parcel',)),
    'EVENT_BEAT_BROCK':(54,('delivered_oaks_parcel',)),
}


def available_events(state):
    completed=state.get('completed_events')
    if not isinstance(completed,list):raise ValueError('Event state unavailable')
    return [event for event,(required_map,flags) in EVENT_PREREQUISITES.items()
            if event not in completed and state.get('map_id')==required_map
            and all(state.get(flag) is True for flag in flags)]


def available_maps(state):
    """Conservative early-story mask; not a proof of arbitrary reachability."""
    current=state.get('map_id')
    if type(current) is not int:raise ValueError('Map state unavailable')
    blocked=set()
    if state.get('delivered_oaks_parcel') is False and current in {0,1,12,33,37,38,40,41,42}:
        blocked={2,13,47,50,51,54,58}
    return [i for i in MAP_NAMES if i!=current and i not in blocked]


class StrictExecutiveResponse(BaseModel):
    model_config=ConfigDict(extra='forbid',strict=True)
    kind:Literal['reach_map','event','abstain']
    map_id:Literal[0,1,2,12,13,33,37,38,40,41,42,47,50,51,54,58] | None
    event:Literal['EVENT_GOT_STARTER','EVENT_GOT_OAKS_PARCEL','EVENT_OAK_GOT_PARCEL',
                  'EVENT_GOT_POKEDEX','EVENT_BEAT_BROCK'] | None
    reason:str
    evidence:list[str]

    @model_validator(mode='after')
    def validate_fields(self):
        if not self.reason.strip():raise ValueError('A reason is required')
        if self.kind=='reach_map' and (self.map_id is None or self.event is not None):raise ValueError('reach_map requires map_id and null event')
        if self.kind=='event' and (self.event is None or self.map_id is not None):raise ValueError('event requires event identifier and null map_id')
        if self.kind=='abstain' and (self.event is not None or self.map_id is not None):raise ValueError('abstain has no target')
        if len(set(self.evidence))!=len(self.evidence):raise ValueError('Duplicate evidence IDs')
        return self


def compile_response(raw,state,documents=(),*,require_retrieved_evidence=False):
    """Fail closed on bad IDs, absent required citations or already-done goals."""
    response=StrictExecutiveResponse.model_validate(raw)
    if response.kind=='abstain':return None
    doc_ids={doc['id'] for doc in documents}
    if any(e not in doc_ids for e in response.evidence):raise ValueError('Unknown evidence ID')
    if require_retrieved_evidence and not any(e in doc_ids and not e.startswith('memory_') for e in response.evidence):
        raise ValueError('Retrieved evidence required')
    goal=({'kind':'reach_map','map_id':response.map_id} if response.kind=='reach_map'
          else {'kind':'event','event':response.event})
    goal=validate_goal(goal)
    if goal_completed(goal,state,False):raise ValueError('Goal already complete')
    if goal['kind']=='reach_map' and goal['map_id'] not in available_maps(state):
        raise ValueError('Map blocked by current prerequisite or already complete')
    if goal['kind']=='event':
        # Conservative actionability gate: the event requires a specific local
        # interaction and an established prerequisite. Do not turn this into
        # a fabricated replacement goal if the executive asks for it too early.
        required_map,flags=EVENT_PREREQUISITES[goal['event']]
        if state.get('map_id')!=required_map:raise ValueError('Event requires interaction at a different map')
        if any(state.get(flag) is not True for flag in flags):raise ValueError('Event prerequisites not satisfied')
    return goal


SYSTEM=('Choose one next executable Pokemon Red objective. Use only the supplied canonical map IDs or '
        'event identifiers, or abstain. An event means perform an action that changes its flag, not merely '
        'visit a map. Do not propose an already complete goal. Memory answers are unverified. '
        'Return the required JSON fields; map_id and event must be null when not applicable. '
        'Cite provided document IDs if using evidence. Do not invent IDs or assume reachability.')


class StrictGoalSelector:
    """One local executive call per invocation, recording accepted and rejected plans."""
    def __init__(self,objective,*,model='qwen3.5:4b-q4_K_M',url='http://127.0.0.1:11434/api/chat',
                 documents_for=None,require_retrieved_evidence=False,trace_path=None,timeout=180):
        if not isinstance(objective,str) or not objective.strip():raise ValueError('Objective required')
        self.objective,self.model,self.url,self.documents_for=objective,model,url,documents_for
        self.require_retrieved_evidence=require_retrieved_evidence
        self.trace_path=Path(trace_path) if trace_path is not None else None;self.timeout=timeout

    def __call__(self,state,reason):
        start=time.perf_counter();row={'state':state,'trigger':reason,'objective':self.objective}
        try:
            docs=list(self.documents_for(state,self.objective)) if self.documents_for else []
            maps=available_maps(state);events=available_events(state)
            prompt={'state':state,'objective':self.objective,'available_maps':{i:MAP_NAMES[i] for i in maps},'available_events':events,
                    'context':[{'id':d['id'],'section':d.get('section'),'text':d['text']} for d in docs]}
            schema=StrictExecutiveResponse.model_json_schema()
            schema['properties']['kind']['enum']=['reach_map','abstain']+(['event'] if events else [])
            schema['properties']['map_id']={'anyOf':[{'type':'integer','enum':maps},{'type':'null'}]}
            schema['properties']['event']=({'anyOf':[{'type':'string','enum':events},{'type':'null'}]}
                                           if events else {'type':'null'})
            payload={'model':self.model,'messages':[{'role':'system','content':SYSTEM},
                {'role':'user','content':json.dumps(prompt,ensure_ascii=False)}],
                'format':schema,'stream':False,'think':False,
                'options':{'temperature':0}}
            response=requests.post(self.url,json=payload,timeout=self.timeout);response.raise_for_status()
            raw=response.json()['message']['content'];row['raw']=raw;row['documents']=docs
            parsed=StrictExecutiveResponse.model_validate_json(raw)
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
