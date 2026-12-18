"""Separate, deterministic story progress and milestone-aware LLM executive.

Predicates use verified cartridge event flags, badge bits, and explicitly named
locations.  This is an evaluation component, not part of the running L2 job.
"""
import json
from pathlib import Path
import time

import requests

from pokemon_game.executive_goals import goal_completed, validate_goal
from pokemon_game.state_encoder import BADGES, EVENT_FLAGS, encode_state
from pokemon_game.strict_goal_executive_v1 import StrictExecutiveResponse
from pokemon_game.strict_citation_executive_v2 import StrictCitationSelector

MOON = frozenset((59, 60, 61))
CERULEAN = frozenset((3, 62, 63, 64, 65, 67, 69, 230))
NAMES = {0:'PALLET_TOWN', 1:'VIRIDIAN_CITY', 2:'PEWTER_CITY', 3:'CERULEAN_CITY',
         12:'ROUTE_1', 13:'ROUTE_2', 14:'ROUTE_3', 15:'ROUTE_4', 37:'REDS_HOUSE_1F',
         38:'REDS_HOUSE_2F', 40:'OAKS_LAB', 41:'VIRIDIAN_POKECENTER', 42:'VIRIDIAN_MART',
         47:'VIRIDIAN_FOREST_NORTH_GATE', 50:'VIRIDIAN_FOREST_SOUTH_GATE',
         51:'VIRIDIAN_FOREST', 54:'PEWTER_GYM', 58:'PEWTER_POKECENTER',
         59:'MT_MOON_1F', 60:'MT_MOON_B1F', 61:'MT_MOON_B2F', 64:'CERULEAN_POKECENTER',
         65:'CERULEAN_GYM', 68:'MT_MOON_POKECENTER'}


def read_state(memory, lookups):
    state = encode_state(memory, lookups)
    state['badge_mask'] = int(memory[BADGES])
    for name in ('EVENT_BEAT_MISTY',):
        bit = lookups['events'][name]['id']
        if memory[EVENT_FLAGS + bit // 8] & (1 << (bit % 8)):
            state['completed_events'].append(name)
    return state


def current_milestones(state):
    events = set(state['completed_events'])
    badge = state['badge_mask']
    map_id, x = state['map_id'], state['x']
    after_cave = map_id in CERULEAN or (map_id == 15 and x >= 24)
    return {'starter': 'EVENT_GOT_STARTER' in events,
            'parcel_obtained': 'EVENT_GOT_OAKS_PARCEL' in events or state['has_oaks_parcel'],
            'parcel_delivered': state['delivered_oaks_parcel'],
            'pokedex': 'EVENT_GOT_POKEDEX' in events,
            'boulder': 'EVENT_BEAT_BROCK' in events and bool(badge & 1),
            'entered_mt_moon': map_id in MOON or after_cave,
            'cleared_mt_moon': after_cave,
            'reached_cerulean': map_id in CERULEAN,
            'cascade': 'EVENT_BEAT_MISTY' in events and bool(badge & 2)}


class MilestoneTracker:
    def __init__(self, state):
        self.inherited = {k for k,v in current_milestones(state).items() if v}
        self.achieved = set(self.inherited)
        self.new = set()

    def observe(self, state):
        for name, done in current_milestones(state).items():
            if done and name not in self.achieved:
                self.achieved.add(name); self.new.add(name)
        return self.objective(state)

    def objective(self, state):
        # The earlier event flags are game-persistent; visited locations are
        # retained in this episode's tracker once actually observed.
        for name, text in (
            ('starter','Obtain the starter Pokémon from Professor Oak.'),
            ('parcel_obtained','Obtain Oak’s Parcel from the Viridian Poké Mart.'),
            ('parcel_delivered','Deliver Oak’s Parcel to Professor Oak.'),
            ('pokedex','Receive the Pokédex from Professor Oak.'),
            ('boulder','Defeat Brock and obtain the Boulder Badge.'),
            ('entered_mt_moon','Travel east from Pewter and enter Mt. Moon.'),
            ('cleared_mt_moon','Traverse Mt. Moon and reach its eastern Route 4 exit.'),
            ('reached_cerulean','Travel east to Cerulean City.'),
            ('cascade','Defeat Misty and obtain the Cascade Badge.'),
        ):
            if name not in self.achieved:
                return {'id':name, 'text':text}
        return {'id':'beyond_scope','text':'No further reviewed milestone is available; abstain.'}


def allowed_targets(state, objective):
    """Conservative progression masks, plus low-HP healing exceptions.

    These are not shortest-path or reachability proofs. Event goals are only
    allowed at their verified local interaction map, and completed events fail.
    """
    stage = objective['id']; m = state['map_id']
    maps = {
        'starter': ({37,0,40} if m == 38 else {0,40} if m == 37 else {40}),
        'parcel_obtained': ({12,1,42} if m == 0 else {1,42} if m == 12 else {42}),
        'parcel_delivered': ({1,12,0,40} if m == 42 else {12,0,40} if m == 1 else
                             {0,40} if m == 12 else {40}),
        'pokedex': ({1,12,0,40} if m == 42 else {12,0,40} if m == 1 else
                    {0,40} if m == 12 else {40}),
        'boulder': ({13,50,51,47,2,54} if m == 1 else {50,51,47,2,54} if m == 13 else
                    {51,47,2,54} if m == 50 else {47,2,54} if m == 51 else
                    {2,54} if m == 47 else {54}),
        'entered_mt_moon': {14,15,59},
        'cleared_mt_moon': ({60,61} if m==59 else {59,61} if m==60 else {60,15}),
        'reached_cerulean': {3,15},
        'cascade': {3,65},
        'beyond_scope': set(),
    }[stage].copy()
    hp = state.get('hp_fraction')
    if isinstance(hp,(float,int)) and hp < .5:
        if m in {0,1,12,13,41,42,50,51}: maps.add(41)
        elif m in {2,13,14,47,54,58}: maps.add(58)
        elif m in {15,59,60,61,68}: maps.add(68)
        elif m in CERULEAN: maps.add(64)
    maps.discard(m)
    events = {'starter':('EVENT_GOT_STARTER',40), 'parcel_obtained':('EVENT_GOT_OAKS_PARCEL',42),
              'parcel_delivered':('EVENT_OAK_GOT_PARCEL',40), 'pokedex':('EVENT_GOT_POKEDEX',40),
              'boulder':('EVENT_BEAT_BROCK',54)}
    event = events.get(stage)
    available_events = [event[0]] if event and m==event[1] and event[0] not in state['completed_events'] else []
    return sorted(maps), available_events


def compile_milestone_response(raw, state, objective):
    """Strict goal validation, including the empty LLM-only evidence list."""
    # The original schema has a narrow Literal map vocabulary; use its other
    # strict checks after validating the expanded map against our fixed list.
    if not isinstance(raw,dict) or set(raw)!={'kind','map_id','event','reason','evidence'}:
        raise ValueError('Invalid response fields')
    if raw['evidence'] != []:
        raise ValueError('LLM-only responses must not cite external evidence')
    maps, events = allowed_targets(state,objective)
    if not isinstance(raw['reason'],str) or not raw['reason'].strip():
        raise ValueError('A reason is required')
    if raw['kind']=='abstain':
        if raw['map_id'] is not None or raw['event'] is not None: raise ValueError('Invalid abstention')
        return None
    if raw['kind']=='reach_map':
        if type(raw['map_id']) is not int or raw['map_id'] not in maps or raw['event'] is not None:
            raise ValueError('Map is not permitted for the current milestone')
        goal={'kind':'reach_map','map_id':raw['map_id']}
    elif raw['kind']=='event':
        if raw['map_id'] is not None or raw['event'] not in events:
            raise ValueError('Event is not locally actionable for the current milestone')
        goal={'kind':'event','event':raw['event']}
    else:
        raise ValueError('Unknown goal kind')
    goal=validate_goal(goal)
    if goal_completed(goal,state,False):raise ValueError('Goal is already complete')
    return goal


class MilestoneSelector:
    def __init__(self, tracker, *, model='qwen3.5:4b-q4_K_M', url='http://127.0.0.1:11434/api/chat',
                 timeout=180, trace_path=None):
        self.tracker,self.model,self.url,self.timeout=tracker,model,url,timeout
        self.trace_path=Path(trace_path) if trace_path else None

    def __call__(self,state,reason):
        begin=time.perf_counter();objective=self.tracker.observe(state);maps,events=allowed_targets(state,objective)
        row={'state':state,'trigger':reason,'objective':objective,'allowed_maps':maps,'allowed_events':events}
        try:
            schema=StrictExecutiveResponse.model_json_schema()
            schema['properties']['kind']['enum']=['reach_map','abstain']+(['event'] if events else [])
            schema['properties']['map_id']={'anyOf':[{'type':'integer','enum':maps},{'type':'null'}]}
            schema['properties']['event']=({'anyOf':[{'type':'string','enum':events},{'type':'null'}]}
                                           if events else {'type':'null'})
            schema['properties']['evidence']={'type':'array','items':{'type':'string'},'maxItems':0}
            prompt={'state':state,'objective':objective,'available_maps':{i:NAMES[i] for i in maps},
                    'available_events':events,'external_evidence':[]}
            system=('Select one next supported game objective for the current milestone. '
                    'Return empty evidence: there are no external documents. Do not invent IDs. '
                    'Choose abstain if uncertain. Only revisit earlier locations when permitted.')
            payload={'model':self.model,'messages':[{'role':'system','content':system},
                {'role':'user','content':json.dumps(prompt,ensure_ascii=False)}], 'format':schema,
                'stream':False,'think':False,'options':{'temperature':0}}
            response=requests.post(self.url,json=payload,timeout=self.timeout);response.raise_for_status()
            row['raw']=response.json()['message']['content']
            goal=compile_milestone_response(json.loads(row['raw']),state,objective)
            if goal is None:raise ValueError('Executive abstained')
            row.update(accepted=True,goal=goal);return goal
        except Exception as exc:
            row.update(accepted=False,error=f'{type(exc).__name__}: {exc}');raise
        finally:
            row['wall_seconds']=time.perf_counter()-begin
            if self.trace_path:
                self.trace_path.parent.mkdir(parents=True,exist_ok=True)
                with self.trace_path.open('a') as f:f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')


class LLMOnlyFixedSelector(StrictCitationSelector):
    """Existing L2 goal validation with a constrained empty citation list.

    This is a separately selectable control; it never changes the frozen
    existing selector or permits invented IDs and invalid goals.
    """
    def __init__(self, objective, **kwargs):
        if 'documents_for' in kwargs or 'require_retrieved_evidence' in kwargs:
            raise ValueError('LLM-only selector does not accept external documents')
        super().__init__(objective,documents_for=None,require_retrieved_evidence=False,**kwargs)
