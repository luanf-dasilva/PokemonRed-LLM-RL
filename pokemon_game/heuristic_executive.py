"""Small, explicit early-game heuristic for paired executive evaluation.

This proposes goals; it does not execute or establish reachability of them.
Its event, healing and trainer goals are not supported by the existing
map-only PPO goal wrapper.
"""
from pokemon_rag.schemas import Goal


def heuristic_goal(state, objective):
    if not isinstance(state, dict) or not isinstance(objective, str) or not objective.strip():
        raise ValueError('State and a nonempty objective are required')
    for key in ('has_starter', 'has_oaks_parcel', 'delivered_oaks_parcel'):
        if type(state.get(key)) is not bool:
            raise ValueError(f'Heuristic requires boolean {key}')
    location=state.get('map_name') or state.get('location')
    if not isinstance(location,str) or not location.strip():
        raise ValueError('Heuristic requires a known location')
    place=location.upper().replace("'",'').replace(' ', '_')
    place={'PROFESSOR_OAKS_LAB':'OAKS_LAB','VIRIDIAN_POKÉ_MART':'VIRIDIAN_MART',
           'VIRIDIAN_POKE_MART':'VIRIDIAN_MART'}.get(place,place)

    def goal(kind,target,reason,completion):
        return Goal(goal_type=kind,target=target,target_value=None,reason=reason,
                    completion_condition=completion,evidence=[]).model_dump()
    def reach(target,reason):
        return goal('REACH_LOCATION',target,reason,f'Enter {target} outside battle')
    def event(target,reason):
        return goal('COMPLETE_EVENT',target,reason,f'{target} is set')
    def abstain(reason):
        return goal('INSUFFICIENT_CONTEXT','unknown',reason,'No goal selected')

    if 'boulder' not in objective.lower() or 'badge' not in objective.lower():
        return abstain('This heuristic is defined only for the Boulder Badge objective')
    if state.get('badges',0):
        return abstain('This baseline only covers the pre-Boulder-Badge route')
    hp=state.get('hp_fraction')
    if hp is not None and (isinstance(hp,bool) or not isinstance(hp,(int,float)) or not 0<=hp<=1):
        raise ValueError('Invalid party health fraction')
    if not state['has_starter']:
        if place=='OAKS_LAB':return event('EVENT_GOT_STARTER','Obtain a starter from Oak')
        if place in ('PALLET_TOWN','REDS_HOUSE_1F','REDS_HOUSE_2F'):
            return reach('OAKS_LAB','Meet Oak and obtain a starter')
        return abstain('Starter route from this location is not specified')
    if not state['delivered_oaks_parcel']:
        if state['has_oaks_parcel']:
            if place=='OAKS_LAB':return event('EVENT_OAK_GOT_PARCEL','Deliver the parcel to Oak')
            return reach('OAKS_LAB','Return Oak’s Parcel')
        if place=='VIRIDIAN_MART':return event('EVENT_GOT_OAKS_PARCEL','Obtain Oak’s Parcel')
        if place=='VIRIDIAN_CITY':return reach('VIRIDIAN_MART','Obtain Oak’s Parcel')
        if place in ('PALLET_TOWN','ROUTE_1','OAKS_LAB'):
            return reach('VIRIDIAN_CITY','Travel to the Poké Mart for Oak’s Parcel')
        return abstain('Parcel route from this location is not specified')
    if place=='PEWTER_CITY':
        return reach('PEWTER_POKECENTER','Heal the party') if hp is not None and hp<0.5 else reach('PEWTER_GYM','Prepare for Brock')
    if place=='PEWTER_POKECENTER' and hp is not None and hp<0.5:
        return goal('HEAL','PARTY','Heal before progressing','Restore party health')
    if place=='PEWTER_GYM':return goal('DEFEAT_TRAINER','BROCK','Challenge Brock','Defeat Brock')
    if place=='VIRIDIAN_FOREST':return reach('PEWTER_CITY','Continue toward Pewter')
    if place=='ROUTE_2':return reach('VIRIDIAN_FOREST','Continue north toward Pewter')
    if place=='VIRIDIAN_CITY':return reach('ROUTE_2','Continue north after the parcel')
    if place in ('PALLET_TOWN','ROUTE_1','OAKS_LAB','VIRIDIAN_MART'):
        return reach('VIRIDIAN_CITY','Continue toward Route 2')
    return abstain('This baseline has no rule for this location')
