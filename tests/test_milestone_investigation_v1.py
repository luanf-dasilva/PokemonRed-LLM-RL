import unittest
from pathlib import Path
import json
from unittest.mock import Mock, patch

from pokemon_game.milestone_executive_v1 import (LLMOnlyFixedSelector, MilestoneTracker,
    allowed_targets, compile_milestone_response)
from pokemon_game.trainer_verification_v1 import (classify_trainer, TRAINER_EVENTS,
    CUR_OPPONENT, TRAINER_NO, event_set)
from pokemon_game.state_encoder import load_lookups, MAP_ID
from pokemon_game.milestone_analysis_v1 import confirmed_battles, location_summary


def state(map_id=0,x=0,events=(),badge=0,hp=1.0,parcel=False):
    return {'map_id':map_id,'x':x,'y':0,'badge_mask':badge,'badges':badge.bit_count(),
            'completed_events':list(events),'has_oaks_parcel':parcel,
            'delivered_oaks_parcel':'EVENT_OAK_GOT_PARCEL' in events,'hp_fraction':hp}


class Tests(unittest.TestCase):
    def test_inherited_and_new_badge_and_location_milestones(self):
        early=('EVENT_GOT_STARTER','EVENT_GOT_OAKS_PARCEL','EVENT_OAK_GOT_PARCEL','EVENT_GOT_POKEDEX')
        first=state(2,events=early);t=MilestoneTracker(first)
        self.assertEqual(t.objective(first)['id'],'boulder')
        self.assertIn('pokedex',t.inherited);self.assertNotIn('boulder',t.inherited)
        brock=state(54,events=early+('EVENT_BEAT_BROCK',),badge=1)
        self.assertEqual(t.observe(brock)['id'],'entered_mt_moon');self.assertEqual(t.new,{'boulder'})
        moon=state(59,events=early+('EVENT_BEAT_BROCK',),badge=1)
        self.assertEqual(t.observe(moon)['id'],'cleared_mt_moon')
        west=state(15,x=18,events=early+('EVENT_BEAT_BROCK',),badge=1)
        self.assertEqual(t.observe(west)['id'],'cleared_mt_moon')
        east=state(15,x=24,events=early+('EVENT_BEAT_BROCK',),badge=1)
        self.assertEqual(t.observe(east)['id'],'reached_cerulean')

    def test_event_without_badge_does_not_finish_brock(self):
        e=('EVENT_GOT_STARTER','EVENT_GOT_OAKS_PARCEL','EVENT_OAK_GOT_PARCEL','EVENT_GOT_POKEDEX','EVENT_BEAT_BROCK')
        s=state(54,events=e,badge=0);self.assertEqual(MilestoneTracker(s).objective(s)['id'],'boulder')
        self.assertEqual(allowed_targets(s,{'id':'boulder'})[1],[])

    def test_completed_early_targets_disallowed_but_low_hp_healing_allowed(self):
        e=('EVENT_GOT_STARTER','EVENT_GOT_OAKS_PARCEL','EVENT_OAK_GOT_PARCEL','EVENT_GOT_POKEDEX','EVENT_BEAT_BROCK')
        s=state(14,events=e,badge=1);obj=MilestoneTracker(s).objective(s)
        maps,_=allowed_targets(s,obj);self.assertNotIn(54,maps);self.assertNotIn(40,maps)
        s['hp_fraction']=.2;self.assertIn(58,allowed_targets(s,obj)[0])

    def test_empty_evidence_and_strict_goal_validation(self):
        e=('EVENT_GOT_STARTER','EVENT_GOT_OAKS_PARCEL','EVENT_OAK_GOT_PARCEL','EVENT_GOT_POKEDEX','EVENT_BEAT_BROCK')
        s=state(14,events=e,badge=1);obj=MilestoneTracker(s).objective(s)
        raw={'kind':'reach_map','map_id':59,'event':None,'reason':'Travel east','evidence':[]}
        self.assertEqual(compile_milestone_response(raw,s,obj),{'kind':'reach_map','map_id':59})
        with self.assertRaises(ValueError):compile_milestone_response({**raw,'evidence':['fake']},s,obj)
        with self.assertRaises(ValueError):compile_milestone_response({**raw,'map_id':54},s,obj)
        with self.assertRaises(ValueError):compile_milestone_response({**raw,'map_id':True},s,obj)
        with self.assertRaises(ValueError):compile_milestone_response({**raw,'extra':1},s,obj)

    def test_citation_only_l2_allows_empty_list_and_preserves_goal_checks(self):
        selector=LLMOnlyFixedSelector('Obtain the Boulder Badge')
        s=state(1,events=('EVENT_GOT_STARTER','EVENT_GOT_OAKS_PARCEL','EVENT_OAK_GOT_PARCEL'),badge=0)
        s.update({'has_starter':True})
        raw={'kind':'reach_map','map_id':2,'event':None,'reason':'Go to Pewter','evidence':[]}
        response=Mock();response.json.return_value={'message':{'content':json.dumps(raw)}}
        with patch('pokemon_game.strict_citation_executive_v2.requests.post',return_value=response) as request:
            self.assertEqual(selector(s,'test'),{'kind':'reach_map','map_id':2})
            self.assertEqual(request.call_args.kwargs['json']['format']['properties']['evidence']['maxItems'],0)
            response.json.return_value={'message':{'content':json.dumps({**raw,'evidence':['invented']})}}
            with self.assertRaises(ValueError):selector(s,'test')
            response.json.return_value={'message':{'content':json.dumps({**raw,'map_id':1})}}
            with self.assertRaises(ValueError):selector(s,'test')

    def test_trainer_verification_requires_identity_new_flag_and_stability(self):
        self.assertEqual(TRAINER_EVENTS[(54,234,1)],'EVENT_BEAT_BROCK')
        row={'mapped_event':'EVENT_BEAT_BROCK','event_before':False,'event_after':True,
             'same_map':True,'stable_samples':2,'party_alive':True,'battle_flag':0,
             'experience_gained':200,'opponent_progression':2}
        self.assertEqual(classify_trainer(row),'verified_victory')
        for k,value in [('mapped_event',None),('event_before',True),('event_after',False),
                        ('same_map',False),('stable_samples',1),('party_alive',False),('battle_flag',255)]:
            self.assertEqual(classify_trainer({**row,k:value}),'ended_unverified')
        self.assertEqual(classify_trainer({**row,'event_after':False,'experience_gained':1000}), 'ended_unverified')

    def test_late_trainer_confirmation_replaces_unverified_only_after_confirmation(self):
        rows=[{'condition':'milestone','battle_outcomes':[{'step':5,'id':1,'mode':'trainer',
               'outcome':'ended_unverified'},{'step':7,'outcome':'unsupported_battle_state'}],
               'trainer_verifications':[{'step':10,'battle_id':1,'classification':'verified_victory'}]}]
        early=confirmed_battles(rows,9)['milestone'];later=confirmed_battles(rows,10)['milestone']
        self.assertEqual(early['trainer:ended_unverified'],1)
        self.assertEqual(later['trainer:verified_victory'],1)
        self.assertNotIn('trainer:ended_unverified',later)
        self.assertEqual(later['unknown:unsupported_battle_state'],1)

    def test_location_summary_excludes_initial_and_respects_horizon(self):
        base={'state_id':'a','mode':'deterministic','seed':0,'initial_state':{'map_id':0}}
        null={**base,'condition':'null','states':[{'map_id':0},{'map_id':1},{'map_id':2}]}
        guided={**base,'condition':'milestone','states':[{'map_id':0},{'map_id':12},{'map_id':2}]}
        result=location_summary([null,guided],2)
        self.assertEqual(dict(result['null']['observed_map_counts']),{1:1})
        self.assertEqual(result['milestone']['pairs'][0]['arm_only_map_ids'],[12])
        self.assertEqual(result['milestone']['pairs'][0]['null_only_map_ids'],[1])

    def test_real_route22_trainer_snapshot_has_mapped_identity(self):
        root=Path(__file__).resolve().parents[1];rom=root/'PokemonRed.gb'
        snap=root/'pokemon_game/data/strategic-battle-20261202/prepared-trainer-v2/trainer.state'
        if not rom.exists() or not snap.exists():self.skipTest('ROM and captured trainer state required')
        from pyboy import PyBoy
        p=PyBoy(str(rom),window='null')
        try:
            with snap.open('rb') as f:p.load_state(f)
            identity=(p.memory[MAP_ID],p.memory[CUR_OPPONENT],p.memory[TRAINER_NO])
            name=TRAINER_EVENTS[identity]
            self.assertEqual(name,'EVENT_BEAT_ROUTE22_RIVAL_1ST_BATTLE')
            self.assertFalse(event_set(p.memory,load_lookups(root/'pokemon_rag/data/pret-pokered/processed/lookups.json'),name))
        finally:p.stop(save=False)


if __name__=='__main__':unittest.main()
