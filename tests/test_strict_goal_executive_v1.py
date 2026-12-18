import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock,patch

from pydantic import ValidationError
from pokemon_game.strict_goal_executive_v1 import StrictExecutiveResponse, StrictGoalSelector, available_events, available_maps, compile_response


def response(kind='reach_map',map_id=42,event=None,evidence=None):
    return {'kind':kind,'map_id':map_id,'event':event,'reason':'next step','evidence':evidence or []}


class StrictGoalTests(unittest.TestCase):
    def setUp(self):self.state={'map_id':1,'completed_events':[]}

    def test_map_and_event_compile_and_already_completed_rejected(self):
        self.assertEqual(compile_response(response(),self.state),{'kind':'reach_map','map_id':42})
        self.assertEqual(compile_response(response('event',None,'EVENT_OAK_GOT_PARCEL'),
                         {'map_id':40,'completed_events':[],'has_oaks_parcel':True}),
                         {'kind':'event','event':'EVENT_OAK_GOT_PARCEL'})
        with self.assertRaisesRegex(ValueError,'already complete'):
            compile_response(response(map_id=1),self.state)
        with self.assertRaisesRegex(ValueError,'already complete'):
            compile_response(response('event',None,'EVENT_OAK_GOT_PARCEL'),
                             {'map_id':1,'completed_events':['EVENT_OAK_GOT_PARCEL']})

    def test_invalid_and_freeform_targets_are_rejected(self):
        for payload in (response(map_id=999),response(map_id=True),response('event',None,"deliver parcel"),
                        response('event',42,'EVENT_GOT_STARTER'),{**response(),'extra':1}):
            with self.subTest(payload=payload),self.assertRaises((ValueError,ValidationError)):
                compile_response(payload,self.state)
        self.assertIsNone(compile_response(response('abstain',None,None),self.state))

    def test_early_brock_and_parcel_without_item_are_rejected(self):
        with self.assertRaisesRegex(ValueError,'different map'):
            compile_response(response('event',None,'EVENT_BEAT_BROCK'),self.state)
        with self.assertRaisesRegex(ValueError,'prerequisites'):
            compile_response(response('event',None,'EVENT_OAK_GOT_PARCEL'),
                             {'map_id':40,'completed_events':[],'has_oaks_parcel':False})

    def test_dynamic_vocabulary_excludes_complete_and_story_blocked_options(self):
        state={'map_id':1,'completed_events':['EVENT_GOT_STARTER'],
               'has_starter':True,'has_oaks_parcel':False,'delivered_oaks_parcel':False}
        self.assertEqual(available_events(state),[])
        self.assertNotIn(1,available_maps(state));self.assertNotIn(54,available_maps(state))
        self.assertIn(42,available_maps(state))
        with self.assertRaisesRegex(ValueError,'prerequisite'):
            compile_response(response(map_id=54),state)

    def test_retrieval_requires_real_document_not_memory_id(self):
        docs=[{'id':'chunk_1','text':'x'},{'id':'memory_1','text':'y'}]
        with self.assertRaisesRegex(ValueError,'Retrieved evidence required'):
            compile_response(response(evidence=['memory_1']),self.state,docs,require_retrieved_evidence=True)
        with self.assertRaisesRegex(ValueError,'Unknown evidence'):
            compile_response(response(evidence=['bogus']),self.state,docs)
        self.assertEqual(compile_response(response(evidence=['chunk_1']),self.state,docs,
                         require_retrieved_evidence=True),{'kind':'reach_map','map_id':42})

    def test_rejection_is_logged_with_original_response(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'plans.jsonl';client=StrictGoalSelector('Boulder Badge',trace_path=path)
            fake=Mock();fake.json.return_value={'message':{'content':json.dumps(response(map_id=1))}}
            with patch('pokemon_game.strict_goal_executive_v1.requests.post',return_value=fake):
                with self.assertRaisesRegex(ValueError,'already complete'):client(self.state,'episode_start')
            row=json.loads(path.read_text());self.assertFalse(row['accepted']);self.assertIn('already complete',row['error'])
            self.assertIn('raw',row);self.assertEqual(row['trigger'],'episode_start')

    def test_schema_masks_event_kind_when_no_event_is_actionable(self):
        client=StrictGoalSelector('Boulder Badge');fake=Mock()
        fake.json.return_value={'message':{'content':json.dumps(response())}}
        with patch('pokemon_game.strict_goal_executive_v1.requests.post',return_value=fake) as post:
            self.assertEqual(client(self.state,'episode_start'),{'kind':'reach_map','map_id':42})
        self.assertNotIn('event',post.call_args.kwargs['json']['format']['properties']['kind']['enum'])

    def test_schema_constrains_ids_before_generation(self):
        schema=StrictExecutiveResponse.model_json_schema()
        self.assertIn('enum',schema['properties']['kind'])
        self.assertFalse(schema['additionalProperties'])


if __name__=='__main__':unittest.main()
