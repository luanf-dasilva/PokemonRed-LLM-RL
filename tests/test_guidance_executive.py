import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock,patch

from pokemon_game.guidance_executive import ExecutiveAbstained, LlmGoalSelector
from pokemon_game.executive_goals import ExecutiveGoalWrapper
from test_executive_goals import FakeGame, flags, state


def response(evidence):
    return {'schema_valid':True,'citation_ids_valid':True,'evidence_present':bool(evidence),
            'goal':{'goal_type':'REACH_LOCATION','target':'VIRIDIAN_CITY','evidence':evidence}}


class GuidanceSelectorTests(unittest.TestCase):
    def setUp(self):
        self.state={'location':'Pallet Town','map_id':0}
        self.lookups={'maps':{'VIRIDIAN_CITY':{'id':1}}}

    def test_llm_only_compiles_and_records_result(self):
        executive=Mock();executive.generate.return_value=response([])
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'trace.jsonl'
            select=LlmGoalSelector(executive,self.lookups,'Obtain Boulder Badge',trace_path=path)
            self.assertEqual(select(self.state,'episode_start'),{'kind':'reach_map','map_id':1})
            self.assertEqual(executive.generate.call_args.args[-1],[])
            self.assertTrue(json.loads(path.read_text())['accepted'])

    @patch('pokemon_game.guidance_executive.retrieve_context')
    def test_rag_requires_citations_and_preserves_sources(self,retrieve):
        docs=[{'id':'chunk_1','section':'walkthrough','text':'facts'}];retrieve.return_value=docs
        executive=Mock();executive.generate.return_value=response(['chunk_1'])
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'trace.jsonl'
            select=LlmGoalSelector(executive,self.lookups,'Obtain Boulder Badge',retriever=object(),trace_path=path)
            self.assertEqual(select(self.state,'goal_completed')['map_id'],1)
            self.assertEqual(json.loads(path.read_text())['documents'],docs)
            self.assertEqual(retrieve.call_args.args[-1],'top4')
            executive.generate.return_value=response([])
            with self.assertRaisesRegex(ValueError,'lacks evidence'):select(self.state,'goal_timeout')
            self.assertFalse(json.loads(path.read_text().splitlines()[-1])['accepted'])

    def test_invalid_and_unsupported_responses_never_fall_back(self):
        executive=Mock();select=LlmGoalSelector(executive,self.lookups,'Boulder Badge')
        executive.generate.return_value={'schema_valid':False}
        with self.assertRaisesRegex(ValueError,'Invalid structured'):select(self.state,'episode_start')
        executive.generate.return_value={**response([]),'goal':{'goal_type':'HEAL','target':'PARTY'}}
        with self.assertRaisesRegex(ValueError,'Unsupported'):select(self.state,'episode_start')
        executive.generate.return_value={**response([]),'goal':{'goal_type':'INSUFFICIENT_CONTEXT','reason':'uncertain'}}
        with self.assertRaisesRegex(ExecutiveAbstained,'uncertain'):select(self.state,'episode_start')

    def test_llm_goal_is_consumed_completed_and_replanned(self):
        lookup={'maps':{'VIRIDIAN_CITY':{'id':1},'PEWTER_CITY':{'id':2}}}
        executive=Mock()
        executive.generate.side_effect=[response([]),{**response([]),
            'goal':{'goal_type':'REACH_LOCATION','target':'PEWTER_CITY','evidence':[]}}]
        selector=LlmGoalSelector(executive,lookup,'Boulder Badge')
        env=ExecutiveGoalWrapper(FakeGame(),flags(),selector,state_reader=state)
        _,info=env.reset();self.assertEqual(info['executive']['goal']['map_id'],1)
        _,_,_,_,info=env.step(1)
        self.assertTrue(info['executive_goal_completed'])
        self.assertEqual(info['executive']['reason'],'goal_completed')
        self.assertEqual(info['executive']['goal']['map_id'],2)
        self.assertEqual(executive.generate.call_count,2)


if __name__=='__main__':unittest.main()
