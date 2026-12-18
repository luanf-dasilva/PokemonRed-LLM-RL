import json
import unittest
from unittest.mock import Mock,patch

from pokemon_game.strict_citation_executive_v2 import StrictCitationSelector,citation_schema
from pokemon_game.strict_goal_executive_v1 import StrictExecutiveResponse


class CitationTests(unittest.TestCase):
    def test_retrieval_schema_only_lists_real_documents(self):
        schema=citation_schema(StrictExecutiveResponse.model_json_schema(),
            [{'id':'chunk_1'},{'id':'chunk_2'},{'id':'memory_1'}],True)
        self.assertEqual(schema['properties']['evidence']['items']['enum'],['chunk_1','chunk_2'])
        self.assertEqual(schema['properties']['evidence']['maxItems'],2)

    def test_empty_and_duplicate_ids_are_rejected(self):
        for docs,required in [([],True),([{'id':'x'},{'id':'x'}],False),([{'id':''}],False),([{'id':'memory_1'}],True)]:
            with self.subTest(docs=docs),self.assertRaises(ValueError):
                citation_schema(StrictExecutiveResponse.model_json_schema(),docs,required)

    def test_model_cannot_bypass_constrained_evidence(self):
        state={'map_id':1,'delivered_oaks_parcel':True,'completed_events':[],
               'has_starter':True,'has_oaks_parcel':False,'badges':0}
        docs=[{'id':'chunk_1','text':'x'},{'id':'memory_1','text':'x'}]
        selector=StrictCitationSelector('Badge',documents_for=lambda *_:docs,require_retrieved_evidence=True)
        raw={'kind':'reach_map','map_id':2,'event':None,'reason':'go','evidence':['chunk_1','memory_1']}
        response=Mock();response.json.return_value={'message':{'content':json.dumps(raw)}}
        with patch('pokemon_game.strict_citation_executive_v2.requests.post',return_value=response):
            with self.assertRaisesRegex(ValueError,'outside constrained'):selector(state,'test')


if __name__=='__main__':unittest.main()
