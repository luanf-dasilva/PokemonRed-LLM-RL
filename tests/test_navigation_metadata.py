import unittest
from unittest.mock import Mock
from pokemon_rag.retrieval_experiments import navigation_metadata, retrieve_context
from pokemon_rag.evaluate_navigation_metadata import evaluate


class NavigationMetadataTests(unittest.TestCase):
    def test_filter_requires_both_provenance_and_navigation_category(self):
        base={'generation':1,'source':'url','game':'Pokémon Red and Blue','site':'bulbapedia',
              'scope':'generation I walkthrough','category':'walkthrough'}
        self.assertTrue(navigation_metadata(base))
        self.assertFalse(navigation_metadata({**base,'category':'external_learnset'}))
        self.assertFalse(navigation_metadata({**base,'category':None}))
        self.assertFalse(navigation_metadata({**base,'generation':2}))

    def test_filter_does_not_fall_back_and_evaluation_uses_fixed_cutoff(self):
        retriever=Mock();retriever.retrieve.return_value=[]
        state={'location':'Pallet Town'}
        self.assertEqual(retrieve_context(retriever,state,'Badge','metadata_nav'),[])
        self.assertEqual(retriever.retrieve.call_args.kwargs['predicate'],navigation_metadata)
        case={'id':'a','state':state,'objective':'Badge','relevant_record_ids':['target']}
        report=evaluate([case],retriever,k=4)
        self.assertTrue(all(v['hit_rate_at_k']==0 for v in report['summary'].values()))


if __name__=='__main__':unittest.main()
