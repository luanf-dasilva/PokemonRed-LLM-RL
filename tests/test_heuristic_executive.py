import json
import unittest
from pathlib import Path

from pokemon_game.heuristic_executive import heuristic_goal


class HeuristicExecutiveTests(unittest.TestCase):
    def test_early_game_cases_follow_parcel_and_health_prerequisites(self):
        cases=json.loads(Path('pokemon_rag/planner_cases.json').read_text())
        expected=['OAKS_LAB','VIRIDIAN_MART','OAKS_LAB','ROUTE_2',
                  'VIRIDIAN_FOREST','PEWTER_CITY','PEWTER_POKECENTER','PEWTER_GYM']
        for case,target in zip(cases,expected):
            with self.subTest(case=case['id']):
                result=heuristic_goal(case['state'],'Obtain the Boulder Badge')
                self.assertEqual(result['target'],target)
                self.assertEqual(result['goal_type'],'REACH_LOCATION')

    def test_same_map_goals_are_events_not_false_map_success(self):
        state={'location':'Viridian Mart','has_starter':True,'has_oaks_parcel':False,
               'delivered_oaks_parcel':False}
        result=heuristic_goal(state,'Obtain the Boulder Badge')
        self.assertEqual((result['goal_type'],result['target']),('COMPLETE_EVENT','EVENT_GOT_OAKS_PARCEL'))

    def test_incomplete_state_is_not_silently_assumed(self):
        with self.assertRaisesRegex(ValueError,'has_oaks_parcel'):
            heuristic_goal({'location':'Viridian City','has_starter':True},'Boulder Badge')


if __name__=='__main__':unittest.main()
