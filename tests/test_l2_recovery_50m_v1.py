from collections import OrderedDict
from pathlib import Path
import json
import tempfile
import unittest

from pokemon_game.l2_recovery_50m_v1 import CachedSelector


class FakeSelector:
    objective = 'Obtain the Boulder Badge'
    def __init__(self,path):self.trace_path=path;self.calls=0
    def __call__(self,state,reason):
        self.calls+=1
        if state.get('bad'):raise ValueError('rejected')
        return {'kind':'reach_map','map_id':state['target']}


class CacheTests(unittest.TestCase):
    def test_exact_successes_are_shared_and_logged(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache=OrderedDict();one=FakeSelector(Path(tmp)/'one');two=FakeSelector(Path(tmp)/'two')
            a,b=CachedSelector(one,cache),CachedSelector(two,cache)
            self.assertEqual(a({'target':2},'start'),b({'target':2},'start'))
            self.assertEqual((one.calls,two.calls),(1,0))
            row=json.loads(two.trace_path.read_text())
            self.assertTrue(row['cache_hit']);self.assertFalse(row['model_call'])
            b({'target':2},'timeout')
            self.assertEqual(two.calls,1)

    def test_failures_are_not_cached(self):
        selector=FakeSelector(None);cache=CachedSelector(selector,OrderedDict())
        for _ in range(2):
            with self.assertRaises(ValueError):cache({'bad':True},'start')
        self.assertEqual(selector.calls,2)

    def test_capacity_evicts_oldest(self):
        selector=FakeSelector(None);cache=CachedSelector(selector,OrderedDict(),capacity=1)
        cache({'target':1},'start');cache({'target':2},'start');cache({'target':1},'start')
        self.assertEqual(selector.calls,3)


if __name__=='__main__':unittest.main()
