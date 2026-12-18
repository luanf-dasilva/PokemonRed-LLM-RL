import unittest

from pokemon_game.oracle_navigation_v2 import GraphPotential, SampledOracle
from pokemon_game.train_oracle_bonus_v1 import CheckpointableBonus, hash_obj
from test_oracle_navigation import TinyDataset, TinyEnv


def make(bonus):
    return CheckpointableBonus(GraphPotential(SampledOracle(TinyEnv(),TinyDataset()),0,gamma=.9),bonus)


class OracleBonusTests(unittest.TestCase):
    def test_bonus_changes_only_goal_completion_and_not_null(self):
        control,bonus=make(0),make(1)
        for env in (control,bonus):env.reset(seed=7,options={'state_id':'a','goal':'center'})
        self.assertEqual(control.step(1)[1],2)
        self.assertEqual(bonus.step(1)[1],3)
        for env in (control,bonus):env.reset(seed=7,options={'state_id':'a','goal':None})
        self.assertEqual(control.step(0)[1],bonus.step(0)[1])

    def test_sampler_restore_and_protocol_identity(self):
        first,second=make(1),make(1);first.reset(seed=5);saved=first.export_sampler()
        second.restore_sampler(saved)
        self.assertEqual(first.reset()[1]['oracle']['goal'],second.reset()[1]['oracle']['goal'])
        self.assertNotEqual(hash_obj({'bonus':0}),hash_obj({'bonus':1}))


if __name__=='__main__':unittest.main()
