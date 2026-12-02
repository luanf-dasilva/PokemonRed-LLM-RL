import unittest
from pathlib import Path

from pyboy import PyBoy

from pokemon_game.battle_env import ENEMY, PLAYER, BattleAction, mon
from pokemon_game.strategic_battle_v1 import (BattleDriver, Knowledge, Lookahead, ROOT, legal_moves,
                                              run_battle, select_damage, snapshot, telemetry)

WILD=ROOT/'pokemon_game/data/battle-v2-0/battle_0001.state'
TRAINER=ROOT/'pokemon_game/data/trainer-battle-investigation-20261202/capture-o2-seed0/unsupported-battle.state'
AVAILABLE=(ROOT/'PokemonRed.gb').exists() and WILD.exists() and TRAINER.exists()


class KnowledgeTests(unittest.TestCase):
    def test_disassembly_move_ids_and_type_rules(self):
        k=Knowledge();self.assertEqual(k.moves[33]['name'],'TACKLE');self.assertEqual(k.moves[33]['power'],35)
        self.assertEqual(k.moves[55]['name'],'WATER_GUN')
        ours={'level':15,'attack':20,'special':25,'status':0,'type_ids':[21,21]}
        enemy={'defense':15,'special':15,'status':0,'type_ids':[20,20]}
        result=k.estimate(55,ours,enemy)
        self.assertTrue(result['supported']);self.assertEqual(result['stab'],1.5)
        self.assertEqual(result['type_effectiveness'],2)
        self.assertFalse(k.estimate(39,ours,enemy)['supported'])
        ours['status']=1;self.assertEqual(k.estimate(55,ours,enemy)['reason'],'status_effect_not_modelled')

    def test_replacement_does_not_invent_damage(self):
        party=[{'identity':[1], 'experience':10}]
        a={'player':{'moves':[33], 'hp':10},'opponent':{'species_id':1,'level':4,'max_hp':10,'hp':3},'party_experience':party}
        b={'player':{'moves':[33], 'hp':9},'opponent':{'species_id':2,'level':4,'max_hp':10,'hp':9},'party_experience':[{'identity':[1],'experience':20}]}
        result=telemetry(a,b,0,12,'decision')
        self.assertTrue(result['opponent_replaced']);self.assertIsNone(result['damage_dealt']);self.assertEqual(result['experience_gained'],10)


@unittest.skipUnless(AVAILABLE,'Local ROM and captured battles required')
class EmulatorTests(unittest.TestCase):
    def setUp(self):
        self.live=PyBoy(str(ROOT/'PokemonRed.gb'),window='null');self.live.set_emulation_speed(0)
        self.sim=PyBoy(str(ROOT/'PokemonRed.gb'),window='null');self.sim.set_emulation_speed(0)

    def tearDown(self):self.live.stop(save=False);self.sim.stop(save=False)

    def load(self,path):
        with path.open('rb') as f:self.live.load_state(f)

    def test_search_isolated_and_bounded_for_both_depths(self):
        self.load(WILD);driver=BattleDriver(self.live,1);choices=legal_moves(self.live.memory,driver)
        for depth in (1,2):
            before=snapshot(self.live);planner=Lookahead(self.live,self.sim,1,depth,max_branches=8)
            action,details=planner.choose(choices)
            self.assertEqual(snapshot(self.live),before);self.assertIn(action,choices)
            self.assertGreater(details['simulated_frames'],0);self.assertLessEqual(details['branches'],8)
        with self.assertRaisesRegex(ValueError,'separate'):Lookahead(self.live,self.live,1)

    def test_damage_estimate_compared_with_natural_emulator_turn(self):
        self.load(WILD);k=Knowledge();driver=BattleDriver(self.live,1)
        choices=legal_moves(self.live.memory,driver);chosen,info=select_damage(self.live.memory,choices,k)
        self.assertEqual(chosen,0);estimate=info['estimates'][chosen]['expected_damage']
        hp=mon(self.live.memory,ENEMY)['hp'];driver.command(BattleAction(chosen))
        dealt=hp-mon(self.live.memory,ENEMY)['hp']
        self.assertGreater(dealt,0);self.assertLess(abs(dealt-estimate),4)

    def test_natural_trainer_defeat_and_wild_verified_victory(self):
        k=Knowledge();self.load(TRAINER);result=run_battle(self.live,self.sim,'C0',k)
        self.assertEqual(result['outcome'],'defeat');self.assertEqual(result['final']['player']['hp'],0)
        self.load(WILD);result=run_battle(self.live,self.sim,'C0',k)
        self.assertEqual(result['outcome'],'verified_victory')
        self.assertGreater(result['opponents_defeated_with_xp_evidence'],0)


if __name__=='__main__':unittest.main()
