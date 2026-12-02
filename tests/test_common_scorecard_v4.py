import os
import json
import copy
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from pokemon_game.common_scorecard_v4 import classify_handoff, ObjectiveTracker
from pokemon_game.state_encoder import load_lookups

ROOT=Path(__file__).resolve().parent.parent


class ScorecardV4Tests(unittest.TestCase):
    def test_new_party_slot_is_incomplete_only_while_empty(self):
        from pokemon_game.common_scorecard_v4 import EvaluationProbe
        probe=EvaluationProbe.__new__(EvaluationProbe)
        probe.last_complete_party_count=0
        memory=bytearray(65536)
        memory[0xD163]=1; memory[0xD164]=176; memory[0xD165]=255
        state=probe.read_state(memory,load_lookups())
        self.assertTrue(state['party_data_incomplete'])
        self.assertIsNone(state['party'][0]['hp'])
        self.assertIsNone(state['hp_fraction'])
        memory[0xD16B]=176
        with self.assertRaises(ValueError): probe.read_state(memory,load_lookups())

    def test_victory_requires_corroboration(self):
        enemy={'species_id':165,'hp':0,'max_hp':10}
        xp=[{'experience_gained':12}]
        self.assertEqual(classify_handoff('ended','overworld',enemy,xp)['classification'],'verified_wild_victory')
        self.assertEqual(classify_handoff('ended','overworld',enemy,[])['classification'],'unknown')
        self.assertEqual(classify_handoff('ended','overworld',{**enemy,'hp':2},xp)['classification'],'unknown')
        self.assertEqual(classify_handoff('ended','lost_battle',enemy,xp)['classification'],'verified_defeat')
        self.assertEqual(classify_handoff('timeout','wild_battle',enemy,xp)['classification'],'timeout')
        self.assertEqual(classify_handoff('unsupported_battle','trainer_battle',enemy,xp)['classification'],'unsupported_battle')

    def test_objectives_applicability_and_first_hit(self):
        initial={'map_id':40,'completed_events':[],'has_starter':False,'has_oaks_parcel':False,
                 'delivered_oaks_parcel':False,'badges':0,'boulder_badge':False}
        tracker=ObjectiveTracker(initial,'oaks_lab',load_lookups())
        later={**initial,'map_id':0,'has_starter':True}
        tracker.observe(later,3,'overworld'); tracker.observe(later,4,'overworld')
        rows=tracker.results()
        self.assertEqual(rows['T3_exit_oaks_lab']['first_transition'],3)
        self.assertTrue(rows['T2_starter']['completed'])
        self.assertIsNone(rows['T1_leave_house']['completed'])
        self.assertIsNone(rows['T13_digletts_cave']['completed'])

    def test_cycles_exclude_fabricated_battle_wins(self):
        # An ending with no supported, identity-checked XP is never assigned victory.
        self.assertEqual(classify_handoff('ended','overworld',{'species_id':0,'hp':0,'max_hp':0},[{'experience_gained':5}])['classification'],'unknown')

    def test_cross_map_cycle_and_repeat_counts(self):
        from pokemon_game.common_scorecard_v4 import EvaluationProbe
        from test_exploration_reward_v2 import FakeGame
        with tempfile.TemporaryDirectory() as tmp:
            state=Path(tmp)/'initial.state'
            state.write_text(json.dumps({'map':1,'x':0,'y':0,'party':0,'battle':0}))
            base=FakeGame(state); env=EvaluationProbe(base,load_lookups(),'fixture',0); env.reset()
            for p in ((2,0,0),(1,0,0),(2,0,0)):
                base.next_position=p; env.step(2)
            d=env.diagnostics()
            self.assertEqual(d['observed_undirected_edges'],1)
            self.assertEqual(d['repeated_edge_traversals'],2)
            self.assertEqual(d['cross_map_cycle_closures_by_length'][2],1)

    def test_initial_capture_precedes_existing_evaluation(self):
        from pokemon_game.screen_capture_initial import InitialCaptureRecorder
        events=[]
        class Model:
            def save(self, path):
                Path(path).write_bytes(b'policy')
                events.append('save')
        with tempfile.TemporaryDirectory() as tmp:
            recorder=InitialCaptureRecorder.__new__(InitialCaptureRecorder)
            recorder.output=Path(tmp); recorder.model=Model()
            with patch('pokemon_game.curriculum_experiment.Recorder._on_training_start',
                       lambda self: events.append('existing_evaluation')):
                recorder._on_training_start()
            self.assertEqual(events,['save','existing_evaluation'])
            self.assertTrue((Path(tmp)/'initial_model.zip').exists())

    def test_prepared_screen_preserves_matrix_and_rounds_budget(self):
        from pokemon_game.screening_plan_v4 import build
        plan=build('/tmp/example-screen','/tmp/example-plan.json')
        self.assertEqual(len(plan['runs']),24)
        self.assertEqual(plan['budget']['total_transitions'],2457600)
        self.assertEqual(plan['budget']['evaluation_points'],[0,102400])
        self.assertEqual(len(plan['supplementary_upstream']['runs']),3)
        b6=next(r for r in plan['runs'] if r['seed']==1 and r['condition']=='B6')
        self.assertIn('--teacher-initialize',b6['train'])
        self.assertNotIn('--teacher-no-imitation',b6['train'])
        self.assertEqual(len(b6['evaluate']),2)
        from pokemon_game.run_screening_plan_v4 import validate_schedule
        for run in plan['supplementary_upstream']['runs']: run.pop('manifest_payload')
        validate_schedule(plan,Path('/tmp/example-plan.json'))
        changed=copy.deepcopy(plan)
        changed['runs'][0]['train'][changed['runs'][0]['train'].index('--rollouts')+1]='250'
        with self.assertRaises(ValueError): validate_schedule(changed,Path('/tmp/example-plan.json'))

    def test_upstream_capture_initial_and_post_update(self):
        from pokemon_game.upstream_capture_initial import main
        with tempfile.TemporaryDirectory() as tmp:
            bundle=Path(tmp); (bundle/'run').mkdir()
            (bundle/'launcher.py').write_text('''from stable_baselines3 import PPO
from pathlib import Path
def run(bundle):
 class Model:
  num_timesteps=102400
  def save(self,path): Path(path).write_bytes(b"policy")
 m=Model(); PPO.learn(m); PPO.train(m)
''')
            with patch('stable_baselines3.PPO.learn',lambda self: None), \
                 patch('stable_baselines3.PPO.train',lambda self: None), \
                 patch.object(sys,'argv',['upstream_capture_initial','--bundle',str(bundle)]):
                main()
            self.assertTrue((bundle/'run/initial_model.zip').exists())
            self.assertTrue((bundle/'run/ppo-post-update-000102400.zip').exists())


@unittest.skipUnless((ROOT/'PokemonRed.gb').exists() and (ROOT/'v2/runs/poke_125829120_steps.zip').exists(), 'ROM and pretrained model required')
class RealScorecardTests(unittest.TestCase):
    def test_original_save_starter_write_from_failed_checkpoint(self):
        import torch
        from stable_baselines3 import PPO
        from pokemon_game.common_scorecard_v4 import evaluate_one
        from pokemon_game.curriculum_experiment import make_env
        checkpoint=ROOT/'pokemon_game/data/controlled-5m-20261130/runs/G0-seed-0/checkpoints/step-000102400/model.zip'
        if not checkpoint.exists(): self.skipTest('Reproduction checkpoint not available')
        torch.set_num_threads(1); old=os.getcwd(); sys.path.insert(0,str(ROOT/'v2')); os.chdir(ROOT/'v2')
        try:
            with tempfile.TemporaryDirectory() as tmp:
                config={'headless':True,'save_final_state':False,'early_stop':False,'action_freq':24,
                    'init_state':str(ROOT/'init.state'),'max_steps':1000,'print_rewards':False,'save_video':False,
                    'fast_video':True,'session_path':Path(tmp)/'sessions','gb_path':str(ROOT/'PokemonRed.gb'),
                    'debug':False,'reward_scale':.5,'explore_weight':0,
                    'rewards':{'level':True,'opponent_level':True,'death_penalty':True}}
                model=PPO.load(str(checkpoint),device='cpu')
                env=make_env(config,Path(tmp)/'archive','initial',battle_handoff=True,reward_features=True)()
                try:
                    row=evaluate_one(model,env,seed=4,deterministic=False,horizon=1000,
                                     lookups=load_lookups(ROOT/'pokemon_rag/data/pret-pokered/processed/lookups.json'),save_id='original')
                    self.assertIsNone(row['error'])
                    self.assertEqual(row['world_policy_transitions'],1000)
                    self.assertIn(878,row['incomplete_party_data_steps'])
                finally: env.close()
        finally: os.chdir(old)

    def test_real_deterministic_and_reproducible_stochastic_episode(self):
        import torch
        from stable_baselines3 import PPO
        from pokemon_game.common_scorecard_v4 import evaluate_one
        from pokemon_game.curriculum_experiment import make_env
        torch.set_num_threads(1)
        old=os.getcwd(); sys.path.insert(0,str(ROOT/'v2')); os.chdir(ROOT/'v2')
        try:
            with tempfile.TemporaryDirectory() as tmp:
                config={'headless':True,'save_final_state':False,'early_stop':False,'action_freq':24,
                    'init_state':str(ROOT/'has_pokedex.state'),'max_steps':8,'print_rewards':False,'save_video':False,
                    'fast_video':True,'session_path':Path(tmp)/'sessions','gb_path':str(ROOT/'PokemonRed.gb'),
                    'debug':False,'reward_scale':.5,'explore_weight':0,'rewards':{}}
                model=PPO.load(str(ROOT/'v2/runs/poke_125829120_steps.zip'),device='cpu')
                env=make_env(config,Path(tmp)/'archive','initial',battle_handoff=True,reward_features=True)()
                try:
                    lookups=load_lookups(ROOT/'pokemon_rag/data/pret-pokered/processed/lookups.json')
                    a=evaluate_one(model,env,seed=3,deterministic=False,horizon=8,lookups=lookups,save_id='oaks_lab')
                    b=evaluate_one(model,env,seed=3,deterministic=False,horizon=8,lookups=lookups,save_id='oaks_lab')
                    c=evaluate_one(model,env,seed=0,deterministic=True,horizon=8,lookups=lookups,save_id='oaks_lab')
                    self.assertIsNone(a['error']); self.assertIsNone(b['error']); self.assertIsNone(c['error'])
                    self.assertEqual(a['actions'],b['actions']); self.assertEqual(a['final_state'],b['final_state'])
                    self.assertEqual(a['policy_entropy_nats']['samples'],8)
                    self.assertAlmostEqual(sum(a['action_frequencies'].values()),1.)
                    self.assertEqual(c['policy_mode'],'deterministic')
                finally: env.close()
        finally: os.chdir(old)

    def test_verified_victory_from_real_wild_battle_fixture(self):
        import torch
        from stable_baselines3 import PPO
        from pokemon_game.common_scorecard_v4 import evaluate_one
        from pokemon_game.curriculum_experiment import make_env
        fixture=ROOT/'pokemon_game/data/battle-development/entry.state'
        if not fixture.exists(): self.skipTest('Wild-battle save not available')
        torch.set_num_threads(1); old=os.getcwd(); sys.path.insert(0,str(ROOT/'v2')); os.chdir(ROOT/'v2')
        try:
            with tempfile.TemporaryDirectory() as tmp:
                config={'headless':True,'save_final_state':False,'early_stop':False,'action_freq':24,
                    'init_state':str(fixture),'max_steps':8,'print_rewards':False,'save_video':False,
                    'fast_video':True,'session_path':Path(tmp)/'sessions','gb_path':str(ROOT/'PokemonRed.gb'),
                    'debug':False,'reward_scale':.5,'explore_weight':0,'rewards':{}}
                model=PPO.load(str(ROOT/'v2/runs/poke_125829120_steps.zip'),device='cpu')
                env=make_env(config,Path(tmp)/'archive','initial',battle_handoff=True,reward_features=True)()
                try:
                    row=evaluate_one(model,env,seed=0,deterministic=True,horizon=8,
                                     lookups=load_lookups(ROOT/'pokemon_rag/data/pret-pokered/processed/lookups.json'),save_id='battle_fixture')
                    self.assertIsNone(row['error'])
                    self.assertEqual(row['verified_battle_counts'].get('verified_wild_victory'),1)
                    self.assertGreater(row['verified_battle_records'][0]['experience_gained'],0)
                finally: env.close()
        finally: os.chdir(old)


if __name__=='__main__': unittest.main()
