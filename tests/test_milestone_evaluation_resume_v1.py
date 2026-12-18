import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from pokemon_game import milestone_evaluation_v1 as evaluation


class Tests(unittest.TestCase):
    def test_resume_skips_complete_episodes_and_preserves_pairs(self):
        class Response:
            def raise_for_status(self):pass
            def json(self):return {'models':[{'name':'model','digest':'digest'}]}
        spec={'executive_model':'model','executive_digest':'digest','horizons':[300,1000],
              'snapshots':[{'id':'one','sha256':'sha'}],'conditions':['null','existing','milestone']}
        called=[]
        def fake_episode(model,spec,output,start,condition,mode,seed,lookups):
            called.append(condition)
            b={'horizon':64,'at_step':64,'final_state':{},'new_milestones':[],
               'achieved_milestones':[],'reward':0.,'emulator_frames':0,'wall_seconds':0.,'termination':'horizon'}
            return {'state_id':'one','mode':mode,'seed':seed,'condition':condition,
                'initial_observation_sha256':'same','boundaries':[b],'states':[],'actions':[],'selections':[],
                'goal_completions':[],'battle_outcomes':[]}
        count={'n':0}
        def interrupt(*args,**kwargs):
            count['n']+=1
            if count['n']==2:raise RuntimeError('simulated interruption')
            return fake_episode(*args,**kwargs)
        old=os.getcwd();old_path=list(sys.path)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                output=Path(tmp);(output/'protocol.json').write_text('{}\n')
                with patch.object(evaluation,'verify',return_value=spec),patch('requests.get',return_value=Response()),\
                     patch.object(evaluation.PPO,'load',return_value=type('Model',(),{'observation_space':type('Space',(),{'spaces':{'executive_goal':None}})()})()),\
                     patch.object(evaluation,'load_lookups',return_value={}),patch.object(evaluation,'episode',side_effect=interrupt):
                    with self.assertRaisesRegex(RuntimeError,'simulated interruption'):
                        evaluation._run_locked(output,smoke=True)
                self.assertEqual(len((output/'smoke-episodes.jsonl').read_text().splitlines()),1)
                with patch.object(evaluation,'verify',return_value=spec),patch('requests.get',return_value=Response()),\
                     patch.object(evaluation.PPO,'load',return_value=type('Model',(),{'observation_space':type('Space',(),{'spaces':{'executive_goal':None}})()})()),\
                     patch.object(evaluation,'load_lookups',return_value={}),patch.object(evaluation,'episode',side_effect=fake_episode):
                    evaluation._run_locked(output,smoke=True)
                self.assertEqual(called,['null','existing','milestone'])
                self.assertEqual(len((output/'smoke-episodes.jsonl').read_text().splitlines()),3)
                summary=json.loads((output/'smoke-summary.json').read_text())
                self.assertEqual(summary['paired_new_milestones']['64']['existing']['pairs'],1)
        finally:os.chdir(old);sys.path[:]=old_path


if __name__=='__main__':unittest.main()
