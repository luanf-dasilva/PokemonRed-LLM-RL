import argparse
import json
from pathlib import Path
import tempfile
import unittest
import sys
from unittest.mock import patch

from pokemon_game.experiment_registry_5m import write
from pokemon_game.experiment_suite_5m import run


class ConcurrentQueueTests(unittest.TestCase):
    def test_target_checkpoint_resumes_final_evaluation_without_training(self):
        from pokemon_game.resumable_ppo_5m import main
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); spec={'run_id':'b7','workers':8,'n_steps':512,'device':'cpu'}
            spec_path=root/'spec.json'; spec_path.write_text(json.dumps(spec))
            checkpoint=root/'checkpoint'; checkpoint.mkdir()
            argv=['resumable','--suite',str(root),'--spec',str(spec_path),
                  '--target','4096','--resume',str(checkpoint)]
            with patch.object(sys,'argv',argv), \
                 patch('pokemon_game.resumable_ppo_5m.validate_checkpoint',return_value={'timesteps':4096}), \
                 patch('pokemon_game.resumable_ppo_5m.evaluate_checkpoint') as evaluate, \
                 patch('pokemon_game.resumable_ppo_5m.update') as update:
                main()
            evaluate.assert_called_once()
            self.assertEqual(update.call_args.kwargs['state'],'completed')

    def test_cuda_request_does_not_silently_fall_back_to_cpu(self):
        from pokemon_game.resumable_ppo_5m import main
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); spec=root/'spec.json'
            spec.write_text(json.dumps({'run_id':'b0','device':'cpu'}))
            argv=['resumable','--suite',str(root),'--spec',str(spec),'--target','4096','--device','cuda']
            with patch.object(sys,'argv',argv),patch('torch.cuda.is_available',return_value=False):
                with self.assertRaisesRegex(RuntimeError,'CUDA requested but unavailable'):main()

    def test_supervisor_must_match_recorded_thermal_settings(self):
        from pokemon_game.experiment_suite_5m import validate_supervisor
        settings={'supervisor_hot_c':98,'supervisor_cool_c':90,'stable_seconds':3,
                  'on_seconds':300,'off_seconds':1,'temperature_only':True}
        argv=b'\0'.join(x.encode() for x in ['python','thermal_supervisor.py','--cpus','4','--hot','98',
            '--cool','90','--stable-seconds','3','--on-seconds','300','--off-seconds','1','--temperature-only'])
        with patch('os.sched_getaffinity',return_value={24,25,26,27}),patch('pathlib.Path.read_bytes',return_value=argv):
            validate_supervisor([24,25,26,27],settings)
            with self.assertRaisesRegex(RuntimeError,'settings mismatch'):
                validate_supervisor([24,25,26,27],{**settings,'supervisor_hot_c':95})

    def test_six_runs_overlap(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for name in ('source/pokemon_game','logs','specs','runs'):(root/name).mkdir(parents=True)
            (root/'source/pokemon_game/__init__.py').write_text('')
            (root/'source/pokemon_game/resumable_ppo_5m.py').write_text('''
import argparse,fcntl,json,os,time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--suite');p.add_argument('--spec');p.add_argument('--target');a=p.parse_args()
root=Path(a.suite);run=Path(a.spec).stem
with (root/'events').open('a') as f:f.write(f'{run} start {time.time_ns()}\\n')
time.sleep(1.5)
with (root/'events').open('a') as f:f.write(f'{run} end {time.time_ns()}\\n')
with (root/'.registry.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 path=root/'registry.json';data=json.loads(path.read_text());data['runs'][run].update(state='completed',timesteps=1)
 temp=root/'registry.tmp';temp.write_text(json.dumps(data));os.replace(temp,path)
''')
            write(root,{'queue':{},'scheduling':{'cpu_affinity':list(range(16,32)),'concurrency':6},'runs':{
                name:{'state':'queued','timesteps':0,'target':1} for name in ('a','b','c','d','e','f')}})
            with patch('pokemon_game.experiment_suite_5m.validate_supervisor'), \
                 patch('pokemon_game.experiment_suite_5m.verify_source'), \
                 patch('pokemon_game.experiment_suite_5m.verify_spec'), \
                 patch('pokemon_game.experiment_suite_5m.power_snapshot',return_value={}):
                run(argparse.Namespace(root=root))
            entries=[line.split() for line in (root/'events').read_text().splitlines()]
            times={(name,event):int(t) for name,event,t in entries}
            self.assertLess(max(times[n,'start'] for n in 'abcdef'),min(times[n,'end'] for n in 'abcdef'))
            self.assertEqual(json.loads((root/'registry.json').read_text())['queue']['state'],'complete')

    def test_failure_stops_peer_and_does_not_start_next_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for name in ('source/pokemon_game','logs','specs','runs'):(root/name).mkdir(parents=True)
            (root/'source/pokemon_game/__init__.py').write_text('')
            (root/'source/pokemon_game/resumable_ppo_5m.py').write_text('''
import argparse,time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--suite');p.add_argument('--spec');p.add_argument('--target');a=p.parse_args()
if Path(a.spec).stem=='a': time.sleep(.3);raise SystemExit(3)
time.sleep(30)
''')
            write(root,{'queue':{},'scheduling':{'cpu_affinity':[24,25,26,27],'concurrency':2},'runs':{
                name:{'state':'queued','timesteps':0,'target':1} for name in ('a','b','c')}})
            with patch('pokemon_game.experiment_suite_5m.validate_supervisor'), \
                 patch('pokemon_game.experiment_suite_5m.verify_source'), \
                 patch('pokemon_game.experiment_suite_5m.verify_spec'), \
                 patch('pokemon_game.experiment_suite_5m.power_snapshot',return_value={}):
                with self.assertRaisesRegex(RuntimeError,'a exited 3'):run(argparse.Namespace(root=root))
            result=json.loads((root/'registry.json').read_text())
            self.assertEqual(result['queue']['state'],'failed')
            self.assertEqual(result['runs']['a']['state'],'failed')
            self.assertEqual(result['runs']['b']['state'],'interrupted')
            self.assertEqual(result['runs']['c']['state'],'queued')

    def test_two_runs_overlap_and_queue_completes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for name in ('source/pokemon_game','logs','specs','runs'):(root/name).mkdir(parents=True)
            (root/'source/pokemon_game/__init__.py').write_text('')
            (root/'source/pokemon_game/resumable_ppo_5m.py').write_text('''
import argparse,fcntl,json,os,time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--suite');p.add_argument('--spec');p.add_argument('--target');p.add_argument('--resume');a=p.parse_args()
root=Path(a.suite);run=Path(a.spec).stem
with (root/'events').open('a') as f:f.write(f'{run} start {time.time_ns()}\\n')
time.sleep(1.5)
with (root/'events').open('a') as f:f.write(f'{run} end {time.time_ns()}\\n')
with (root/'.registry.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 path=root/'registry.json';data=json.loads(path.read_text());data['runs'][run].update(state='completed',timesteps=1)
 temp=root/'registry.tmp';temp.write_text(json.dumps(data));os.replace(temp,path)
''')
            data={'queue':{},'scheduling':{'cpu_affinity':[24,25,26,27],'concurrency':2},'runs':{
                name:{'state':'queued','timesteps':0,'target':1} for name in ('a','b','c')}}
            write(root,data)
            with patch('pokemon_game.experiment_suite_5m.validate_supervisor'), \
                 patch('pokemon_game.experiment_suite_5m.verify_source'), \
                 patch('pokemon_game.experiment_suite_5m.verify_spec'), \
                 patch('pokemon_game.experiment_suite_5m.power_snapshot',return_value={}):
                run(argparse.Namespace(root=root))
            entries=[line.split() for line in (root/'events').read_text().splitlines()]
            times={(name,event):int(t) for name,event,t in entries}
            self.assertLess(times['b','start'],times['a','end'])
            self.assertGreaterEqual(times['c','start'],min(times['a','end'],times['b','end']))
            result=json.loads((root/'registry.json').read_text())
            self.assertEqual(result['queue']['state'],'complete')
            self.assertTrue(all(r['state']=='completed' for r in result['runs'].values()))

if __name__=='__main__':unittest.main()
