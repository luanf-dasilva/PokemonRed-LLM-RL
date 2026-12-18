import contextlib
import fcntl
import io
import json
import os
from pathlib import Path
import queue
import random
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np
import pokemon_game

from pokemon_rl import experiments
from pokemon_rl import guidance_training as guidance
from pokemon_rl import interactive


class GeneralExperimentTests(unittest.TestCase):
    def test_interactive_checkpoint_selection_is_confined_to_experiment(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoints = root / 'checkpoints'
            checkpoints.mkdir()
            first = checkpoints / 'step-000004096'
            latest = checkpoints / 'step-000008192'
            first.mkdir()
            latest.mkdir()
            outside = root / 'other'
            outside.mkdir()
            self.assertEqual(interactive.checkpoint_path(checkpoints, None), latest)
            self.assertEqual(interactive.checkpoint_path(checkpoints, first), first)
            with self.assertRaisesRegex(ValueError, 'belong'):
                interactive.checkpoint_path(checkpoints, outside)

    def test_budget_rounds_to_a_complete_rollout(self):
        self.assertEqual(experiments.rounded_target(100_000), 102_400)
        self.assertEqual(experiments.rounded_target(5_000_000), 5_001_216)
        with self.assertRaises(ValueError):
            experiments.rounded_target(0)
        self.assertEqual(experiments.rounded_target(1000, 384), 1152)

    def test_b0_is_not_available_for_new_experiments(self):
        self.assertNotIn('B0', experiments.CONDITIONS)
        self.assertIn('G0', experiments.CONDITIONS)
        self.assertIn('L5', experiments.CONDITIONS)

    def test_condition_listing_reports_knowledge_requirements(self):
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream):
            experiments.describe_conditions(types.SimpleNamespace(baseline_suite=None, json=True))
        rows = {row['condition']: row for row in json.loads(stream.getvalue())}
        self.assertEqual(set(rows), set(experiments.CONDITIONS))
        self.assertEqual((rows['L2']['retrieval'], rows['L2']['memory']), (False, False))
        self.assertEqual((rows['L5']['retrieval'], rows['L5']['memory']), (True, True))

    def test_b_command_resumes_latest_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoints = root / 'runs' / 'B2-seed-1' / 'checkpoints'
            checkpoints.mkdir(parents=True)
            (checkpoints / 'step-000004096').mkdir()
            (checkpoints / 'step-000008192').mkdir()
            spec = {'run_id': 'B2-seed-1', 'spec_file': 'B2-seed-1.json',
                    'target': 16384, 'device': 'cpu'}
            with patch.object(experiments, '_verify_b', return_value=spec):
                cmd = experiments._execute_b(root)
            self.assertEqual(cmd[cmd.index('--resume') + 1], str(checkpoints / 'step-000008192'))
            self.assertEqual(cmd[cmd.index('--device') + 1], 'cpu')

    def test_status_reports_a_held_lock_without_calling_it_progress(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'experiment.json').write_text(json.dumps({'condition': 'L0', 'seed': 0, 'target': 4096}))
            args = types.SimpleNamespace(output=root)
            with (root / '.run.lock').open('a') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                stream = io.StringIO()
                with contextlib.redirect_stdout(stream):
                    experiments.status(args)
            result = json.loads(stream.getvalue())
            self.assertTrue(result['runner_lock_held'])
            self.assertIsNone(result['latest_complete_rollout'])

    def test_status_reads_legacy_rollout_configuration(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            experiments._write_json(root / 'experiment.json', {'condition': 'L5', 'seed': 0, 'target': 4096})
            (root / 'training').mkdir()
            experiments._write_json(root / 'training' / 'protocol.json',
                                    {'spec': {'workers': 8, 'n_steps': 512, 'batch_size': 512}})
            stream = io.StringIO()
            with contextlib.redirect_stdout(stream):
                experiments.status(types.SimpleNamespace(output=root))
            result = json.loads(stream.getvalue())
            self.assertEqual((result['workers'], result['rollout_steps'], result['batch_size']), (8, 512, 512))

    def test_one_run_command_executes_a_frozen_b_runner(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            package = root / 'source' / 'pokemon_game'
            package.mkdir(parents=True)
            (package / '__init__.py').write_text('')
            (package / 'resumable_ppo_5m.py').write_text("print('fake B runner started')\n")
            (root / 'specs').mkdir()
            spec_path = root / 'specs' / 'B2-seed-0.json'
            spec_path.write_text('{}')
            launcher = root / 'launcher.py'
            shutil.copy2(Path(experiments.__file__), launcher)
            spec = {'condition': 'B2', 'seed': 0, 'target': 4096, 'device': 'cpu',
                    'run_id': 'B2-seed-0', 'spec_file': spec_path.name,
                    'spec_sha256': experiments._hash(spec_path), 'launcher_sha256': experiments._hash(launcher),
                    'source_sha256': {}}
            experiments._write_json(root / 'experiment.json', spec)
            (root / 'experiment.sha256').write_text(experiments._hash(root / 'experiment.json'))
            env = os.environ.copy()
            env['PYTHONPATH'] = str(Path(experiments.__file__).resolve().parents[1])
            result = subprocess.run([sys.executable, '-m', 'pokemon_rl.experiments', 'run',
                                     '--output', str(root), '--no-thermal'], env=env,
                                    capture_output=True, text=True, check=True)
            self.assertIn('fake B runner started', result.stdout)
            self.assertIn('fake B runner started', (root / 'run.log').read_text())

    def test_one_run_command_executes_a_frozen_l_runner(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            package = root / 'source' / 'pokemon_game'
            package.mkdir(parents=True)
            (package / '__init__.py').write_text('')
            shutil.copy2(Path(experiments.__file__), package / 'experiments.py')
            (package / 'guidance_training.py').write_text("def run(root): print('fake L runner started')\n")
            experiments._write_json(root / 'experiment.json', {'version': 'guidance-experiment-v1',
                                    'condition': 'L3', 'seed': 0, 'target': 4096, 'device': 'cpu'})
            env = os.environ.copy()
            env['PYTHONPATH'] = str(Path(experiments.__file__).resolve().parents[1])
            result = subprocess.run([sys.executable, '-m', 'pokemon_rl.experiments', 'run',
                                     '--output', str(root), '--no-thermal'], env=env,
                                    capture_output=True, text=True, check=True)
            self.assertIn('fake L runner started', result.stdout)
            self.assertIn('fake L runner started', (root / 'run.log').read_text())

    def test_evaluation_refuses_corrupt_initial_policy(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            experiments._write_json(root / 'experiment.json', {'condition': 'L0', 'dataset': '/dataset'})
            training = root / 'training'
            training.mkdir()
            experiments._write_json(training / 'protocol.json', {'identity': 'correct'})
            experiments._write_json(training / 'initial_model.json', {'identity': 'correct', 'sha256': 'bad'})
            (training / 'initial_model.zip').write_text('corrupt')
            args = types.SimpleNamespace(output=root, checkpoint='initial', horizon=120)
            with patch('pokemon_game.guidance_training.verify'), \
                 patch.object(experiments.subprocess, 'run') as execute:
                with self.assertRaisesRegex(ValueError, 'integrity'):
                    experiments.evaluate(args)
                execute.assert_not_called()

    def test_evaluation_uses_configured_states_seeds_and_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            experiments._write_json(root / 'experiment.json', {'condition': 'L0', 'dataset': '/dataset'})
            training = root / 'training'
            training.mkdir()
            experiments._write_json(training / 'protocol.json', {'identity': 'correct'})
            model = training / 'initial_model.zip'
            model.write_text('valid')
            experiments._write_json(training / 'initial_model.json',
                                    {'identity': 'correct', 'sha256': experiments._hash(model)})
            destination = root / 'custom' / 'comparison'
            args = types.SimpleNamespace(output=root, checkpoint='initial', horizon=250,
                    states=['heldout-12'], stochastic_seeds=[7, 9], device='cpu', evaluation_output=destination)
            with patch('pokemon_game.guidance_training.verify'), \
                 patch.object(experiments.subprocess, 'run') as execute:
                experiments.evaluate(args)
            cmd = execute.call_args.args[0]
            self.assertEqual(cmd[cmd.index('--states') + 1], 'heldout-12')
            self.assertEqual(cmd[cmd.index('--stochastic-seeds') + 1:cmd.index('--device')], ['7', '9'])
            self.assertEqual(cmd[cmd.index('--horizon') + 1], '250')
            self.assertEqual(cmd[cmd.index('--output') + 1], str(destination))

    def test_evaluation_rejects_duplicate_seeds(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            experiments._write_json(root / 'experiment.json', {'condition': 'L0', 'dataset': '/dataset'})
            training = root / 'training'
            training.mkdir()
            experiments._write_json(training / 'protocol.json', {'identity': 'correct'})
            model = training / 'initial_model.zip'
            model.write_text('valid')
            experiments._write_json(training / 'initial_model.json',
                                    {'identity': 'correct', 'sha256': experiments._hash(model)})
            args = types.SimpleNamespace(output=root, checkpoint='initial', horizon=120,
                                         states=['a'], stochastic_seeds=[1, 1])
            with patch('pokemon_game.guidance_training.verify'), \
                 patch.object(experiments.subprocess, 'run') as execute:
                with self.assertRaisesRegex(ValueError, 'unique'):
                    experiments.evaluate(args)
                execute.assert_not_called()

    def test_evaluation_accepts_configurable_rollout_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            experiments._write_json(root / 'experiment.json', {'condition': 'L0', 'dataset': '/dataset'})
            training = root / 'training'
            (training / 'checkpoints').mkdir(parents=True)
            experiments._write_json(training / 'protocol.json',
                                    {'identity': 'run', 'spec': {'workers': 3, 'n_steps': 128}})
            class Model:
                num_timesteps = 384
                def save(self, path):
                    Path(path).write_bytes(b'policy')
            class Env:
                def env_method(self, name):
                    return [{'worker_id': i} for i in range(3)]
            guidance.save_checkpoint(Model(), Env(), training, 'run', 3, 128)
            args = types.SimpleNamespace(output=root, checkpoint='latest', horizon=120)
            with patch('pokemon_game.guidance_training.verify'), \
                 patch.object(experiments.subprocess, 'run') as execute:
                experiments.evaluate(args)
            self.assertTrue(execute.called)

    def test_evaluation_still_accepts_historical_guidance_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            experiments._write_json(root / 'experiment.json', {'condition': 'L5', 'dataset': '/dataset'})
            training = root / 'training'
            checkpoint = training / 'checkpoints' / 'step-000004096'
            checkpoint.mkdir(parents=True)
            experiments._write_json(training / 'protocol.json', {'identity': 'historic'})
            files = {}
            for name in ('model.zip', 'rng.pt', 'samplers.json'):
                (checkpoint / name).write_bytes(b'data')
                files[name] = experiments._hash(checkpoint / name)
            experiments._write_json(checkpoint / 'manifest.json',
                                    {'version': 'oracle-checkpoint-v1', 'identity': 'historic',
                                     'timesteps': 4096, 'files': files})
            args = types.SimpleNamespace(output=root, checkpoint='latest', horizon=120)
            with patch('pokemon_game.guidance_training.verify'), \
                 patch.object(experiments.subprocess, 'run') as execute:
                experiments.evaluate(args)
            self.assertTrue(execute.called)


class GuidanceIntegrityTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / 'source').mkdir()
        (self.root / 'source' / 'runner.py').write_text('original')
        (self.root / 'dataset').mkdir()
        (self.root / 'dataset' / 'manifest.json').write_text('{}')
        (self.root / 'model.zip').write_text('model')
        spec = {'source_sha256': {'runner.py': guidance.digest(self.root / 'source' / 'runner.py')},
                'index': str(self.root), 'index_sha256': {},
                'memory': str(self.root), 'memory_sha256': {},
                'embedding_snapshot': str(self.root), 'embedding_sha256': {},
                'dataset': str(self.root / 'dataset'),
                'dataset_sha256': guidance.digest(self.root / 'dataset' / 'manifest.json'),
                'b2_checkpoint': str(self.root / 'model.zip'),
                'b2_sha256': guidance.digest(self.root / 'model.zip')}
        guidance.write_json(self.root / 'experiment.json', spec)
        (self.root / 'experiment.sha256').write_text(guidance.digest(self.root / 'experiment.json'))

    def test_matching_inputs_and_source_tampering(self):
        self.assertIn('source_sha256', guidance.verify(self.root))
        (self.root / 'source' / 'runner.py').write_text('changed')
        with self.assertRaisesRegex(ValueError, 'Frozen source changed'):
            guidance.verify(self.root)

    def test_rejects_changed_checkpoint(self):
        (self.root / 'model.zip').write_text('changed')
        with self.assertRaisesRegex(ValueError, 'B2 checkpoint changed'):
            guidance.verify(self.root)

    def test_never_overwrites_existing_experiment(self):
        with self.assertRaises(FileExistsError):
            guidance.prepare(self.root, condition='L0', target=4096)
        self.assertTrue((self.root / 'experiment.json').exists())

    def test_checkpoint_interval_is_validated(self):
        with self.assertRaisesRegex(ValueError, 'Checkpoint interval'):
            guidance.prepare(self.root / 'new', condition='L1', target=4096, checkpoint_interval=123)

    def test_rollout_and_minibatch_validation(self):
        self.assertEqual(guidance.rollout_quantum(3, 128), 384)
        self.assertEqual(guidance.choose_batch_size(384), 384)
        self.assertEqual(guidance.choose_batch_size(768), 384)
        for workers, steps in ((0, 128), (2, 0), (1, 1)):
            with self.assertRaises(ValueError):
                guidance.rollout_quantum(workers, steps)
        for batch in (1, 129, 385):
            with self.assertRaises(ValueError):
                guidance.choose_batch_size(384, batch)

    def test_checkpoint_tracks_rollout_configuration_and_samplers(self):
        (self.root / 'checkpoints').mkdir()
        class Model:
            num_timesteps = 384
            def save(self, path):
                Path(path).write_bytes(b'policy')
        class Env:
            def env_method(self, name):
                return [{'worker_id': i} for i in range(3)]
        checkpoint = guidance.save_checkpoint(Model(), Env(), self.root, 'run', 3, 128)
        manifest = guidance.validate_checkpoint(checkpoint, 'run', 3, 128)
        self.assertEqual((manifest['timesteps'], manifest['workers']), (384, 3))
        with self.assertRaisesRegex(ValueError, 'configuration'):
            guidance.validate_checkpoint(checkpoint, 'run', 4, 128)
        wrong_path = checkpoint.with_name('step-000000768')
        checkpoint.rename(wrong_path)
        with self.assertRaisesRegex(ValueError, 'transition count'):
            guidance.validate_checkpoint(wrong_path, 'run', 3, 128)
        wrong_path.rename(checkpoint)
        (checkpoint / 'model.zip').write_bytes(b'corrupted')
        with self.assertRaisesRegex(ValueError, 'checksum'):
            guidance.validate_checkpoint(checkpoint, 'run', 3, 128)

    def test_broker_accepts_worker_indices_above_the_old_limit(self):
        from pokemon_game import l_guidance_runner_v2 as runner
        class Selector:
            def __init__(self, *args, **kwargs):
                pass
            def __call__(self, state, reason):
                return {'kind': 'reach_map', 'map_id': 2}
        response = types.SimpleNamespace(raise_for_status=lambda: None,
            json=lambda: {'models': [{'name': runner.MODEL, 'digest': 'digest'}]})
        requests = queue.Queue()
        requests.put({'worker': 11, 'request_id': 42, 'state': {}, 'reason': 'test'})
        requests.put(None)
        responses = [queue.Queue() for _ in range(12)]
        ready = queue.Queue()
        previous_workers = runner.WORKERS
        try:
            with patch('pokemon_game.strict_goal_executive_v1.StrictGoalSelector', Selector), \
                 patch.object(runner.requests, 'get', return_value=response):
                guidance.run_broker(12, 'L2', requests, responses, ready, self.root, None, None, 'digest')
        finally:
            runner.WORKERS = previous_workers
        self.assertTrue(ready.get_nowait()['ok'])
        self.assertEqual(responses[11].get_nowait()['request_id'], 42)

    def test_knowledge_manifests_match_each_condition(self):
        guidance.validate_knowledge_hashes(guidance.guidance_mode('L0'), {}, {}, {})
        index = {'chunks.json': 'a', 'pokemon.index': 'b', 'index_metadata.json': 'c'}
        embedding = {'model.safetensors': 'd'}
        memory = {'memo_manifest.json': 'e', 'model.safetensors': 'f'}
        guidance.validate_knowledge_hashes(guidance.guidance_mode('L5'), index, embedding, memory)
        with self.assertRaisesRegex(ValueError, 'RAG index'):
            guidance.validate_knowledge_hashes(guidance.guidance_mode('L3'), {}, embedding, {})
        with self.assertRaisesRegex(ValueError, 'Memory model'):
            guidance.validate_knowledge_hashes(guidance.guidance_mode('L4'), {}, {}, {})

    def test_scratch_control_does_not_require_the_baseline_suite(self):
        if not (guidance.PRIOR / 'suite.json').exists():
            self.skipTest('Frozen guidance inputs are unavailable')
        output = self.root / 'new'
        guidance.prepare(output, condition='L0', target=8192, seed=17, device='cpu',
                         initialization='scratch', checkpoint_interval=4096,
                         baseline_suite=self.root / 'missing-baseline')
        spec = guidance.verify(output)
        self.assertEqual(spec['condition'], 'L0')
        self.assertEqual(spec['seed'], 17)
        self.assertEqual(spec['checkpoint_interval'], 4096)
        self.assertIsNone(spec['b2_checkpoint'])

    def test_preparation_records_custom_worker_and_rollout_settings(self):
        if not (guidance.PRIOR / 'suite.json').exists():
            self.skipTest('Frozen guidance inputs are unavailable')
        output = self.root / 'custom'
        guidance.prepare(output, condition='L0', target=1152, seed=17, device='cpu',
                         initialization='scratch', workers=3, rollout_steps=128, checkpoint_interval=768)
        spec = guidance.verify(output)
        self.assertEqual((spec['workers'], spec['rollout_steps'], spec['batch_size']), (3, 128, 384))
        self.assertEqual((spec['target'], spec['checkpoint_interval']), (1152, 768))

    def test_g0_reward_is_configurable_for_guidance_conditions(self):
        if not (guidance.PRIOR / 'suite.json').exists() or not (guidance.B_SUITE / 'registry.json').exists():
            self.skipTest('Frozen comparison inputs are unavailable')
        output = self.root / 'new'
        guidance.prepare(output, condition='L2', target=4096, device='cpu',
                         reward='g0', initialization='scratch')
        spec = guidance.verify(output)
        self.assertEqual((spec['condition'], spec['reward_configuration']), ('L2', 'g0'))
        original = guidance.PRIOR / 'source/pokemon_game/l_guidance_runner_v2.py'
        self.assertEqual(guidance.digest(output / 'source/pokemon_game/l_guidance_runner_v2.py'),
                         guidance.digest(original))

    def test_scratch_training_and_resume_restore_the_saved_checkpoint(self):
        root = self.root
        (root / 'source' / 'v2').mkdir()
        spec = {'condition': 'L0', 'seed': 2, 'target': 8192, 'device': 'cpu',
                'checkpoint_interval': 4096, 'dataset': str(root / 'dataset'),
                'index': str(root), 'memory': str(root), 'reward_configuration': 'g0',
                'initialization': 'scratch', 'limitations': []}
        events = []
        fake = types.ModuleType('pokemon_game.l_guidance_runner_v2')
        fake.WORKERS = 8
        fake.hash_obj = lambda value: 'stable-id'
        fake.mp = types.SimpleNamespace(get_context=lambda name: None)
        fake.torch = types.SimpleNamespace(set_num_threads=lambda count: None,
            cuda=types.SimpleNamespace(is_available=lambda: False),
            load=lambda *args, **kwargs: {'python': random.getstate(), 'numpy': np.random.get_state(),
                                          'torch': b'rng', 'cuda': None},
            set_rng_state=lambda state: events.append('restored_torch_rng'))
        fake.np = np

        class Dataset:
            def __init__(self, path, rom):
                self.root = Path(path)
                self.states = {'train': {'split': 'train', 'file': 'start.state'}}

        class Env:
            def __init__(self, factories, start_method):
                events.append(('workers', len(factories)))
            def env_method(self, method, value, indices):
                events.append(('sampler', indices))
            def close(self):
                events.append('closed')

        class Recorder:
            def __init__(self, output, identity):
                self.output, self.identity, self.counts = output, identity, {}

        class Model:
            def __init__(self, *args, **kwargs):
                self.num_timesteps = 0
                self.n_steps, self.n_envs = 512, 8
                events.append(('initial_policy', kwargs['seed'], kwargs['device']))
            @classmethod
            def load(cls, path, env, device):
                model = cls(seed=2, device=device)
                model.num_timesteps = 4096
                events.append(('loaded', str(path)))
                return model
            def save(self, path):
                Path(path).write_bytes(b'initial')
            def learn(self, total_timesteps, callback, reset_num_timesteps):
                events.append(('learn', total_timesteps, reset_num_timesteps))
                self.num_timesteps += total_timesteps

        fake.SubprocVecEnv, fake.Recorder, fake.PPO = Env, Recorder, Model
        fake.validate_checkpoint = lambda path, identity: {'timesteps': 4096}
        fake.save_checkpoint = lambda *args: None
        oracle = types.ModuleType('pokemon_game.oracle_navigation_v2')
        oracle.OracleDataset = Dataset
        previous_path, previous_cwd = sys.path[:], Path.cwd()
        try:
            with patch.object(guidance, 'verify', return_value=spec), \
                 patch.object(guidance, 'validate_checkpoint', return_value={'timesteps': 4096}), \
                 patch.object(guidance, 'save_checkpoint'), \
                 patch.object(pokemon_game, 'l_guidance_runner_v2', fake, create=True), \
                 patch.dict(sys.modules, {'pokemon_game.l_guidance_runner_v2': fake,
                                         'pokemon_game.oracle_navigation_v2': oracle}):
                guidance.run(root)
                self.assertIn(('initial_policy', 2, 'cpu'), events)
                self.assertIn(('learn', 8192, True), events)
                checkpoint = root / 'training/checkpoints/step-000004096'
                checkpoint.mkdir()
                (checkpoint / 'samplers.json').write_text(json.dumps([{}] * 8))
                (checkpoint / 'rng.pt').write_bytes(b'placeholder')
                events.clear()
                guidance.run(root)
                self.assertIn(('learn', 4096, False), events)
                self.assertIn('restored_torch_rng', events)
                self.assertEqual(sum(isinstance(x, tuple) and x[0] == 'sampler' for x in events), 8)
        finally:
            os.chdir(previous_cwd)
            sys.path[:] = previous_path


if __name__ == '__main__':
    unittest.main()
