import copy
import hashlib
import json
import os
import subprocess
from pathlib import Path
import sys
import tempfile
import unittest

import gymnasium as gym
import numpy as np

from pokemon_game.adaptive_curriculum import SnapshotArchive
from pokemon_game.spatial_exploration_v4 import PersistentSpatialReward, SnapshotBoundSpatialStarts, SpatialConfig, canonical_hash
from test_exploration_reward_v2 import FakeGame, make_state

ROOT = Path(__file__).resolve().parent.parent


class PersistentTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name); self.initial = self.root/'initial.state'; make_state(self.initial)
        self.base = FakeGame(self.initial)

    def test_restart_counts_and_corruption(self):
        env = PersistentSpatialReward(self.base, worker_id=2)
        env.reset(); self.base.next_position = (1, 1, 0); self.assertAlmostEqual(env.step(2)[-1]['persistent_spatial']['tile_reward'], .01)
        package = json.loads(json.dumps(env.export_worker_memory()))
        restored = PersistentSpatialReward(FakeGame(self.initial), worker_id=2)
        restored.import_worker_memory(package); restored.reset()
        restored.unwrapped.next_position = (1, 1, 0)
        self.assertAlmostEqual(restored.step(2)[-1]['persistent_spatial']['tile_reward'], .01 / 2**.5)
        broken = copy.deepcopy(package); broken['memory']['tiles'][0][-1] = 999
        fresh = PersistentSpatialReward(FakeGame(self.initial), worker_id=2)
        with self.assertRaises(ValueError): fresh.import_worker_memory(broken)
        with self.assertRaises(ValueError): PersistentSpatialReward(FakeGame(self.initial), worker_id=1).import_worker_memory(package)
        with self.assertRaises(RuntimeError): restored.import_worker_memory(package)
        statefile = self.root/'worker.json'; statefile.write_text(json.dumps(package))
        code = '''import json,sys
sys.path.insert(0, "tests")
from test_exploration_reward_v2 import FakeGame
from pokemon_game.spatial_exploration_v4 import PersistentSpatialReward
e=PersistentSpatialReward(FakeGame(sys.argv[1]),worker_id=2)
e.import_worker_memory(json.load(open(sys.argv[2])))
e.reset(); e.unwrapped.next_position=(1,1,0)
print(e.step(2)[-1]["persistent_spatial"]["tile_reward"])
'''
        child = subprocess.run([sys.executable, '-c', code, str(self.initial), str(statefile)], cwd=ROOT,
                               text=True, capture_output=True, check=True)
        self.assertAlmostEqual(float(child.stdout.strip()), .01 / 2**.5)

    def test_all_exponents_caps_and_nonqualifying_edge(self):
        for p in (.5, .75, 1.):
            env = PersistentSpatialReward(FakeGame(self.initial), SpatialConfig(decay_exponent=p, map_reward=0, tile_episode_budget=.015))
            for n in range(1, 4):
                env.reset(); env.unwrapped.next_position = (1,1,0)
                self.assertAlmostEqual(env.step(2)[-1]['persistent_spatial']['tile_reward'], .01/n**p)
        env = PersistentSpatialReward(self.base); env.reset()
        self.base.next_position = (1, 2, 0)
        d = env.step(4)[-1]['persistent_spatial']
        self.assertEqual(d['tile_reward'], 0); self.assertEqual(d['unique_worker_edges'], 1)
        self.assertEqual(d['totals']['observed_unrewarded_displacements'], 1)

    def test_conditional_edge_uses_persistent_worker_knowledge(self):
        env = PersistentSpatialReward(self.base); env.reset()
        # First episode establishes B and C; A-C is never traversed.
        self.base.next_position = (1,1,0); env.step(2)
        self.base.next_position = (1,1,1); env.step(2)
        env.reset()
        # C is new in this episode, but is already known to this worker.
        self.base.next_position = (1,0,1); env.step(2)
        self.base.next_position = (1,1,1)
        info = env.step(2)[-1]['persistent_spatial']
        self.assertAlmostEqual(info['edge_reward'], .005)
        self.assertAlmostEqual(info['tile_reward'], .01 / 2**.5)

    def test_independent_budgets_and_lost_reward(self):
        config = SpatialConfig(tile_episode_budget=.015, map_episode_budget=.30, edge_episode_budget=.005)
        env = PersistentSpatialReward(self.base, config); env.reset()
        def move(p):
            self.base.next_position = p
            return env.step(2)[-1]['persistent_spatial']
        self.assertAlmostEqual(move((2,0,0))['map_reward'], .25)
        second = move((3,0,0))
        self.assertAlmostEqual(second['tile_reward'], .005)
        self.assertAlmostEqual(second['map_reward'], .05)
        self.assertAlmostEqual(move((1,0,0))['edge_reward'], .005)
        move((1,1,0))
        capped = move((2,0,0))
        self.assertEqual(capped['edge_reward'], 0)
        self.assertAlmostEqual(capped['edge_lost_to_cap'], .005)
        self.assertGreater(capped['totals']['lost_to_cap'], .005)

    def test_lineage_bound_to_actual_snapshot(self):
        archive = SnapshotArchive(self.root/'archive', overworld_only=True)
        parent = SnapshotBoundSpatialStarts(PersistentSpatialReward(self.base), self.initial, archive.directory, 'initial')
        parent.reset(); self.base.next_position = (1,1,0); self.base.done_next = True
        candidate = parent.step(2)[-1]['curriculum_episode']
        self.assertEqual(candidate['exploration_lineage_v2']['snapshot_sha256'], hashlib.sha256(candidate['snapshot']).hexdigest())
        archive.publish([candidate], 1)
        child = SnapshotBoundSpatialStarts(PersistentSpatialReward(FakeGame(self.initial), worker_id=1), self.initial, archive.directory, 'best')
        _, info = child.reset(); self.assertEqual(info['curriculum_start']['source'], 'best')
        self.assertEqual(child.env.inherited_tiles, 2)
        manifest = json.loads(archive.manifest.read_text()); line = manifest['states']['best']['exploration_lineage_v2']
        line['snapshot_sha256'] = 'a'*64; manifest['states']['best']['exploration_lineage_sha256'] = canonical_hash(line)
        archive.manifest.write_text(json.dumps(manifest))
        _, info = child.reset(); self.assertEqual(info['curriculum_start']['source'], 'initial_fallback')

    def test_checkpoint_packages_policy_workers_and_archive(self):
        from pokemon_game.spatial_experiment_v4 import write_checkpoint, read_checkpoint
        config = SpatialConfig()
        wrapped = PersistentSpatialReward(self.base, config, worker_id=0)
        wrapped.reset(); self.base.next_position = (1, 1, 0); wrapped.step(2)
        class DummyVec:
            def env_method(self, name): return [getattr(wrapped, name)()]
        class DummyModel:
            num_timesteps = 12
            def save(self, path): Path(path).write_bytes(b'policy')
        protocol = {'workers':1,'n_steps':8,'batch_size':8,'seed':0,'max_steps':10,'device':'cpu',
                    'rom_sha256':'r','initial_sha256':'s','spatial_config':{},'source_sha256':{},'dependencies':{}}
        archive = SnapshotArchive(self.root/'archive')
        archive_base = FakeGame(self.initial)
        parent = SnapshotBoundSpatialStarts(PersistentSpatialReward(archive_base), self.initial, archive.directory, 'initial')
        parent.reset(); archive_base.next_position = (1,1,0); archive_base.done_next = True
        archive.publish([parent.step(2)[-1]['curriculum_episode']], 1)
        path = write_checkpoint(DummyModel(), DummyVec(), archive, self.root, 1, protocol)
        _, manifest = read_checkpoint(path, protocol)
        self.assertEqual(manifest['timesteps'],12)
        self.assertIn('archive/current.json', manifest['files'])
        saved_archive = SnapshotArchive(path/'archive')
        child = SnapshotBoundSpatialStarts(PersistentSpatialReward(FakeGame(self.initial), worker_id=1), self.initial, saved_archive.directory, 'best')
        self.assertEqual(child.reset()[1]['curriculum_start']['source'], 'best')
        fresh = PersistentSpatialReward(FakeGame(self.initial), config, worker_id=0)
        fresh.import_worker_memory(json.loads((path/'worker-000.json').read_text()))
        self.assertEqual(fresh.tile_visits[(1,1,0)],1)
        (path/'model.zip').write_bytes(b'corrupt')
        with self.assertRaises(ValueError): read_checkpoint(path, protocol)


@unittest.skipUnless((ROOT/'PokemonRed.gb').exists() and (ROOT/'pokemon_game/data/cache-benchmark-20261127/pallet-post-starter.state').exists(), 'ROM and save required')
class RealEmulatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.oldcwd = os.getcwd(); sys.path.insert(0,str(ROOT/'v2')); os.chdir(ROOT/'v2')
        from red_gym_env_v2 import RedGymEnv
        cls.Red = RedGymEnv

    @classmethod
    def tearDownClass(cls): os.chdir(cls.oldcwd)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name); self.start = ROOT/'pokemon_game/data/cache-benchmark-20261127/pallet-post-starter.state'
        self.config = {'headless': True, 'save_final_state':False,'early_stop':False,'action_freq':24,'init_state':str(self.start),
          'max_steps':8,'print_rewards':False,'save_video':False,'fast_video':True,'session_path':self.root/'sessions',
          'gb_path':str(ROOT/'PokemonRed.gb'),'debug':False,'reward_scale':.5,'explore_weight':0,'rewards':{}}

    def create(self, archive, role):
        from pokemon_game.battle_handoff import WildBattleHandoff
        base = self.Red(self.config); base.pyboy.set_emulation_speed(0)
        return SnapshotBoundSpatialStarts(PersistentSpatialReward(WildBattleHandoff(base)), self.start, archive, role)

    def test_real_snapshot_restore_and_revisit(self):
        archive = SnapshotArchive(self.root/'archive', overworld_only=True)
        parent = self.create(archive.directory, 'initial')
        try:
            obs, info = parent.reset(); self.assertEqual(obs['screens'].shape, (72,80,3))
            self.assertEqual(parent.observation_space, parent.unwrapped.observation_space)
            positions=[]
            for action in [1,1,1,3,3,3,3,3]:
                obs, _, term, trunc, info = parent.step(action); positions.append(info['persistent_spatial']['position'])
            self.assertTrue(trunc); self.assertEqual(positions[-1], [0,9,7])
            candidate = info['curriculum_episode']; self.assertTrue(candidate['eligible'])
            archive.publish([candidate], 1)
        finally: parent.close()
        child = self.create(archive.directory, 'best')
        try:
            _, info = child.reset(); self.assertEqual(info['curriculum_start']['source'], 'best')
            self.assertEqual([info['curriculum_start'][k] for k in ('map_id','x','y')], positions[-1])
            self.assertGreaterEqual(child.env.inherited_tiles, 8)
            _, _, _, _, info = child.step(0)
            self.assertEqual(info['persistent_spatial']['position'], positions[-2])
            self.assertEqual(info['persistent_spatial']['tile_reward'], 0)
            self.assertEqual(info['persistent_spatial']['edge_reward'], 0)
        finally: child.close()

    def test_real_map_transition_and_injected_displacement(self):
        self.config['max_steps']=20
        env = self.create(self.root/'archive', 'initial')
        try:
            env.reset(); rows=[]
            for action in [1,1,1,3,3,3,3,3,2,3,3,3,3,3,3,3,3]:
                _,_,_,_,info=env.step(action); rows.append(info['persistent_spatial'])
            self.assertEqual(rows[-1]['position'][0], 12)
            self.assertEqual(rows[-1]['map_reward'], .25)
            old = env.env.position()
            # Real emulator memory, injected displacement via non-directional input; not a naturally triggered script.
            env.unwrapped.pyboy.memory[0xD362] = (old[1]+1) % 255
            _,_,_,_,info=env.step(4)
            self.assertFalse(info['persistent_spatial']['qualified_movement'])
            self.assertEqual(info['persistent_spatial']['tile_reward'], 0)
        finally: env.close()

    def test_real_wild_battle_handoff_excludes_novelty(self):
        battle = ROOT/'pokemon_game/data/battle-development/entry.state'
        if not battle.exists(): self.skipTest('Saved wild-battle state unavailable')
        self.start = battle; self.config['init_state'] = str(battle); self.config['max_steps'] = 20
        env = self.create(self.root/'archive', 'initial')
        try:
            _, initial = env.reset()
            self.assertEqual(initial['curriculum_start']['mode'], 'wild_battle')
            _, _, _, _, info = env.step(4)
            self.assertIn('battle_handoff', info)
            self.assertFalse(info['persistent_spatial']['qualified_movement'])
            self.assertEqual(info['persistent_spatial']['tile_reward'], 0)
            self.assertEqual(info['persistent_spatial']['map_reward'], 0)
            self.assertEqual(info['persistent_spatial']['edge_reward'], 0)
        finally: env.close()

    def test_real_emulator_with_injected_directional_script_marker(self):
        from pokemon_game.battle_handoff import WildBattleHandoff
        from pokemon_game.state_encoder import X_COORD
        class ScriptMarker(gym.Wrapper):
            def step(self, action):
                obs, reward, terminated, truncated, info = self.env.step(action)
                self.unwrapped.pyboy.memory[X_COORD] = (self.unwrapped.pyboy.memory[X_COORD] + 1) % 255
                return obs, reward, terminated, truncated, {**info, 'scripted_displacement': True}
        base = self.Red(self.config); base.pyboy.set_emulation_speed(0)
        env = SnapshotBoundSpatialStarts(PersistentSpatialReward(ScriptMarker(WildBattleHandoff(base))), self.start, self.root/'archive', 'initial')
        try:
            env.reset(); _, _, _, _, info = env.step(2)
            self.assertFalse(info['persistent_spatial']['qualified_movement'])
            self.assertEqual(info['persistent_spatial']['tile_reward'], 0)
            self.assertEqual(info['persistent_spatial']['totals']['observed_unrewarded_displacements'], 1)
        finally: env.close()

    def test_real_subprocess_checkpoint_restart_without_training(self):
        from stable_baselines3 import PPO
        from stable_baselines3.common.vec_env import SubprocVecEnv
        import torch
        from pokemon_game.spatial_experiment_v4 import make_env, write_checkpoint, read_checkpoint
        torch.set_num_threads(1)
        archive = SnapshotArchive(self.root/'archive')
        protocol = {'workers':4,'n_steps':2,'batch_size':8,'seed':0,'max_steps':8,'device':'cpu',
                    'rom_sha256':'r','initial_sha256':'s','spatial_config':{},'source_sha256':{},'dependencies':{}}
        def create_vec():
            return SubprocVecEnv([make_env(self.config, archive.directory, 'initial', SpatialConfig(), i)
                                  for i in range(4)], start_method='forkserver')
        env = create_vec()
        try:
            env.reset(); env.step(np.array([1,1,1,1]))
            before = env.env_method('export_worker_memory')
            self.assertTrue(all(x['memory']['tiles'] for x in before))
            model = PPO('MultiInputPolicy', env, n_steps=2, batch_size=8, n_epochs=1, device='cpu')
            teacher_path = ROOT/'v2/runs/poke_125829120_steps.zip'
            if teacher_path.exists():
                teacher = PPO.load(str(teacher_path), device='cpu')
                self.assertEqual(teacher.observation_space, model.observation_space)
                self.assertEqual(teacher.action_space, model.action_space)
                model.policy.load_state_dict(teacher.policy.state_dict(), strict=True)
            path = write_checkpoint(model, env, archive, self.root, 1, protocol)
        finally: env.close()
        path, _ = read_checkpoint(path, protocol)
        env = create_vec()
        try:
            for i in range(4):
                env.env_method('import_worker_memory', json.loads((path/f'worker-{i:03}.json').read_text()), indices=i)
            self.assertEqual(env.env_method('export_worker_memory'), before)
            model = PPO.load(str(path/'model.zip'), env=env, device='cpu')
            env.reset()
            self.assertEqual(model.observation_space, model.get_env().observation_space)
        finally: env.close()


if __name__ == '__main__': unittest.main()
