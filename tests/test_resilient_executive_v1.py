import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest

import gymnasium as gym
from gymnasium import spaces
import numpy as np
from stable_baselines3.common.vec_env import SubprocVecEnv

from pokemon_game.executive_goals import GOAL_KEY
from pokemon_game.resilient_executive_v1 import ResilientExecutive, terminate_vec_env
from pokemon_game.l2_resilient_continuation_v1 import BoundedSubprocVecEnv, ImportedWorldStarts
from pokemon_game.state_encoder import (PARTY_COUNT, PARTY_HP, PARTY_MAX_HP,
    PARTY_SPECIES, encode_state, load_lookups)
from test_executive_goals import FakeGame, flags, state


class SnapshotFake(FakeGame):
    def __init__(self):
        super().__init__(); self.pending = 'safe'; self.invalid = False
    def save_state(self, stream):
        stream.write(bytes(self.memory))
    def step(self, action):
        result = super().step(action); self.invalid = True
        return result


def invalid_reader(memory, lookup):
    if memory[PARTY_COUNT] == 9:
        raise ValueError('different state failure')
    if memory[PARTY_COUNT] == 1:
        raise ValueError('Invalid party HP; snapshot may be inconsistent')
    return state(memory, lookup)


class CorruptOnStep(SnapshotFake):
    def step(self, action):
        result = super().step(action); self.memory[PARTY_COUNT] = 1
        self.memory[PARTY_SPECIES] = 177
        return result


class CorruptFirstReset(SnapshotFake):
    def reset(self, **kwargs):
        obs, info = super().reset(**kwargs)
        self.memory[PARTY_COUNT] = 0
        if self.pending:
            self.memory[PARTY_COUNT] = 1
        return obs, info


class BlockEnv(gym.Env):
    def __init__(self):
        self.observation_space = spaces.Box(0, 1, (1,), dtype=np.float32)
        self.action_space = spaces.Discrete(2)
    def reset(self, **kwargs):
        return np.zeros(1, dtype=np.float32), {}
    def step(self, action):
        time.sleep(60)
        return np.zeros(1, dtype=np.float32), 0., False, False, {}


class ExitEnv(BlockEnv):
    def step(self, action):
        os._exit(3)


class Tests(unittest.TestCase):
    def test_imports_all_worker_worlds_from_real_checkpoint(self):
        root=Path(__file__).resolve().parents[1]
        path=root/'pokemon_game/data/l2-recovery-50m-32w-cuda-20261202/checkpoints/step-001966080/samplers.json'
        if not path.exists():
            self.skipTest('L2 checkpoint required')
        rows=json.loads(path.read_text())
        class Dataset:
            root=Path('/tmp')
            states={'start':{'id':'start','file':'start.state','split':'train'}}
        with tempfile.TemporaryDirectory() as tmp:
            for worker,row in enumerate(rows):
                env=ImportedWorldStarts(SnapshotFake(),Dataset(),worker,tmp)
                env.restore_sampler(row)
                if row.get('resume_world'):
                    self.assertEqual(env.pending['sha256'],row['resume_world']['sha256'])
                    self.assertTrue(Path(env.pending['path']).is_file())
                    self.assertNotEqual(env.pending['path'],row['resume_world']['path'])

    def test_quarantines_bad_party_and_keeps_transition(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = CorruptOnStep()
            env = ResilientExecutive(base, flags(), lambda s,r:{'kind':'reach_map','map_id':2},
                state_reader=invalid_reader, diagnostic_dir=tmp, worker_id=3)
            env.reset()
            obs, reward, terminated, truncated, info = env.step(0)
            self.assertEqual((reward, terminated, truncated), (2.5, False, True))
            self.assertIn(GOAL_KEY, obs)
            event = info['invalid_executive_state']
            self.assertEqual(event['party'][0]['max_hp'], 0)
            self.assertEqual(base.pending, 'safe')
            self.assertTrue(Path(event['snapshot']).exists())
            self.assertEqual(json.loads((Path(tmp)/'worker-3/events.jsonl').read_text())['sha256'], event['sha256'])

    def test_other_state_errors_are_not_hidden(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=CorruptOnStep()
            env=ResilientExecutive(base,flags(),lambda s,r:{'kind':'reach_map','map_id':2},
                state_reader=lambda m,l: state(m,l) if not base.invalid else (_ for _ in ()).throw(ValueError('other')),
                diagnostic_dir=tmp,worker_id=0)
            env.reset()
            with self.assertRaisesRegex(ValueError,'other'):
                env.step(0)

    def test_bad_restored_world_is_quarantined_then_falls_back(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=CorruptFirstReset()
            env=ResilientExecutive(base,flags(),lambda s,r:{'kind':'reach_map','map_id':2},
                state_reader=invalid_reader, diagnostic_dir=tmp,worker_id=0)
            _,info=env.reset()
            self.assertIsNone(base.pending)
            self.assertEqual(info['quarantined_reset']['phase'],'reset')
            self.assertTrue(Path(info['quarantined_reset']['snapshot']).exists())

    def test_blocked_subprocess_cleanup_is_bounded(self):
        env=SubprocVecEnv([BlockEnv],start_method='forkserver')
        env.reset(); env.step_async(np.array([0]))
        begin=time.monotonic(); terminate_vec_env(env,timeout=2)
        self.assertLess(time.monotonic()-begin, 4)
        self.assertTrue(all(not p.is_alive() for p in env.processes))

    def test_dead_worker_and_blocked_peer_do_not_hang_close(self):
        env=BoundedSubprocVecEnv([ExitEnv,BlockEnv],start_method='forkserver')
        env.reset(); env.step_async(np.array([0,0]))
        with self.assertRaises((EOFError,ConnectionResetError)):
            env.step_wait()
        begin=time.monotonic(); env.close()
        self.assertLess(time.monotonic()-begin, 4)
        self.assertTrue(all(not p.is_alive() for p in env.processes))

    def test_real_emulator_quarantines_inconsistent_hp(self):
        root=Path(__file__).resolve().parents[1]; rom=root/'PokemonRed.gb'
        save=root/'pokemon_game/data/cache-benchmark-20261127/pallet-post-starter.state'
        if not rom.exists() or not save.exists():
            self.skipTest('ROM and save required')
        from pyboy import PyBoy
        with tempfile.TemporaryDirectory() as tmp:
            class RealMemoryGame(FakeGame):
                def __init__(self):
                    super().__init__(); self.pyboy=PyBoy(str(rom),window='null'); self.pending='safe'
                def reset(self,**kwargs):
                    with save.open('rb') as f:self.pyboy.load_state(f)
                    return {'image':np.array([0],dtype=np.uint8)},{}
                def step(self,action):
                    self.pyboy.tick(1,False)
                    m=self.pyboy.memory; m[PARTY_HP]=0xff; m[PARTY_HP+1]=0xff
                    return {'image':np.array([0],dtype=np.uint8)},1.,False,False,{}
            base=RealMemoryGame()
            try:
                lookups=load_lookups(root/'pokemon_rag/data/pret-pokered/processed/lookups.json')
                env=ResilientExecutive(base,lookups,lambda s,r:{'kind':'reach_map','map_id':2},
                    diagnostic_dir=tmp,worker_id=4)
                env.reset(); _,_,_,truncated,info=env.step(0)
                self.assertTrue(truncated)
                snapshot=Path(info['invalid_executive_state']['snapshot'])
                with snapshot.open('rb') as f:base.pyboy.load_state(f)
                with self.assertRaisesRegex(ValueError,'Invalid party HP'):
                    encode_state(base.pyboy.memory,lookups)
            finally:
                base.pyboy.stop(save=False)

    def test_real_parent_world_restores_and_steps(self):
        root=Path(__file__).resolve().parents[1]
        ckpt=root/'pokemon_game/data/l2-recovery-50m-32w-cuda-20261202/checkpoints/step-001966080/samplers.json'
        data=root/'pokemon_game/data/oracle-goal-states-v2-20261202'
        rom=root/'PokemonRed.gb'
        if not all(x.exists() for x in (ckpt,data,rom)):
            self.skipTest('L2 checkpoint, dataset and ROM required')
        from pokemon_game.adaptive_curriculum import AdaptiveStarts
        from pokemon_game.battle_recovery_handoff_v1 import BattleRecoveryHandoff
        from pokemon_game.oracle_navigation_v2 import OracleDataset
        old=os.getcwd();sys.path.insert(0,str(root/'v2'));os.chdir(root/'v2')
        try:
            from red_gym_env_v2 import RedGymEnv
            with tempfile.TemporaryDirectory() as tmp:
                dataset=OracleDataset(data,rom)
                initial=dataset.root/next(x['file'] for x in dataset.states.values() if x['split']=='train')
                config={'headless':True,'save_final_state':False,'early_stop':False,'action_freq':24,
                    'init_state':str(initial),'max_steps':5000,'print_rewards':False,'save_video':False,
                    'fast_video':True,'session_path':Path(tmp),'gb_path':str(rom),'debug':False,
                    'reward_scale':.5,'explore_weight':.25,
                    'rewards':{'level':True,'opponent_level':True,'death_penalty':True}}
                base=RedGymEnv(config);base.pyboy.set_emulation_speed(0)
                try:
                    starts=ImportedWorldStarts(AdaptiveStarts(BattleRecoveryHandoff(base,record_details=False),
                        initial,Path(tmp)/'archive','initial'),dataset,0,tmp)
                    starts.restore_sampler(json.loads(ckpt.read_text())[0])
                    lookups=load_lookups(root/'pokemon_rag/data/pret-pokered/processed/lookups.json')
                    env=ResilientExecutive(starts,lookups,lambda s,r:{'kind':'null'},
                        diagnostic_dir=Path(tmp)/'invalid',worker_id=0)
                    obs,info=env.reset()
                    self.assertEqual(info['guidance_start'],'worker_world')
                    self.assertIn(GOAL_KEY,obs)
                    for _ in range(8):
                        obs,reward,terminated,truncated,info=env.step(0)
                        if terminated or truncated:
                            break
                    self.assertNotIn('invalid_executive_state',info)
                finally:
                    base.pyboy.stop(save=False)
        finally:
            os.chdir(old);sys.path.remove(str(root/'v2'))


if __name__ == '__main__':
    unittest.main()
