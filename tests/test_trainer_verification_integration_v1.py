"""Replay a real cartridge battle; altered stats are test fixtures, not evidence of skill."""
from pathlib import Path
import unittest

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from pokemon_game.battle_env import PLAYER
from pokemon_game.state_encoder import load_lookups
from pokemon_game.trainer_verification_v1 import TrainerEvidenceHandoff


class Tests(unittest.TestCase):
    def test_real_rival_victory_requires_new_trainer_flag(self):
        root=Path(__file__).resolve().parents[1];rom=root/'PokemonRed.gb'
        snapshot=root/'pokemon_game/data/strategic-battle-20261202/prepared-trainer-v2/trainer.state'
        if not rom.exists() or not snapshot.exists():self.skipTest('ROM and trainer snapshot required')
        from pyboy import PyBoy
        pyboy=PyBoy(str(rom),window='null')
        try:
            with snapshot.open('rb') as stream:pyboy.load_state(stream)
            m=pyboy.memory
            # Boost the test fixture in isolated RAM to make the real game
            # produce a win. This is not a naturally achieved battle result.
            for a in (0xD16C,0xD18D,PLAYER+1,PLAYER+15):m[a]=1;m[a+1]=244
            for a in (0xD18F,0xD191,0xD193,0xD195,PLAYER+17,PLAYER+19,PLAYER+21,PLAYER+23):m[a]=0;m[a+1]=250
            class Base(gym.Env):
                observation_space=spaces.Box(0,255,(1,),dtype=np.uint8)
                action_space=spaces.Discrete(1)
                def __init__(self):self.pyboy=pyboy
                def step(self,action):
                    self.pyboy.tick(24,False)
                    return np.zeros(1,dtype=np.uint8),0.,False,False,{}
                def update_seen_coords(self):pass
                def update_explore_map(self):pass
                def update_heal_reward(self):pass
                def update_reward(self):return 0.
                def read_hp_fraction(self):return 1.
                def update_map_progress(self):pass
                def _get_obs(self):return np.zeros(1,dtype=np.uint8)
            base=Base();env=TrainerEvidenceHandoff(base,load_lookups(root/'pokemon_rag/data/pret-pokered/processed/lookups.json'))
            _,_,_,_,info=env.step(0)
            self.assertEqual(info['battle_handoff']['outcome'],'ended_unverified')
            self.assertEqual(info['battle_handoff']['mapped_event'],'EVENT_BEAT_ROUTE22_RIVAL_1ST_BATTLE')
            verified=None
            for _ in range(12):
                _,_,_,_,info=env.step(0)
                if info.get('trainer_verification'):
                    verified=info['trainer_verification'];break
            self.assertIsNotNone(verified)
            self.assertEqual(verified['classification'],'verified_victory')
            self.assertFalse(verified['event_before']);self.assertTrue(verified['event_after'])
            self.assertGreaterEqual(verified['stable_samples'],2)
            self.assertGreater(verified['experience_gained'],0)
            self.assertGreater(verified['opponent_progression'],0)
        finally:pyboy.stop(save=False)


if __name__=='__main__':unittest.main()
