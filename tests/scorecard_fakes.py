"""Small emulator stand-ins shared by the common evaluation tests."""

import json
from pathlib import Path

import gymnasium as gym
import numpy as np

from pokemon_game.emulator_simulator import BATTLE_FLAG
from pokemon_game.state_encoder import MAP_ID, PARTY_COUNT, X_COORD, Y_COORD


class FakeBoy:
    def __init__(self):
        self.memory = bytearray(65536)

    def save_state(self, stream):
        memory = self.memory
        stream.write(json.dumps({'map': memory[MAP_ID], 'x': memory[X_COORD],
                                 'y': memory[Y_COORD], 'party': memory[PARTY_COUNT],
                                 'battle': memory[BATTLE_FLAG]}).encode())

    def stop(self, save=False):
        pass


class FakeGame(gym.Env):
    def __init__(self, path):
        self.init_state = str(path)
        self.pyboy = FakeBoy()
        self.next_position = (1, 0, 0)
        self.done_next = False
        self.next_info = {}

    def reset(self, **kwargs):
        data = json.loads(Path(self.init_state).read_text())
        for key, address in (('map', MAP_ID), ('x', X_COORD), ('y', Y_COORD),
                             ('party', PARTY_COUNT), ('battle', BATTLE_FLAG)):
            self.pyboy.memory[address] = data[key]
        self.recent_screens = np.zeros((2, 2, 3), dtype=np.uint8)
        self.last_health, self.party_size = 1.0, 0
        return {'screens': self.recent_screens.copy()}, {}

    def read_hp_fraction(self):
        return 1.0

    def step(self, action):
        memory = self.pyboy.memory
        memory[MAP_ID], memory[X_COORD], memory[Y_COORD] = self.next_position
        done, self.done_next = self.done_next, False
        info, self.next_info = self.next_info, {}
        return {'screens': self.recent_screens.copy()}, 1.0, False, done, info
