"""Opt-in bounded experience and spatial/visual novelty rewards."""
from collections import Counter
import hashlib
import math

import gymnasium as gym
import numpy as np

from pokemon_game.emulator_simulator import BATTLE_FLAG
from pokemon_game.state_encoder import MAP_ID, X_COORD, Y_COORD


def novelty_key(map_id, x, y, screen):
    """Hash a map/coordinate and coarse quantized screen into one stable key."""
    pixels = np.asarray(screen, dtype=np.uint8)
    if pixels.ndim == 3:
        pixels = pixels[:, :, 0]
    if pixels.ndim != 2 or not pixels.size:
        raise ValueError('Expected a nonempty grayscale or RGB frame')
    rows = np.linspace(0, pixels.shape[0] - 1, 12, dtype=int)
    cols = np.linspace(0, pixels.shape[1] - 1, 10, dtype=int)
    coarse = (pixels[np.ix_(rows, cols)] // 32).astype(np.uint8)
    payload = bytes((map_id, x, y)) + coarse.tobytes()
    return hashlib.blake2b(payload, digest_size=16).digest()


def experience_bonus(events, scale=0.1, max_bonus=0.5, overlevel_margin=5):
    """Favor experience against similarly leveled opponents; cap each handoff."""
    reward = 0.0
    for event in events:
        level, opponent, xp = event['level'], event['opponent_level'], event['experience_gained']
        if not (1 <= level <= 100 and 1 <= opponent <= 100 and xp > 0):
            continue
        if level >= opponent + overlevel_margin:
            continue
        closeness = math.exp(-abs(level - opponent) / 5.0)
        reward += scale * math.log1p(xp) * closeness
    return min(max_bonus, reward)


class RewardFeatures(gym.Wrapper):
    """Reward new hashed location/screen states and level-matched battle XP.

    Counts are per episode. Stationary screen changes earn nothing, and at most
    four distinct screen hashes at a coordinate are rewarded within an episode.
    The base environment's coordinate exploration bonus should be disabled.
    """
    def __init__(self, env, novelty_bonus=0.025):
        super().__init__(env)
        self.novelty_bonus = novelty_bonus

    def _position(self):
        memory = self.unwrapped.pyboy.memory
        return memory[MAP_ID], memory[X_COORD], memory[Y_COORD]

    def _key(self, position):
        return novelty_key(*position, self.unwrapped.pyboy.screen.ndarray)

    def reset(self, **kwargs):
        observation, info = self.env.reset(**kwargs)
        self.seen = set()
        self.per_coordinate = Counter()
        self.previous_position = self._position()
        if self.unwrapped.pyboy.memory[BATTLE_FLAG] == 0:
            self.seen.add(self._key(self.previous_position))
            self.per_coordinate[self.previous_position] = 1
        return observation, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        position = self._position()
        novelty = 0.0
        if self.unwrapped.pyboy.memory[BATTLE_FLAG] == 0 and position != self.previous_position:
            key = self._key(position)
            if key not in self.seen and self.per_coordinate[position] < 4:
                novelty = self.novelty_bonus
                self.per_coordinate[position] += 1
                self.seen.add(key)
        self.previous_position = position
        xp = experience_bonus(info.get('battle_handoff', {}).get('experience_events', []))
        info = dict(info)
        info['reward_features'] = {'novelty': novelty, 'experience': xp, 'base_reward': float(reward)}
        return obs, reward + novelty + xp, terminated, truncated, info
