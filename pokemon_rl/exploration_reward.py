"""Optional independent exploration components; existing rewards remain unchanged."""
import math
from collections import Counter
from dataclasses import dataclass

import gymnasium as gym

from pokemon_game.emulator_simulator import BATTLE_FLAG
from pokemon_game.reward_features import novelty_key
from pokemon_game.state_encoder import MAP_ID, X_COORD, Y_COORD


@dataclass(frozen=True)
class ExplorationConfig:
    tile: float = 0.0
    map: float = 0.0
    visual: float = 0.0
    repetition_penalty: float = 0.0
    visual_variants_per_tile: int = 4
    oscillation_transitions: int = 6
    positive_cap_per_step: float = 1.0

    def __post_init__(self):
        for name in ('tile', 'map', 'visual', 'repetition_penalty', 'positive_cap_per_step'):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f'{name} must be finite and nonnegative')
        if self.visual_variants_per_tile < 1 or self.oscillation_transitions < 3:
            raise ValueError('Invalid visual cap or oscillation threshold')


class ExplorationReward(gym.Wrapper):
    """Per-episode tile/map/screen rewards with optional movement-only repetition penalty.

    The initial tile and map are already visited. Visual variants count only on
    movement, and repetition penalties apply only to directional A-B-A movement
    in the overworld; stationary dialogue, menus and battle actions are exempt.
    This is experimental and must not be mixed with existing exploration rewards
    without an explicit ablation configuration.
    """
    def __init__(self, env, config=ExplorationConfig()):
        super().__init__(env)
        self.config = config

    def position(self):
        memory = self.unwrapped.pyboy.memory
        return memory[MAP_ID], memory[X_COORD], memory[Y_COORD]

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        position = self.position()
        self.visited_tiles, self.visited_maps = {position}, {position[0]}
        self.visual_keys, self.visual_per_tile = set(), Counter()
        self.history = [position]
        self.alternations = 0
        if self.unwrapped.pyboy.memory[BATTLE_FLAG] == 0:
            self.visual_keys.add(novelty_key(*position, self.unwrapped.pyboy.screen.ndarray))
            self.visual_per_tile[position] = 1
        return obs, info

    def step(self, action):
        before = self.history[-1]
        obs, reward, terminated, truncated, info = self.env.step(action)
        position = self.position()
        overworld = self.unwrapped.pyboy.memory[BATTLE_FLAG] == 0
        moved = position != before
        tile = map_reward = visual = repetition = 0.0
        if overworld and moved:
            if position not in self.visited_tiles:
                tile = self.config.tile
            if position[0] not in self.visited_maps:
                map_reward = self.config.map
            key = novelty_key(*position, self.unwrapped.pyboy.screen.ndarray)
            if key not in self.visual_keys and self.visual_per_tile[position] < self.config.visual_variants_per_tile:
                visual = self.config.visual
                self.visual_keys.add(key)
                self.visual_per_tile[position] += 1
            self.visited_tiles.add(position)
            self.visited_maps.add(position[0])
            if (int(action) in (0, 1, 2, 3) and len(self.history) >= 2
                    and position == self.history[-2] and before[0] == position[0]):
                self.alternations += 1
            else:
                self.alternations = 0
            if self.alternations >= self.config.oscillation_transitions:
                repetition = -self.config.repetition_penalty
        else:
            # Pause/reset the movement streak at interactions and battles.
            self.alternations = 0
        self.history.append(position)
        if len(self.history) > 3:
            self.history.pop(0)
        positive = tile + map_reward + visual
        factor = min(1.0, self.config.positive_cap_per_step / positive) if positive else 1.0
        parts = {'tile': tile * factor, 'map': map_reward * factor, 'visual': visual * factor,
                 'repetition': repetition}
        info = dict(info)
        info['experimental_exploration'] = {**parts, 'positive_before_cap': positive,
                                            'cap_applied': factor < 1.0}
        return obs, reward + sum(parts.values()), terminated, truncated, info
