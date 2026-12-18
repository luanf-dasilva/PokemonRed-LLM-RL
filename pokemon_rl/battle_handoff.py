"""Hand ordinary wild battles to a separate bounded heuristic controller."""
import gymnasium as gym

from pokemon_game.battle_env import (BattleAction, BattleController, DISABLED_MOVE,
                                     ENEMY, PLAYER, mon, validate_decision)
from pokemon_game.emulator_simulator import BATTLE_FLAG
from pokemon_game.state_encoder import PARTY_COUNT, PARTY_STRIDE


def party_experience(memory):
    """Read party identities, levels and three-byte experience totals."""
    count = memory[PARTY_COUNT]
    if count > 6:
        raise ValueError('Invalid party size')
    result = []
    for index in range(count):
        start = 0xD16B + index * PARTY_STRIDE
        identity = (memory[start], memory[start + 12], memory[start + 13],
                    memory[start + 27], memory[start + 28])
        xp = (memory[start + 14] << 16) | (memory[start + 15] << 8) | memory[start + 16]
        result.append({'identity': identity, 'level': memory[start + 33], 'experience': xp})
    return result


def experience_events(before, after, opponent_level):
    """Avoid credit if party membership or ordering changed during a command."""
    if len(before) != len(after) or any(a['identity'] != b['identity'] for a, b in zip(before, after)):
        return []
    return [{'party_index': index, 'level': old['level'], 'opponent_level': opponent_level,
             'experience_gained': new['experience'] - old['experience']}
            for index, (old, new) in enumerate(zip(before, after))
            if new['experience'] > old['experience'] and 1 <= old['level'] <= 100
            and 1 <= opponent_level <= 100]


class WildBattleHandoff(gym.Wrapper):
    """Resolve battles inside a world transition, never train PPO on battle inputs.

    The controller supports ordinary one-Pokemon wild battles only. Unsupported
    encounters and controller failures truncate the episode. Emulator frames
    consumed by the battle are reported separately from PPO world transitions.
    """
    def __init__(self, env, max_decisions=30):
        super().__init__(env)
        self.max_decisions = max_decisions

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        base = self.unwrapped
        if terminated or truncated or base.pyboy.memory[BATTLE_FLAG] == 0:
            return observation, reward, terminated, truncated, info

        controller = BattleController(base.pyboy)
        decisions = 0
        xp_events = []
        outcome = 'unsupported_battle'
        if base.pyboy.memory[BATTLE_FLAG] == 1:
            try:
                result = controller.advance()
                while result == 'decision' and decisions < self.max_decisions:
                    ours, _ = validate_decision(base.pyboy.memory)
                    disabled = base.pyboy.memory[DISABLED_MOVE] >> 4
                    available = [i for i, (move, pp) in enumerate(zip(ours['moves'], ours['pp']))
                                 if move and pp and i + 1 != disabled]
                    if not available:
                        raise ValueError('No supported legal move')
                    party_before = party_experience(base.pyboy.memory)
                    opponent_level = mon(base.pyboy.memory, ENEMY)['level']
                    result = controller.command(BattleAction(available[0]))
                    xp_events.extend(experience_events(party_before, party_experience(base.pyboy.memory), opponent_level))
                    decisions += 1
                outcome = 'ended' if result == 'ended' and base.pyboy.memory[BATTLE_FLAG] == 0 else 'timeout'
            except (ValueError, RuntimeError) as exc:
                outcome = f'controller_error: {exc}'

        # The battle controller advances PyBoy directly. Reconcile the base
        # environment's reward and observation with the post-battle emulator.
        base.update_seen_coords()
        base.update_explore_map()
        base.update_heal_reward()
        base.party_size = base.pyboy.memory[0xD163]
        reward += base.update_reward()
        base.last_health = base.read_hp_fraction()
        base.update_map_progress()
        observation = base._get_obs()
        info = dict(info)
        info['battle_handoff'] = {'outcome': outcome, 'decisions': decisions,
                                  'frames': controller.frames, 'inputs': controller.inputs,
                                  'experience_events': xp_events}
        if outcome != 'ended':
            truncated = True
        return observation, reward, terminated, truncated, info
