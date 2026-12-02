"""Isolated, bounded trainer-battle prototype; not used by frozen experiments.

Only normal Gen I command/move menus and a one-Pokemon player party are handled.
Exiting battle is not reported as a win. Items, switching, move learning and
other unexpected menus remain unsupported.
"""
import gymnasium as gym

from pokemon_game.battle_env import (BattleAction, BattleController, BATTLE_TYPE,
    DISABLED_MOVE, ENEMY, MENU_ITEM, MENU_X, MENU_Y, PLAYER, TILEMAP, _encoded, mon)
from pokemon_game.battle_handoff import WildBattleHandoff
from pokemon_game.emulator_simulator import BATTLE_FLAG
from pokemon_game.state_encoder import PARTY_COUNT


class TrainerController(BattleController):
    """Navigate normal trainer menus with bounded frame and decision budgets."""
    def text(self, x, y, length):
        return bytes(self.pyboy.memory[TILEMAP + y * 20 + x + i] for i in range(length))

    def command_text(self):
        return self.pyboy.memory[BATTLE_FLAG] == 2 and self.text(10, 14, 5) == _encoded('FIGHT')

    def battle_menu(self):
        memory = self.pyboy.memory
        return (self.command_text() and memory[BATTLE_TYPE] == 0 and
                self.text(16, 16, 3) == _encoded('RUN') and
                memory[MENU_Y] == 14 and memory[MENU_X] in (9, 15))

    def move_menu(self):
        memory = self.pyboy.memory
        return (memory[BATTLE_FLAG] == 2 and memory[MENU_Y] == 12 and memory[MENU_X] == 5
                and self.text(1, 9, 4) == _encoded('TYPE'))

    def advance(self, max_frames=6000, require_departure=False):
        start = self.frames
        departed = not require_departure
        while self.frames - start < max_frames:
            flag = self.pyboy.memory[BATTLE_FLAG]
            if flag != 2:
                return {0: 'ended_unverified', 255: 'defeat'}.get(flag, 'unexpected_battle_flag')
            menu = self.battle_menu()
            if not menu:
                departed = True
            if menu and departed:
                self.tick(8)
                if self.battle_menu():
                    return 'decision'
            if self.command_text():
                self.tick(4)
                continue
            self.tick(32)
            if self.pyboy.memory[BATTLE_FLAG] == 2 and not self.command_text():
                self.advance_text()
        return 'timeout'

    def command(self, action):
        if action not in (BattleAction.MOVE_1, BattleAction.MOVE_2, BattleAction.MOVE_3, BattleAction.MOVE_4):
            raise ValueError('Trainer controller supports move actions only')
        memory = self.pyboy.memory
        if not self.battle_menu():
            raise RuntimeError('Not at trainer command menu')
        if memory[MENU_X] != 9:
            self.press('left')
        if memory[MENU_ITEM] != 0:
            self.press('up')
        if not self.battle_menu() or memory[MENU_X] != 9 or memory[MENU_ITEM] != 0:
            raise RuntimeError('Failed to select FIGHT')
        self.press('a')
        for _ in range(30):
            if self.move_menu():
                break
            self.tick(8)
        else:
            raise RuntimeError('Move menu did not appear')
        target = int(action) + 1
        for _ in range(8):
            current = memory[MENU_ITEM]
            if current == target:
                break
            self.press('down' if current < target else 'up')
        if not self.move_menu() or memory[MENU_ITEM] != target:
            raise RuntimeError('Failed to select requested move')
        self.press('a')
        return self.advance(require_departure=True)

    def choose_move(self):
        memory = self.pyboy.memory
        if memory[PARTY_COUNT] != 1 or not self.battle_menu():
            raise ValueError('Expected normal trainer battle with one player Pokemon')
        ours, enemy = mon(memory, PLAYER), mon(memory, ENEMY)
        for creature in (ours, enemy):
            if not creature['species_id'] or not 0 < creature['hp'] <= creature['max_hp']:
                raise ValueError('Invalid active battle Pokemon')
        disabled = memory[DISABLED_MOVE] >> 4
        legal = [i for i, (move, pp) in enumerate(zip(ours['moves'], ours['pp']))
                 if move and pp and i + 1 != disabled]
        if not legal:
            raise ValueError('No supported legal move')
        return BattleAction(legal[0])

    def resolve(self, max_decisions=30):
        if type(max_decisions) is not int or max_decisions < 1:
            raise ValueError('max_decisions must be positive')
        if self.pyboy.memory[BATTLE_FLAG] != 2:
            raise ValueError('Expected trainer battle flag')
        decisions = []
        try:
            outcome = self.advance()
            while outcome == 'decision' and len(decisions) < max_decisions:
                action = self.choose_move()
                before = {'player': mon(self.pyboy.memory, PLAYER), 'opponent': mon(self.pyboy.memory, ENEMY)}
                outcome = self.command(action)
                decisions.append({'action': int(action), 'before': before,
                                  'flag_after': int(self.pyboy.memory[BATTLE_FLAG])})
            if outcome == 'decision':
                outcome = 'decision_limit'
        except (ValueError, RuntimeError) as exc:
            outcome = 'controller_error'
            error = str(exc)
        else:
            error = None
        return {'outcome': outcome, 'error': error, 'battle_flag': int(self.pyboy.memory[BATTLE_FLAG]),
                'frames': self.frames, 'inputs': self.inputs, 'decisions': decisions}


class ExperimentalTrainerHandoff(gym.Wrapper):
    """Opt-in trainer extension around the unchanged wild-only wrapper.

    Only flag-2 encounters rejected by the wild wrapper are attempted. Defeat,
    limits and unknown menu states truncate. A normal exit permits continuation
    but is explicitly not classified as a verified victory.
    """
    def __init__(self, env, max_decisions=30):
        if not isinstance(env, WildBattleHandoff):
            raise TypeError('Wrap the existing WildBattleHandoff')
        super().__init__(env)
        self.max_decisions = max_decisions

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        base = self.unwrapped
        previous = info.get('battle_handoff')
        if not previous or previous.get('outcome') != 'unsupported_battle' or base.pyboy.memory[BATTLE_FLAG] != 2:
            return observation, reward, terminated, truncated, info
        result = TrainerController(base.pyboy).resolve(self.max_decisions)
        base.update_seen_coords(); base.update_explore_map(); base.update_heal_reward()
        base.party_size = base.pyboy.memory[PARTY_COUNT]
        reward += base.update_reward()
        base.last_health = base.read_hp_fraction(); base.update_map_progress()
        observation = base._get_obs()
        info = dict(info)
        info['trainer_battle_handoff'] = result
        # The original unsupported result is retained as provenance.
        truncated = result['outcome'] != 'ended_unverified'
        return observation, reward, terminated, truncated, info
