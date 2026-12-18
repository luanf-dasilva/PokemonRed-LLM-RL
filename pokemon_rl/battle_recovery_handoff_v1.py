"""Opt-in trainer/wild battle handoff with natural blackout recovery.

This version is independent of frozen training environments. It uses the
cartridge's own blackout behavior; it never edits HP, XP, money or game flags.
"""
import hashlib
import io
from pathlib import Path

import gymnasium as gym

from pokemon_game.emulator_simulator import BATTLE_FLAG
from pokemon_game.state_encoder import MAP_ID, X_COORD, Y_COORD, PARTY_COUNT, PARTY_HP, PARTY_MAX_HP, PARTY_STRIDE
from pokemon_game.strategic_battle_v1 import Knowledge, run_battle


def party_health(memory):
    count = memory[PARTY_COUNT]
    if not 1 <= count <= 6:
        raise ValueError('Invalid party size')
    result = []
    for i in range(count):
        hp_addr = PARTY_HP + i * PARTY_STRIDE
        max_addr = PARTY_MAX_HP + i * PARTY_STRIDE
        hp = 256 * memory[hp_addr] + memory[hp_addr + 1]
        maximum = 256 * memory[max_addr] + memory[max_addr + 1]
        if maximum < 1 or hp > maximum:
            raise ValueError('Invalid party HP')
        result.append({'hp': hp, 'max_hp': maximum})
    return result


def recover_blackout(pyboy, *, max_frames=6000, stable_frames=128):
    """Wait for a natural all-party blackout and stable fully healed overworld.

    A short A tap is attempted only while the game remains in its defeat state.
    No input is sent after the battle flag changes to overworld. A bounded
    failure stays explicit; this does not forge a victory or teleport a player.
    """
    if type(max_frames) is not int or type(stable_frames) is not int or min(max_frames, stable_frames) < 1:
        raise ValueError('Recovery limits must be positive integers')
    memory = pyboy.memory
    if memory[BATTLE_FLAG] != 255 or any(p['hp'] > 0 for p in party_health(memory)):
        raise ValueError('Recovery requires an observed all-party defeat')
    frames = stable = inputs = 0
    next_tap = 256
    last = None
    while frames < max_frames:
        flag = int(memory[BATTLE_FLAG])
        if flag not in (0, 255):
            return {'outcome': 'unexpected_battle_flag', 'frames': frames, 'inputs': inputs, 'flag': flag}
        # Give the automatic blackout a chance to progress before tapping text.
        if flag == 255 and frames >= next_tap:
            pyboy.button_press('a'); pyboy.tick(1, True); pyboy.button_release('a')
            frames += 1; inputs += 1
            next_tap += 256
            continue
        ticks = min(32, max_frames - frames)
        pyboy.tick(ticks, True)
        frames += ticks
        try:
            hp = party_health(memory)
        except ValueError:
            hp = []
        location = (int(memory[MAP_ID]), int(memory[X_COORD]), int(memory[Y_COORD]))
        fully_healed = bool(hp) and all(p['hp'] == p['max_hp'] for p in hp)
        current = (location, tuple((p['hp'], p['max_hp']) for p in hp))
        if memory[BATTLE_FLAG] == 0 and fully_healed:
            stable = stable + ticks if current == last else ticks
            last = current
            if stable >= stable_frames:
                return {'outcome': 'recovered', 'frames': frames, 'inputs': inputs,
                        'position': list(location), 'party': hp, 'battle_flag': 0}
        else:
            stable = 0; last = None
    return {'outcome': 'recovery_timeout', 'frames': frames, 'inputs': inputs,
            'battle_flag': int(memory[BATTLE_FLAG])}


def reconcile(base):
    """Update the base environment once after emulator-only transitions."""
    base.update_seen_coords(); base.update_explore_map(); base.update_heal_reward()
    base.party_size = base.pyboy.memory[PARTY_COUNT]
    reward = base.update_reward()
    base.last_health = base.read_hp_fraction(); base.update_map_progress()
    return reward


class BattleRecoveryHandoff(gym.Wrapper):
    """Play ordinary trainer/wild battles, continuing after verified blackout.

    The controller supports normal menus and one-player-Pokemon parties.
    Verified defeat is followed by real-game recovery, allowing accumulated XP
    to survive within the episode. Unsupported states or recovery limits
    truncate explicitly. An unverified normal battle exit is never a win.
    """
    def __init__(self, env, *, max_decisions=30, frame_limit=6000, recovery_frames=6000, capture_dir=None,
                 record_details=True):
        super().__init__(env)
        if env is not env.unwrapped:
            raise ValueError('Wrap the base environment directly')
        if any(type(x) is not int or x < 1 for x in (max_decisions, frame_limit, recovery_frames)):
            raise ValueError('Battle limits must be positive integers')
        self.max_decisions, self.frame_limit, self.recovery_frames = max_decisions, frame_limit, recovery_frames
        self.record_details = record_details
        self.knowledge = Knowledge()
        self.capture_dir = Path(capture_dir).resolve() if capture_dir is not None else None
        if self.capture_dir is not None:
            self.capture_dir.mkdir(parents=True, exist_ok=True)

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        base = self.unwrapped
        flag = int(base.pyboy.memory[BATTLE_FLAG])
        if terminated or truncated or flag == 0:
            return observation, reward, terminated, truncated, info
        info = dict(info)
        if flag not in (1, 2):
            info['battle_handoff'] = {'outcome': 'unsupported_battle_state', 'battle_flag': flag}
            return observation, reward, False, True, info
        capture = None
        if flag == 2 and self.capture_dir is not None:
            stream = io.BytesIO(); base.pyboy.save_state(stream); data = stream.getvalue()
            sha = hashlib.sha256(data).hexdigest(); path = self.capture_dir/f'{sha}.state'
            if not path.exists():
                with path.open('xb') as out: out.write(data)
            elif hashlib.sha256(path.read_bytes()).hexdigest() != sha:
                raise ValueError('Trainer capture checksum mismatch')
            capture = {'path':str(path), 'sha256':sha}
        result = run_battle(base.pyboy, None, 'C1', self.knowledge, self.max_decisions, self.frame_limit, 1)
        reward += reconcile(base)
        recovery = None
        outcome = result['outcome']
        if outcome == 'defeat':
            try:
                recovery = recover_blackout(base.pyboy, max_frames=self.recovery_frames)
            except ValueError as exc:
                recovery = {'outcome': 'unsupported_defeat_state', 'error': str(exc), 'frames': 0}
            if recovery['outcome'] == 'recovered':
                reward += reconcile(base)
                outcome = 'defeat_recovered'
        observation = base._get_obs()
        xp_events = [{'experience_gained': row['experience_gained']}
                     for row in result['decisions'] if row.get('experience_gained', 0) is not None
                     and row['experience_gained'] > 0]
        info['battle_handoff'] = {'outcome': outcome, 'mode': result['mode'],
            'battle_outcome': result['outcome'], 'frames': result['actual_frames'] + (recovery or {}).get('frames', 0),
            'battle_frames': result['actual_frames'], 'decisions': len(result['decisions']),
            'verified_victory': result['outcome'] == 'verified_victory', 'recovery': recovery,
            'experience_events': xp_events, 'capture': capture}
        if self.record_details:
            info['battle_detail'] = result
        truncated = outcome not in ('defeat_recovered', 'verified_victory', 'ended_unverified')
        return observation, reward, False, truncated, info
