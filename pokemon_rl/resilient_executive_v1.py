"""Opt-in executive state quarantine and bounded subprocess cleanup.

Existing frozen L2 implementations remain untouched.  The diagnostic snapshot
is evidence, not a recoverable start: invalid state is never sent to the LLM.
"""
from copy import deepcopy
import hashlib
import io
import json
import os
from pathlib import Path
import time

from pokemon_game.emulator_simulator import BATTLE_FLAG
from pokemon_game.executive_goals import GOAL_KEY, goal_completed, goal_vector, story_state
from pokemon_game.l_guidance_runner_v2 import SafeExecutive
from pokemon_game.state_encoder import (PARTY_COUNT, PARTY_HP, PARTY_MAX_HP,
                                        PARTY_SPECIES, PARTY_STRIDE)


INVALID_HP = 'Invalid party HP; snapshot may be inconsistent'


class ResilientExecutive(SafeExecutive):
    """Truncate a bad state and save evidence; retry a failed reset once.

    Only the specific known state-reader error is handled. Unexpected errors
    propagate so they are not mislabeled or hidden. A reset failure discards
    the selected worker-world pointer and samples a verified training start.
    """
    def __init__(self, *args, diagnostic_dir, worker_id, **kwargs):
        super().__init__(*args, **kwargs)
        self.diagnostic_dir = Path(diagnostic_dir)
        self.worker_id = worker_id

    def _capture(self, phase, exc, action=None):
        target = self.diagnostic_dir / f'worker-{self.worker_id}'
        target.mkdir(parents=True, exist_ok=True)
        memory = self.unwrapped.pyboy.memory
        buffer = io.BytesIO()
        self.unwrapped.pyboy.save_state(buffer)
        raw = buffer.getvalue()
        sha = hashlib.sha256(raw).hexdigest()
        path = target / f'{sha}.state'
        if path.exists():
            if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
                raise ValueError('Diagnostic snapshot checksum mismatch')
        else:
            tmp = target / f'.{sha}.{os.getpid()}.tmp'
            with tmp.open('xb') as stream:
                stream.write(raw); stream.flush(); os.fsync(stream.fileno())
            os.replace(tmp, path)
        count = int(memory[PARTY_COUNT])
        slots = []
        for i in range(min(count, 6)):
            hp_addr, max_addr = PARTY_HP + i * PARTY_STRIDE, PARTY_MAX_HP + i * PARTY_STRIDE
            slots.append({'species_id': int(memory[PARTY_SPECIES + i]),
                          'hp': int(memory[hp_addr]) * 256 + int(memory[hp_addr + 1]),
                          'max_hp': int(memory[max_addr]) * 256 + int(memory[max_addr + 1])})
        event = {'time': time.time(), 'worker': self.worker_id, 'phase': phase,
                 'error': str(exc), 'action': int(action) if action is not None else None,
                 'battle_flag': int(memory[BATTLE_FLAG]), 'party_count': count,
                 'party': slots, 'snapshot': str(path), 'sha256': sha}
        with (target / 'events.jsonl').open('a') as stream:
            stream.write(json.dumps(event, allow_nan=False) + '\n'); stream.flush(); os.fsync(stream.fileno())
        return event

    def reset(self, **kwargs):
        try:
            return super().reset(**kwargs)
        except ValueError as exc:
            if str(exc) != INVALID_HP:
                raise
            event = self._capture('reset', exc)
            if not hasattr(self.env, 'pending'):
                raise
            self.env.pending = None
            observation, info = super().reset(**kwargs)
            return observation, {**info, 'quarantined_reset': event}

    def step(self, action):
        if self.goal is None:
            raise RuntimeError('Reset required before stepping')
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.age += 1
        info = dict(info)
        memory = self.unwrapped.pyboy.memory
        if self.select_goal is not None and memory[BATTLE_FLAG] == 0:
            try:
                state = self._state()
            except ValueError as exc:
                if str(exc) != INVALID_HP:
                    raise
                event = self._capture('step', exc, action)
                info['invalid_executive_state'] = event
                # Never publish the invalid current state as a future start.
                # PersistentWorldStarts retains its last qualifying snapshot.
                return {**obs, GOAL_KEY: goal_vector(self.goal)}, reward, False, True, info
            current_story = story_state(state)
            completed = goal_completed(self.goal, state, False)
            info['executive_goal_completed'] = completed
            reason = ('goal_completed' if completed else 'goal_invalid' if self.invalid_reason else
                      'goal_timeout' if self.age >= self.timeout_steps else
                      'story_changed' if current_story != self.story else None)
            self.story = current_story
            if reason and not terminated and not truncated:
                previous = deepcopy(self.goal)
                invalid_reason = self.invalid_reason
                selected = self._choose(state, reason)
                info['executive'] = {**selected, 'previous_goal': previous,
                    'invalidation_detail': invalid_reason if reason == 'goal_invalid' else None}
        return {**obs, GOAL_KEY: goal_vector(self.goal)}, reward, terminated, truncated, info


def terminate_vec_env(env, timeout=3):
    """Bound cleanup after a worker dies, including workers blocked in a step."""
    if timeout < 0:
        raise ValueError('timeout must be nonnegative')
    for process in env.processes:
        if process.is_alive():
            process.terminate()
    deadline = time.monotonic() + timeout
    for process in env.processes:
        process.join(max(0, deadline - time.monotonic()))
    for process in env.processes:
        if process.is_alive():
            process.kill()
    for process in env.processes:
        process.join(max(0, deadline - time.monotonic()))
    for remote in env.remotes:
        remote.close()
    env.closed = True
