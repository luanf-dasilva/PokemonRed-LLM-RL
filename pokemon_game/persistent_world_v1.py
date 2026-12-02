"""Opt-in per-worker world snapshots across safe episode and process resets."""
import hashlib
import io
import os
from pathlib import Path

import numpy as np

from pokemon_game.battle_recovery_handoff_v1 import party_health
from pokemon_game.emulator_simulator import BATTLE_FLAG
from pokemon_game.l_guidance_runner_v2 import SampledStarts


class PersistentWorldStarts(SampledStarts):
    """Keep in-game progress at safe time limits, per worker, not shared.

    Emulator state is saved by content hash and checked on reload. Rewards,
    exploration history and policy recurrent state are reset at episode
    boundaries; this is an explicitly new experimental condition. On a
    controller error, resume from the last safe snapshot when available.
    """
    def __init__(self, env, dataset, worker_id, output):
        super().__init__(env, dataset, worker_id)
        self.snapshot_dir = (Path(output)/'worker-worlds'/f'worker-{worker_id}').resolve()
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)
        self.pending = None

    def _safe(self):
        memory = self.unwrapped.pyboy.memory
        if memory[BATTLE_FLAG] != 0:
            return False
        try:
            return any(p['hp'] > 0 for p in party_health(memory))
        except ValueError:
            return False

    def _save_world(self):
        if not self._safe():
            raise ValueError('Worker world is not a safe overworld state')
        buffer = io.BytesIO(); self.unwrapped.pyboy.save_state(buffer); data = buffer.getvalue()
        sha = hashlib.sha256(data).hexdigest()
        path = self.snapshot_dir / f'{sha}.state'
        if path.exists():
            if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
                raise ValueError('Existing worker snapshot checksum mismatch')
        else:
            temp = self.snapshot_dir / f'.{sha}.{os.getpid()}.tmp'
            with temp.open('xb') as stream:
                stream.write(data); stream.flush(); os.fsync(stream.fileno())
            os.replace(temp, path)
        return {'path': str(path), 'sha256': sha}

    def _validate_world(self, entry):
        if not isinstance(entry, dict) or set(entry) != {'path', 'sha256'}:
            raise ValueError('Invalid worker snapshot record')
        path = Path(entry['path']).resolve(strict=True)
        if path.parent != self.snapshot_dir or path.name != f"{entry['sha256']}.state":
            raise ValueError('Worker snapshot path mismatch')
        if hashlib.sha256(path.read_bytes()).hexdigest() != entry['sha256']:
            raise ValueError('Worker snapshot checksum mismatch')
        return path

    def reset(self, *, seed=None, options=None):
        if self.pending is None:
            return super().reset(seed=seed, options=options)
        path = self._validate_world(self.pending)
        if seed is not None and not self.restored:
            self.rng = np.random.default_rng(seed)
        self.restored = False
        self.null_episode = (self.worker_id == 0 and self.episodes == 0) or self.rng.random() < 0.2
        self.env.initial_state = path
        obs, info = self.env.reset(seed=seed)
        self.episodes += 1
        return obs, {**info, 'guidance_start': 'worker_world', 'sampled_null_episode': self.null_episode,
                     'persistent_world_sha256': self.pending['sha256']}

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        base = self.unwrapped
        battle = info.get('battle_handoff')
        normal_battle = not battle or battle.get('outcome') in ('defeat_recovered','verified_victory','ended_unverified')
        if truncated and not terminated and normal_battle and base.step_count >= base.max_steps and self._safe():
            self.pending = self._save_world()
            info = {**info, 'persistent_world': {'saved': True, 'reason': 'episode_limit', **self.pending}}
        return obs, reward, terminated, truncated, info

    def export_sampler(self):
        snapshot = super().export_sampler()
        snapshot['resume_world'] = self._save_world() if self._safe() else self.pending
        return snapshot

    def restore_sampler(self, snapshot):
        entry = snapshot.get('resume_world')
        if entry is not None:
            self._validate_world(entry)
        super().restore_sampler(snapshot)
        self.pending = entry
