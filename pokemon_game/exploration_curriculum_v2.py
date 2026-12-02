"""Opt-in adaptive starts that bind exploration lineage to emulator snapshots."""
import hashlib
import json
from pathlib import Path

from pokemon_game.adaptive_curriculum import AdaptiveStarts
from pokemon_game.exploration_reward_v2 import ExplorationRewardV2, validate_lineage


class LineageAdaptiveStarts(AdaptiveStarts):
    """Require checksummed snapshots with valid lineage; otherwise use the initial save.

    Wrap an ExplorationRewardV2 directly. SnapshotArchive already atomically
    publishes the candidate metadata, including its embedded lineage, together
    with the path and hash of the matching emulator state.
    """
    def __init__(self, env, initial_state, archive_dir, role):
        if not isinstance(env, ExplorationRewardV2) or not env.config.preserve_lineage:
            raise ValueError('A lineage-enabled ExplorationRewardV2 must be the direct inner wrapper')
        super().__init__(env, initial_state, archive_dir, role)
        self.initial_sha256 = hashlib.sha256(self.initial_state.read_bytes()).hexdigest()
        self._selected_lineage = None
        self._selected_parent = None
        self._lineage_error = None

    def _starting_state(self):
        self._selected_lineage = None
        self._selected_parent = None
        self._lineage_error = None
        if self.role == 'initial':
            return self.initial_state, 'initial'
        manifest_path = self.archive_dir / 'current.json'
        if not manifest_path.exists():
            return self.initial_state, 'initial_fallback'
        try:
            manifest = json.loads(manifest_path.read_text())
            entry = manifest['states'][self.role]
            filename = entry['filename']
            if not isinstance(filename, str) or Path(filename).name != filename:
                raise ValueError('Invalid archive filename')
            path = self.archive_dir / filename
            if hashlib.sha256(path.read_bytes()).hexdigest() != entry['sha256']:
                raise ValueError('Snapshot hash mismatch')
            lineage = entry['exploration_lineage_v2']
            validate_lineage(lineage)
            digest = hashlib.sha256(json.dumps(lineage, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
            if digest != entry['exploration_lineage_sha256']:
                raise ValueError('Exploration lineage hash mismatch')
            # State and lineage are taken from the same manifest read.
            self._selected_lineage = lineage
            self._selected_parent = {'source': self.role, 'filename': filename,
                                     'sha256': entry['sha256'], 'archive_rollout': manifest['rollout']}
            return path, self.role
        except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError) as error:
            self._lineage_error = str(error)
            return self.initial_state, 'initial_fallback'

    def reset(self, **kwargs):
        obs, info = super().reset(**kwargs)
        source = info['curriculum_start']['source']
        if source in ('best', 'worst') and self._selected_lineage is not None:
            self.env.set_lineage(self._selected_lineage, self._selected_parent)
        else:
            self.env.set_lineage(parent_snapshot={'source': source, 'sha256': self.initial_sha256})
        info['exploration_lineage_v2'] = {'inherited_tiles': self.env.inherited_tiles,
                                          'inherited_maps': self.env.inherited_maps,
                                          'parent_snapshot': self.env.parent_snapshot}
        if self._lineage_error:
            info['exploration_lineage_v2']['fallback_reason'] = self._lineage_error
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        if terminated or truncated:
            candidate = info.get('curriculum_episode')
            if candidate is not None:
                lineage = self.env.export_lineage()
                candidate['exploration_lineage_v2'] = lineage
                candidate['exploration_lineage_sha256'] = hashlib.sha256(
                    json.dumps(lineage, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
        return obs, reward, terminated, truncated, info
