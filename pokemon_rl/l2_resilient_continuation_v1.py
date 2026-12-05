"""Provenance-pinned L2 continuation with state quarantine and bounded cleanup."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil

from stable_baselines3.common.vec_env import SubprocVecEnv

from pokemon_game import l2_recovery_50m_v1 as original
from pokemon_game import l2_full_capacity_v1 as checkpoints
from pokemon_game.adaptive_curriculum import AdaptiveStarts
from pokemon_game.battle_recovery_handoff_v1 import BattleRecoveryHandoff
from pokemon_game.l_guidance_runner_v2 import BrokerSelector
from pokemon_game.oracle_navigation_v2 import OracleDataset, digest
from pokemon_game.persistent_world_v1 import PersistentWorldStarts
from pokemon_game.resilient_executive_v1 import ResilientExecutive, terminate_vec_env
from pokemon_game.state_encoder import load_lookups
from pokemon_game.train_oracle_investigation_v2 import hash_obj

ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT / 'pokemon_game/data/l2-recovery-50m-32w-cuda-20261202'
NEW_FILES = ('pokemon_game/l2_resilient_continuation_v1.py', 'pokemon_game/resilient_executive_v1.py')
_ORIGINAL_PARENT_INPUTS = original.parent_inputs
_ORIGINAL_OLD = original.OLD


class ImportedWorldStarts(PersistentWorldStarts):
    """Import verified parent checkpoint worlds into the new worker lineage."""
    def restore_sampler(self, snapshot):
        snapshot = dict(snapshot)
        entry = snapshot.get('resume_world')
        if entry is not None:
            if not isinstance(entry, dict) or set(entry) != {'path', 'sha256'}:
                raise ValueError('Invalid imported worker world')
            source = Path(entry['path']).resolve(strict=True)
            own_parent = (PARENT / 'worker-worlds' / f'worker-{self.worker_id}').resolve()
            if source.parent not in (own_parent, self.snapshot_dir):
                raise ValueError('Imported worker snapshot path mismatch')
            data = source.read_bytes()
            sha = hashlib.sha256(data).hexdigest()
            if sha != entry['sha256'] or source.name != f'{sha}.state':
                raise ValueError('Imported worker snapshot checksum mismatch')
            dest = self.snapshot_dir / source.name
            if dest.exists() and digest(dest) != sha:
                raise ValueError('Existing imported snapshot checksum mismatch')
            if not dest.exists():
                temp = dest.with_name(f'.{dest.name}.{os.getpid()}.tmp')
                with temp.open('xb') as stream:
                    stream.write(data); stream.flush(); os.fsync(stream.fileno())
                os.replace(temp, dest)
            snapshot['resume_world'] = {'path': str(dest), 'sha256': sha}
        super().restore_sampler(snapshot)


def factory(config, dataset_path, worker, condition, request_queue, responses, timeout, output):
    if condition != 'L2':
        raise ValueError('This continuation supports L2 only')
    def create():
        from red_gym_env_v2 import RedGymEnv
        dataset = OracleDataset(dataset_path, config['gb_path'])
        base = RedGymEnv(config); base.pyboy.set_emulation_speed(0)
        battle = BattleRecoveryHandoff(base, record_details=False)
        starts = ImportedWorldStarts(AdaptiveStarts(battle, config['init_state'], Path(output)/'archive','initial'),
                                     dataset, worker, output)
        lookups = load_lookups(ROOT/'pokemon_rag/data/pret-pokered/processed/lookups.json')
        selector = BrokerSelector(request_queue, responses, worker, timeout)
        return ResilientExecutive(starts, lookups, selector, timeout_steps=256,
            trace_path=Path(output)/'selection'/f'worker-{worker}.jsonl',
            diagnostic_dir=Path(output)/'invalid-states', worker_id=worker)
    return create


class BoundedSubprocVecEnv(SubprocVecEnv):
    def close(self):
        if self.closed:
            return
        if self.waiting or any(not p.is_alive() for p in self.processes):
            terminate_vec_env(self)
        else:
            super().close()


class Recorder(original.Recorder):
    def _on_step(self):
        result = super()._on_step()
        self.counts['invalid_executive_states'] += sum(
            'invalid_executive_state' in info for info in self.locals['infos'])
        return result


def parent_inputs(checkpoint):
    checkpoint = Path(checkpoint).resolve(strict=True)
    if checkpoint.parent != (PARENT/'checkpoints').resolve():
        raise ValueError('Unexpected parent checkpoint path')
    if digest(PARENT/'protocol.json') != (PARENT/'protocol.sha256').read_text().strip():
        raise ValueError('Parent protocol checksum mismatch')
    parent = json.loads((PARENT/'protocol.json').read_text())
    if hash_obj(parent['spec']) != parent['identity']:
        raise ValueError('Invalid parent protocol identity')
    saved = checkpoints.validate_checkpoint(checkpoint, parent['identity'])
    # Check the parent's original suite and checkpoint provenance too.
    saved_old = original.OLD
    try:
        original.OLD = _ORIGINAL_OLD
        suite, _, _ = _ORIGINAL_PARENT_INPUTS(Path(parent['spec']['parent_checkpoint']))
    finally:
        original.OLD = saved_old
    return suite, parent, saved


def prepare(output, checkpoint):
    suite, parent, manifest = parent_inputs(checkpoint)
    output = Path(output).resolve(); checkpoint = Path(checkpoint).resolve()
    output.mkdir(parents=True, exist_ok=False)
    for name in ('checkpoints', 'sessions', 'source'):
        (output/name).mkdir()
    spec = dict(parent['spec'])
    spec.update({'version':'l2-resilient-continuation-v1', 'parent_checkpoint':str(checkpoint),
        'parent_manifest_sha256':digest(checkpoint/'manifest.json'),
        'parent_protocol_sha256':digest(PARENT/'protocol.json'), 'parent_identity':parent['identity'],
        'parent_step':manifest['timesteps'],
        'failure_handling':'Capture invalid party HP snapshot and truncate; bounded subprocess cleanup',
        'world_import':'Copy hash-verified parent worker snapshots into separate per-worker lineage'})
    hashes = dict(spec['source_sha256'])
    hashes.update({name:digest(ROOT/name) for name in NEW_FILES})
    spec['source_sha256'] = hashes
    for name in hashes:
        dst = output/'source'/name; dst.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(ROOT/name,dst)
    original.atomic(output/'protocol.json', {'identity':hash_obj(spec),'spec':spec})
    (output/'protocol.sha256').write_text(digest(output/'protocol.json')+'\n')
    original.atomic(output/'status.json',{'state':'prepared','checkpoint_step':manifest['timesteps'],
                                          'target':original.TARGET})
    print(f'Prepared isolated continuation from {manifest["timesteps"]:,}',flush=True)


def run(output):
    # Preserve the original runner and source; inject the separately pinned
    # recovery components only into this new process and output directory.
    original.OLD = PARENT
    original.parent_inputs = parent_inputs
    original.factory = factory
    original.SubprocVecEnv = BoundedSubprocVecEnv
    original.Recorder = Recorder
    original.run(Path(output))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('prepare','run'))
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--checkpoint',type=Path)
    args=parser.parse_args()
    if args.command=='prepare':
        if args.checkpoint is None:
            parser.error('prepare requires --checkpoint')
        prepare(args.output,args.checkpoint)
    else:
        run(args.output)


if __name__=='__main__':
    main()
