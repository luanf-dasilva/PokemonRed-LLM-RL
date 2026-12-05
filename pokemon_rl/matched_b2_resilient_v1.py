"""Prepare matched null-goal and L2 branches from one resilient checkpoint.

Neither branch is started by prepare.  Both inherit a policy already exposed
to L2; they estimate continued guidance from this checkpoint, not clean B2 vs L2
training from scratch.  Existing running jobs and protocols are untouched.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil

from pokemon_game import l2_recovery_50m_v1 as runner
from pokemon_game import l2_full_capacity_v1 as checkpoints
from pokemon_game import l2_resilient_continuation_v1 as resilient
from pokemon_game.adaptive_curriculum import AdaptiveStarts
from pokemon_game.battle_recovery_handoff_v1 import BattleRecoveryHandoff
from pokemon_game.l_guidance_runner_v2 import BrokerSelector
from pokemon_game.oracle_navigation_v2 import OracleDataset, digest
from pokemon_game.persistent_world_v1 import PersistentWorldStarts
from pokemon_game.resilient_executive_v1 import ResilientExecutive
from pokemon_game.state_encoder import load_lookups
from pokemon_game.train_oracle_investigation_v2 import hash_obj

ROOT=Path(__file__).resolve().parents[1]
PARENT=ROOT/'pokemon_game/data/l2-resilient-50m-32w-cuda-20261203'
FILE='pokemon_game/matched_b2_resilient_v1.py'


class MatchedWorldStarts(PersistentWorldStarts):
    def restore_sampler(self,snapshot):
        snapshot=dict(snapshot);entry=snapshot.get('resume_world')
        if entry is not None:
            if not isinstance(entry,dict) or set(entry)!={'path','sha256'}:raise ValueError('Invalid worker world')
            path=Path(entry['path']).resolve(strict=True)
            parent_dir=(PARENT/'worker-worlds'/f'worker-{self.worker_id}').resolve()
            if path.parent not in (parent_dir,self.snapshot_dir):raise ValueError('Unexpected worker world source')
            data=path.read_bytes();sha=hashlib.sha256(data).hexdigest()
            if sha!=entry['sha256'] or path.name!=sha+'.state':raise ValueError('Worker world checksum mismatch')
            target=self.snapshot_dir/path.name
            if target.exists() and digest(target)!=sha:raise ValueError('Imported worker world changed')
            if not target.exists():
                temp=target.with_name(f'.{target.name}.{os.getpid()}.tmp')
                with temp.open('xb') as stream:stream.write(data);stream.flush();os.fsync(stream.fileno())
                os.replace(temp,target)
            snapshot['resume_world']={'path':str(target),'sha256':sha}
        super().restore_sampler(snapshot)


def parent_inputs(checkpoint):
    checkpoint=Path(checkpoint).resolve(strict=True)
    if checkpoint.parent!=(PARENT/'checkpoints').resolve():raise ValueError('Unexpected parent checkpoint')
    if digest(PARENT/'protocol.json')!=(PARENT/'protocol.sha256').read_text().strip():raise ValueError('Parent protocol changed')
    parent=json.loads((PARENT/'protocol.json').read_text())
    if hash_obj(parent['spec'])!=parent['identity']:raise ValueError('Parent identity mismatch')
    manifest=checkpoints.validate_checkpoint(checkpoint,parent['identity'])
    suite,_,_=resilient.parent_inputs(Path(parent['spec']['parent_checkpoint']))
    return suite,parent,manifest


def make_factory(null_arm):
    def factory(config,dataset_path,worker,condition,request_queue,responses,timeout,output):
        def create():
            from red_gym_env_v2 import RedGymEnv
            dataset=OracleDataset(dataset_path,config['gb_path'])
            base=RedGymEnv(config);base.pyboy.set_emulation_speed(0)
            battle=BattleRecoveryHandoff(base,record_details=False)
            starts=MatchedWorldStarts(AdaptiveStarts(battle,config['init_state'],Path(output)/'archive','initial'),
                                      dataset,worker,output)
            lookups=load_lookups(ROOT/'pokemon_rag/data/pret-pokered/processed/lookups.json')
            selector=(lambda state,reason:{'kind':'null'}) if null_arm else BrokerSelector(request_queue,responses,worker,timeout)
            return ResilientExecutive(starts,lookups,selector,timeout_steps=256,
                trace_path=Path(output)/'selection'/f'worker-{worker}.jsonl',
                diagnostic_dir=Path(output)/'invalid-states',worker_id=worker)
        return create
    return factory


def prepare(root,checkpoint):
    suite,parent,manifest=parent_inputs(checkpoint);checkpoint=Path(checkpoint).resolve();root=Path(root).resolve()
    root.mkdir(parents=True,exist_ok=False)
    arm_rows=[]
    for arm in ('null','l2_guided'):
        out=root/arm;out.mkdir()
        for name in ('checkpoints','sessions','source'):(out/name).mkdir()
        spec=dict(parent['spec']);hashes=dict(spec['source_sha256']);hashes[FILE]=digest(ROOT/FILE)
        spec.update({'version':'matched-b2-resilient-v1','matched_arm':arm,
            'parent_checkpoint':str(checkpoint),'parent_manifest_sha256':digest(checkpoint/'manifest.json'),
            'parent_protocol_sha256':digest(PARENT/'protocol.json'),'parent_identity':parent['identity'],
            'parent_step':manifest['timesteps'],'source_sha256':hashes,
            'goal_policy':'always null' if arm=='null' else 'existing L2 executive with 20% null episodes',
            'comparison_scope':'Paired continuation from the same already L2-trained policy; not clean B2 vs L2 from scratch.',
            'parent_exposure':'Policy and optimizer were previously trained with L2 guidance before this branch.',
            'limitations':list(parent['spec']['limitations'])+['Common starting checkpoint already contains L2-guided exposure.']})
        for name in hashes:
            dest=out/'source'/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/name,dest)
        identity=hash_obj(spec);runner.atomic(out/'protocol.json',{'identity':identity,'spec':spec})
        (out/'protocol.sha256').write_text(digest(out/'protocol.json')+'\n')
        runner.atomic(out/'status.json',{'state':'prepared','checkpoint_step':manifest['timesteps'],'target':runner.TARGET})
        arm_rows.append({'arm':arm,'path':str(out),'identity':identity})
    (root/'pair.json').write_text(json.dumps({'version':'matched-b2-resilient-pair-v1','checkpoint':str(checkpoint),
        'checkpoint_sha256':digest(checkpoint/'manifest.json'),'step':manifest['timesteps'],
        'model_sha256':manifest['files']['model.zip'],'samplers_sha256':manifest['files']['samplers.json'],
        'learner_rng_sha256':manifest['files']['rng.pt'],'arms':arm_rows,
        'warning':'Common checkpoint already includes L2 guidance; no historical causal attribution.'},indent=2)+'\n')
    print(json.dumps({'prepared':str(root),'step':manifest['timesteps'],'arms':arm_rows}),flush=True)


def run(output):
    output=Path(output).resolve(strict=True);protocol=json.loads((output/'protocol.json').read_text())
    arm=protocol['spec'].get('matched_arm')
    if arm not in ('null','l2_guided'):raise ValueError('Unexpected matched arm')
    runner.OLD=PARENT;runner.parent_inputs=parent_inputs;runner.factory=make_factory(arm=='null')
    runner.SubprocVecEnv=resilient.BoundedSubprocVecEnv;runner.Recorder=resilient.Recorder
    runner.run(output)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=('prepare','run'))
    p.add_argument('--output',type=Path,required=True);p.add_argument('--checkpoint',type=Path)
    a=p.parse_args()
    if a.command=='prepare':
        if not a.checkpoint:p.error('prepare requires --checkpoint')
        prepare(a.output,a.checkpoint)
    else:run(a.output)


if __name__=='__main__':main()
