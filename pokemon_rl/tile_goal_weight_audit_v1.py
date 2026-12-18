"""Measure tile-goal input weight changes between matched PPO checkpoints."""
import argparse
import json
from pathlib import Path

import torch
from stable_baselines3 import PPO

from pokemon_game.bootstrap_b2_goal_policy import _blocks
from pokemon_game.executive_goals import GOAL_KEY,KINDS
from pokemon_game.oracle_navigation_v2 import digest
from pokemon_game.tile_goal_data_v1 import TILE_KEY
from pokemon_game.train_oracle_investigation_v2 import validate_checkpoint


def measure(initial,final):
    a,b=PPO.load(str(initial),device='cpu'),PPO.load(str(final),device='cpu')
    blocks=_blocks(a.policy)
    if blocks!=_blocks(b.policy):raise ValueError('Feature blocks differ')
    indices={'null_kind':blocks[GOAL_KEY][0], 'reach_map_kind':blocks[GOAL_KEY][0]+KINDS.index('reach_map'),
             'map_1':blocks[GOAL_KEY][0]+len(KINDS)+1,
             'delta_x':blocks[TILE_KEY][0], 'delta_y':blocks[TILE_KEY][0]+1}
    rows={}
    for name in ('policy_net','value_net'):
        before=getattr(a.policy.mlp_extractor,name)[0].weight.detach().cpu()
        after=getattr(b.policy.mlp_extractor,name)[0].weight.detach().cpu()
        rows[name]={key:{'initial_norm':float(torch.linalg.vector_norm(before[:,idx])),
            'final_norm':float(torch.linalg.vector_norm(after[:,idx])),
            'change_norm':float(torch.linalg.vector_norm(after[:,idx]-before[:,idx]))} for key,idx in indices.items()}
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--step',type=int,default=16384)
    a=p.parse_args();root=a.root.resolve(strict=True);suite=json.loads((root/'suite.json').read_text());bc=Path(suite['bc_dir'])
    report={'version':'tile-goal-weight-audit-v1','suite_sha256':digest(root/'suite.json'),'step':a.step,'conditions':{},
        'limitations':['Weight change is indirect evidence of an optimizer update, not a recorded per-step PPO gradient.',
                       'Parameter changes alone do not establish goal-directed behavior.']}
    for condition in suite['conditions']:
        run=root/condition;protocol=json.loads((run/'protocol.json').read_text());checkpoint=run/'checkpoints'/f'step-{a.step:09d}'
        if validate_checkpoint(checkpoint,protocol['identity'])['timesteps']!=a.step:raise ValueError('Invalid checkpoint')
        source=bc/('bc.zip' if condition=='GC3' else 'initial.zip')
        if digest(source)!=protocol['spec']['initial_policy_sha256']:raise ValueError('Initial model mismatch')
        report['conditions'][condition]={'initial_sha256':digest(source),'checkpoint_sha256':digest(checkpoint/'model.zip'),
                                         'weights':measure(source,checkpoint/'model.zip')}
    with a.output.open('x') as f:json.dump(report,f,indent=2,allow_nan=False);f.write('\n')
    for condition,row in report['conditions'].items():
        print(condition,{k:round(v['change_norm'],7) for k,v in row['weights']['policy_net'].items()})


if __name__=='__main__':main()
