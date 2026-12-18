"""Audit goal-vector propagation, synthetic gradients and logged goal selections."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch
from stable_baselines3 import PPO

from pokemon_game.bootstrap_b2_goal_policy import _blocks
from pokemon_game.evaluate_oracle_causality import js_divergence, make_env
from pokemon_game.executive_goals import GOAL_KEY, KINDS, goal_vector
from pokemon_game.oracle_navigation_v2 import OracleDataset, digest

ROOT = Path(__file__).resolve().parents[1]


def audit(checkpoint, dataset_path, selection_dir, output):
    checkpoint=checkpoint.resolve(strict=True);dataset_path=dataset_path.resolve(strict=True)
    selection_dir=selection_dir.resolve(strict=True)
    data=OracleDataset(dataset_path,ROOT/'PokemonRed.gb')
    out=output.resolve();out.mkdir(parents=True,exist_ok=False);(out/'sessions').mkdir()
    torch.set_num_threads(1);model=PPO.load(str(checkpoint),device='cpu');model.policy.set_training_mode(False)
    if GOAL_KEY not in model.observation_space.spaces:raise ValueError('Checkpoint lacks goal observation')
    sys.path.insert(0,str(ROOT/'v2'));os.chdir(ROOT/'v2')
    env,base=make_env(data,ROOT/'PokemonRed.gb',out/'sessions','heldout')
    rows=[];captures=[]
    hook=model.policy.features_extractor.extractors[GOAL_KEY].register_forward_hook(
        lambda module, inputs, result: captures.append(result.detach().cpu().numpy().copy()))
    try:
        obs,_=env.reset(seed=0,options={'state_id':'heldout-08','goal':None})
        goal_offset,goal_width=_blocks(model.policy)[GOAL_KEY]
        first=model.policy.mlp_extractor.policy_net[0]
        distributions={}
        for name in ('null',*data.goals):
            goal={'kind':'null'} if name=='null' else {'kind':'reach_map','map_id':data.goals[name]}
            vector=goal_vector(goal);tensor,_=model.policy.obs_to_tensor({**obs,GOAL_KEY:vector})
            captures.clear();model.policy.zero_grad(set_to_none=True)
            distribution=model.policy.get_distribution(tensor).distribution
            probability=distribution.probs[0];position=env.env.position()
            candidates=data.shortest_actions(name,position) if name!='null' else []
            action=candidates[0] if candidates else int(torch.argmax(probability).item())
            (-torch.log(probability[action])).backward()
            idx=int(np.flatnonzero(vector[len(KINDS):len(KINDS)+256])[0])+len(KINDS) if name!='null' else 0
            grad=first.weight.grad[:,goal_offset+idx].detach().cpu()
            weights=first.weight.detach().cpu()[:,goal_offset+idx]
            if len(captures)!=1:raise RuntimeError('Unexpected goal-extractor call count')
            actual=captures[0].reshape(-1)
            if not np.array_equal(actual,vector):raise ValueError('Goal extractor did not preserve the goal vector')
            values=probability.detach().cpu().numpy().astype(np.float64);values/=values.sum();distributions[name]=values
            rows.append({'goal':name,'goal_spec':goal,'goal_vector_nonzero':np.flatnonzero(vector).tolist(),
                'feature_extractor_matches_goal':True,'action_used_for_gradient_probe':action,
                'action_is_graph_shortest':action in candidates,'policy_probabilities':values.tolist(),
                'goal_specific_column_weight_norm':float(torch.linalg.vector_norm(weights)),
                'synthetic_goal_column_gradient_norm':float(torch.linalg.vector_norm(grad))})
        pairs={f'{a}|{b}':js_divergence(distributions[a],distributions[b]) for a in distributions for b in distributions if a<b}
    finally:
        hook.remove();base.pyboy.stop(save=False)
    selections=[]
    for path in sorted(selection_dir.glob('worker-*.jsonl')):
        for line in path.read_text().splitlines():selections.append(json.loads(line))
    goal_counts=Counter();rejected=sampled_null=0
    for row in selections:
        goal=row.get('goal',{});kind=goal.get('kind','unknown')
        goal_counts[f"{kind}:{goal.get('map_id',goal.get('event',''))}"]+=1
        rejected+=int(bool(row.get('rejected')));sampled_null+=int(bool(row.get('sampled_null_episode')))
    result={'version':'goal-conditioning-audit-v1','checkpoint':str(checkpoint),'checkpoint_sha256':digest(checkpoint),
        'dataset_sha256':digest(dataset_path/'manifest.json'),'state_id':'heldout-08','goal_width':goal_width,
        'goal_feature_offset':goal_offset,'goals':rows,'first_action_js_nats':pairs,
        'selection_counts':dict(goal_counts),'selection_records':len(selections),'rejected_selections':rejected,
        'sampled_null_selections':sampled_null,
        'limitations':['Gradients are synthetic one-observation negative-log-probability probes, not recorded PPO gradients.',
            'Selection logs count requests, not time steps spent on each goal.',
            'Goal-vector propagation and gradients do not establish goal-following behavior.']}
    (out/'audit.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--checkpoint',required=True,type=Path)
    p.add_argument('--dataset',required=True,type=Path);p.add_argument('--selection-dir',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path);args=p.parse_args()
    result=audit(args.checkpoint,args.dataset,args.selection_dir,args.output)
    print(json.dumps({'output':str(args.output),'selections':result['selection_counts'],
        'gradients':{x['goal']:x['synthetic_goal_column_gradient_norm'] for x in result['goals']},
        'js':result['first_action_js_nats']},indent=2))


if __name__=='__main__':main()
