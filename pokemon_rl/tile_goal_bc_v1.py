"""B2-initialized tile-goal PPO policy and separate goal-conditioned BC."""
import argparse
import copy
import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from pokemon_game.adaptive_curriculum import AdaptiveStarts
from pokemon_game.battle_handoff import WildBattleHandoff
from pokemon_game.bootstrap_b2_goal_policy import _blocks
from pokemon_game.executive_goals import GOAL_KEY, goal_vector
from pokemon_game.oracle_navigation_v2 import digest
from pokemon_game.tile_goal_data_v1 import TILE_KEY
from pokemon_game.tile_goal_env_v1 import TileGoalEnv, TileTasks

ROOT=Path(__file__).resolve().parents[1]


def initialize_from_b2(source,target):
    """Copy old feature blocks exactly; initialize both new goal blocks to zero."""
    a,b=source.policy,target.policy;old_spaces=a.observation_space.spaces;new_spaces=b.observation_space.spaces
    if source.action_space!=target.action_space or set(new_spaces)!=set(old_spaces)|{GOAL_KEY,TILE_KEY}:
        raise ValueError('Unexpected B2/tile policy spaces')
    if any(old_spaces[k]!=new_spaces[k] for k in old_spaces):raise ValueError('B2 observation mismatch')
    if b.optimizer.state:raise ValueError('Expected fresh PPO optimizer')
    old_blocks,new_blocks=_blocks(a),_blocks(b);old=a.state_dict();new=b.state_dict()
    if set(old)!=set(new):raise ValueError('Unexpected policy parameter set')
    expanded={'mlp_extractor.policy_net.0.weight','mlp_extractor.value_net.0.weight'}
    for name,dest in new.items():
        src=old[name]
        if name not in expanded:
            if src.shape!=dest.shape:raise ValueError(f'Shape mismatch: {name}')
            dest.copy_(src);continue
        dest.zero_()
        for key,(offset,size) in old_blocks.items():
            target_offset,target_size=new_blocks[key]
            if size!=target_size:raise ValueError(f'Feature size mismatch: {key}')
            dest[:,target_offset:target_offset+size].copy_(src[:,offset:offset+size])
    b.load_state_dict(new,strict=True)
    return {'new_feature_blocks':{key:list(new_blocks[key]) for key in (GOAL_KEY,TILE_KEY)},'initial_goal_effect':'zero'}


def load_samples(path):
    with np.load(path,allow_pickle=False) as data:
        obs={key[4:]:data[key].copy() for key in data.files if key.startswith('obs_')}
        obs[GOAL_KEY]=data[GOAL_KEY].copy();obs[TILE_KEY]=data[TILE_KEY].copy()
        return obs,data['action'].copy()


def probabilities(policy,obs):
    tensor,_=policy.obs_to_tensor(obs)
    return policy.get_distribution(tensor).distribution.probs


def null_obs(obs):
    result=dict(obs);count=len(obs[GOAL_KEY]);result[GOAL_KEY]=np.repeat(goal_vector({'kind':'null'})[None,:],count,axis=0)
    result[TILE_KEY]=np.zeros((count,2),dtype=np.float32);return result


def score(policy,obs,actions,teacher):
    with torch.no_grad():
        p=probabilities(policy,obs);pn=probabilities(policy,null_obs(obs));pt=probabilities(teacher,null_obs(obs))
        accuracy=float((torch.argmax(p,dim=1).cpu()==torch.as_tensor(actions)).float().mean())
        kl=float((pt*(torch.log(pt.clamp_min(1e-12))-torch.log(pn.clamp_min(1e-12)))).sum(dim=1).mean())
    return {'exact_action_accuracy':accuracy,'null_teacher_kl_nats':kl,'samples':len(actions)}


def make_env(tasks,output,condition='GC0',split='train'):
    from red_gym_env_v2 import RedGymEnv
    row=next(x for x in tasks.oracle.states.values() if x['split']=='train')
    config={'headless':True,'save_final_state':False,'early_stop':False,'action_freq':24,
        'init_state':str(tasks.oracle.root/row['file']),'max_steps':128,'print_rewards':False,'save_video':False,
        'fast_video':True,'session_path':output/'sessions','gb_path':str(ROOT/'PokemonRed.gb'),'debug':False,
        'reward_scale':.5,'explore_weight':.25,'rewards':{'level':True,'opponent_level':True,'death_penalty':True}}
    base=RedGymEnv(config);base.pyboy.set_emulation_speed(0)
    return TileGoalEnv(AdaptiveStarts(WildBattleHandoff(base),config['init_state'],output/'archive','initial'),tasks,condition=condition,split=split)


def train(args):
    dataset=args.dataset.resolve(strict=True);demos=args.demos.resolve(strict=True);out=args.output.resolve()
    tasks=TileTasks(dataset,demos,ROOT/'PokemonRed.gb');foundation=json.loads((ROOT/'research/controlled_experiments/llm-b2-foundation-v1.json').read_text())
    source_entry=next(x for x in foundation['historical_checkpoints'] if x['seed']==args.seed)
    source=Path(source_entry['checkpoint'])/'model.zip'
    if digest(source)!=source_entry['model_sha256']:raise ValueError('B2 checkpoint mismatch')
    out.mkdir(parents=True,exist_ok=False);(out/'sessions').mkdir()
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed);torch.set_num_threads(1)
    sys.path.insert(0,str(ROOT/'v2'));os.chdir(ROOT/'v2')
    env=DummyVecEnv([lambda:make_env(tasks,out)])
    try:
        target=PPO('MultiInputPolicy',env,n_steps=512,batch_size=512,n_epochs=1,gamma=.997,
                   learning_rate=.0003,ent_coef=.01,seed=args.seed,device='cpu',verbose=0)
        initialization=initialize_from_b2(PPO.load(str(source),device='cpu'),target)
        target.save(str(out/'initial.zip'));teacher=copy.deepcopy(target.policy).eval()
        train_obs,train_actions=load_samples(demos/'train.npz');test_obs,test_actions=load_samples(demos/'heldout.npz')
        before={'train':score(target.policy,train_obs,train_actions,teacher),
                'heldout':score(target.policy,test_obs,test_actions,teacher)}
        counts=np.bincount(train_actions,minlength=target.action_space.n);weights=np.zeros_like(counts,dtype=np.float64)
        weights[counts>0]=1/counts[counts>0];weights=weights[train_actions];weights/=weights.mean()
        weights=torch.as_tensor(weights,dtype=torch.float32);actions=torch.as_tensor(train_actions,dtype=torch.long)
        null_input=null_obs(train_obs)
        with torch.no_grad():reference=probabilities(teacher,null_input).detach()
        optimizer=torch.optim.Adam(target.policy.parameters(),lr=args.learning_rate)
        started=time.monotonic();history=[]
        for update in range(args.updates):
            p=probabilities(target.policy,train_obs);selected=p.gather(1,actions[:,None]).squeeze(1)
            ce=-(weights*torch.log(selected.clamp_min(1e-12))).mean()
            pn=probabilities(target.policy,null_input)
            kl=(reference*(torch.log(reference.clamp_min(1e-12))-torch.log(pn.clamp_min(1e-12)))).sum(dim=1).mean()
            loss=ce+args.null_kl*kl;optimizer.zero_grad();loss.backward()
            torch.nn.utils.clip_grad_norm_(target.policy.parameters(),.5);optimizer.step()
            if update==0 or (update+1)%32==0 or update+1==args.updates:
                history.append({'update':update+1,'weighted_bc_loss':float(ce.detach()),'null_kl_nats':float(kl.detach())})
        target.save(str(out/'bc.zip'))
        after={'train':score(target.policy,train_obs,train_actions,teacher),
               'heldout':score(target.policy,test_obs,test_actions,teacher)}
        report={'version':'tile-goal-bc-v1','seed':args.seed,'b2_checkpoint_sha256':digest(source),
            'dataset_manifest_sha256':digest(dataset/'manifest.json'),'demos_manifest_sha256':digest(demos/'manifest.json'),
            'source_sha256':{n:digest(ROOT/n) for n in ('pokemon_game/tile_goal_bc_v1.py','pokemon_game/tile_goal_data_v1.py',
                'pokemon_game/tile_goal_env_v1.py','pokemon_game/bootstrap_b2_goal_policy.py','pokemon_game/battle_handoff.py',
                'pokemon_game/adaptive_curriculum.py','v2/red_gym_env_v2.py')},
            'initial_policy_sha256':digest(out/'initial.zip'),'bc_policy_sha256':digest(out/'bc.zip'),
            'initialization':initialization,'updates':args.updates,'learning_rate':args.learning_rate,'null_kl_weight':args.null_kl,
            'train_action_counts':counts.tolist(),'before':before,'after':after,'history':history,
            'training_seconds':time.monotonic()-started,
            'limitations':['Offline exact-action accuracy does not demonstrate goal completion.',
                'Tiny class-weighted data set; train and heldout positions share one game lineage.',
                'Null regularization measures action distributions on demonstration observations only.',
                'No LLM inference; PPO optimizer remains fresh after separate BC updates.']}
        (out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
        print(json.dumps({'before':before,'after':after,'seconds':report['training_seconds']}),flush=True)
    finally:env.close()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dataset',required=True,type=Path)
    p.add_argument('--demos',required=True,type=Path);p.add_argument('--output',required=True,type=Path)
    p.add_argument('--seed',type=int,choices=(0,1,2),default=0);p.add_argument('--updates',type=int,default=256)
    p.add_argument('--learning-rate',type=float,default=.0003);p.add_argument('--null-kl',type=float,default=.5)
    a=p.parse_args()
    if a.updates<1 or not 0<a.learning_rate<=.01 or not 0<=a.null_kl<=100:p.error('Invalid BC settings')
    train(a)


if __name__=='__main__':main()
