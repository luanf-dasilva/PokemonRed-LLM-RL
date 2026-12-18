"""Initialize a new goal-input policy from B2 without copying its optimizer.

This optional, common initialization copies B2 weights while zeroing all new
goal-input columns. Initially its outputs are therefore independent of the
goal; a goal-following effect must be learned and demonstrated separately.
"""
import numpy as np
import torch
from gymnasium.spaces.utils import flatdim
from torch import nn

from pokemon_game.executive_goals import GOAL_KEY, GOAL_SIZE


def _blocks(policy):
    extractor=policy.features_extractor
    if not getattr(policy,'share_features_extractor',False) or not hasattr(extractor,'extractors'):
        raise ValueError('Expected a shared CombinedExtractor policy')
    blocks={};offset=0
    for name,module in extractor.extractors.items():
        if isinstance(module,nn.Flatten):size=flatdim(policy.observation_space.spaces[name])
        elif hasattr(module,'features_dim'):size=module.features_dim
        else:raise ValueError(f'Unsupported feature extractor for {name}')
        blocks[name]=(offset,int(size));offset+=int(size)
    if offset!=extractor.features_dim:raise ValueError('Feature dimensions do not match extractor')
    return blocks


def initialize_from_b2(source, target):
    """Copy policy parameters into a fresh goal-aware PPO model.

    The goal feature is inserted in dictionary feature order, so the first
    policy/value layers must be copied by feature block, not by a raw prefix.
    """
    a,b=source.policy,target.policy
    if source.action_space!=target.action_space:raise ValueError('Action spaces differ')
    old_spaces=a.observation_space.spaces;new_spaces=b.observation_space.spaces
    if set(new_spaces)!=set(old_spaces)|{GOAL_KEY} or GOAL_KEY in old_spaces:
        raise ValueError('Target observation space must add only the executive goal')
    if any(old_spaces[key]!=new_spaces[key] for key in old_spaces):
        raise ValueError('Original observation spaces differ')
    goal_space=new_spaces[GOAL_KEY]
    if goal_space.shape!=(GOAL_SIZE,) or goal_space.dtype!=np.dtype('float32'):
        raise ValueError('Unexpected executive-goal observation')
    if b.optimizer.state:
        raise ValueError('Target optimizer must be fresh')
    old_blocks,new_blocks=_blocks(a),_blocks(b)
    old=a.state_dict();new=b.state_dict()
    if set(old)!=set(new):raise ValueError('Policy parameter names differ')
    expanded={'mlp_extractor.policy_net.0.weight','mlp_extractor.value_net.0.weight'}
    for name,dest in new.items():
        source_tensor=old[name]
        if name not in expanded:
            if source_tensor.shape!=dest.shape:raise ValueError(f'Parameter shape differs: {name}')
            dest.copy_(source_tensor)
            continue
        if source_tensor.ndim!=2 or source_tensor.shape[0]!=dest.shape[0]:
            raise ValueError(f'Invalid first-layer shape: {name}')
        dest.zero_()
        for key,(old_offset,size) in old_blocks.items():
            new_offset,new_size=new_blocks[key]
            if size!=new_size:raise ValueError(f'Feature width differs for {key}')
            dest[:,new_offset:new_offset+size].copy_(source_tensor[:,old_offset:old_offset+size])
    b.load_state_dict(new,strict=True)
    return {'goal_offset':new_blocks[GOAL_KEY][0], 'goal_width':new_blocks[GOAL_KEY][1],
            'optimizer':'fresh', 'initial_goal_effect':'zero', 'source_timesteps':source.num_timesteps}
