"""Executable goals and event-driven observations for the B2 guidance track.

This wrapper preserves the underlying environment reward and episode endings.
It does not establish that a policy can execute a goal or that a goal is reachable.
"""
from copy import deepcopy

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from pokemon_game.emulator_simulator import BATTLE_FLAG
from pokemon_game.goal_resolver import resolve_goal
from pokemon_game.state_encoder import EVENTS, MAP_ID, encode_state

GOAL_KEY = 'executive_goal'
KINDS = ('null', 'reach_map', 'leave_region', 'event')
EVENT_NAMES = tuple(EVENTS)
GOAL_SIZE = len(KINDS) + 256 + len(EVENT_NAMES)
STORY_FIELDS = ('has_starter', 'has_oaks_parcel', 'delivered_oaks_parcel', 'badges')


def validate_goal(goal):
    if not isinstance(goal, dict) or goal.get('kind') not in KINDS:
        raise ValueError('Invalid goal kind')
    kind = goal['kind']
    keys = {'null': {'kind'}, 'reach_map': {'kind', 'map_id'},
            'leave_region': {'kind', 'map_ids'}, 'event': {'kind', 'event'}}[kind]
    if set(goal) != keys:
        raise ValueError('Unexpected or missing goal fields')
    if kind == 'reach_map':
        ids = [goal['map_id']]
    elif kind == 'leave_region':
        ids = goal['map_ids']
        if not isinstance(ids, list) or not ids:
            raise ValueError('Region must contain distinct map IDs')
    else:
        ids = []
    if any(type(value) is not int or not 0 <= value <= 255 for value in ids):
        raise ValueError('Map IDs must be integers from 0 to 255')
    if kind == 'leave_region' and len(set(ids)) != len(ids):
        raise ValueError('Region must contain distinct map IDs')
    if kind == 'event' and goal['event'] not in EVENT_NAMES:
        raise ValueError('Unsupported event goal')
    return deepcopy(goal)


def planner_goal(goal, lookups):
    """Compile supported structured planner goals without executing text."""
    if not isinstance(goal, dict):
        raise ValueError('Planner goal must be an object')
    if goal.get('goal_type') == 'REACH_LOCATION':
        return validate_goal({'kind': 'reach_map', 'map_id': resolve_goal(goal, lookups)})
    if goal.get('goal_type') == 'COMPLETE_EVENT':
        return validate_goal({'kind': 'event', 'event': goal.get('target')})
    raise ValueError(f"Unsupported planner goal type: {goal.get('goal_type')}")


def goal_vector(goal):
    goal = validate_goal(goal)
    vector = np.zeros(GOAL_SIZE, dtype=np.float32)
    vector[KINDS.index(goal['kind'])] = 1
    if goal['kind'] == 'reach_map':
        vector[len(KINDS) + goal['map_id']] = 1
    elif goal['kind'] == 'leave_region':
        for map_id in goal['map_ids']:
            vector[len(KINDS) + map_id] = 1
    elif goal['kind'] == 'event':
        vector[len(KINDS) + 256 + EVENT_NAMES.index(goal['event'])] = 1
    return vector


def goal_completed(goal, state, in_battle):
    goal = validate_goal(goal)
    if type(in_battle) is not bool:
        raise ValueError('Battle status must be explicit')
    if in_battle or goal['kind'] == 'null':
        return False
    if goal['kind'] == 'event':
        events = state.get('completed_events')
        if not isinstance(events, list):
            raise ValueError('Event state unavailable')
        return goal['event'] in events
    map_id = state.get('map_id')
    if type(map_id) is not int or not 0 <= map_id <= 255:
        raise ValueError('Map state unavailable')
    if goal['kind'] == 'reach_map':
        return map_id == goal['map_id']
    return map_id not in goal['map_ids']


def story_state(state):
    if any(field not in state for field in STORY_FIELDS):
        raise ValueError('Story state unavailable')
    if any(type(state[field]) is not bool for field in STORY_FIELDS[:3]):
        raise ValueError('Story flags must be booleans')
    if type(state['badges']) is not int or not 0 <= state['badges'] <= 8:
        raise ValueError('Invalid badge count')
    return tuple(state[field] for field in STORY_FIELDS)


class ExecutiveGoalWrapper(gym.Wrapper):
    """Select per-worker goals only at explicit events; null means no executive.

    ``select_goal(state, reason)`` returns a validated canonical goal. Failures
    propagate instead of silently substituting a heuristic or fabricated goal.
    LLM/RAG/model lifecycle, persistent logging and restart are runner concerns.
    """
    def __init__(self, env, lookups, select_goal=None, timeout_steps=1000, state_reader=encode_state):
        super().__init__(env)
        if not isinstance(env.observation_space, spaces.Dict) or GOAL_KEY in env.observation_space.spaces:
            raise ValueError('Expected dictionary observations without an executive goal')
        if type(timeout_steps) is not int or timeout_steps <= 0:
            raise ValueError('Goal timeout must be a positive integer')
        self.observation_space = spaces.Dict({**env.observation_space.spaces,
            GOAL_KEY: spaces.Box(0.0, 1.0, shape=(GOAL_SIZE,), dtype=np.float32)})
        self.lookups, self.select_goal, self.timeout_steps, self.state_reader = lookups, select_goal, timeout_steps, state_reader
        self.goal, self.age, self.story, self.invalid_reason = None, 0, None, None

    def _state(self):
        return self.state_reader(self.unwrapped.pyboy.memory, self.lookups)

    def _choose(self, state, reason):
        goal = {'kind': 'null'} if self.select_goal is None else validate_goal(self.select_goal(deepcopy(state), reason))
        if goal_completed(goal, state, False):
            raise ValueError('Selected goal is already complete')
        self.goal, self.age, self.invalid_reason = goal, 0, None
        return {'reason': reason, 'goal': deepcopy(goal)}

    def invalidate_goal(self, reason):
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError('Invalidation requires a reason')
        self.invalid_reason = reason

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        memory = self.unwrapped.pyboy.memory
        if memory[BATTLE_FLAG] != 0:
            raise ValueError('Executive reset requires an overworld state')
        state = self._state()
        self.story = story_state(state)
        selected = self._choose(state, 'episode_start')
        return {**obs, GOAL_KEY: goal_vector(self.goal)}, {**info, 'executive': selected}

    def step(self, action):
        if self.goal is None:
            raise RuntimeError('Reset required before stepping')
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.age += 1
        info = dict(info)
        memory = self.unwrapped.pyboy.memory
        if self.select_goal is not None and memory[BATTLE_FLAG] == 0:
            state = self._state()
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
