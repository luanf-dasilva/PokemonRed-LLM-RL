"""Opt-in E1–E5 exploration experiments; never changes the existing B matrix."""
import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import gymnasium as gym
import yaml
from torch.utils.tensorboard import SummaryWriter

from pokemon_game import curriculum_experiment as base
from pokemon_game.adaptive_curriculum import AdaptiveStarts
from pokemon_game.exploration_curriculum_v2 import LineageAdaptiveStarts
from pokemon_game.exploration_reward_v2 import ExplorationRewardV2, ExplorationV2Config
from pokemon_game.reward_features import RewardFeatures, experience_bonus
from pokemon_game.state_encoder import load_lookups


CONDITIONS = {
    'E1': ExplorationV2Config(tile_reward=0, map_reward=0, decay_enabled=False,
                              preserve_lineage=False, tile_episode_budget=None, map_episode_budget=None),
    'E2': ExplorationV2Config(tile_reward=0.025, map_reward=0, decay_enabled=False,
                              preserve_lineage=False, tile_episode_budget=None, map_episode_budget=None),
    'E3': ExplorationV2Config(tile_reward=0.025, map_reward=0, decay_enabled=False,
                              preserve_lineage=True, tile_episode_budget=None, map_episode_budget=None),
    'E4': ExplorationV2Config(tile_reward=0.025, map_reward=0, decay_enabled=True,
                              preserve_lineage=True, tile_episode_budget=None, map_episode_budget=None),
    'E5': ExplorationV2Config(),
}


def load_custom_config(path):
    """Parse the supported profile strictly; reject ignored or misspelled options."""
    doc = yaml.safe_load(Path(path).read_text())
    def fields(value, expected, label):
        if not isinstance(value, dict) or set(value) != set(expected):
            raise ValueError(f'{label} requires exactly: {", ".join(expected)}')
        return value
    root = fields(doc, ('exploration',), 'root')['exploration']
    root = fields(root, ('tile_reward', 'map_reward', 'visual_reward', 'decay', 'memory', 'budget', 'repetition'), 'exploration')
    decay = fields(root['decay'], ('enabled', 'method', 'exponent'), 'decay')
    memory = fields(root['memory'], ('episodic', 'persistent', 'preserve_snapshot_lineage'), 'memory')
    budget = fields(root['budget'], ('tile_per_episode', 'map_per_episode'), 'budget')
    repetition = fields(root['repetition'], ('enabled', 'penalty'), 'repetition')
    if isinstance(root['visual_reward'], bool) or root['visual_reward'] != 0 or decay['method'] != 'inverse_sqrt' or decay['exponent'] != 0.5:
        raise ValueError('Custom profile supports zero visual reward and inverse-square-root decay only')
    if memory['episodic'] is not True or memory['persistent'] is not True or repetition['enabled'] is not False:
        raise ValueError('Custom profile requires episodic and worker-local persistent memory, with repetition disabled')
    penalty = repetition['penalty']
    if isinstance(penalty, bool) or not isinstance(penalty, (int, float)) or not 0 <= penalty < float('inf'):
        raise ValueError('Repetition penalty must be a finite nonnegative number')
    return ExplorationV2Config(tile_reward=root['tile_reward'], map_reward=root['map_reward'],
        decay_enabled=decay['enabled'], decay_exponent=decay['exponent'],
        preserve_lineage=memory['preserve_snapshot_lineage'],
        tile_episode_budget=budget['tile_per_episode'], map_episode_budget=budget['map_per_episode'])


# A deliberately partial early-story route ordering; optional branches and later
# maps are not ranked. A map observation is not proof of first-ever discovery.
EARLY_GEOGRAPHY = {
    0: (0, 'Pallet Town'), 12: (1, 'Route 1'), 1: (2, 'Viridian City'),
    13: (3, 'Route 2'), 51: (4, 'Viridian Forest'), 2: (5, 'Pewter City'),
}


def validate_early_geography(lookups):
    names = {0: 'PALLET_TOWN', 12: 'ROUTE_1', 1: 'VIRIDIAN_CITY', 13: 'ROUTE_2',
             51: 'VIRIDIAN_FOREST', 2: 'PEWTER_CITY'}
    for map_id, name in names.items():
        if lookups['maps'][name]['id'] != map_id:
            raise ValueError(f'Unrecognized geography mapping: {name}')


def early_geography(map_ids):
    candidates = [(EARLY_GEOGRAPHY[map_id][0], map_id, EARLY_GEOGRAPHY[map_id][1])
                  for map_id in map_ids if map_id in EARLY_GEOGRAPHY]
    if not candidates:
        return None
    stage, map_id, label = max(candidates)
    return {'version': 'early-story-geography-v1', 'stage': stage,
            'map_id': map_id, 'name': label, 'scope': 'observed ranked early-story maps only'}


class ExperienceOnly(gym.Wrapper):
    """Retain the existing battle-XP calculation without hash novelty."""
    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        xp = experience_bonus(info.get('battle_handoff', {}).get('experience_events', []))
        info = dict(info)
        info['reward_features'] = {'novelty': 0.0, 'experience': xp, 'base_reward': float(reward)}
        return obs, float(reward) + xp, terminated, truncated, info


def make_factory(condition, lookups, config_v2=None):
    config_v2 = config_v2 if config_v2 is not None else CONDITIONS[condition]
    def make_env(config, archive_dir, role, goal_map=None, battle_handoff=False, reward_features=False):
        def create():
            from red_gym_env_v2 import RedGymEnv
            from pokemon_game.battle_handoff import WildBattleHandoff
            env = RedGymEnv(config)
            env.pyboy.set_emulation_speed(0)
            if goal_map is not None:
                env = base.FixedGoal(env, goal_map)
            if not battle_handoff or not reward_features:
                raise ValueError('E1–E5 require the same battle handoff and XP-only reward context')
            env = WildBattleHandoff(env)
            env = RewardFeatures(env) if condition == 'E1' else ExperienceOnly(env)
            env = ExplorationRewardV2(env, config_v2, lookups)
            wrapper = LineageAdaptiveStarts if config_v2.preserve_lineage else AdaptiveStarts
            return wrapper(env, config['init_state'], archive_dir, role)
        return create
    return make_env


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def recorder_class(condition, config_v2=None, config_path=None):
    config_v2 = config_v2 if config_v2 is not None else CONDITIONS[condition]
    class ExplorationRecorder(base.Recorder):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.seen_tiles, self.seen_maps, self.milestones = set(), set(), set()
            self.worker_latest = {}
            self.exploration_totals = Counter()
            self.completed_exploration = []
            self.writer = SummaryWriter(log_dir=str(self.output / 'exploration_tensorboard'))
            protocol = {'version': 'exploration-v2-experiment-v1', 'condition': condition,
                        'config': asdict(config_v2),
                        'custom_config_sha256': _sha(config_path) if config_path is not None else None,
                        'base_hash_novelty': condition == 'E1',
                        'fixed_context': 'adaptive starts, wild-battle handoff, existing level-matched XP, base coordinate reward disabled',
                        'persistent_counts': 'worker-local; no cross-worker synchronization or resume restoration',
                        'training_coverage': 'exact union of positions observed in training infos; not used for worker rewards',
                        'lineage_transport': 'embedded in the atomically published adaptive snapshot manifest',
                        'known_limitations': ['Reward treats directional overworld displacement without battle handoff as a movement proxy; scripted displacement is not perfectly distinguishable.',
                            'Geographic progression is a partial, explicit early-story map ordering; optional branches and later maps are unranked.',
                            'Checkpoint restart does not restore worker-local visitation counters or emulator state.',
                            'Fixed-start scorecards are separate evaluations; they are not independent seeds.'],
                        'source_sha256': {str(path.relative_to(base.ROOT)): _sha(path) for path in
                            (Path(__file__).resolve(), Path(__file__).with_name('exploration_reward_v2.py'),
                             Path(__file__).with_name('exploration_curriculum_v2.py'),
                             Path(__file__).with_name('curriculum_experiment.py'),
                             Path(__file__).with_name('adaptive_curriculum.py'),
                             Path(__file__).with_name('reward_features.py'))}}
            (self.output / 'exploration-protocol.json').write_text(json.dumps(protocol, indent=2) + '\n')

        def _on_step(self):
            result = super()._on_step()
            for rank, info in enumerate(self.locals['infos']):
                data = info.get('exploration_v2')
                if data is None:
                    raise RuntimeError('Missing exploration-v2 telemetry')
                self.worker_latest[rank] = data
                for pos in (data.get('episode_start_position'), data.get('position')):
                    if pos is not None:
                        self.seen_tiles.add(tuple(pos))
                        self.seen_maps.add(pos[0])
                for key in ('tile_reward', 'map_reward', 'lost_to_decay', 'lost_to_cap', 'lost_to_lineage'):
                    self.exploration_totals[key] += data[key]
                if data['qualified_movement'] and not data['first_tile_in_episode']:
                    self.exploration_totals['revisits'] += 1
                if 'curriculum_episode' in info:
                    self.milestones.update(data.get('episode_verified_milestones', []))
                    summary = {'timesteps': self.num_timesteps, 'worker': rank,
                               'unique_tiles': data['episode_unique_tiles'],
                               'unique_maps': data['episode_unique_maps'], 'revisits': data['episode_revisits'],
                               'inherited_tiles': data['inherited_tiles'], 'inherited_maps': data['inherited_maps'],
                               'verified_milestones': data.get('episode_verified_milestones', [])}
                    self.completed_exploration.append(summary)
                    base.append(self.output / 'exploration_episodes.jsonl', summary)
            return result

        def _on_rollout_end(self):
            self.rollouts += 1
            published = self.archive.publish(self.candidates, self.rollouts) if self.condition == 'adaptive' else None
            steps = self.recorded_transitions
            metrics = {'unique_tiles_across_workers': len(self.seen_tiles),
                       'unique_maps_across_workers': len(self.seen_maps), 'visited_map_ids': sorted(self.seen_maps),
                       'unique_tiles_per_1000_transitions': len(self.seen_tiles) * 1000 / steps if steps else 0,
                       'unique_maps_per_million_transitions': len(self.seen_maps) * 1000000 / steps if steps else 0,
                       'qualified_revisits': int(self.exploration_totals['revisits']),
                       'tile_reward': self.exploration_totals['tile_reward'],
                       'map_reward': self.exploration_totals['map_reward'],
                       'reward_lost_to_decay': self.exploration_totals['lost_to_decay'],
                       'reward_lost_to_cap': self.exploration_totals['lost_to_cap'],
                       'reward_lost_to_lineage': self.exploration_totals['lost_to_lineage'],
                       'verified_story_milestones': sorted(self.milestones),
                       'maximum_geographical_progression': early_geography(self.seen_maps),
                       'completed_episodes': self.completed_exploration,
                       'workers': [{'worker': rank, 'inherited_tiles': data['inherited_tiles'],
                                    'inherited_maps': data['inherited_maps'],
                                    'worker_unique_tiles': data['worker_unique_tiles'],
                                    'worker_unique_maps': data['worker_unique_maps']}
                                   for rank, data in sorted(self.worker_latest.items())]}
            row = {'rollout': self.rollouts, 'timesteps': self.num_timesteps,
                   'elapsed_wall_seconds': time.perf_counter() - self.started, 'completed_episodes': self.completed,
                   'rollout_episodes': len(self.candidates),
                   'transition_counts': [{'role': role, 'source': source, 'count': count}
                                         for (role, source), count in sorted(self.transitions.items())],
                   'battle_outcomes': dict(self.battles), 'reward_component_totals': dict(self.reward_totals),
                   'world_action_frames': self.recorded_transitions * 24,
                   'battle_controller_frames': self.battle_frames,
                   'accounted_emulator_frames': self.recorded_transitions * 24 + self.battle_frames,
                   'published': published, 'exploration_v2': metrics}
            base.append(self.output / 'training.jsonl', row)
            for key in ('unique_tiles_across_workers', 'unique_maps_across_workers', 'unique_tiles_per_1000_transitions',
                        'unique_maps_per_million_transitions', 'qualified_revisits', 'tile_reward', 'map_reward',
                        'reward_lost_to_decay', 'reward_lost_to_cap', 'reward_lost_to_lineage'):
                self.writer.add_scalar('exploration/' + key, metrics[key], self.num_timesteps)
            self.writer.add_scalar('exploration/verified_story_milestone_count', len(self.milestones), self.num_timesteps)
            if metrics['maximum_geographical_progression'] is not None:
                self.writer.add_scalar('exploration/maximum_known_early_geography_stage',
                                       metrics['maximum_geographical_progression']['stage'], self.num_timesteps)
            if self.completed_exploration:
                for key in ('unique_tiles', 'unique_maps', 'revisits', 'inherited_tiles', 'inherited_maps'):
                    self.writer.add_scalar('exploration/episode_mean_' + key,
                        sum(item[key] for item in self.completed_exploration) / len(self.completed_exploration), self.num_timesteps)
            self.writer.flush()
            self.candidates = []
            self.completed_exploration = []
            print(f"[Exploration {condition}] rollout {self.rollouts}, {self.num_timesteps} transitions, "
                  f"{len(self.seen_tiles)} unique tiles, {len(self.seen_maps)} maps", flush=True)

        def _on_training_end(self):
            try:
                super()._on_training_end()
            finally:
                self.writer.close()
    return ExplorationRecorder


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument('--exploration-condition', choices=(*CONDITIONS, 'CUSTOM'), required=True)
    parser.add_argument('--exploration-config', type=Path)
    known, rest = parser.parse_known_args(argv)
    condition_values = []
    for index, arg in enumerate(rest):
        if arg == '--condition':
            condition_values.append(rest[index + 1] if index + 1 < len(rest) else None)
        elif arg.startswith('--condition='):
            condition_values.append(arg.split('=', 1)[1])
    if condition_values != ['adaptive']:
        parser.error('Exploration conditions require --condition adaptive so the comparison context is shared')
    if any(arg == flag or arg.startswith(flag + '=') for flag in ('--teacher-checkpoint', '--goal-map-id') for arg in rest):
        parser.error('Exploration conditions do not combine teacher or fixed-goal interventions')
    if (known.exploration_condition == 'CUSTOM') != (known.exploration_config is not None):
        parser.error('Use --exploration-config only with --exploration-condition CUSTOM')
    try:
        config_v2 = load_custom_config(known.exploration_config) if known.exploration_config else CONDITIONS[known.exploration_condition]
    except (ValueError, OSError, yaml.YAMLError) as error:
        parser.error(str(error))
    for required in ('--battle-handoff', '--reward-features'):
        if required not in rest:
            rest.append(required)
    lookups = load_lookups(base.ROOT / 'pokemon_rag/data/pret-pokered/processed/lookups.json')
    validate_early_geography(lookups)
    base.make_env = make_factory(known.exploration_condition, lookups, config_v2)
    base.Recorder = recorder_class(known.exploration_condition, config_v2, known.exploration_config)
    sys.argv = [sys.argv[0], *rest]
    base.main()


if __name__ == '__main__':
    main()
