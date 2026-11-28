"""Train a standalone PPO baseline or the three-start adaptive curriculum."""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from collections import Counter, deque

os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'

import torch
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import SubprocVecEnv

from pokemon_game.adaptive_curriculum import AdaptiveStarts, SnapshotArchive, role_for_worker, state_info

ROOT = Path(__file__).resolve().parent.parent


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def append(path, record):
    with Path(path).open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(record, allow_nan=False) + '\n')


class FixedGoal(gym.Wrapper):
    """Apply the same map-goal termination to control and adaptive runs."""
    def __init__(self, env, goal_map):
        super().__init__(env)
        self.goal_map = goal_map

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        if self.unwrapped.pyboy.memory[0xD35E] == self.goal_map:
            raise ValueError('Starting snapshot is already on the goal map')
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        memory = self.unwrapped.pyboy.memory
        success = memory[0xD35E] == self.goal_map and memory[0xD057] == 0
        info = dict(info)
        info['goal_reached'] = success
        return obs, reward, terminated or success, truncated and not success, info


def make_env(config, archive_dir, role, goal_map=None, battle_handoff=False, reward_features=False):
    def create():
        from red_gym_env_v2 import RedGymEnv
        env = RedGymEnv(config)
        env.pyboy.set_emulation_speed(0)
        if goal_map is not None:
            env = FixedGoal(env, goal_map)
        if battle_handoff:
            from pokemon_game.battle_handoff import WildBattleHandoff
            env = WildBattleHandoff(env)
        if reward_features:
            from pokemon_game.reward_features import RewardFeatures
            env = RewardFeatures(env)
        return AdaptiveStarts(env, config['init_state'], archive_dir, role)
    return create


def evaluate(model, env, max_steps):
    started = time.perf_counter()
    obs, reset_info = env.reset()
    reward_total = 0.0
    for steps in range(1, max_steps + 1):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(int(action))
        reward_total += float(reward)
        if terminated or truncated:
            break
    return {'steps': steps, 'original_return': reward_total,
            'start': reset_info['curriculum_start'], 'final': state_info(env.unwrapped.pyboy.memory),
            'goal_reached': bool(info.get('goal_reached', False)),
            'badges': int(env.unwrapped.get_badges()),
            'evaluation_wall_seconds': time.perf_counter() - started}


def save_training_checkpoint(model, path, teacher_sha256):
    model.save(str(path))
    distiller = getattr(model, 'teacher_distiller', None)
    if distiller is not None:
        distiller.save_state(Path(str(path) + '.teacher.pt'), teacher_sha256)


class Recorder(BaseCallback):
    def __init__(self, output, archive, condition, eval_envs, max_steps, eval_every, started, checkpoint_every=0,
                 teacher_sha256=None):
        super().__init__()
        self.output, self.archive, self.condition = output, archive, condition
        self.eval_envs, self.max_steps, self.eval_every = eval_envs, max_steps, eval_every
        self.started, self.rollouts, self.candidates = started, 0, []
        self.completed = 0
        self.checkpoint_every = checkpoint_every
        self.teacher_sha256 = teacher_sha256
        self.battles = Counter()
        self.reward_totals = Counter()
        self.recent_returns = deque(maxlen=100)
        self.transitions = Counter()
        self.recorded_transitions = 0
        self.battle_frames = 0

    def record_eval(self):
        for label, env in self.eval_envs:
            result = evaluate(self.model, env, self.max_steps)
            append(self.output / 'evaluation.jsonl', {'timesteps': self.num_timesteps, 'save': label,
                'elapsed_wall_seconds': time.perf_counter() - self.started, **result})

    def _on_training_start(self):
        self.record_eval()

    def _on_rollout_start(self):
        if self.checkpoint_every and self.rollouts and self.rollouts % self.checkpoint_every == 0:
            save_training_checkpoint(self.model, self.output / f'ppo-rollout-{self.rollouts:04d}', self.teacher_sha256)
            print(f'Checkpoint saved after {self.rollouts} completed PPO updates.', flush=True)
        if self.rollouts and self.rollouts % self.eval_every == 0:
            self.record_eval()

    def _on_step(self):
        for info in self.locals['infos']:
            self.recorded_transitions += 1
            for key, value in info.get('reward_features', {}).items():
                self.reward_totals[key] += value
            if 'battle_handoff' in info:
                battle = info['battle_handoff']
                self.battles[battle['outcome']] += 1
                self.battle_frames += battle['frames']
                append(self.output / 'battles.jsonl', {'timesteps': self.num_timesteps, **battle})
            transition = info['curriculum_transition']
            self.transitions[(transition['role'], transition['source'])] += 1
            candidate = info.get('curriculum_episode')
            if candidate is not None:
                candidate['timesteps'] = self.num_timesteps
                self.candidates.append(candidate)
                self.completed += 1
                self.recent_returns.append(candidate['original_return'])
                append(self.output / 'episodes.jsonl',
                       {key: value for key, value in candidate.items() if key != 'snapshot'})
        return True

    def _on_rollout_end(self):
        self.rollouts += 1
        published = (self.archive.publish(self.candidates, self.rollouts)
                     if self.condition == 'adaptive' else None)
        append(self.output / 'training.jsonl', {'rollout': self.rollouts, 'timesteps': self.num_timesteps,
            'elapsed_wall_seconds': time.perf_counter() - self.started, 'completed_episodes': self.completed,
            'rollout_episodes': len(self.candidates),
            'transition_counts': [{'role': role, 'source': source, 'count': count}
                                  for (role, source), count in sorted(self.transitions.items())],
            'battle_outcomes': dict(self.battles), 'reward_component_totals': dict(self.reward_totals),
            'world_action_frames': self.recorded_transitions * 24, 'battle_controller_frames': self.battle_frames,
            'accounted_emulator_frames': self.recorded_transitions * 24 + self.battle_frames,
            'published': published})
        self.candidates = []
        mean_return = (sum(self.recent_returns) / len(self.recent_returns)) if self.recent_returns else 0.0
        print(f'Rollout {self.rollouts}: {self.num_timesteps} transitions; '
              f'{self.completed} completed episodes; last {len(self.recent_returns)} mean return {mean_return:.3f}; '
              f'battle outcomes {dict(self.battles)}; {time.perf_counter() - self.started:.1f}s elapsed', flush=True)

    def _on_training_end(self):
        self.record_eval()


def run(args):
    if args.workers < 4 or args.workers % 4 or args.n_steps < 2 or args.rollouts < 1:
        raise ValueError('Workers must be a multiple of four; rollout limits must be positive')
    if args.batch_size < 2 or args.workers * args.n_steps % args.batch_size:
        raise ValueError('Batch size must divide the rollout size')
    if args.max_steps < 1 or args.eval_every < 1 or args.checkpoint_every < 0:
        raise ValueError('Invalid episode or evaluation interval')
    if args.goal_map_id is not None and not 0 <= args.goal_map_id <= 255:
        raise ValueError('Goal map ID must be a byte')
    if args.reward_features and not args.battle_handoff:
        raise ValueError('Experience reward requires --battle-handoff')
    if args.teacher_initialize and args.teacher_checkpoint is None:
        raise ValueError('--teacher-initialize requires --teacher-checkpoint')
    if args.teacher_no_imitation and (args.teacher_checkpoint is None or not args.teacher_initialize):
        raise ValueError('--teacher-no-imitation requires --teacher-checkpoint and --teacher-initialize')
    if (args.teacher_interval < 1 or args.teacher_samples < 1 or args.teacher_batch_size < 1
            or args.teacher_learning_rate <= 0):
        raise ValueError('Invalid teacher imitation settings')
    output, start, rom = args.output.resolve(), args.start_state.resolve(), args.rom.resolve()
    teacher_path = args.teacher_checkpoint.resolve(strict=True) if args.teacher_checkpoint else None
    if output.exists():
        raise FileExistsError(f'Choose a new output directory: {output}')
    eval_states = [('initial', start)] + [(f'heldout_{i}', p.resolve()) for i, p in enumerate(args.eval_state, 1)]
    if any(digest(path) == digest(start) for _, path in eval_states[1:]):
        raise ValueError('Held-out save must differ from the initial save')
    output.mkdir(parents=True)
    archive = SnapshotArchive(output / 'archive', excluded_goal_map=args.goal_map_id,
                              overworld_only=args.battle_handoff)
    started = time.perf_counter()
    torch.set_num_threads(1)
    config = {'headless': True, 'save_final_state': False, 'early_stop': False, 'action_freq': 24,
        'init_state': str(start), 'max_steps': args.max_steps, 'print_rewards': False, 'save_video': False,
        'fast_video': True, 'session_path': output / 'sessions', 'gb_path': str(rom), 'debug': False,
        'reward_scale': 0.5, 'explore_weight': 0.25,
        'rewards': {'level': True, 'opponent_level': True, 'death_penalty': True}}
    if args.reward_features:
        config['explore_weight'] = 0
    config['session_path'].mkdir()
    roles = [role_for_worker(i, args.workers) if args.condition == 'adaptive' else 'initial'
             for i in range(args.workers)]
    protocol = {'condition': args.condition, 'seed': args.seed, 'workers': args.workers,
        'roles': roles, 'rollout_steps': args.n_steps, 'rollouts': args.rollouts,
        'total_timesteps': args.workers * args.n_steps * args.rollouts, 'batch_size': args.batch_size,
        'epochs': 1, 'gamma': 0.997, 'learning_rate': 0.0003, 'ent_coef': 0.01,
        'episode_limit': args.max_steps,
        'policy': ('MultiInputPolicy initialized from teacher weights with a fresh PPO optimizer'
                   if teacher_path and args.teacher_initialize else 'MultiInputPolicy from scratch'),
        'goal_map_id': args.goal_map_id,
        'battle_handoff': 'first available legal move in supported wild battles' if args.battle_handoff else None,
        'reward_features': ('per-episode hashed map/coordinate/quantized-screen novelty and bounded '
                            'level-matched battle experience; base coordinate exploration disabled')
                           if args.reward_features else None,
        'battle_snapshot_exclusion': 'non-overworld states excluded' if args.battle_handoff else None,
        'teacher': ({'checkpoint_name': teacher_path.name, 'checkpoint_sha256': digest(teacher_path),
                     'initialize_policy_weights': args.teacher_initialize, 'imitation_enabled': not args.teacher_no_imitation,
                     'interval_rollouts': args.teacher_interval,
                     'samples_per_update': args.teacher_samples, 'batch_size': args.teacher_batch_size,
                     'learning_rate': args.teacher_learning_rate,
                     'labels': (None if args.teacher_no_imitation else
                                'deterministic teacher actions on the latest learner PPO rollout'),
                     'behavior': 'stochastic learner PPO policy, not teacher actions'} if teacher_path else None),
        'checkpoint_every_rollouts': args.checkpoint_every,
        'goal_exclusion': 'all final snapshots on goal map excluded' if args.goal_map_id is not None else None,
        'base_rewards': config['rewards'], 'rom_sha256': digest(rom), 'initial_sha256': digest(start),
        'eval_sha256': {label: digest(path) for label, path in eval_states},
        'selection': ('highest and lowest episode return including optional reward features '
                      'among eligible completions in the last rollout'),
        'initial_fallback': 'before first publication and on invalid/missing/corrupt snapshots',
        'eligibility': 'finite return, snapshot bytes, valid party count and battle flag; not proof of recoverability',
        'snapshot_updates': 'published at rollout boundary; adopted by each worker at its next reset',
        'evaluation': 'one deterministic episode per fixed save; not an independent success-rate estimate',
        'source_sha256': {str(p.relative_to(ROOT)): digest(p) for p in
            (ROOT / 'pokemon_game/adaptive_curriculum.py', ROOT / 'pokemon_game/curriculum_experiment.py',
             ROOT / 'pokemon_game/battle_handoff.py', ROOT / 'pokemon_game/battle_env.py',
             ROOT / 'pokemon_game/reward_features.py', ROOT / 'pokemon_game/demonstrations/teacher_training.py',
             ROOT / 'v2/red_gym_env_v2.py')}}
    (output / 'protocol.json').write_text(json.dumps(protocol, indent=2) + '\n')
    sys.path.insert(0, str(ROOT / 'v2'))
    os.chdir(ROOT / 'v2')
    env = None
    eval_envs = []
    try:
        env = SubprocVecEnv([make_env(config, archive.directory, role, args.goal_map_id, args.battle_handoff,
                                      args.reward_features) for role in roles], start_method='forkserver')
        for label, path in eval_states:
            eval_config = {**config, 'init_state': str(path)}
            eval_envs.append((label, make_env(eval_config, archive.directory, 'initial', args.goal_map_id,
                                              args.battle_handoff, args.reward_features)()))
        if teacher_path and not args.teacher_no_imitation:
            from pokemon_game.demonstrations.teacher_training import TeacherGuidedPPO
            model_class = TeacherGuidedPPO
        else:
            model_class = PPO
        model = model_class('MultiInputPolicy', env, n_steps=args.n_steps, batch_size=args.batch_size, n_epochs=1,
                            gamma=0.997, learning_rate=0.0003, ent_coef=0.01, seed=args.seed, device='cpu', verbose=0)
        if teacher_path:
            from pokemon_game.demonstrations.teacher_training import TeacherDistiller, validate_policy_spaces
            teacher = PPO.load(str(teacher_path), device='cpu')
            validate_policy_spaces(teacher, model)
            if args.teacher_initialize:
                model.policy.load_state_dict(teacher.policy.state_dict(), strict=True)
            if not args.teacher_no_imitation:
                model.teacher_distiller = TeacherDistiller(teacher, model, output, interval=args.teacher_interval,
                    samples=args.teacher_samples, batch_size=args.teacher_batch_size, learning_rate=args.teacher_learning_rate)
                print(f'[Teacher] Loaded {teacher_path.name}; imitation every {args.teacher_interval} PPO rollouts.', flush=True)
            else:
                print(f'[Teacher] Initialized from {teacher_path.name}; periodic imitation disabled.', flush=True)
                del teacher
        recorder = Recorder(output, archive, args.condition, eval_envs, args.max_steps, args.eval_every, started,
                            checkpoint_every=args.checkpoint_every, teacher_sha256=digest(teacher_path) if teacher_path else None)
        model.learn(total_timesteps=protocol['total_timesteps'], callback=recorder)
        save_training_checkpoint(model, output / 'final_model', digest(teacher_path) if teacher_path else None)
        (output / 'complete.json').write_text(json.dumps({'timesteps': model.num_timesteps,
            'wall_seconds': time.perf_counter() - started}, indent=2) + '\n')
    finally:
        for _, eval_env in eval_envs:
            eval_env.close()
        if env is not None:
            env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--condition', choices=('control', 'adaptive'), required=True)
    parser.add_argument('--start-state', type=Path, default=ROOT / 'init.state')
    parser.add_argument('--rom', type=Path, default=ROOT / 'PokemonRed.gb')
    parser.add_argument('--eval-state', type=Path, action='append', default=[])
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--workers', type=int, default=32)
    parser.add_argument('--n-steps', type=int, default=512)
    parser.add_argument('--batch-size', type=int, default=512)
    parser.add_argument('--rollouts', type=int, default=61)
    parser.add_argument('--max-steps', type=int, default=300)
    parser.add_argument('--eval-every', type=int, default=5)
    parser.add_argument('--goal-map-id', type=int, help='Optional fixed map goal; goal snapshots are excluded')
    parser.add_argument('--battle-handoff', action='store_true', help='Use a separate heuristic for supported wild battles')
    parser.add_argument('--reward-features', action='store_true', help='Use hashed novelty and level-matched experience rewards')
    parser.add_argument('--teacher-checkpoint', type=Path, help='Imitate this PPO policy on learner-visited states')
    parser.add_argument('--teacher-initialize', action='store_true', help='Initialize learner weights from the teacher')
    parser.add_argument('--teacher-no-imitation', action='store_true', help='Only initialize weights; disable teacher updates')
    parser.add_argument('--teacher-interval', type=int, default=5, help='PPO rollouts per teacher imitation update')
    parser.add_argument('--teacher-samples', type=int, default=2048, help='Maximum learner states per teacher update')
    parser.add_argument('--teacher-batch-size', type=int, default=512)
    parser.add_argument('--teacher-learning-rate', type=float, default=3e-5)
    parser.add_argument('--checkpoint-every', type=int, default=0, help='Save every N completed PPO updates; 0 disables')
    run(parser.parse_args())


if __name__ == '__main__':
    main()
