"""Short isolated PPO smoke test of the experimental trainer handoff.

This starts from a captured Route 22 emulator state and an existing policy copy.
It is not a controlled training comparison and does not train the battle policy.
"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys
import time

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv

from pokemon_game.battle_handoff import WildBattleHandoff
from pokemon_game.experimental_trainer_battle import ExperimentalTrainerHandoff
from pokemon_game.executive_goals import GOAL_KEY, GOAL_SIZE, goal_vector
from pokemon_game.oracle_navigation_v2 import digest

ROOT = Path(__file__).resolve().parents[1]


class NullGoal(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)
        self.observation_space = spaces.Dict({**env.observation_space.spaces,
            GOAL_KEY: spaces.Box(0.0, 1.0, shape=(GOAL_SIZE,), dtype=np.float32)})

    def observation(self, obs):
        return {**obs, GOAL_KEY: goal_vector({'kind': 'null'})}

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        return self.observation(obs), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        return self.observation(obs), reward, terminated, truncated, info


class Recorder(BaseCallback):
    def __init__(self, output, baseline):
        super().__init__()
        self.output, self.baseline = output, baseline
        self.counts = Counter()
        self.started = time.monotonic()

    def _on_step(self):
        for info, done in zip(self.locals['infos'], self.locals['dones']):
            self.counts['episodes_ended'] += int(done)
            wild = info.get('battle_handoff')
            trainer = info.get('trainer_battle_handoff')
            if wild:
                self.counts['original_' + str(wild['outcome'])] += 1
            if trainer:
                self.counts['trainer_' + str(trainer['outcome'])] += 1
                self.counts['trainer_decisions'] += len(trainer['decisions'])
                self.counts['trainer_frames'] += trainer['frames']
                with (self.output / 'trainer-battles.jsonl').open('a') as stream:
                    stream.write(json.dumps({'smoke_transitions': self.num_timesteps - self.baseline,
                        **trainer}, allow_nan=False) + '\n')
        if (self.num_timesteps - self.baseline) % 64 == 0:
            row = {'smoke_transitions': self.num_timesteps - self.baseline,
                'wall_seconds': time.monotonic() - self.started, 'counts': dict(self.counts)}
            with (self.output / 'progress.jsonl').open('a') as stream:
                stream.write(json.dumps(row) + '\n')
            print(json.dumps(row), flush=True)
        return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--capture', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=512)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    args = parser.parse_args()
    if args.steps < 512 or args.steps % 512 or args.seed < 0:
        parser.error('Steps must be a positive multiple of 512 and seed nonnegative')
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    checkpoint = args.checkpoint.resolve(strict=True)
    checkpoint_manifest = json.loads((checkpoint.parent / 'manifest.json').read_text())
    if digest(checkpoint) != checkpoint_manifest['files']['model.zip']:
        raise ValueError('Checkpoint hash mismatch')
    capture = args.capture.resolve(strict=True)
    capture_manifest = json.loads((capture / 'capture.json').read_text())
    snapshot = capture / 'before-action.state'
    if digest(snapshot) != capture_manifest['snapshots'][snapshot.name] or digest(ROOT / 'PokemonRed.gb') != capture_manifest['rom_sha256']:
        raise ValueError('Snapshot or ROM hash mismatch')
    output = args.output.resolve(); output.mkdir(parents=True, exist_ok=False)
    sessions = output / 'sessions'; sessions.mkdir()
    source_files = ('pokemon_game/train_trainer_handoff_smoke.py', 'pokemon_game/experimental_trainer_battle.py',
        'pokemon_game/battle_handoff.py', 'pokemon_game/battle_env.py', 'v2/red_gym_env_v2.py')
    protocol = {'version': 'trainer-handoff-smoke-v1', 'checkpoint_sha256': digest(checkpoint),
        'checkpoint_timesteps': checkpoint_manifest['timesteps'], 'snapshot_sha256': digest(snapshot),
        'capture_sha256': digest(capture / 'capture.json'), 'rom_sha256': capture_manifest['rom_sha256'],
        'device': args.device, 'seed': args.seed, 'additional_transitions': args.steps,
        'workers': 1, 'n_steps': 512, 'max_episode_steps': 256, 'goal': 'null',
        'source_sha256': {name: digest(ROOT / name) for name in source_files},
        'limitations': ['Smoke test with one fixed start and a pretrained goal-conditioned policy.',
            'Battle controller is hand-coded and not trained; no win-rate or goal-conditioning claims.',
            'Prior checkpoint is loaded with its optimizer, but emulator and worker state are restarted.']}
    (output / 'protocol.json').write_text(json.dumps(protocol, indent=2) + '\n')
    sys.path.insert(0, str(ROOT / 'v2')); os.chdir(ROOT / 'v2'); torch.set_num_threads(1)
    from red_gym_env_v2 import RedGymEnv
    config = {'headless': True, 'save_final_state': False, 'early_stop': False,
        'action_freq': 24, 'init_state': str(snapshot), 'max_steps': 256, 'print_rewards': False,
        'save_video': False, 'fast_video': True, 'session_path': sessions, 'gb_path': str(ROOT / 'PokemonRed.gb'),
        'debug': False, 'reward_scale': .5, 'explore_weight': .25,
        'rewards': {'level': True, 'opponent_level': True, 'death_penalty': True}}
    def create():
        base = RedGymEnv(config); base.pyboy.set_emulation_speed(0)
        return NullGoal(ExperimentalTrainerHandoff(WildBattleHandoff(base)))
    env = DummyVecEnv([create])
    try:
        model = PPO.load(str(checkpoint), env=env, device=args.device)
        if model.device.type != args.device or model.num_timesteps != checkpoint_manifest['timesteps']:
            raise ValueError('Unexpected device or checkpoint transition count')
        model.set_random_seed(args.seed)
        baseline = model.num_timesteps
        model.verbose = 1
        recorder = Recorder(output, baseline)
        model.learn(total_timesteps=args.steps, callback=recorder, reset_num_timesteps=False)
        model.save(str(output / 'model.zip'))
        result = {'status': 'completed', 'additional_transitions': model.num_timesteps - baseline,
            'prior_transitions': baseline, 'counts': dict(recorder.counts),
            'wall_seconds': time.monotonic() - recorder.started, 'output_model_sha256': digest(output / 'model.zip')}
        (output / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
        print(json.dumps(result, indent=2), flush=True)
    except BaseException as exc:
        (output / 'failure.json').write_text(json.dumps({'error': f'{type(exc).__name__}: {exc}'}, indent=2) + '\n')
        raise
    finally:
        env.close()


if __name__ == '__main__':
    main()
