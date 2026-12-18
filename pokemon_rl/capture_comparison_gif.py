"""Capture reproducible time-window GIFs from the common scorecard environment."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import types

import numpy as np
from PIL import Image
import torch
from stable_baselines3 import PPO

from pokemon_game.battle_env import BattleController
from pokemon_game.curriculum_experiment import make_env

ROOT = Path(__file__).resolve().parents[1]
SUITE = ROOT / 'pokemon_game/data/controlled-5m-20261130'
START = ROOT / 'pokemon_game/data/cache-benchmark-20261127/pallet-post-starter.state'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--condition', choices=('B2', 'G0'), required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, choices=(0, 1, 2), default=0)
    parser.add_argument('--warmup-seconds', type=int, default=60)
    parser.add_argument('--duration-seconds', type=int, default=30)
    parser.add_argument('--speed', type=int, default=1)
    parser.add_argument('--frame-stride', type=int, default=4)
    parser.add_argument('--stochastic', action='store_true')
    parser.add_argument('--action-seed', type=int, default=0)
    args = parser.parse_args()
    if args.warmup_seconds < 0 or min(args.duration_seconds, args.speed, args.frame_stride) < 1:
        parser.error('Durations, speed and frame stride must be positive (warmup may be zero)')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    sessions = output / 'sessions'
    sessions.mkdir()
    checkpoint = SUITE / 'runs' / f'{args.condition}-seed-{args.seed}' / 'checkpoints/step-005001216/model.zip'
    torch.set_num_threads(1)
    random.seed(args.action_seed)
    np.random.seed(args.action_seed)
    torch.manual_seed(args.action_seed)
    model = PPO.load(str(checkpoint), device='cpu')
    sys.path.insert(0, str(ROOT / 'v2'))
    os.chdir(ROOT / 'v2')
    config = {'headless': True, 'save_final_state': False, 'early_stop': False, 'action_freq': 24,
              'init_state': str(START), 'max_steps': 5000, 'print_rewards': False, 'save_video': False,
              'fast_video': True, 'session_path': sessions, 'gb_path': str(ROOT / 'PokemonRed.gb'),
              'debug': False, 'reward_scale': .5, 'explore_weight': 0,
              'rewards': {'level': True, 'opponent_level': True, 'death_penalty': True}}
    env = make_env(config, output / 'archive', 'initial', battle_handoff=True, reward_features=True)()
    base = env.unwrapped
    frames = []
    count = 0
    warmup = args.warmup_seconds * 60
    end = warmup + args.duration_seconds * 60
    stride = args.frame_stride
    original_battle_tick = BattleController.tick

    def tick(n):
        nonlocal count
        while n:
            if count < warmup:
                step = min(n, warmup - count)
            elif count < end:
                step = min(n, stride - ((count - warmup) % stride))
            else:
                step = n
            base.pyboy.tick(step, True)
            count += step
            n -= step
            if warmup < count <= end and (count - warmup) % stride == 0:
                image = Image.fromarray(base.pyboy.screen.ndarray[:, :, :3].copy())
                frames.append(image.resize((320, 288), Image.Resampling.NEAREST).convert('P', palette=Image.Palette.ADAPTIVE))

    def recorded_action(self, action):
        self.pyboy.send_input(self.valid_actions[action])
        tick(8)
        self.pyboy.send_input(self.release_actions[action])
        tick(self.act_freq - 9)
        tick(1)

    def recorded_battle_tick(controller, n):
        if controller.pyboy is not base.pyboy:
            return original_battle_tick(controller, n)
        tick(n)
        controller.frames += n

    base.run_action_on_emulator = types.MethodType(recorded_action, base)
    BattleController.tick = recorded_battle_tick
    handoffs = []
    steps = 0
    ended = False
    try:
        obs, _ = env.reset(seed=args.seed)
        while count < end:
            action, _ = model.predict(obs, deterministic=not args.stochastic)
            obs, _, terminated, truncated, info = env.step(int(action))
            steps += 1
            if info.get('battle_handoff'):
                handoffs.append({'at_emulator_frame': count, **info['battle_handoff']})
            if terminated or truncated:
                ended = True
                break
    finally:
        BattleController.tick = original_battle_tick
        env.close()
    # GIF time units are 10 ms. Distribute rounding to preserve total duration.
    per_frame_centiseconds = stride * 100 / (60 * args.speed)
    durations = [10 * (round((i + 1) * per_frame_centiseconds) - round(i * per_frame_centiseconds))
                 for i in range(len(frames))]
    if durations and min(durations) < 10:
        raise ValueError('Frame stride is too small for this speed and GIF timing precision')
    if frames:
        frames[0].save(output / f'{args.condition}.gif', save_all=True, append_images=frames[1:],
                       duration=durations, loop=0, optimize=True)
    summary = {'condition': args.condition, 'checkpoint': str(checkpoint), 'checkpoint_sha256': sha(checkpoint),
               'training_seed': args.seed, 'training_transitions': 5001216, 'start_state': str(START),
               'start_sha256': sha(START), 'deterministic': not args.stochastic,
               'action_seed': args.action_seed, 'scorecard_environment': True,
               'battle_handoff_for_both': True, 'emulator_frames_at_60fps': count,
               'capture_start_seconds': args.warmup_seconds, 'requested_gameplay_seconds': args.duration_seconds,
               'playback_speed': args.speed, 'frame_stride': stride, 'captured_frames': len(frames),
               'captured_gameplay_seconds': len(frames) * stride / 60,
               'captured_playback_seconds': sum(durations) / 1000, 'policy_actions': steps,
               'episode_ended_before_target': ended and count < end, 'battle_handoffs': handoffs}
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps({k: v for k, v in summary.items() if k != 'battle_handoffs'}), flush=True)


if __name__ == '__main__':
    main()
