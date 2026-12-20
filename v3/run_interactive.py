"""Watch a PPO checkpoint using the v3 Pokémon Red environment."""
import argparse
import os
from pathlib import Path
import random
import tempfile

import numpy as np
import torch
from stable_baselines3 import PPO


def main(argv=None):
    v3 = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True, help='PPO model zip file')
    parser.add_argument('--start-state', type=Path, default=v3.parent / 'init.state')
    parser.add_argument('--rom', type=Path, default=v3.parent / 'PokemonRed.gb')
    parser.add_argument('--speed', type=int, default=3, help='Emulator speed multiplier; 0 is unlimited')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--max-steps', type=int, default=163840)
    parser.add_argument('--deterministic', action='store_true')
    parser.add_argument('--headless', action='store_true', help='Run without a visible window')
    args = parser.parse_args(argv)
    if args.speed < 0 or args.seed < 0 or args.max_steps <= 0:
        parser.error('Speed and seed must be nonnegative; max steps must be positive')
    checkpoint = args.checkpoint.resolve(strict=True)
    start = args.start_state.resolve(strict=True)
    rom = args.rom.resolve(strict=True)
    os.chdir(v3)  # The environment loads events.json relative to its working directory.
    from red_gym_env_v2 import RedGymEnv

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory(prefix='pokemon-view-') as session:
        config = {
            'headless': args.headless, 'save_final_state': False, 'early_stop': False,
            'action_freq': 24, 'init_state': str(start), 'max_steps': args.max_steps,
            'print_rewards': False, 'save_video': False, 'fast_video': True,
            'session_path': Path(session), 'gb_path': str(rom), 'debug': False,
            'reward_scale': 0.5, 'explore_weight': 0.25,
            'rewards': {'level': False, 'opponent_level': False, 'death_penalty': False},
        }
        env = RedGymEnv(config)
        try:
            env.pyboy.set_emulation_speed(args.speed)
            model = PPO.load(str(checkpoint), device='cpu')
            obs, _ = env.reset(seed=args.seed)
            print(f'Watching {checkpoint} at {model.num_timesteps:,} training transitions; '
                  f'{"deterministic" if args.deterministic else "stochastic"} actions.', flush=True)
            while True:
                action, _ = model.predict(obs, deterministic=args.deterministic)
                obs, _, terminated, truncated, _ = env.step(int(action))
                if terminated or truncated:
                    print('Episode finished.', flush=True)
                    break
        except KeyboardInterrupt:
            print('\nStopped.', flush=True)
        finally:
            env.pyboy.stop(save=False)


if __name__ == '__main__':
    main()
