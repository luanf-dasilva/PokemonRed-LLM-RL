import argparse
import os
from os.path import exists
from pathlib import Path
import uuid
import time
import glob
import sys
from red_gym_env_v2 import RedGymEnv
from stable_baselines3 import A2C, PPO
from stable_baselines3.common import env_checker
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.callbacks import CheckpointCallback

def make_env(rank, env_conf, seed=0):
    """
    Utility function for multiprocessed env.
    :param env_id: (str) the environment ID
    :param num_env: (int) the number of environments you wish to have in subprocesses
    :param seed: (int) the initial seed for RNG
    :param rank: (int) index of the subprocess
    """
    def _init():
        env = RedGymEnv(env_conf)
        #env.seed(seed + rank)
        return env
    set_random_seed(seed)
    return _init

def get_most_recent_zip_with_age(folder_path):
    # Get all zip files in the folder
    zip_files = glob.glob(os.path.join(folder_path, "*.zip"))
    
    if not zip_files:
        return None, None  # Return None if no zip files are found
    
    # Find the most recently modified zip file
    most_recent_zip = max(zip_files, key=os.path.getmtime)
    
    # Calculate how old the file is in hours
    current_time = time.time()
    modification_time = os.path.getmtime(most_recent_zip)
    age_in_hours = (current_time - modification_time) / 3600  # Convert seconds to hours
    
    return most_recent_zip, age_in_hours

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run a PPO checkpoint interactively.')
    parser.add_argument('--checkpoint', type=Path, help='Checkpoint to load; defaults to the newest zip in runs/')
    parser.add_argument('--start-state', type=Path, default=Path('../init.state'),
                        help='Starting emulator save (default: ../init.state)')
    parser.add_argument('--battle-handoff', action='store_true',
                        help='Use the training run’s separate heuristic for supported wild battles')
    parser.add_argument('--battle-fallback', '--trainer-battle-fallback', dest='battle_fallback',
                        action='store_true', help='Press A during trainer battles or if wild battle handoff fails')
    parser.add_argument('--matched-b2-start', action='store_true',
                        help='Use B2 reward settings and initial-frame history for a B2 checkpoint')
    args = parser.parse_args()
    if not args.start_state.is_file():
        parser.error(f'Starting state not found: {args.start_state}')

    sess_path = Path(f'session_{str(uuid.uuid4())[:8]}')
    ep_length = 2**23

    env_config = {
                'headless': False, 'save_final_state': True, 'early_stop': False,
                'action_freq': 24, 'init_state': str(args.start_state), 'max_steps': ep_length,
                'print_rewards': True, 'save_video': False, 'fast_video': True, 'session_path': sess_path,
                'gb_path': '../PokemonRed.gb', 'debug': False, 'sim_frame_dist': 2_000_000.0, 'extra_buttons': False
            }
    if args.matched_b2_start:
        env_config.update({'reward_scale': 0.5, 'explore_weight': 0.25,
                           'rewards': {'level': True, 'opponent_level': True, 'death_penalty': True}})
    
    num_cpu = 1 #64 #46  # Also sets the number of episodes per training iteration
    base_env = make_env(0, env_config)() #SubprocVecEnv([make_env(i, env_config) for i in range(num_cpu)])
    env = base_env
    if args.battle_handoff or args.battle_fallback:
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        from pokemon_game.emulator_simulator import BATTLE_FLAG
    if args.battle_handoff:
        from pokemon_game.battle_handoff import WildBattleHandoff
        env = WildBattleHandoff(env)
    if args.matched_b2_start:
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        from pokemon_game.adaptive_curriculum import AdaptiveStarts
        env = AdaptiveStarts(env, args.start_state.resolve(), sess_path / 'archive', 'initial')
    
    #env_checker.check_env(env)
    if args.checkpoint is not None:
        if not args.checkpoint.is_file():
            parser.error(f"Checkpoint not found: {args.checkpoint}")
        file_name = str(args.checkpoint)
        print(f"using checkpoint: {file_name}")
    else:
        file_name, time_since = get_most_recent_zip_with_age("runs")
        if file_name is None:
            parser.error("No checkpoint found in runs/; provide --checkpoint")
        print(f"using checkpoint: {file_name}, which is {time_since} hours old")
    print('\nloading checkpoint')
    model = PPO.load(file_name, env=env, custom_objects={'lr_schedule': 0, 'clip_range': 0})
        
    #keyboard.on_press_key("M", toggle_agent)
    obs, info = env.reset()
    if args.matched_b2_start:
        # AdaptiveStarts fixes the initial observation but marks an episode
        # finished on handoff timeout. The viewer may continue via fallback, so
        # use the wrapped gameplay environment after the matched reset.
        env = env.env
    trainer_fallback_active = False
    wild_fallback_active = False
    while True:
        try:
            with open("agent_enabled.txt", "r") as f:
                agent_enabled = f.readlines()[0].startswith("yes")
        except:
            agent_enabled = False
        if agent_enabled:
            mode = base_env.pyboy.memory[BATTLE_FLAG] if args.battle_fallback else 0
            if args.battle_fallback and (mode in (2, 255) or (mode == 1 and wild_fallback_active)):
                if not trainer_fallback_active:
                    print('Battle: using viewer-only first-move fallback.', flush=True)
                trainer_fallback_active = True
                obs, rewards, terminated, truncated, info = base_env.step(4)
            else:
                if trainer_fallback_active:
                    print('Battle ended; returning control to the PPO policy.', flush=True)
                    trainer_fallback_active = False
                    wild_fallback_active = False
                action, _states = model.predict(obs, deterministic=False)
                obs, rewards, terminated, truncated, info = env.step(action)
                if args.battle_fallback and truncated and 'battle_handoff' in info:
                    mode = base_env.pyboy.memory[BATTLE_FLAG]
                    if mode in (1, 2, 255):
                        wild_fallback_active = mode == 1
                        print(f"Battle handoff stopped: {info['battle_handoff']['outcome']}; "
                              'continuing with viewer fallback.', flush=True)
                        truncated = False
        else:
            base_env.pyboy.tick(1, True)
            obs = base_env._get_obs()
            truncated = base_env.step_count >= base_env.max_steps - 1
        base_env.render()
        if truncated:
            if 'battle_handoff' in info:
                print(f"Battle handoff stopped: {info['battle_handoff']['outcome']}", flush=True)
            break
    base_env.close()


