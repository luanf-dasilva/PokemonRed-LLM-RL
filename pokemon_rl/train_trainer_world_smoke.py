"""Isolated PPO smoke test with trainer handoff and a normal overworld start."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from pokemon_game.battle_handoff import WildBattleHandoff
from pokemon_game.experimental_trainer_battle import ExperimentalTrainerHandoff
from pokemon_game.oracle_navigation_v2 import OracleDataset, digest
from pokemon_game.state_encoder import MAP_ID, X_COORD, Y_COORD
from pokemon_game.train_trainer_handoff_smoke import NullGoal, Recorder

ROOT = Path(__file__).resolve().parents[1]


def evaluate(model, make_env, seed, horizon):
    env = make_env('heldout-08', 'evaluation', vectorized=False)
    obs, _ = env.reset(seed=seed)
    base = env.unwrapped
    positions = []
    battles = []
    total_reward = 0.0
    result = {'termination': 'horizon'}
    try:
        for step in range(horizon):
            memory = base.pyboy.memory
            positions.append([int(memory[MAP_ID]), int(memory[X_COORD]), int(memory[Y_COORD])])
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(int(action))
            total_reward += float(reward)
            if 'trainer_battle_handoff' in info:
                battle = info['trainer_battle_handoff']
                battles.append({'outcome': battle['outcome'], 'decisions': len(battle['decisions']),
                                'frames': battle['frames']})
            if terminated or truncated:
                result['termination'] = 'truncated' if truncated else 'terminated'
                break
        memory = base.pyboy.memory
        result.update(actions=len(positions), initial_position=positions[0],
                      distinct_positions=len({tuple(x) for x in positions}),
                      final_position=[int(memory[MAP_ID]), int(memory[X_COORD]), int(memory[Y_COORD])], total_reward=total_reward,
                      trainer_battles=battles, positions=positions)
        return result
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--dataset', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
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
    data = OracleDataset(args.dataset, ROOT / 'PokemonRed.gb')
    if data.states['train-03']['split'] != 'train' or data.states['heldout-08']['split'] != 'heldout':
        raise ValueError('Unexpected dataset split')
    output = args.output.resolve(); output.mkdir(parents=True, exist_ok=False)
    sessions = output / 'sessions'; sessions.mkdir()
    source_files = ('pokemon_game/train_trainer_world_smoke.py', 'pokemon_game/train_trainer_handoff_smoke.py',
        'pokemon_game/experimental_trainer_battle.py', 'pokemon_game/battle_handoff.py',
        'pokemon_game/battle_env.py', 'v2/red_gym_env_v2.py')
    protocol = {'version': 'trainer-world-smoke-v1', 'checkpoint_sha256': digest(checkpoint),
        'checkpoint_timesteps': checkpoint_manifest['timesteps'], 'dataset_manifest_sha256': digest(data.root / 'manifest.json'),
        'train_state': 'train-03', 'evaluation_state': 'heldout-08', 'evaluation_horizon': 120,
        'device': args.device, 'seed': args.seed, 'additional_transitions': args.steps,
        'workers': 1, 'n_steps': 512, 'max_episode_steps': 256, 'goal': 'null',
        'source_sha256': {name: digest(ROOT / name) for name in source_files},
        'limitations': ['One train state and one related held-out state from the same save.',
            'Battle controller is hand-coded and not trained. A single short run is a smoke test.',
            'Prior checkpoint optimizer is loaded, but emulator and worker state restart.']}
    (output / 'protocol.json').write_text(json.dumps(protocol, indent=2) + '\n')
    sys.path.insert(0, str(ROOT / 'v2')); os.chdir(ROOT / 'v2'); torch.set_num_threads(1)
    from red_gym_env_v2 import RedGymEnv

    def make_env(state_id, role, vectorized=True):
        snapshot = data.root / data.states[state_id]['file']
        config = {'headless': True, 'save_final_state': False, 'early_stop': False,
            'action_freq': 24, 'init_state': str(snapshot), 'max_steps': 256, 'print_rewards': False,
            'save_video': False, 'fast_video': True, 'session_path': sessions / role,
            'gb_path': str(ROOT / 'PokemonRed.gb'), 'debug': False, 'reward_scale': .5, 'explore_weight': .25,
            'rewards': {'level': True, 'opponent_level': True, 'death_penalty': True}}
        def create():
            base = RedGymEnv(config); base.pyboy.set_emulation_speed(0)
            return NullGoal(ExperimentalTrainerHandoff(WildBattleHandoff(base)))
        return DummyVecEnv([create]) if vectorized else create()

    env = make_env('train-03', 'training')
    try:
        model = PPO.load(str(checkpoint), env=env, device=args.device)
        if model.device.type != args.device or model.num_timesteps != checkpoint_manifest['timesteps']:
            raise ValueError('Unexpected device or checkpoint transition count')
        model.set_random_seed(args.seed)
        baseline = model.num_timesteps
        before = evaluate(model, make_env, args.seed, 120)
        (output / 'evaluation-before.json').write_text(json.dumps(before, indent=2) + '\n')
        print('Initial held-out evaluation:', json.dumps({k:v for k,v in before.items() if k!='positions'}), flush=True)
        model.verbose = 1
        recorder = Recorder(output, baseline)
        model.learn(total_timesteps=args.steps, callback=recorder, reset_num_timesteps=False)
        model.save(str(output / 'model.zip'))
        after = evaluate(model, make_env, args.seed, 120)
        (output / 'evaluation-after.json').write_text(json.dumps(after, indent=2) + '\n')
        result = {'status': 'completed', 'additional_transitions': model.num_timesteps - baseline,
            'prior_transitions': baseline, 'counts': dict(recorder.counts),
            'wall_seconds_training_and_final_evaluation': time.monotonic() - recorder.started,
            'output_model_sha256': digest(output / 'model.zip'),
            'evaluation_before': {k:v for k,v in before.items() if k!='positions'},
            'evaluation_after': {k:v for k,v in after.items() if k!='positions'}}
        (output / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
        print(json.dumps(result, indent=2), flush=True)
    except BaseException as exc:
        (output / 'failure.json').write_text(json.dumps({'error': f'{type(exc).__name__}: {exc}'}, indent=2) + '\n')
        raise
    finally:
        env.close()


if __name__ == '__main__':
    main()
