"""Watch a prepared G0 or L0–L5 experiment from a validated checkpoint."""
import argparse
import json
import os
from pathlib import Path
import random
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_START = ROOT / 'pokemon_rl/data/cache-benchmark-20261127/pallet-post-starter.state'


def checkpoint_path(directory, requested):
    directory = Path(directory).resolve(strict=True)
    if requested is not None:
        path = Path(requested).resolve(strict=True)
        if path.parent != directory:
            raise ValueError('Checkpoint must belong to the selected experiment')
        return path
    checkpoints = sorted(p for p in directory.glob('step-*') if p.is_dir())
    if not checkpoints:
        raise ValueError(f'No checkpoints found in {directory}')
    return checkpoints[-1]


def inspect_experiment(root, requested=None):
    """Validate the frozen input and checkpoint before creating a viewer."""
    from pokemon_rl.experiments import _verify_b
    from pokemon_rl.guidance_training import verify, validate_checkpoint as validate_guidance

    root = Path(root).resolve(strict=True)
    metadata = json.loads((root / 'experiment.json').read_text())
    condition = metadata['condition']
    source = root / 'source'
    if condition == 'G0':
        from pokemon_rl.experiment_suite_5m import verify_spec
        from pokemon_rl.resumable_ppo_5m import validate_checkpoint
        metadata = _verify_b(root)
        spec_path = root / 'specs' / metadata['spec_file']
        verify_spec(spec_path, metadata)
        spec = json.loads(spec_path.read_text())
        path = checkpoint_path(root / 'runs' / metadata['run_id'] / 'checkpoints', requested)
        manifest = validate_checkpoint(path, spec)
    elif condition in {f'L{i}' for i in range(6)}:
        metadata = verify(root)
        protocol = json.loads((root / 'training/protocol.json').read_text())
        path = checkpoint_path(root / 'training/checkpoints', requested)
        raw = json.loads((path / 'manifest.json').read_text())
        if raw.get('version') == 'oracle-checkpoint-v1':
            from pokemon_rl.train_oracle_investigation_v2 import validate_checkpoint
            manifest = validate_checkpoint(path, protocol['identity'])
        elif raw.get('version') == 'guidance-checkpoint-v2':
            manifest = validate_guidance(path, protocol['identity'], metadata.get('workers', 8),
                                         metadata.get('rollout_steps', 512))
        else:
            raise ValueError('Unsupported guidance checkpoint format')
        spec = protocol['spec']
    else:
        raise ValueError(f'Interactive viewing is not yet supported for {condition}')
    return metadata, spec, source, path, manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', type=Path, required=True, help='Prepared experiment directory')
    parser.add_argument('--checkpoint', type=Path, help='Checkpoint directory; defaults to latest')
    parser.add_argument('--start-state', type=Path, default=DEFAULT_START)
    parser.add_argument('--speed', type=int, default=3, help='Emulator speed multiplier; 0 is unlimited')
    parser.add_argument('--seed', type=int, default=0, help='Action-sampling seed')
    parser.add_argument('--deterministic', action='store_true')
    parser.add_argument('--null-goal', action='store_true', help='Disable executive selection for this viewer')
    parser.add_argument('--validate-only', action='store_true', help='Verify inputs without opening a window')
    args = parser.parse_args(argv)
    if args.speed < 0 or args.seed < 0:
        parser.error('Speed and seed must be nonnegative')
    metadata, spec, source, checkpoint, manifest = inspect_experiment(args.experiment, args.checkpoint)
    start = args.start_state.resolve(strict=True)
    condition = metadata['condition']
    if args.null_goal and condition == 'G0':
        parser.error('G0 has no executive goal')
    print(f"{condition}: validated checkpoint at {manifest['timesteps']:,} transitions; start {start}", flush=True)
    if args.validate_only:
        return

    import numpy as np
    import torch
    from gymnasium import spaces
    from stable_baselines3 import PPO
    from stable_baselines3.common.preprocessing import is_image_space, is_image_space_channels_first
    from stable_baselines3.common.utils import check_for_correct_spaces
    from stable_baselines3.common.vec_env import VecTransposeImage
    from types import SimpleNamespace

    # Use the source snapshot that produced the selected experiment.
    sys.path.insert(0, str(source))
    # Checkpoint validators may have imported the live package already. Reload
    # its modules from the experiment snapshot before constructing the env.
    for name in list(sys.modules):
        if name == 'pokemon_game' or name.startswith('pokemon_game.'):
            del sys.modules[name]
    upstream = source / ('upstream-v2' if condition == 'G0' else 'v2')
    sys.path.insert(0, str(upstream))
    os.chdir(upstream)
    from red_gym_env_v2 import RedGymEnv
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed); torch.set_num_threads(1)
    session = ROOT / 'pokemon_rl/data' / f'interactive-{condition.lower()}-{uuid.uuid4().hex[:8]}'
    session.mkdir(parents=True)
    config = {'headless': False, 'save_final_state': False, 'early_stop': False, 'action_freq': 24,
              'init_state': str(start), 'max_steps': spec.get('max_episode_steps', 5000),
              'print_rewards': False, 'save_video': False, 'fast_video': True,
              'session_path': session, 'gb_path': str(source / 'PokemonRed.gb'),
              'debug': False, 'reward_scale': .5, 'explore_weight': .25}
    if condition != 'G0':
        config['rewards'] = {'level': True, 'opponent_level': True, 'death_penalty': True}
    broker = manager = requests = None
    base = None
    try:
        selector = None
        if condition != 'G0':
            from pokemon_game.l_guidance_runner_v2 import BrokerSelector, SafeExecutive, heuristic_selector, run_broker
            from pokemon_game.state_encoder import load_lookups
            lookups = load_lookups(source / 'pokemon_rag/data/pret-pokered/processed/lookups.json')
            if not args.null_goal and condition == 'L1':
                selector = heuristic_selector(lookups)
            elif not args.null_goal and condition in ('L2', 'L3', 'L4', 'L5'):
                import multiprocessing as mp
                import queue
                ctx = mp.get_context('spawn')
                manager = ctx.Manager()
                requests, ready, response = manager.Queue(), manager.Queue(), manager.Queue()
                broker = ctx.Process(target=run_broker, args=(condition, requests, [response], ready, session,
                    Path(metadata['index']), Path(metadata['memory']), metadata['executive_digest']))
                broker.start()
                try:
                    status = ready.get(timeout=360)
                except queue.Empty as exc:
                    raise TimeoutError('Executive broker startup timed out') from exc
                if not status['ok']:
                    raise RuntimeError('Executive broker failed: ' + status['error'])
                selector = BrokerSelector(requests, response, 0, 360)
        base = RedGymEnv(config)
        base.pyboy.set_emulation_speed(args.speed)
        env = base
        if condition != 'G0':
            import gymnasium as gym
            from pokemon_game.battle_handoff import WildBattleHandoff
            class ViewerStarts(gym.Wrapper):
                # A viewer starts from the explicitly chosen snapshot; null goals
                # are selected explicitly rather than randomly during viewing.
                null_episode = False
            env = SafeExecutive(ViewerStarts(WildBattleHandoff(base)), lookups, selector,
                                timeout_steps=256, trace_path=session / 'selection.jsonl')
        model = PPO.load(str(checkpoint / 'model.zip'), device='cpu')
        # SB3 stores image spaces channels-first and predict() automatically
        # transposes the channels-last observations produced by the emulator.
        obs_space = env.observation_space
        if isinstance(obs_space, spaces.Dict):
            obs_space = spaces.Dict({key: VecTransposeImage.transpose_space(space)
                if is_image_space(space) and not is_image_space_channels_first(space) else space
                for key, space in obs_space.spaces.items()})
        check_for_correct_spaces(SimpleNamespace(observation_space=obs_space, action_space=env.action_space),
                                 model.observation_space, model.action_space)
        observation, info = env.reset(seed=args.seed)
        print(f'Viewing {condition}; {"deterministic" if args.deterministic else "stochastic"} actions; '
              f'speed {args.speed}x; session {session}', flush=True)
        if info.get('executive'):
            print('Executive:', json.dumps(info['executive']), flush=True)
        while True:
            action, _ = model.predict(observation, deterministic=args.deterministic)
            observation, _, terminated, truncated, info = env.step(int(action))
            for key in ('executive', 'battle_handoff'):
                if info.get(key):
                    print(f'{key}:', json.dumps(info[key]), flush=True)
            if terminated or truncated:
                print(f'Episode ended after {base.step_count} actions.', flush=True)
                break
    finally:
        if base is not None:
            base.pyboy.stop(save=False)
        if broker is not None:
            if broker.is_alive():
                requests.put(None)
                broker.join(timeout=10)
            if broker.is_alive():
                broker.terminate(); broker.join()
        if manager is not None:
            manager.shutdown()


if __name__ == '__main__':
    main()
