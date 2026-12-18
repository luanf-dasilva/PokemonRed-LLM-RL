"""Train goal-conditioned PPO with a separate MeMo-backed executive planner.

This is exploratory: memory answers are unverified and only map goals can be
executed. Invalid plans never silently become goals. Each running episode keeps
its goal; new plans are picked up at the next reset.
"""
import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'

import gymnasium as gym
from gymnasium import spaces
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv

from pokemon_game.adaptive_curriculum import AdaptiveStarts, SnapshotArchive, role_for_worker
from pokemon_game.curriculum_experiment import ROOT, Recorder, append, digest
from pokemon_game.goal_conditioning import GOAL_KEY, goal_vector
from pokemon_game.goal_resolver import resolve_goal
from pokemon_game.state_encoder import MAP_ID, encode_state, load_lookups
from pokemon_game.emulator_simulator import BATTLE_FLAG
from pokemon_rag.memo_prepare import write_json


class PlannedGoal(gym.Wrapper):
    """Adopt the latest executive map goal on reset, and reward reaching it."""
    def __init__(self, env, goal_file, lookups, goal_reward):
        super().__init__(env)
        if not isinstance(env.observation_space, spaces.Dict) or GOAL_KEY in env.observation_space.spaces:
            raise ValueError('Expected a dictionary observation without a goal')
        self.observation_space = spaces.Dict({**env.observation_space.spaces,
            GOAL_KEY: spaces.Box(0.0, 1.0, shape=(256, ), dtype='float32')})
        self.goal_file, self.lookups, self.goal_reward = Path(goal_file), lookups, goal_reward
        self.goal = None

    def planner_state(self):
        return encode_state(self.unwrapped.pyboy.memory, self.lookups)

    def reset(self, **kwargs):
        goal = json.loads(self.goal_file.read_text())['goal_map_id']
        goal_vector(goal)
        obs, info = self.env.reset(**kwargs)
        if self.unwrapped.pyboy.memory[MAP_ID] == goal:
            # AdaptiveStarts catches this for archived snapshots and retries the
            # original start. The controller rejects goals at that start.
            raise ValueError('Start is already on the requested goal map')
        self.goal = goal
        return {**obs, GOAL_KEY: goal_vector(goal)}, {**info, 'goal_map_id': goal}

    def step(self, action):
        if self.goal is None:
            raise RuntimeError('Reset required')
        obs, reward, terminated, truncated, info = self.env.step(action)
        memory = self.unwrapped.pyboy.memory
        reached = memory[MAP_ID] == self.goal and not memory[BATTLE_FLAG]
        info = {**info, 'goal_map_id': self.goal, 'goal_reached': bool(reached),
                'planned_goal_reward': self.goal_reward if reached else 0.0}
        return ({**obs, GOAL_KEY: goal_vector(self.goal)}, reward + (self.goal_reward if reached else 0.0),
                terminated or reached, truncated and not reached, info)


def validate_plan(result, lookups, initial_map, current_map):
    if not result.get('schema_valid') or not result.get('citation_ids_valid'):
        raise ValueError('Planner returned invalid schema or evidence IDs')
    if not result.get('evidence_present'):
        raise ValueError('Planner returned a goal without memory evidence')
    goal = result.get('goal') or {}
    target = resolve_goal(goal, lookups)
    if target in (initial_map, current_map):
        raise ValueError('Planner target is already satisfied at the initial or planning state')
    return target


class PlanController:
    def __init__(self, planner, objective, lookups, initial_map, output):
        self.planner, self.objective, self.lookups = planner, objective, lookups
        self.initial_map, self.output = initial_map, Path(output)

    def update(self, state, timesteps):
        result = None
        try:
            result = self.planner.generate(state, self.objective)
            target = validate_plan(result, self.lookups, self.initial_map, state['map_id'])
            row = {'timesteps': timesteps, 'accepted': True, 'goal_map_id': target, 'plan': result}
            # Publish only after full validation. Existing episodes keep their goal.
            append(self.output / 'planner.jsonl', row)
            write_json(self.output / 'current-goal.json', {'goal_map_id': target, 'timesteps': timesteps})
            print(f'[Planner] At {timesteps:,} transitions, selected {result["goal"]["target"]} '
                  f'(map {target}). Memory answers are unverified.', flush=True)
            return True
        except Exception as exc:
            append(self.output / 'planner.jsonl', {'timesteps': timesteps, 'accepted': False,
                   'state': state, 'error': f'{type(exc).__name__}: {exc}', 'plan': result})
            print(f'[Planner] Rejected plan at {timesteps:,} transitions: {exc}', flush=True)
            return False


def make_env(config, archive, role, goal_file, lookups, goal_reward):
    def create():
        from red_gym_env_v2 import RedGymEnv
        from pokemon_game.battle_handoff import WildBattleHandoff
        from pokemon_game.reward_features import RewardFeatures
        env = RedGymEnv(config)
        env.pyboy.set_emulation_speed(0)
        env = WildBattleHandoff(env)
        env = RewardFeatures(env)
        env = PlannedGoal(env, goal_file, lookups, goal_reward)
        return AdaptiveStarts(env, config['init_state'], archive, role)
    return create


class PlannedRecorder(Recorder):
    def __init__(self, *args, planner, plan_interval, max_plan_failures=3, **kwargs):
        super().__init__(*args, **kwargs)
        self.planner, self.plan_interval = planner, plan_interval
        self.goal_successes = 0
        self.max_plan_failures, self.plan_failures, self.stop_reason = max_plan_failures, 0, None

    def _on_rollout_start(self):
        if self.rollouts and self.rollouts % self.plan_interval == 0:
            try:
                state = self.training_env.env_method('planner_state', indices=0)[0]
                accepted = self.planner.update(state, self.num_timesteps)
            except Exception as exc:
                append(self.output / 'planner.jsonl', {'timesteps': self.num_timesteps, 'accepted': False,
                       'error': f'{type(exc).__name__}: {exc}'})
                print(f'[Planner] Retaining previous goal: {exc}', flush=True)
                accepted = False
            self.plan_failures = 0 if accepted else self.plan_failures + 1
            if self.plan_failures >= self.max_plan_failures:
                self.stop_reason = f'{self.plan_failures} consecutive planner failures'
                print(f'[Planner] Stopping training: {self.stop_reason}.', flush=True)
        super()._on_rollout_start()

    def _on_step(self):
        for info in self.locals['infos']:
            self.goal_successes += bool(info.get('goal_reached', False))
        return super()._on_step() and self.stop_reason is None

    def _on_rollout_end(self):
        super()._on_rollout_end()
        append(self.output / 'goals.jsonl', {'rollout': self.rollouts, 'timesteps': self.num_timesteps,
            'goal_successes_total': self.goal_successes,
            'published_goal': json.loads((self.output / 'current-goal.json').read_text())})
        print(f'[Planner] Goal successes so far: {self.goal_successes}.', flush=True)


def snapshot_state(rom, path, lookups):
    from pyboy import PyBoy
    pyboy = PyBoy(str(rom), window='null')
    try:
        with path.open('rb') as stream:
            pyboy.load_state(stream)
        return encode_state(pyboy.memory, lookups)
    finally:
        pyboy.stop(save=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--memory-model', type=Path, required=True)
    parser.add_argument('--start-state', type=Path, required=True)
    parser.add_argument('--rom', type=Path, default=ROOT / 'PokemonRed.gb')
    parser.add_argument('--objective', default='Obtain the Boulder Badge')
    parser.add_argument('--ollama-models', type=Path, default=Path('/usr/share/ollama/.ollama/models'))
    parser.add_argument('--port', type=int, default=11437)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--n-steps', type=int, default=512)
    parser.add_argument('--batch-size', type=int, default=512)
    parser.add_argument('--rollouts', type=int, required=True)
    parser.add_argument('--max-steps', type=int, default=300)
    parser.add_argument('--plan-every', type=int, default=25)
    parser.add_argument('--max-plan-failures', type=int, default=3)
    parser.add_argument('--eval-every', type=int, default=50)
    parser.add_argument('--checkpoint-every', type=int, default=25)
    parser.add_argument('--goal-reward', type=float, default=5.0)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    if (args.workers < 4 or args.workers % 4 or args.n_steps < 2 or args.rollouts < 1
        or args.batch_size < 2 or args.workers * args.n_steps % args.batch_size or args.max_steps < 1
        or args.plan_every < 1 or args.max_plan_failures < 1 or args.eval_every < 1 or args.checkpoint_every < 0 or args.goal_reward <= 0
        or not 1 <= args.port <= 65535):
        parser.error('Invalid training, planner, or server settings')
    output, memory, start, rom = (args.output.resolve(), args.memory_model.resolve(strict=True),
                                  args.start_state.resolve(strict=True), args.rom.resolve(strict=True))
    if output.exists():
        raise FileExistsError(f'Choose a new output directory: {output}')
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', args.port))
    ollama = shutil.which('ollama')
    if not ollama:
        raise RuntimeError('Ollama is required')
    output.mkdir(parents=True)
    from pokemon_rag.memo import MemoryModel, MemoPlanner
    from pokemon_rag.memo_pilot import create_model_store, parent_death_signal
    from pokemon_rag.planner import PokemonPlanner
    lookups = load_lookups(ROOT / 'pokemon_rag/data/pret-pokered/processed/lookups.json')
    initial = snapshot_state(rom, start, lookups)
    store = output / 'ollama-models'
    create_model_store(args.ollama_models, store)
    server_env = {**os.environ, 'OLLAMA_HOST': f'127.0.0.1:{args.port}', 'OLLAMA_MODELS': str(store)}
    server, env, eval_envs = None, None, []
    try:
        with (output / 'ollama.log').open('w') as log:
            server = subprocess.Popen([ollama, 'serve'], cwd=ROOT, env=server_env,
                                      stdout=log, stderr=subprocess.STDOUT, preexec_fn=parent_death_signal)
            import requests
            deadline = time.monotonic() + 300
            while True:
                if server.poll() is not None:
                    raise RuntimeError('Dedicated planner server exited; see ollama.log')
                try:
                    if requests.get(f'http://127.0.0.1:{args.port}/', timeout=2).ok:
                        break
                except requests.RequestException:
                    pass
                if time.monotonic() > deadline:
                    raise TimeoutError('Planner server did not become ready')
                time.sleep(1)
            torch.set_num_threads(1)
            planner = MemoPlanner(MemoryModel(memory, device='cuda'), executive=PokemonPlanner(
                                  url=f'http://127.0.0.1:{args.port}/api/chat', timeout=900))
            controller = PlanController(planner, args.objective, lookups, initial['map_id'], output)
            if not controller.update(initial, 0):
                raise RuntimeError('Initial planner goal rejected; training was not started')
            started = time.perf_counter()
            archive = SnapshotArchive(output / 'archive', overworld_only=True)
            config = {'headless': True, 'save_final_state': False, 'early_stop': False, 'action_freq': 24,
                'init_state': str(start), 'max_steps': args.max_steps, 'print_rewards': False, 'save_video': False,
                'fast_video': True, 'session_path': output / 'sessions', 'gb_path': str(rom), 'debug': False,
                'reward_scale': 0.5, 'explore_weight': 0,
                'rewards': {'level': True, 'opponent_level': True, 'death_penalty': True}}
            config['session_path'].mkdir()
            roles = [role_for_worker(i, args.workers) for i in range(args.workers)]
            protocol = {'kind': 'exploratory MeMo-backed goal-conditioned adaptive PPO', 'seed': args.seed,
                'objective': args.objective, 'memory_model': str(memory),
                'memory_manifest': json.loads((memory / 'memo_manifest.json').read_text()),
                'memory_answers': 'unverified; citations refer to generated answers, not source passages',
                'initial_state': initial, 'initial_sha256': digest(start), 'rom_sha256': digest(rom),
                'workers': args.workers, 'roles': roles, 'rollout_steps': args.n_steps, 'rollouts': args.rollouts,
                'total_timesteps': args.workers * args.n_steps * args.rollouts, 'batch_size': args.batch_size,
                'plan_every_rollouts': args.plan_every, 'goal_reward': args.goal_reward,
                'goal_updates': 'applied on episode reset; existing episodes retain their previous goals',
                'invalid_plan': 'retain last valid goal; no training if initial plan is invalid',
                'max_consecutive_plan_failures': args.max_plan_failures,
                'goal_limits': 'REACH_LOCATION map goals only; target must differ from initial and planner-state maps',
                'battle_handoff': 'first available legal move in supported wild battles',
                'training': 'PPO from scratch, adaptive starts, hashed novelty and level-matched XP, no imitation',
                'checkpoint_every_rollouts': args.checkpoint_every,
                'evaluation': 'one deterministic initial-save episode at each interval; not a success-rate estimate'}
            write_json(output / 'protocol.json', protocol)
            sys.path.insert(0, str(ROOT / 'v2'))
            os.chdir(ROOT / 'v2')
            goal_file = output / 'current-goal.json'
            env = SubprocVecEnv([make_env(config, archive.directory, role, goal_file, lookups, args.goal_reward)
                                 for role in roles], start_method='forkserver')
            eval_envs = [('initial', make_env(config, archive.directory, 'initial', goal_file, lookups,
                                              args.goal_reward)())]
            model = PPO('MultiInputPolicy', env, n_steps=args.n_steps, batch_size=args.batch_size, n_epochs=1,
                        gamma=0.997, learning_rate=0.0003, ent_coef=0.01, seed=args.seed, device='cpu', verbose=0)
            recorder = PlannedRecorder(output, archive, 'adaptive', eval_envs, args.max_steps, args.eval_every,
                started, checkpoint_every=args.checkpoint_every, planner=controller, plan_interval=args.plan_every,
                max_plan_failures=args.max_plan_failures)
            model.learn(total_timesteps=protocol['total_timesteps'], callback=recorder)
            finished = model.num_timesteps >= protocol['total_timesteps'] and not recorder.stop_reason
            model.save(str(output / ('final_model' if finished else 'stopped_model')))
            write_json(output / ('complete.json' if finished else 'stopped.json'),
                       {'timesteps': model.num_timesteps, 'reason': recorder.stop_reason,
                        'wall_seconds': time.perf_counter() - started})
    finally:
        for _, evaluation in eval_envs:
            evaluation.close()
        if env is not None:
            env.close()
        if server is not None and server.poll() is None:
            server.terminate()
            try:
                server.wait(timeout=30)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()


if __name__ == '__main__':
    main()
