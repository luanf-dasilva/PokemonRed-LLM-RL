"""Replay a recorded oracle evaluation and capture the first unsupported battle."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys

import numpy as np
import torch

from pokemon_game.battle_env import BATTLE_TYPE, ENEMY, PLAYER, mon
from pokemon_game.emulator_simulator import BATTLE_FLAG
from pokemon_game.evaluate_oracle_causality import make_env, observation_hash
from pokemon_game.oracle_navigation_v2 import OracleDataset, digest
from pokemon_game.state_encoder import PARTY_COUNT

ROOT = Path(__file__).resolve().parents[1]


def snapshot(pyboy, path):
    with path.open('xb') as stream:
        pyboy.save_state(stream)
    return digest(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluation', type=Path, required=True)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--state', default='heldout-08')
    parser.add_argument('--goal', default='center')
    parser.add_argument('--mode', choices=('deterministic', 'stochastic'), default='deterministic')
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    evaluation = args.evaluation.resolve(strict=True)
    summary = json.loads((evaluation / 'summary.json').read_text())
    goal = None if args.goal == 'null' else args.goal
    selected = [row for row in summary['episodes'] if (row['state_id'], row['goal'], row['mode'], row['seed']) ==
                (args.state, goal, args.mode, args.seed)]
    if len(selected) != 1:
        raise ValueError('Expected exactly one matching episode')
    rows = [json.loads(line) for line in (evaluation / 'steps.jsonl').open()]
    rows = [row for row in rows if (row['state_id'], row['goal'], row['mode'], row['seed']) ==
            (args.state, goal, args.mode, args.seed)]
    if not rows or not any((r.get('battle_handoff') or {}).get('outcome') == 'unsupported_battle' for r in rows):
        raise ValueError('Recorded episode does not have an unsupported battle')
    dataset = OracleDataset(args.dataset, ROOT / 'PokemonRed.gb')
    if digest(dataset.root / 'manifest.json') != summary['dataset_manifest_sha256']:
        raise ValueError('Evaluation dataset hash mismatch')
    output = args.output.resolve(); output.mkdir(parents=True, exist_ok=False)
    (output / 'sessions').mkdir()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed); torch.set_num_threads(1)
    sys.path.insert(0, str(ROOT / 'v2')); os.chdir(ROOT / 'v2')
    env, base = make_env(dataset, ROOT / 'PokemonRed.gb', output / 'sessions', dataset.states[args.state]['split'])
    try:
        obs, _ = env.reset(seed=args.seed, options={'state_id': args.state, 'goal': goal})
        if observation_hash(obs) != selected[0]['initial_observation_sha256']:
            raise ValueError('Initial observation does not match recorded evaluation')
        for row in rows:
            if list(env.env.position()) != row['position']:
                raise ValueError(f"Replay position mismatch at step {row['step']}")
            is_target = (row.get('battle_handoff') or {}).get('outcome') == 'unsupported_battle'
            if is_target:
                before_hash = snapshot(base.pyboy, output / 'before-action.state')
            obs, reward, terminated, truncated, info = env.step(row['action'])
            if info.get('battle_handoff') != row.get('battle_handoff'):
                raise ValueError(f"Replay battle mismatch at step {row['step']}")
            if (bool(terminated), bool(truncated)) != (row['terminated'], row['truncated']):
                raise ValueError(f"Replay termination mismatch at step {row['step']}")
            if is_target:
                memory = base.pyboy.memory
                capture_hash = snapshot(base.pyboy, output / 'unsupported-battle.state')
                flag = int(memory[BATTLE_FLAG])
                report = {'version': 'unsupported-battle-capture-v1', 'evaluation': str(evaluation),
                    'evaluation_summary_sha256': digest(evaluation / 'summary.json'),
                    'evaluation_steps_sha256': digest(evaluation / 'steps.jsonl'),
                    'checkpoint_sha256': summary['checkpoint_sha256'],
                    'dataset_manifest_sha256': summary['dataset_manifest_sha256'],
                    'rom_sha256': digest(ROOT / 'PokemonRed.gb'),
                    'state_id': args.state, 'goal': goal, 'mode': args.mode, 'seed': args.seed,
                    'step': row['step'], 'action': row['action'], 'position': list(env.env.position()),
                    'battle_flag': flag, 'battle_type_byte': int(memory[BATTLE_TYPE]),
                    'battle_mode': {0: 'overworld', 1: 'wild', 2: 'trainer', 255: 'lost'}.get(flag, 'unknown'),
                    'party_count': int(memory[PARTY_COUNT]), 'player': mon(memory, PLAYER),
                    'opponent': mon(memory, ENEMY), 'recorded_handoff': info['battle_handoff'],
                    'snapshots': {'before-action.state': before_hash, 'unsupported-battle.state': capture_hash}}
                (output / 'capture.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
                print(json.dumps(report, indent=2)); return
            if terminated or truncated:
                raise ValueError('Replay ended before unsupported battle')
        raise ValueError('Unsupported battle was not reproduced')
    finally:
        base.pyboy.stop(save=False)


if __name__ == '__main__':
    main()
