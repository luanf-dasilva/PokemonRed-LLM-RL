"""Replay a recorded wild-controller timeout and preserve pre/post emulator states."""
import argparse
import json
import os
from pathlib import Path
import random
import sys

import numpy as np
import torch

from pokemon_game.battle_env import BATTLE_TYPE, MENU_ITEM, MENU_X, MENU_Y, TILEMAP, ENEMY, PLAYER, mon
from pokemon_game.capture_unsupported_battle import snapshot
from pokemon_game.emulator_simulator import BATTLE_FLAG
from pokemon_game.evaluate_oracle_causality import make_env, observation_hash
from pokemon_game.oracle_navigation_v2 import OracleDataset, digest

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--evaluation', type=Path, required=True); p.add_argument('--dataset', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True); p.add_argument('--state', default='heldout-08')
    p.add_argument('--seed', type=int, default=0)
    args = p.parse_args()
    evaluation = args.evaluation.resolve(strict=True)
    summary = json.loads((evaluation / 'summary.json').read_text())
    selected = [x for x in summary['episodes'] if (x['state_id'], x['mode'], x['seed'], x['goal']) ==
                (args.state, 'stochastic', args.seed, None)]
    if len(selected) != 1: raise ValueError('Episode missing or duplicated')
    rows = [json.loads(line) for line in (evaluation / 'steps.jsonl').open()]
    rows = [x for x in rows if (x['state_id'], x['mode'], x['seed'], x['goal']) ==
            (args.state, 'stochastic', args.seed, None)]
    data = OracleDataset(args.dataset, ROOT / 'PokemonRed.gb')
    if digest(data.root / 'manifest.json') != summary['dataset_manifest_sha256']:
        raise ValueError('Dataset hash mismatch')
    out = args.output.resolve(); out.mkdir(parents=True, exist_ok=False); (out / 'sessions').mkdir()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed); torch.set_num_threads(1)
    sys.path.insert(0, str(ROOT / 'v2')); os.chdir(ROOT / 'v2')
    env, base = make_env(data, ROOT / 'PokemonRed.gb', out / 'sessions', data.states[args.state]['split'])
    try:
        obs, _ = env.reset(seed=args.seed, options={'state_id': args.state, 'goal': None})
        if observation_hash(obs) != selected[0]['initial_observation_sha256']:
            raise ValueError('Initial observation mismatch')
        for row in rows:
            if list(env.env.position()) != row['position']: raise ValueError('Replay position mismatch')
            is_target = (row.get('battle_handoff') or {}).get('outcome') == 'timeout'
            if is_target: before = snapshot(base.pyboy, out / 'before-action.state')
            _, _, terminated, truncated, info = env.step(row['action'])
            if info.get('battle_handoff') != row.get('battle_handoff'):
                raise ValueError('Replay handoff mismatch')
            if is_target:
                memory = base.pyboy.memory; after = snapshot(base.pyboy, out / 'after-timeout.state')
                flag = int(memory[BATTLE_FLAG])
                report = {'version':'wild-timeout-capture-v1', 'evaluation_summary_sha256': digest(evaluation/'summary.json'),
                    'evaluation_steps_sha256':digest(evaluation/'steps.jsonl'), 'rom_sha256':digest(ROOT/'PokemonRed.gb'),
                    'dataset_manifest_sha256':summary['dataset_manifest_sha256'], 'state_id':args.state,
                    'mode':'stochastic', 'seed':args.seed, 'goal':None, 'step':row['step'],
                    'action':row['action'], 'position':list(env.env.position()), 'handoff':info['battle_handoff'],
                    'battle_flag':flag, 'battle_type':int(memory[BATTLE_TYPE]),
                    'cursor':{'x':int(memory[MENU_X]),'y':int(memory[MENU_Y]),'item':int(memory[MENU_ITEM])},
                    'tilemap_hex':bytes(memory[TILEMAP+i] for i in range(360)).hex(),
                    'player':mon(memory,PLAYER),'opponent':mon(memory,ENEMY),
                    'snapshots':{'before-action.state':before,'after-timeout.state':after}}
                (out/'capture.json').write_text(json.dumps(report,indent=2)+'\n')
                print(json.dumps(report,indent=2)); return
            if terminated or truncated:raise ValueError('Replay ended before timeout')
        raise ValueError('No timeout in episode')
    finally:base.pyboy.stop(save=False)


if __name__ == '__main__':main()
