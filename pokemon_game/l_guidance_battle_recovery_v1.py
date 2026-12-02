"""Opt-in L0–L5 worker factory using natural blackout and trainer handling.

This is a new environment version. Existing frozen runners remain unchanged;
a future runner must pin this file and the recovery controller in its protocol.
"""
from pathlib import Path

from pokemon_game.adaptive_curriculum import AdaptiveStarts
from pokemon_game.battle_recovery_handoff_v1 import BattleRecoveryHandoff
from pokemon_game.l_guidance_runner_v2 import (BrokerSelector, ROOT, SafeExecutive,
                                                heuristic_selector)
from pokemon_game.oracle_navigation_v2 import OracleDataset
from pokemon_game.persistent_world_v1 import PersistentWorldStarts
from pokemon_game.state_encoder import load_lookups


def factory(config, dataset_path, worker, condition, request_queue, responses, timeout, output):
    """Construct the same goal interface with the new battle environment."""
    if condition not in ('L0', 'L1', 'L2', 'L3', 'L4', 'L5'):
        raise ValueError('Unknown guidance condition')
    def create():
        from red_gym_env_v2 import RedGymEnv
        dataset = OracleDataset(dataset_path, config['gb_path'])
        base = RedGymEnv(config); base.pyboy.set_emulation_speed(0)
        # Full turn-by-turn records stay opt-in to reduce worker IPC overhead.
        battle = BattleRecoveryHandoff(base, record_details=False)
        starts = PersistentWorldStarts(AdaptiveStarts(battle, config['init_state'], Path(output)/'archive', 'initial'),
                                      dataset, worker, output)
        lookups = load_lookups(ROOT/'pokemon_rag/data/pret-pokered/processed/lookups.json')
        selector = None if condition == 'L0' else (heuristic_selector(lookups) if condition == 'L1'
                    else BrokerSelector(request_queue, responses, worker, timeout))
        return SafeExecutive(starts, lookups, selector, timeout_steps=256,
                             trace_path=Path(output)/'selection'/f'worker-{worker}.jsonl')
    return create
