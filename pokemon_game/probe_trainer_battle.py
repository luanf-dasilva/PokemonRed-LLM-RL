"""Replay a captured trainer battle in real and explicitly synthetic test arms."""
import argparse
import json
from pathlib import Path

from pyboy import PyBoy

from pokemon_game.emulator_simulator import BATTLE_FLAG
from pokemon_game.experimental_trainer_battle import TrainerController
from pokemon_game.battle_env import ENEMY, PLAYER, mon
from pokemon_game.oracle_navigation_v2 import digest
from pokemon_game.state_encoder import EVENT_FLAGS

ROOT = Path(__file__).resolve().parents[1]
ROUTE22_RIVAL_VICTORY = 1317


def event(memory, index):
    return bool(memory[EVENT_FLAGS + index // 8] & (1 << (index % 8)))


class SyntheticOneHPController(TrainerController):
    """Test fixture: weaken each enemy at decision time; not game performance."""
    def choose_move(self):
        action = super().choose_move()
        self.pyboy.memory[ENEMY + 1] = 0
        self.pyboy.memory[ENEMY + 2] = 1
        return action


def run_arm(snapshot, synthetic=False):
    pyboy = PyBoy(str(ROOT / 'PokemonRed.gb'), window='null')
    pyboy.set_emulation_speed(0)
    try:
        with snapshot.open('rb') as stream:
            pyboy.load_state(stream)
        before = event(pyboy.memory, ROUTE22_RIVAL_VICTORY)
        controller = (SyntheticOneHPController if synthetic else TrainerController)(pyboy)
        result = controller.resolve()
        flag_at_exit = int(pyboy.memory[BATTLE_FLAG])
        # Probe only: settle the scripted post-battle dialogue, then inspect a
        # specific known story event. Do not conflate flag-zero exit with a win.
        if result['outcome'] == 'ended_unverified':
            for _ in range(10):
                controller.advance_text()
        after = event(pyboy.memory, ROUTE22_RIVAL_VICTORY)
        return {'synthetic_enemy_hp_intervention': synthetic, 'result': result,
                'flag_at_exit': flag_at_exit, 'route22_rival_victory_event_before': before,
                'route22_rival_victory_event_after': after,
                'verified_route22_victory': not before and after,
                'player_after': mon(pyboy.memory, PLAYER), 'opponent_after': mon(pyboy.memory, ENEMY)}
    finally:
        pyboy.stop(save=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    capture = args.capture.resolve(strict=True)
    manifest = json.loads((capture / 'capture.json').read_text())
    snapshot = capture / 'unsupported-battle.state'
    if digest(ROOT / 'PokemonRed.gb') != manifest['rom_sha256'] or digest(snapshot) != manifest['snapshots'][snapshot.name]:
        raise ValueError('ROM or capture hash mismatch')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = {'version': 'trainer-battle-probe-v1', 'capture_sha256': digest(capture / 'capture.json'),
              'snapshot_sha256': digest(snapshot), 'rom_sha256': manifest['rom_sha256'],
              'arms': [run_arm(snapshot), run_arm(snapshot, synthetic=True)],
              'limitations': ['Synthetic arm alters opponent HP at every move selection.',
                  'One captured battle and its emulator RNG; no estimate of battle win rate.',
                  'Trainer-controller prototype is separate from frozen training environments.']}
    with args.output.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False); stream.write('\n')
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
