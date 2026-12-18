# Isolated trainer-battle investigation

The running oracle and 5M comparisons use their original, frozen battle handoff. This investigation is a separate prototype and does not change their controller, observations, reward definitions, policies, checkpoints or processes.

## Captures and findings

`pokemon_game.capture_unsupported_battle` replays recorded evaluation actions against the same hash-checked snapshot. It checks the initial observation, every recorded position, battle handoff and termination, then saves both the state immediately before the triggering action and the battle-entry state. Capture manifests record the raw battle flag, ROM, state and evaluation hashes. The snapshots are ignored local artifacts, not redistributed ROM data.

Two deterministic seed-0 captures replayed exactly: O2 at evaluation step 97 and O3 at step 106. Both entered battle at Route 22 `(map=33, x=29, y=5)` with battle flag 2 (trainer). Zero moves or frames were spent by the old wild-only handoff; it immediately marked them unsupported. The RAM battle structs at initial flag transition can still contain stale data; inspect the command menu before interpreting the opponent's species or HP.

With the new experimental menu driver, the O2 capture reached a normal trainer command menu: the level-6 Squirtle had 17 HP remaining and faced a level-9 Pidgey. Choosing the first legal move, it fainted after three commands. The O3 capture also ended in defeat, after eight commands. These are two correlated snapshots from the same game lineage; they are not an estimate of win rate. Battle exit or completion does not automatically mean victory.

## Prototype and tests

`pokemon_game.experimental_trainer_battle` provides a separately opt-in wrapper around the unchanged `WildBattleHandoff`. It handles the ordinary trainer FIGHT/move menus, uses the first available legal move, follows successive opponent Pokémon, and applies frame and decision limits. A lost battle, unexpected flag, menu error or limit is explicitly reported. A normal flag-zero exit is `ended_unverified`, not a win. It permits world continuation after this unverified exit and preserves the original unsupported-handoff record as provenance. This interface has not been used in the oracle experiments.

The battle prototype is not a general combat solution. It assumes one player Pokémon and ordinary menus; it does not plan strategically, switch Pokémon, use items, deliberately learn moves or guarantee handling of unfamiliar prompts. Its simple text-advance behavior may encounter unexpected menus. A cautious truncation or an unverified ending must not be counted as a win. A version change to any environment used in controlled comparisons requires its own frozen protocol and affected comparisons must be rerun.

The real-emulator tests cover the original triggering action through the opt-in wrapper, the natural defeat, the decision limit, and preserved wild-only behavior. A deliberately synthetic test changes each opponent's HP to one: the controller reaches two different opponents, exits the battle, and after scripted post-battle dialogue the first Route 22 rival victory event changes from false to true. The event verifies the test path, but the manipulated battle is not a natural victory. A second synthetic integration test checks that observation keys and dimensions survive the handoff and a following world step is possible.

Raw local results: `pokemon_game/data/trainer-battle-investigation-20261202/probe.json` and `probe-o3.json`. The captured state manifests and probe results identify their input hashes. Captures share the same original save and should not be treated as independent generalization tests.

## Reproduction

From the repository root, with the ROM and original evaluation artifacts present:

```bash
.venv/bin/python -m pokemon_game.capture_unsupported_battle \
  --evaluation pokemon_game/data/oracle-investigation-v2/O2-seed0/evaluation-000102400 \
  --dataset pokemon_game/data/oracle-goal-states-v2-20261202 \
  --output pokemon_game/data/trainer-battle-investigation-20261202/new-capture

.venv/bin/python -m pokemon_game.probe_trainer_battle \
  --capture pokemon_game/data/trainer-battle-investigation-20261202/new-capture \
  --output pokemon_game/data/trainer-battle-investigation-20261202/new-probe.json

PYTHONPATH=.:tests .venv/bin/python -m unittest -v \
  test_experimental_trainer_battle test_battle_handoff
```

The test fixture expects the original `capture-o2-seed0` directory; if the local capture or ROM is absent, its real-emulator tests skip. The probe output must be a new file, and the capture output must be a new directory.
