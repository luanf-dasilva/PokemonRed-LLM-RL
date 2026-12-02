# Strategic battle-controller investigation

This is a separate investigation of commit `85208fd`. It does not alter O0–O3, L0–L5, the existing 5M suite, their running processes, or the old wild/trainer wrappers. No additional large PPO training was launched. The completed 5M queue and running oracle queue retain their original controller and historical labels.

## Wild timeout diagnosis

Three recorded wild `timeout` episodes were independently replayed from their original evaluation traces and hash-checked snapshots: O0 seed 0 / action seed 0, O0 seed 2 / action seed 1, and O1 seed 1 / action seed 2. Each replay matched its recorded action positions and handoff output. In all three, the final battle flag was `255` and player HP was zero: these particular entries are defeats, not frame-limit exhaustion. They used 1,992, 1,240 and 2,216 controller frames respectively. The old controller reports `ended` whenever the flag is not 1, while the old handoff classifies the result as `timeout` unless the flag is 0. Other historical `timeout` entries have not been individually classified and may have other causes.

The captures include the pre-action and post-handoff emulator states, hashes, RAM battle flag, battle type, menu cursor, tilemap, player and opponent. See `pokemon_game/data/strategic-battle-20261202/wild-timeout-*`. These local save artifacts are not committed.

## Strategies and matched results

The comparison uses unmodified natural snapshots and the same starting snapshot, normal-menu legal move interface, outcome rules, 30-decision battle limit and 6,000-frame per-advance limit for each condition. C0 selects the first legal move. C1 chooses the largest supported approximate expected damage. C2 and C3 search one and two decisions respectively, with at most 32 speculative branches per decision. Search runs in a separate PyBoy instance, checks that the live save-state hash is unchanged, and copies the exact internal RNG state. This is privileged simulator access, not a human-information policy.

| Condition | Verified wild victories | Trainer defeats | Actual frames | Speculative frames | Wall seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| C0 | 7 / 7 | 3 / 3 | 19,248 | 0 | 0.99 |
| C1 | 7 / 7 | 3 / 3 | 19,384 | 0 | 1.00 |
| C2 | 7 / 7 | 3 / 3 | 25,328 | 54,688 | 6.49 |
| C3 | 7 / 7 | 3 / 3 | 32,216 | 231,888 | 21.36 |

The ten snapshots are two original Route 22 captures, four earlier wild captures and four newly derived natural captures (three wild, one trainer). Several share original save and encounter histories. They are not independent samples and cannot establish population win rates. Timing is a small sequential experiment on a machine running other jobs; it is not a controlled system-throughput benchmark. Results, detailed per-action telemetry and protocol: `pokemon_game/data/strategic-battle-20261202/comparison-v3/{summary.json,results.jsonl,protocol.json}`.

The new trainer snapshot was reached from a naturally trained B7-seed-2 archive by a recorded bounded navigation search; no HP or stats were changed. The level-10 Squirtle began at 17/30 HP against level-9 Pidgey. Every condition defeated one opponent, but all ultimately lost the trainer battle. The two original level-6 captures also lost under all four strategies. In one natural level-15 wild encounter, C1 selected Water Gun where C0 used Tackle; both won. No natural trainer victory was demonstrated.

An additional exhaustive tree search of supported legal sequences to depth six examined 62 branches for O2 and 68 for O3, with no verified win and no branch/frame-budget exhaustion. Some branches reached the depth limit alive, so **this does not prove either fight is unwinnable**. The search inherits exact emulator RNG and reports speculative frames separately; raw results are `tree-search-depth6.json`.

A depth-ten repeat examined 89 O2 branches and 186 O3 branches, again with no verified win and some live depth-limited leaves. A further depth-20 search found no verified win in 1,368 O2 branches before its one-million-frame budget was reached, or in 911 O3 branches before the search exhausted its depth-20 tree. O3 still had 273 live depth-limited leaves; O2's frame budget was checked between actions and overshot by 160 frames. These remain bounded searches over the captured exact RNG state, not impossibility proofs. Results are `tree-search-depth10.json` and `tree-search-depth20.json`.

For wild victories, the evaluator requires battle exit, a living player, zero observed opponent HP and a positive party XP gain. For the Route 22 trainer it requires the named first-rival victory event to change after post-battle dialogue. Other exits remain unverified; losses and limits are separate. XP-based defeated-opponent counts are evidence-backed lower bounds, and HP deltas are omitted when an opponent replacement is observed or ambiguous.

## Knowledge and implementation limits

The damage heuristic reads the pinned `pret/pokered` revision `1982c0c7c5fee5ce28c6e3406cca1f4dc6b2b9c7`: move IDs and tables, type constants and matchup data. Its estimate uses the current battle stats, Gen-I physical/special type split, power, nominal accuracy, STAB, type matchup and average damage-roll factor. Current battle stats already reflect the game's stat changes. It explicitly refuses to estimate status or special-effect moves, and labels the first-legal fallback when no supported estimate exists. Accuracy/evasion stages, critical hits, some status interactions, exact integer rounding and overflow are not modeled. One natural Tackle turn was checked against emulator damage; this is not exhaustive damage-formula validation.

The battle driver is restricted to a single player Pokémon and normal menus. Items, switching, unfamiliar prompts and move-learning workflows are not reliably supported; some unknown screens may be advanced as dialogue until a bounded failure. It must not be presented as a general-purpose trainer controller. Search scores use HP, visible status and detected opponent replacement, but replacement of an identical species/level with indistinguishable stats may be ambiguous. No claim is made that lookahead is better based on this sample.

## Separate integration and objective preparation

After the independent comparison, `pokemon_game.strategic_handoff_v1.StrategicBattleHandoff` was added as an opt-in wrapper directly around the base environment. Its default C1 is a conservative integration choice, not a demonstrated winner. Observed defeat terminates; frame/decision limits and unsupported controller states truncate; a normal unverified exit can continue but is never labeled a win. It reconciles the base reward once after combat. Real-emulator tests check reward deltas, repeat reconciliation, HP observation, party state and true defeat; a separate test audits the older nested wrapper without changing its historical truncation semantics.

`pokemon_game.strategic_objectives_v1` provides validated, RAM-observed location, HP-healing, party-level, named-trainer-event and event predicates plus a monitor that leaves observations and rewards unchanged. Trainer events distinguish satisfaction inherited at episode start from a newly observed transition. HEAL currently verifies HP only; it does not verify curing statuses. The monitor does not provide a navigation, healing or training policy, and it does not make an LLM call.

`pokemon_game.goal_completion_bonus_v1` is an additional opt-in completion-bonus wrapper for a future controlled oracle condition; it is not used by O0–O3. It credits a non-null goal at most once per episode only on an untruncated terminal completion.

## Provenance and reproduction

The comparison protocol records ROM, source, disassembly data and every scenario snapshot hash. Key sources: `strategic_battle_v1.py` SHA-256 `019ddf16ecb4d40ba96673c0aefa1d1f7294d8fba5b2120bf915e572d6012a90`; pinned move data `a2cf3e1ec6bf4b5caaeeec974967691c9eb47923d1e7432fb0267ba7d3a5931f`; type matchups `f7f2286029d4fe64c80ed6cc5f5c75ec1f1b8903a9eabd171deab49e23228d39`. The full source and input hashes are in the protocol. The ROM, checkpoints, graphs and emulator snapshots are local artifacts and are not included in this report.

From the repository root, with the pinned local artifacts present, use new output paths:

```bash
.venv/bin/python -m pokemon_game.capture_wild_timeout \
  --evaluation pokemon_game/data/oracle-investigation-v2/O0-seed0/evaluation-000102400 \
  --dataset pokemon_game/data/oracle-goal-states-v2-20261202 \
  --output pokemon_game/data/strategic-battle-20261202/wild-timeout-replay

.venv/bin/python -m pokemon_game.capture_prepared_battles \
  --suite pokemon_game/data/controlled-5m-20261130/runs \
  --output pokemon_game/data/strategic-battle-20261202/prepared-replay

.venv/bin/python -m pokemon_game.capture_prepared_trainer \
  --source pokemon_game/data/controlled-5m-20261130/runs/B7-seed-2/checkpoints/step-001228800/archive/worst-rollout-000300.state \
  --output pokemon_game/data/strategic-battle-20261202/prepared-trainer-replay

.venv/bin/python -m pokemon_game.compare_strategic_battles \
  --prepared pokemon_game/data/strategic-battle-20261202/prepared-v1 \
  --prepared-trainer pokemon_game/data/strategic-battle-20261202/prepared-trainer-v2 \
  --output pokemon_game/data/strategic-battle-20261202/comparison-replay

.venv/bin/python -m pokemon_game.bounded_trainer_search \
  --output pokemon_game/data/strategic-battle-20261202/tree-search-replay.json \
  --depth 6 --branches 256 --frames 200000

PYTHONPATH=.:tests .venv/bin/python -m unittest \
  test_strategic_battle_v1 test_strategic_handoff_v1 \
  test_goal_completion_bonus_v1 test_experimental_trainer_battle test_battle_handoff
```

The source-hash ledger for the capture, comparison, integration and test modules is `research/battle_experiments/strategic-source-hashes-20261202.json`. Archived source copies for the comparison are also kept beside the local comparison output.
