# Pokémon Red exploration diagnostic

## Scope and limits

This is a descriptive, read-only analysis. No PPO training was launched, no
historical checkpoint or experiment output was overwritten, and the active
teacher training process was not changed. A previously scheduled *future* PPO
smoke-test waiter was stopped to honor the no-additional-training instruction;
its old status JSON may still say `waiting_for_teacher_completion` and is not
evidence that the waiter is active.

The requested three checkpoints and three SHA-256-validated saves were placed
in the same evaluation environment: wild-battle handoff and the existing reward
features. This is a **common** environment, not necessarily the original
pretrained policy's native battle behavior. Each checkpoint/save pair was run
with deterministic actions and one stochastic seed (0). The collector records
episode resets and treats the 300/1,000/5,000 horizons as prefixes of a single
5,000-action budget, resetting from the same save after a true truncation.

The run was explicitly bounded: one CPU, a conservative 85°C pause threshold,
1 second on / 4 seconds off, a 180-second internal wall budget, and a 240-second
outer limit. The separate active training process continued heating the machine;
the guard recorded package temperatures up to 98°C even while its evaluation
child was stopped. The child reached its wall limit after **31–32 actions per
trajectory**, not 300 actions. All 18 checkpoint/save/mode combinations have
valid partial traces; **none reached the requested new evaluation horizons**.
The elapsed wall time was 213 seconds because the paused process could only
check its deadline after it resumed. One stochastic seed is not a success-rate
estimate. No further long-running or competing evaluation was started.

Existing historical deterministic evaluations offer limited context, but do
not replace the missing per-step, seeded, matched-horizon measurements. At 300
actions the original pretrained checkpoint stayed on its starting map on all
three saves in an earlier evaluation using the same ROM/save hashes and common
battle/reward switches. For the 50M model, prior 300-, 1,000- and 5,000-action
scorecards show it remained on the starting map from the original and Oak's Lab
saves; from Pallet it visited Viridian and Route 22 and ended on Route 1 at
5,000 actions. The earlier 300-action teacher result used rollout 11350, not the
newer rollout 11550 selected for this diagnostic. These old scorecards lack
the requested complete per-step exploration trace and are not treated as new
matched results.

## Measured partial traces

Each row below describes only the first **32 actions**, except teacher rows,
which describe **31 actions**. `Positions` means unique `(map ID, x, y)` values,
including the initial position; `screens` uses a 128-bit BLAKE2 hash of the full
rendered RGB screen, including the initial screen. `Stationary` counts actions
whose post-action map and coordinates match the pre-action state. `Reversals`
counts directional A→B→A movement, not generic stationary dialogue. The three
right-hand reward columns are retrospective sums on the *same* observed
trajectory; they do not predict what the policy would do after retraining.

| Checkpoint | Save | Policy | Positions | Screens | Stationary | Reversals | Novelty on revisits | Original coord. | Current novelty | Tile only |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original | Original | Deterministic | 11 | 14 | 6 | 10 | 0.050 | 0.1250 | 0.300 | 0.250 |
| Original | Original | Stochastic | 17 | 21 | 14 | 1 | 0.050 | 0.2125 | 0.450 | 0.400 |
| Original | Oak's Lab | Deterministic | 17 | 25 | 15 | 0 | 0.025 | 0.2000 | 0.425 | 0.400 |
| Original | Oak's Lab | Stochastic | 20 | 29 | 10 | 0 | 0.075 | 0.2375 | 0.550 | 0.475 |
| Original | Pallet | Deterministic | 12 | 19 | 21 | 0 | 0.000 | 0.1500 | 0.275 | 0.275 |
| Original | Pallet | Stochastic | 12 | 22 | 20 | 1 | 0.025 | 0.1500 | 0.300 | 0.275 |
| 50M rewards | Original | Deterministic | 10 | 12 | 22 | 1 | 0.025 | 0.1125 | 0.250 | 0.225 |
| 50M rewards | Original | Stochastic | 24 | 29 | 8 | 1 | 0.025 | 0.2875 | 0.600 | 0.575 |
| 50M rewards | Oak's Lab | Deterministic | 1 | 3 | 32 | 0 | 0.000 | 0.0125 | 0.000 | 0.000 |
| 50M rewards | Oak's Lab | Stochastic | 1 | 3 | 32 | 0 | 0.000 | 0.0125 | 0.000 | 0.000 |
| 50M rewards | Pallet | Deterministic | 30 | 31 | 2 | 0 | 0.025 | 0.3625 | 0.750 | 0.725 |
| 50M rewards | Pallet | Stochastic | 30 | 31 | 2 | 0 | 0.025 | 0.3625 | 0.750 | 0.725 |
| Teacher 11550 | Original | Deterministic | 8 | 11 | 0 | 17 | 0.075 | 0.0875 | 0.250 | 0.175 |
| Teacher 11550 | Original | Stochastic | 15 | 24 | 5 | 2 | 0.150 | 0.1875 | 0.500 | 0.350 |
| Teacher 11550 | Oak's Lab | Deterministic | 29 | 31 | 3 | 0 | 0.000 | 0.3625 | 0.700 | 0.700 |
| Teacher 11550 | Oak's Lab | Stochastic | 17 | 29 | 8 | 1 | 0.150 | 0.2125 | 0.550 | 0.400 |
| Teacher 11550 | Pallet | Deterministic | 21 | 29 | 11 | 0 | 0.000 | 0.2500 | 0.500 | 0.500 |
| Teacher 11550 | Pallet | Stochastic | 21 | 29 | 11 | 0 | 0.000 | 0.2500 | 0.500 | 0.500 |

Across these 570 partial transitions, 28 novelty awards totaling **0.700** were
made on episode-previously-visited coordinates, out of **7.650** total novelty
reward. There were 13 first map entries and 3 map revisits under the per-episode
definition. There were 222 stationary transitions; 58 used A, B or Start. Such
actions are not automatically legitimate or illegitimate: observation alone
does not establish whether dialogue or a menu needed attention. There were 34
directional reversals. No battles, reported battle XP or newly verified story
milestones occurred in these short prefixes; that is not evidence that these
policies cannot battle or progress later.

For location time, the recorded **world actions begun on each map** were:
Oak's Lab 188, Red's house 2F 160, Pallet 149, Blue's house 41, Red's house 1F
30 and Route 1 2. At 24 emulator frames per action and approximately 59.73
frames/second, these correspond to roughly 75.5, 64.3, 59.9, 16.5, 12.1 and
0.8 simulated seconds, respectively, across all 18 prefixes. No battle
controller frames occurred. These are not per-location wall-clock durations.

Full, compressed per-step traces, per-trajectory summaries and the evaluation
protocol are under `pokemon_game/data/exploration-diagnostics-20261130/trace-bounded/`.
Every step records action, before/after map/local/global position, battle mode,
full-screen and novelty hashes, visit counts, map transitions, reward components,
XP information and episode-end flags. Unknown/out-of-bounds global coordinates
are `null`, rather than silently using the global-map fallback. All 18 traces
were independently re-read: the reconstructed original-coordinate, current
novelty and tile-only totals matched the online totals with **zero mismatches**.
A duplicate-checkpoint stochastic smoke test produced identical actions and
states for the same seed over 25 actions.

## Reward mechanisms

* **Original coordinate exploration:** with `reward_scale=0.5` and
  `explore_weight=0.25`, the base cumulative exploration term is
  `0.0125 × number of distinct (map,x,y) keys`. A normal step updates this set
  only outside battle; battle handoff may also update it. The initial coordinate
  is not pre-seeded in the original base environment. Its separate `stuck`
  term changes when the current coordinate's episode visit count reaches 600;
  this is a change in a cumulative state score, not a per-action stationary
  penalty. The trace records that base component separately.
* **Current novelty:** 0.025 on movement to a new hash combining map ID, local
  coordinates and a 12×10 sampled, quantized screen; at most four rewarded
  variants per coordinate per episode. The starting coordinate/hash is seeded,
  so at most three additional variants there are rewardable. Changing screens
  while stationary earns no novelty, but revisiting a coordinate with a new
  screen can earn it. Experience is separately level-matched and capped.
* **Tile-only retrospective:** 0.025 for the first movement to each unseen
  `(map,x,y)` per episode, with the initial tile seeded. This is a proposed
  diagnostic baseline, not a historical reward or an observed retrained policy.

## Historical telemetry audit

`historical-v2.json` inventories **25 completed runs** of at least 100,000
transitions: the completed 50M reward run, six curriculum comparison runs and
18 navigation/shaping matrix runs. It hashes both historical JSONL files for
each run and preserves their distinct schemas. In-flight and incomplete runs
were excluded. The existing fixed-goal training logs report occasional training
successes in two conditions; those are not independent deterministic evaluation
successes and must not be pooled with the separate all-failed fixed-goal tests.

For the completed 50M reward run, the final cumulative rollout counters report:

| Quantity | Recorded value |
|---|---:|
| World transitions | 50,003,968 |
| Completed episode records | 310,177 |
| Novelty reward | 1,181,987.750 |
| Level-matched experience reward | 84,907.953 |
| Base reward, signed | 271,715.548 |
| Battle handoffs `ended` / `timeout` / `unsupported_battle` | 634,044 / 179,174 / 711 |
| Summed episode badge-count changes | 0 |

Novelty is approximately 13.9 times the experience **reward**, not the number
of experience points. It represents about 76.8% of the sum of these signed
component totals; these values alone do not establish that novelty caused a
behavior. `ended` is not a verified victory. The 310,177 episode records all
have `truncated=true`; that includes environment limits and battle-handoff
truncations and cannot be attributed to one cause from those episode rows alone.

Workers were allocated approximately 50% initial, 25% best and 25% worst by
transitions. Episode counts were 90,189 initial, 57,992 best and 161,996 worst;
mean recorded episode lengths were about 277.2, 215.6 and 77.2 actions,
respectively. The imbalance in episode counts is therefore consistent with
shorter worst-source episodes, and does not mean workers were allocated in
those episode proportions. Adaptive snapshots were selected from the highest
and lowest eligible **combined episode return**, including optional novelty and
XP rewards; eligibility and overworld mode do not prove recoverability.

The historical files support aggregate returns, outcome counters, episode
start roles/sources, start/end maps and coordinates, raw event-bit deltas,
badge changes and published snapshot identities. They do **not** preserve the
full action/coordinate/screen sequence, visit counts or per-step novelty keys;
therefore true distinct tiles, revisit-novelty, oscillations, time by map and
retrospective tile-only reward cannot be reconstructed for those training
trajectories. Raw event-bit changes are not verified milestones and are counted
again across reset episodes. Some battle XP event details exist in separate
handoff logs, but aggregate experience reward is not raw XP.

## Reproducibility and recommendations

* Original pretrained checkpoint SHA-256:
  `0054c9720eaf5af79a80120b28b765b378d524b41fea8969fe206d81aac1a466`.
* Completed 50M checkpoint SHA-256:
  `3505109ca8b9420e65741e091518b43a6c86389ca6e5d69490b5c1d6aa230923`.
* Teacher checkpoint selected at evaluation start: `ppo-rollout-11550.zip`,
  SHA-256 `0d5a8ad28dc6fb8eee810a69876b44b9d61b84ad685e085ee0d6a2c684145f5d`.
* ROM SHA-256: `5ca7ba01642a3b27b0cc0b5349b52792795b62d3ed977e98a09390659af96b7b`.
* Existing reward-feature source SHA-256:
  `e67a1f2e8de908b7254b59c313a5d490652557e86a5fb50bc6f83ebfeaac145f`.
  Trace collector source SHA-256:
  `7e70e234e37f16ed86c7bf5913c8c96c6cc1ac46368b6965cbddbffe5029fdb7`.
  The protocol includes further source and save hashes; the historical audit
  records hashes for each source JSONL file.

`pokemon_game/exploration_reward.py` is an opt-in, all-zero-by-default proposal
with separate tile, map, visual and movement-repetition weights, a configurable
per-tile visual cap and a per-step positive cap. It exempts stationary actions
and battle actions from its oscillation penalty. It has not been connected to
training and must not be stacked with existing exploration rewards without an
explicit ablation. Existing reward implementations remain untouched.

Before any conclusions about reward design, complete the matched 300/1,000/5,000
evaluations after the machine has cooled or on a separate resource. Use multiple
predeclared stochastic seeds, retain the per-step traces, and compare tile-only,
map and visual factors separately under a frozen configuration. Evaluate
stationary dialogue and battle interactions before interpreting repetition as a
failure. Restore or explicitly cancel any future smoke queue deliberately; the
previous waiting process was stopped for this no-training task.
