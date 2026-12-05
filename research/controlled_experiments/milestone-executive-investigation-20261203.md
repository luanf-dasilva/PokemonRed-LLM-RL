# Milestone-aware executive investigation — December 3, 2026

**Update:** The 90-episode evaluation has completed. See [final results](milestone-evaluation-final-20261203.md); the interim observations below are retained as a record of the earlier checkpoint.

This is a separate investigation. The active L2 resilient continuation keeps its original pinned source, objective, battle environment, and checkpoints. The evaluation shares the machine and local model server, which can affect wall-clock speed and temperature; it does not change the active training configuration.

## Evaluation protocol

`pokemon_game/milestone_evaluation_v1.py` froze the latest available L2 checkpoint at preparation, **3,112,960 transitions**, and copied its policy and five checksum-verified saves into `pokemon_game/data/milestone-evaluation-v1b-20261203/`. The five fixed starts are original save, post-starter Pallet, pre-Brock Pewter, post-Brock Route 3, and Mt. Moon 1F. Each passed an overworld, idle-stability and at-least-one-movement probe. The last three are saved training worlds with related game history and high-level parties; they are not independent from training or independent successful playthroughs.

The planned comparison has 90 episodes: five fixed saves × three conditions × deterministic plus five matched stochastic action seeds. Each episode produces a 300-action and a 1,000-action boundary; an early ending remains a failure at later boundaries. Conditions share the frozen policy and initial emulator state, rewards, action schedule, battle controller, and evaluation environment:

1. **Null:** always supply a null goal.
2. **Existing:** the original fixed-Boulder-badge L2 executive, retaining its original citation behavior for a true historical comparison.
3. **Milestone-aware:** dynamically selected strategic milestone, constrained goals and empty external citation list.

Paired rollouts verify identical non-goal initial observations. Files record trajectories, sampled actions, goal selections and rejections, completion events, previously achieved and newly observed milestones, battle outcomes, emulator frames and wall time. Null-goal arrivals are compared against goals requested by the paired guided rollout; arrival means the null trajectory encountered that predicate at some point, not necessarily at the same time. Milestone comparison is descriptive with a single trained policy; five action seeds are not five independently trained policies. Existing and milestone arms differ in both strategic logic and citation handling, so their contrast does not isolate those two changes. `LLMOnlyFixedSelector` is available as a separately selectable citation-only control, but it is not one of the three default arms and has not been separately scored here.

The 64-action integration smoke completed 15 episodes in a separate temporary preflight. It is not part of the main evaluation and is too short to establish progression. The longer evaluation has completed deterministic comparisons for all five fixed starts. None of those 15 episodes recorded a newly completed tracked strategic milestone by 1,000 actions. From the original save, all three remained in Red's room; from the post-starter save, all three reached Viridian Forest. From the pre-Brock start all three ended in Pewter City, from the post-Brock start all three ended on Route 3, and from the Mt. Moon start all three ended on Mt. Moon 1F. The milestone-aware and null actions were identical for these five deterministic pairs; the existing executive differed from null in some actions on the post-starter start. These are one checkpoint and one deterministic rollout per state. Stochastic comparisons are still running, and the deterministic observations do not establish a general effect.

## Implementation and limitations

`pokemon_game/milestone_executive_v1.py` observes verified event flags, specific badge bits, and named map/coordinate predicates. It preserves already achieved milestones, records which were inherited at the start versus newly observed, and advances the strategic objective once its completion predicate holds. Goal masks exclude completed or unrelated early objectives; low-HP healing targets are explicit exceptions. The route masks are conservative allow-lists, not a pathfinder or proof that a target is reachable. Mt. Moon's eastern Route 4 exit is a location predicate; episode-local location history cannot reconstruct every location visited before a saved start. The reviewed milestone sequence currently ends at the Cascade Badge.

The separate `LLMOnlyFixedSelector` constrains LLM-only evidence to an empty list and continues to apply strict goal and prerequisite validation. It does not accept fabricated citations. The active L2 service continues using its frozen historical selector.

`pokemon_game/trainer_verification_v1.py` maps a limited set of cartridge trainer identities to relevant defeat flags. A newly changed matching flag, stable overworld observations, and a living party are required for confirmation. Opponent progress and XP are captured as corroborating evidence; XP alone cannot confirm a win. Trainer exits with missing or ambiguous evidence remain unverified. The raw battle outcome is retained; a later confirmation is a separate event. `pokemon_game/milestone_analysis_v1.py` folds these deferred confirmations into its `confirmed_battle_outcomes` without double counting. The evaluation's raw summary keeps initial battle classifications; use the analysis command for resolved totals.

Regression tests include a captured Route 22 rival identity and a real-emulator victory with deliberately boosted test-fixture stats. The latter verifies mechanics, not natural agent skill. The full integration smoke checked identical paired initial observations and real emulator transitions. Evaluation episodes are appended one at a time, and a restart skips completed entries after checking the frozen protocol and source. A partial or malformed final record fails closed.

## Prospective matched controls

`pokemon_game/data/clean-b2-resilient-v1-20261203/` contains a **clean** paired initialization from the original seed-0 B2 checkpoint. Goal-input columns are zero and the optimizer is fresh. The null and L2 arms share the same initialization, 32-worker resilient environment, reward settings, start sampler, PPO settings and transition budget; only goal supply differs. A third `l2-citation-fixed` arm shares the same initial model and uses the empty-citation correction. None of these arms has been started. This is a new prospective comparison and cannot retroactively match the historical L2 run, whose environment and worker count changed partway through.

`pokemon_game/data/matched-b2-resilient-v1-20261203/` also contains a matched pair branched from the 3,112,960-step L2 policy and worker snapshots. It can test the effect of **continued** guidance from that point, but is not a clean B2 control because its common initialization already contains L2 exposure. The two pairs answer different questions; neither result exists yet.

## Monitor

```bash
tail -f pokemon_game/data/milestone-evaluation-v1b-20261203/run.log
MPLCONFIGDIR=/tmp/pokemon-5m-mpl .venv/bin/python -m pokemon_game.milestone_analysis_v1 \
  --output pokemon_game/data/milestone-evaluation-v1b-20261203
```

The evaluation service is `pokemon-milestone-eval-v1b-20261203.service`. It is low priority on CPUs 24–27 and has its own conservative thermal supervisor. The L2 service remains `pokemon-l2-resilient-50m-32w-cuda-20261203.service`. Both use the local Qwen service; inference load and thermal pauses can influence each other's elapsed times.
