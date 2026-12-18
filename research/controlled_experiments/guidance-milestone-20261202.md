# Exploratory B2 guidance milestone — December 2

This is a pipeline demonstration, not a controlled comparison or evidence of
learned goal following. The frozen B2 foundation is recorded in
`llm-b2-foundation-v1.json`. The ongoing 5M suite was not modified.

## Oracle and goal-input smoke

Nine deterministic monitoring-only probes used the three historical B2
checkpoints and the existing original, Oak's Lab and post-starter Pallet saves.
The results were C1 house exit 0/3, C2 lab exit 1/3 and C3 Pallet to Viridian
3/3. The original B2 policies cannot consume the goal observation; the goals
were verified by the environment but did not influence those actions. See
`pokemon_game/data/llm-guidance-oracle-b2-baseline-20261202/summary.json`.

An oracle C3 smoke used the B2 seed-0 5M policy as an optional weight warm
start, with a fresh optimizer and zero-initialized new goal-input columns. It
ran four rollouts, eight workers and 16,384 additional PPO transitions on CUDA,
with B2 rewards and no goal reward or potential shaping. It recorded 40 C3
completion events in training. These are not independent policy evaluations;
the checkpoint has prior B2 training. Its protocol, model, events and completion
record are in `pokemon_game/data/llm-guidance-b2-oracle-smoke-20261202/`.

A null-goal control used the same B2 seed-0 weights, fresh optimizer, start,
GPU settings and 16,384-transition budget. On one deterministic C3 evaluation
from the Pallet save, the oracle-smoke policy with the goal, the same policy
with a null goal, and the null-smoke policy with a null goal all reached
Viridian in 147 actions using identical action sequences. See
`pokemon_game/data/llm-guidance-b2-smoke-evaluation-20261202/summary.json`.
This is one training seed and one evaluation save, not a general test of goal
dependence. It does not show a benefit from the oracle input.

## Actual executive attempts

All attempts used the same post-starter Pallet save, the smoke checkpoint,
the local `qwen3.5:4b-q4_K_M` model and the Boulder Badge objective. Their
raw prompts, results, retrieved passages and failures are retained in the
respective run directories.

* **LLM-only:** rejected before gameplay. The model proposed delivering Oak's
  Parcel despite the state already indicating it had been delivered; its
  free-text event target was unsupported. See
  `pokemon_game/data/llm-guidance-l2-trajectory-20261202/`.
* **Top-4 dense RAG:** the executive returned `INSUFFICIENT_CONTEXT`. All four
  retrieved items were unrelated learnsets, and its explanation incorrectly
  located the Boulder Badge in Cerulean City. The historical result file calls
  this an error because abstention had not yet been given a distinct outcome;
  the raw plan records the actual abstention. See
  `pokemon_game/data/llm-guidance-l3-trajectory-20261202/`.
* **Multi-query RAG:** selected Route 1 from Pallet Town; the environment
  verified arrival after 51 policy actions, then the executive selected Pewter
  City as the next goal. The policy received the goal observation and both
  plans passed schema/ID checks. The second goal is relatively distant; its
  reachability and factual support were not established by this trajectory.
  Multi-query was chosen after inspecting the failed top-4 retrieval, so this
  is exploratory and not a prespecified L2–L3 comparison. See
  `pokemon_game/data/llm-guidance-l3-multi-trajectory-20261202/`.

At the first state of the multi-query trajectory, a separate sensitivity probe
fed the same policy null, Route 1, Viridian and Pewter goal vectors. The
deterministic action was the same for all four, and the greatest total
variation from the null-goal action distribution was approximately 0.000019.
This is one state, but it reinforces that the successful trajectory does not
demonstrate that the goal caused the action or that the policy learned to
follow different goals. Goal-conditioned policy training and oracle evaluation
remain the priority before integrated effectiveness claims.
