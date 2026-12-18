# Matched executive-guidance experiments: L0–L5

The user's L0–L5 comparison is a new research track. It does not alter the
running 5M queue or replace B0–B7. Its purpose is to test high-level guidance,
not to call the existing PPO screen an LLM experiment. The chosen shared
foundation is B2: local PPO, control starts, the original B2 reward settings
and wild-battle handoff, with no teacher initialization, imitation, visual
novelty or persistent spatial exploration. `llm-b2-foundation-v1.json` pins
its configuration, three historical checkpoints and source artifact hashes.

| Condition | Executive | Knowledge |
| --- | --- | --- |
| L0 | None | None; a common null-goal input |
| L1 | Deterministic rules | Hardcoded early-game rules |
| L2 | Common LLM | No added knowledge |
| L3 | Common LLM | Top-4 traditional RAG |
| L4 | Common LLM | Trained MeMo-style memory answers |
| L5 | Common LLM | The same top-4 RAG plus the same memory questions |

B2 is the separate historical, unconditioned reference. L0 has the new common
goal observation in its null state. L-Oracle is an additional proposed control
using manually verified goals, outside the frozen L0–L5 matrix.

Organize development and results as three experiments: A tests executive goal
quality without PPO; B tests goal execution with manually supplied objectives;
and C tests integrated gameplay across the conditions above.

## What is available now

`pokemon_rag.controlled_knowledge` has an independently reviewed-case gate and
provides the executive-only preliminary comparison. Its `heuristic`,
`no_context`, `rag_top4`, `trained_memory` and `trained_memory_rag` arms
correspond to L1–L5 at the **executive-only** level; `rag_multi` and
`untuned_memory` are extra knowledge controls. L0 has no executive and belongs in
the gameplay comparison, not in a goal-quality benchmark. The combined arm
uses the same fixed per-state memory questions and top-4 retrieval method as
the individual arms. Generated memory IDs are not source citations. Errors,
malformed responses and abstentions remain in denominators. Human review is
needed for correctness, state consistency and executability.

The LLM arms use the same executive and case inputs; their context labels and
memory-reliability warnings differ to identify the kind of evidence supplied.
`llm-guidance-draft-cases.json` adds fixed questions to eight historical
planner cases and is **not** an independently reviewed held-out dataset. Do not
invent a review attestation or present a smoke test on these cases as a formal
knowledge result.

The early-game heuristic is intentionally limited to the Boulder Badge task.
Its event, healing and trainer goals are proposals, not executed actions. The
historical eight `pokemon_rag/planner_cases.json` cases are useful smoke tests,
not independently reviewed held-out cases. The 437-example memory checkpoint
under `pokemon_rag/data/memo/full-preparation-20261128/memory` exists, but its
own comparison includes an incorrect answer about obtaining a starter. It is
not established as a reliable memory model. The existing retrieval v4 test
reports 7/8 hit rate at four on its small case set; that does not establish
executive correctness or gameplay utility.

## Required integration before an L0–L5 PPO claim

1. Create an independently reviewed state/question set and check it against
   the memory training examples and retrieval corpus. Pin its hash, reviewer,
   LLM digest, memory checkpoint and training data, embedding snapshot, index,
   corpus and prompts. Run the paired executive-only experiment and report
   failures and review coverage; do not claim factual accuracy from citation
   IDs. The combined condition must preserve the distinction between retrieved
   sources and generated, unverified answers.
2. Integrate and validate the new `ExecutiveGoalWrapper`: its shared null,
   map, region-exit and event predicates support explicit completion, timeout,
   invalidation and story-change triggers. It preserves base rewards and
   episode endings. It is tested with a real B2 environment, but is not yet
   integrated into a multiworker, checkpointable training runner or LLM
   executive. The older `GoalConditionedMap` and `PlannedGoal` remain map-only.
   Do not treat a text `completion_condition` as executable code.
3. Build and evaluate a common goal-conditioned policy that understands both
   goal and null-goal inputs. Existing B0–B7 checkpoints have different
   observation spaces and cannot simply be supplied a `goal_map` feature.
   Existing goal-conditioned demonstration and PPO files are exploratory smoke
   artifacts, not evidence that this controller can execute the required goals.
4. Integrate the same worker environment, battle handoff, observation and
   action interfaces, base rewards, reset rules and PPO hyperparameters in all
   six conditions. Avoid adding a goal-success reward to only guided arms;
   if goal shaping is studied, make it a separately named and matched factor.
   A null goal must be represented and trained explicitly rather than passed to
   a model that has only seen active goals.
5. Implement per-worker event-driven replanning and validate it with real
   emulator tests, including dialogue, battle handoff, goal completion,
   invalid plans, timeouts, resets, and process restart. Log plans, state,
   validation failures, context provenance, memory answers, latencies and the
   fallback applied. Do not silently replace LLM failures with heuristic plans.
   Preserve and restore policy, optimizer, worker goal state and relevant RNG;
   record any emulator state that is reset on restart.
6. First run short matched smoke tests and initial-policy evaluations, then
   screen at 102,400 and 1,003,520 transitions before selecting the 5,001,216
   transition comparison across three matched training seeds. A 16,384
   transition integration smoke test precedes those stages. Use
   matched 300- and 1,000-action deterministic evaluations and at least five
   stochastic action seeds per validated starting save. Track new verified
   milestones and inherited flags separately, unsupported battles, actual
   goal completion, emulator frames, wall time, tokens and model/knowledge
   preparation costs. Repeat selected conditions for longer budgets only after
   reviewing these results.

L2 versus L3, L4 and L5 tests the additional knowledge sources; L0 versus L1
tests the heuristic executive; L1 versus L2 tests LLM guidance against rules.
The matching design does not make these comparisons valid until the shared
controller, guidance lifecycle and independent review have actually been run.
The first actual LLM-only and RAG-guided trajectory attempts, the short oracle
and null-goal smokes, and their limitations are recorded in
`guidance-milestone-20261202.md`. The successful wiring demonstration used a
separately identified multi-query RAG variant, not the prespecified top-4 arm.

## Oracle execution baseline

`python -m pokemon_game.oracle_goal_probe` records a manually supplied C1–C8
map/region goal against a compatible policy and B2's environment. For a
historical B2 checkpoint it explicitly removes the new goal feature, because
the checkpoint cannot consume it; such a probe is a monitoring-only baseline,
not evidence that the policy followed a goal. One deterministic episode for
each B2 seed and each of C1–C3 found 0/3 exits from Red's house, 1/3 exits
from Oak's Lab and 3/3 arrivals in Viridian from Pallet. All nine episodes,
hashes and limitations are recorded under
`pokemon_game/data/llm-guidance-oracle-b2-baseline-20261202/`.
The remaining C4–C8 tests require appropriate, validated and hashed starting
saves and a genuinely goal-conditioned B2 policy. The present result is not
the requested LLM-to-goal-conditioned-PPO demonstration.

Potential-based shaping is a separate research factor. Any actual potential
must use a justified navigable distance and be matched across guided arms;
zero shaping under L0 would confound the L0-versus-guided comparison. No
potential-based shaping has been added to B2 by these changes.
