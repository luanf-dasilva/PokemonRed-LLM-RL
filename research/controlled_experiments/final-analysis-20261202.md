# Analysis of completed Pokémon experiments — December 2, 2026

This report is a snapshot as of approximately 1:07 p.m. Eastern. The 30-run 5M PPO suite and the independent combat comparison are complete. The oracle goal-conditioning queue is still active, so its 1M conclusions are **interim**. L0–L5 have not been launched. The existing exploratory strategic-controller files and their results are separate from the frozen PPO/oracle environments.

## Findings

The 5M comparison demonstrates that several interventions can produce navigation from the Oak's Lab and post-starter Pallet saves. It does not demonstrate reliable play from the original save or acquisition of the Boulder Badge. The common evaluation's deterministic policy failed to leave Red's house in all 30 final models within 1,000 actions. Some stochastic rollouts did leave, and a few obtained the starter; five action-sampling seeds from each fixed save do not create five independent trained models or independent emulator RNG states.

Goal-conditioned behavior has not yet been demonstrated. At 102,400 transitions, the only completions among the four oracle conditions also occurred in their matched null-goal trajectories. The first 1M checkpoint's 120-action evaluation also has no completions, but the other 11 models have not reached that stage. The current controlled results do not support starting a full L0–L5 comparison.

The independent combat work found that three sampled historical wild-battle `timeout` records were actually defeats. In a matched ten-snapshot combat comparison, all four strategies won the seven wild cases and lost the three trainer cases. The data do not demonstrate that lookahead is better, and natural trainer victory remains unverified. The snapshots are correlated and should not be used to estimate general combat win rates.

## Completed 5M PPO suite

There are ten conditions, each trained with seeds 0, 1 and 2 for 5,001,216 transitions: G0, B0–B7 and exploratory S. The final common scorecard evaluated each checkpoint from the original save, Oak's Lab and post-starter Pallet at horizons 300 and 1,000, with deterministic policy evaluation and five stochastic action seeds. The table uses the **1,000-action deterministic** evaluations only. Each cell is the number of the three independently trained seed models that achieved the stated local objective.

| Condition | Configuration | Leave Red's house | Exit Oak's Lab | Pallet → Viridian |
| --- | --- | ---: | ---: | ---: |
| G0 | Matched upstream PPO baseline | 0/3 | 1/3 | 0/3 |
| B0 | Local PPO control | 0/3 | 2/3 | 0/3 |
| B1 | B0 + adaptive starts | 0/3 | 1/3 | 0/3 |
| B2 | B0 + wild-battle handoff | 0/3 | 1/3 | 3/3 |
| B3 | B0 + adaptive starts + handoff | 0/3 | 2/3 | 2/3 |
| B4 | B3 + revised reward package | 0/3 | 3/3 | 3/3 |
| B5 | B4 + pretrained initialization | 0/3 | 3/3 | 2/3 |
| B6 | B5 + continued teacher imitation | 0/3 | 3/3 | 2/3 |
| B7 | B4 + teacher imitation without pretrained initialization | 0/3 | 3/3 | 3/3 |
| S | Exploratory spatial variant of B5 | 0/3 | 3/3 | 0/3 |

The strongest narrow B0–B2 contrast is the Pallet task: B0 reached Viridian in 0/3 deterministic models versus B2's 3/3. Under the five stochastic action seeds per model, the corresponding counts are 1/15 and 14/15; these 15 rollouts represent only three training seeds each. B2 had 7/15 stochastic original-save rollouts leave the house and 4/15 obtain the starter. B4 reached Viridian in 13/15 stochastic rollouts but none of its 15 stochastic original-save rollouts left the house. This shows why a single aggregate winner would conceal an important failure.

B3 versus B4 is a **reward-package** comparison: the revision also changes the existing coordinate-exploration reward. It cannot isolate an individual novelty or XP feature. B5 versus B6 differs by continued imitation, but both reached Viridian in 2/3 deterministic models, with different seed successes; the sample does not establish an imitation advantage. S is exploratory and its scripted-displacement handling was not fully validated. The 5M results do not justify claiming that spatial memory improves the baseline.

At the final checkpoint, the mean number of unique observed map positions across the nine deterministic runs (three starts × three training seeds) was G0 15.8, B0 19.7, B1 17.6, B2 173.3, B3 199.6, B4 221.4, B5 273.4, B6 171.2, B7 285.3 and S 54.8. This is descriptive exploration, not a task-success score; maps, episode lengths, battle handoffs and early truncations differ. Across these deterministic final evaluations no new badges were recorded. At the 1,000-action horizon, all deterministic original-save rollouts failed to obtain the starter, while seven stochastic original-save rollouts across the suite did so; these are repeated evaluations, not seven independent training successes.

G0 uses the pinned upstream environment but matched episode length, starts and PPO schedule, so it is not an untouched reproduction of every original Peter Whidden setting or a single-factor comparison with local code. All policies are evaluated in the common evaluation environment, which includes a wild-battle handoff and reward features. The 5M training segments used a mixture of CPU and GPU execution and changing concurrent scheduling/thermal conditions. Do not rank training speed or wall-clock efficiency from those timings. Continuations restore checkpoints but restart emulator episodes. B5/B6/S start from a pretrained teacher and therefore include prior training beyond their 5M budget; comparisons with scratch models are not equal-total-compute comparisons. Verified wild wins are not trainer-battle wins; `ended` alone is not a victory.

## Oracle goal conditioning — interim

All 12 combinations completed the initial, 16,384- and 102,400-transition evaluations. O0/O1 start from scratch without/with potential shaping; O2/O3 start from B2 without/with shaping. The B2 initializers contain 5M previous transitions. These are separate from L0–L5. Each 100K condition below aggregates three models, two nearby held-out positions, three supplied goals, and deterministic plus five stochastic action-seed rollouts: 108 goal-supplied rollouts per condition.

| Condition | 100K goal completions | Completions also visited under matching null goal |
| --- | ---: | ---: |
| O0 scratch, unshaped | 0/108 | — |
| O1 scratch, shaped | 0/108 | — |
| O2 B2 initialization, unshaped | 4/108 | 4/4 |
| O3 B2 initialization, shaped | 0/108 | — |

All four O2 completions came from one training seed and one held-out position; the corresponding null-goal rollout visited Pallet in each case. They are not evidence that supplying Pallet caused the behavior. Across the 100K models, the most probable initial action did not differ between the conflicting Center and Pallet goals at either held-out position. The observation hashes matched between goals. Initial action probabilities can differ slightly, but a difference or Jensen–Shannon divergence by itself would not prove appropriate goal-directed trajectories.

At this snapshot, O0 seed 0 has reached 1,003,520 transitions; its 120- and 300-action evaluations each had 0/36 goal completions. Its 1,000-action evaluation and the other 11 models' 1M stages are not complete. These early results should not be confused with final 1M evidence. Held-out positions share one save lineage and nearby geography. Graph distances cover recorded directed transitions; unknown is not proof of unreachable. Goal-completion episodes terminate in the oracle setup, so the environment is not exactly historical B2. The separately implemented completion bonus has not been tested in O0–O3. The old battle handoff truncates unsupported encounters and can mislabel a defeat as a timeout.

## Independent battle comparison

| Condition | Strategy | Wild victories | Trainer defeats | Speculative frames |
| --- | --- | ---: | ---: | ---: |
| C0 | First legal move | 7/7 | 3/3 | 0 |
| C1 | Conservative expected-damage heuristic | 7/7 | 3/3 | 0 |
| C2 | One-step exact-state lookahead | 7/7 | 3/3 | 54,688 |
| C3 | Two-step exact-state lookahead | 7/7 | 3/3 | 231,888 |

The cases share save and encounter histories. The new level-10 Squirtle trainer capture began at 17/30 HP, defeated one opposing Pokémon, and lost under every condition. One level-15 wild case made C1 choose Water Gun rather than C0's Tackle; both won. Natural trainer victory was not observed. Bounded search to depth 20 found no verified win in the two original rival snapshots: one search exhausted its frame budget and the other had live depth-limited branches. Failure is not a proof of impossibility. Lookahead inherits the exact emulator RNG and therefore uses privileged simulator access.

The new opt-in handoff distinguishes observed defeat from artificial limits and leaves normal exits unverified unless corroborated. Its reward reconciliation passed focused real-emulator tests. It is not used by the 5M or oracle results. C1 omits critical hits, accuracy/evasion stages and special move effects; unsupported cases are explicitly labeled or use a logged fallback. Switching, items and unfamiliar menus remain incomplete. The full source hashes, raw results, diagnostic captures, controlled budgets and test commands are in `research/battle_experiments/strategic-comparison-20261202.md` and the local `pokemon_game/data/strategic-battle-20261202/` artifacts.

## Knowledge and LLM status

On an eight-query canonical retrieval development set, both dense and hybrid retrieval achieved Hit Rate@4 of 7/8; MRR@4 was 0.688 and 0.729 respectively. On a different seven-query navigation development set, top-4, multi-query and metadata-filtered retrieval scored 2/7, 3/7 and 2/7. These small sets use curated relevance labels and are not directly comparable benchmarks; they show that navigation retrieval still needs work. Retrieval hits do not demonstrate factual answers, executable objectives or improved gameplay.

The 33-example MeMo pilot and earlier planner traces remain exploratory; the pilot has visible factual errors and has not established a reliable knowledge model. No matched end-to-end LLM-only, RAG, MeMo or combined L0–L5 PPO evaluation has been completed. Thus this project cannot yet answer whether LLM guidance or either knowledge source improves learning.

## Next decision

1. Preserve the 5M results as a completed controlled suite; do not reinterpret them using the revised battle controller without a newly frozen environment and reruns.
2. Finish or review the ongoing 1M oracle stage, including 300/1,000-action evaluations. Judge goal conditioning using matched goals and null trajectories from the same policy and snapshot across training seeds, not completion alone.
3. Address the learning objective if goal conditioning remains absent: test the separately named goal-completion bonus against a matched control. Verify graph coverage and preserve null-goal performance.
4. Develop and independently validate natural trainer victories, healing/readiness and wild-battle handling in the separately versioned controller. The current goal monitor verifies predicates but cannot itself execute healing or training.
5. Improve and independently review knowledge/executive evaluation. Run L0–L5 only after reliable goal-dependent behavior and the common interface are demonstrated; keep LLM-only as the necessary knowledge-source control.

Raw data: `pokemon_game/data/controlled-5m-20261130/registry.json` and each `runs/<condition>-seed-<n>/evaluations/step-005001216/scorecard.json`; `pokemon_game/data/oracle-investigation-v2/queue-status.json` and `O*-seed*/evaluation-*/summary.json`; `pokemon_rag/data/canonical-red-v1/retrieval-evaluation.json`; and `pokemon_rag/data/navigation-metadata-evaluation-20261202.json`.
