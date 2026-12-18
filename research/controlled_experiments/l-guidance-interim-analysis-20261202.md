# L0–L5 integration smoke: interim analysis

Snapshot: 2 December 2026, approximately 14:32 EST. The 16,384-transition, seed-0 L0–L3 runs and their initial/final evaluations completed. L4 is actively training, with 4,096 transitions in its latest completed rollout. L5 has not started. Seeds 1 and 2 have not been scheduled for this smoke. The queue is active; its `updated_unix` records phase changes rather than a live training heartbeat.

All six arms use the same seed-0 B2 foundation, start sampler, PPO settings, original B2 rewards, goal observation and wild-battle environment. This is a pipeline test with one training seed, not the planned full L0–L5 comparison. The evaluation supplies three oracle goals and a null goal to each checkpoint independently of its training executive. It uses two held-out positions, deterministic actions and five stochastic action seeds, with a 120-action horizon. Thus each checkpoint has 36 goal-supplied and 12 null rollouts; repeated rollouts are not independent training runs.

| Condition | Status | Final goal-supplied completions | Completions also visited under matching null goal | Training observations |
|---|---|---:|---:|---|
| L0: no executive | Complete | 7/36 | 7/7 | Null goals only. |
| L1: heuristic | Complete | 8/36 | 8/8 | Nine unpaired goal completions recorded in training; 2 of 84 attempted selections rejected. |
| L2: Qwen only | Complete | 7/36 | 7/7 | 75/75 executive selections accepted; all selected Pewter City (map 2); no training goal completions. |
| L3: Qwen + top-4 RAG | Complete | 4/36 | 4/4 | 15/69 selections accepted; 52 rejected for missing retrieved citations and 2 for unknown citation IDs. |
| L4: Qwen + memory | In progress | Not available | Not available | Latest completed rollout 4,096 transitions; no final checkpoint or held-out evaluation. |
| L5: Qwen + memory + RAG | Not started | Not available | Not available | No run yet. |

The 16K checkpoints show no causal goal-dependent success on these tests. A matching null trajectory visited the specified destination for every completed goal trajectory. Goal completions stop a goal-supplied episode, so full trajectory equality with the longer null episode is not the right criterion; destination visitation was checked instead. No goal-supplied initial-policy evaluation completed a goal. This is a short screen, not proof that longer training cannot work.

## Critical limitation of these held-out goal tests

The evaluated goals are Pokémon Center (map 41), Poké Mart (map 42) and Pallet Town (map 0). Across L0–L3, the training selection logs show only null, Viridian City (1), Pewter City (2), Route 2 (13) and Viridian Forest (51). The policy starts with goal feature weights set to zero; these held-out goal-ID dimensions were never activated in these training runs. Consistent with that, the three supplied active goals produced exactly identical first-action distributions at both held-out starts in all four checkpoints (pairwise JS divergence 0). This tests transfer to unseen objective IDs, but cannot by itself determine whether the policy responds appropriately to a goal it was actually trained on. The null vector can acquire a different effect, so active-goal versus null distribution differences alone are not evidence of meaningful conditioning.

A supplementary same-state forward pass at heldout-08 included training-selected goals 2, 13 and 51. Small nonzero differences appeared for selected versus unseen goals in L1–L3, but this does not demonstrate appropriate goal-directed trajectories. Future tests should compare conflicting *trained* objectives from validated held-out starts, separately from generalization to unseen objective IDs, and include null controls.

## Executive and battle diagnostics

L2 consistently proposed a distant Pewter City objective rather than breaking the journey into locally verified steps. Format validity does not prove reachability, correctness or execution. L3's strict evidence gate led to explicit null-goal fallbacks for 54/69 executive calls; this is an integration failure rate, not a RAG factual-accuracy score. Prompt/schema citation behavior needs investigation without silently weakening evidence verification. Training metrics' `goal_requests` omit some episode-start choices; the counts above come from all per-worker selection traces.

In the held-out final evaluations, raw handoff timeouts/unsupported encounters were L0 4/0, L1 0/0, L2 8/4 and L3 12/4, respectively, across 48 rollouts per condition. An `ended` handoff is not counted as a verified win. The configurations experienced concurrent load and different executive costs, so their observed times are diagnostics, not a controlled efficiency comparison. In the partial L4 run, memory calls run on CPU and are much slower than L2 calls; no final performance conclusion is possible yet.

The separate 100K oracle bonus study completed all three matched seeds. Across 108 active-goal evaluations, its unshaped control had four completions, all also observed in their matching null episodes; the bonus arm had zero. This does not demonstrate causal goal behavior and is separate from the L0–L5 arms.

## Recommendation

Let L4 and L5 finish or explicitly investigate their slowness. Review accepted and rejected executive decisions, fix citation generation in a separately versioned smoke test if needed, and add matched counterfactual evaluations for objectives actually presented during training. Keep independent reviewed cases for factual comparison. Continue the separately controlled goal-completion-reward study as warranted, preserving null episodes and B2 baseline. Do not rank L0–L5 or launch the full 5M suite on these results.

Evidence: `pokemon_game/data/l-guidance-smoke-v2-20261202/`, including `suite.json`, per-arm `progress.jsonl`, `selection/`, `traces/` and `evaluation-000016384/{summary.json,steps.jsonl}`. The separate bonus results are under `pokemon_game/data/oracle-bonus-v1-20261202/`.
