# Separate tile-goal conditioning investigation

This track is independent of the running L2 continuation and the frozen L0–L5/oracle suites. Its initial curriculum uses 1–5 observed graph steps inside Viridian City. It is a feasibility investigation, not a demonstrated general Pokémon navigation capability.

## Why L5 did not distinguish the Poké Mart and Pallet goals

`pokemon_game/goal_conditioning_audit_v1.py` verified that the actual distinct goal vectors reach the goal feature extractor. A synthetic one-observation negative-log-probability loss generated nonzero gradients in each tested goal column; this is a wiring test, not a recording of the historical PPO gradients. In the L5 training selection logs, the center goal was selected twice, while the Mart and Pallet map IDs were never selected. Those two map-specific policy weights remained exactly zero from the B2 initialization. They consequently produced identical initial action distributions in the audited state. Selection counts measure choices, not the number of transitions spent under each goal. Audit: `pokemon_game/data/goal-conditioning-audit-v2-20261202/audit.json`.

## Demonstrations and representation

`pokemon_game/tile_goal_data_v1.py` replays candidate graph actions through the actual emulator and only records observed, graph-consistent, no-battle transitions. It constructs local canonical `(map_id, x, y)` targets and records map one-hot plus clipped relative tile displacement as policy input. Branches from the same snapshot supply conflicting goals. The current tiny dataset has 35 training samples, 57 held-out samples and three training starts with conflicting first-action goals. It contains no conflicting labels for an identical observation and goal. The train and held-out positions share one save lineage and nearby geography; do not interpret them as independent histories. Missing graph edges are unknown, not proof of a wall or impossibility. Data, hashes and post-generation source snapshot: `pokemon_game/data/tile-goal-demos-v2-20261202/`.

`pokemon_game/tile_goal_bc_v1.py` copies the pretrained B2 model while zero-initializing the two new goal feature blocks, preserving its initial policy. A separate, class-weighted behavior-cloning optimizer learns from verified training demonstrations and regularizes the null-goal policy toward the original model. This uses 256 supervised updates in addition to subsequent PPO transitions. Offline exact-action accuracy improved from 13/35 to 25/35 on the training examples, but declined from 20/57 to 19/57 on held-out examples. Mean null-policy KL against the original on held-out demonstrations rose to approximately 0.215 nats. Exact-action accuracy is not goal success. Artifacts: `pokemon_game/data/tile-goal-bc-v2-20261202/`.

## Paired emulator evaluation before PPO

`pokemon_game/tile_goal_eval_v1.py` evaluated 16 unique held-out tile tasks from two starting states, each deterministically and with five action-sampling seeds, for 64 actions. Each goal-supplied rollout is paired with a null-goal rollout from the same non-goal observation and action seed. These 96 pairs share two related starting snapshots and one trained model; they are not independent model seeds.

| Policy | Goal-supplied visits | Matched null visits | Goal-only pairs | Null-only pairs | Goal − null |
|---|---:|---:|---:|---:|---:|
| B2 initialized | 52/96 | 52/96 | 0 | 0 | 0 |
| After BC | 38/96 | 25/96 | 17 | 4 | +13/96 |

The positive paired difference after BC is a preliminary stochastic goal-sensitivity signal, not an overall improvement: absolute goal success dropped from 52/96 to 38/96, and null success dropped from 52/96 to 25/96. Deterministically, goal and null were identical in success count: 9/16 each before BC and 5/16 each after BC. Goal-input distribution differences alone do not establish useful trajectories or reliability. Full per-episode data and source/checkpoint hashes: `pokemon_game/data/tile-goal-eval-5seed-20261202/`.

## Matched PPO screen

The new opt-in queue compares, at the same starting-state sampler, architecture, B2 initialization, null-goal sampling, eight workers and PPO settings:

| Condition | Assigned-goal B2 reward | Completion bonus | Direct graph-distance progress | BC before PPO |
|---|---:|---:|---:|---|
| GC0 | 0.1× | 0 | 0 | No |
| GC1 | 0.1× | 5.0 | 0 | No |
| GC2 | 0.1× | 5.0 | 0.1 per graph step | No |
| GC3 | 0.1× | 5.0 | 0.1 per graph step | Yes |

Null-goal episodes use the unscaled B2 reward in all conditions. Assigned goals end their episodes when reached in every condition; null goals use the shared 128-action cap or environment termination. Unknown, unrecorded, battle and scripted distance transitions receive no progress reward. The progress term is direct distance change, **not** the potential-based shaping tested in O0–O3; it is not claimed to preserve the original optimal policy. The original wild-battle handoff is held constant across the GC arms. GC3 has additional demonstrations and BC compute, so its total training cost is larger.

The current queue runs seed 0 for 16,384 PPO transitions per condition, then performs the same 64-action paired evaluation with five stochastic action seeds. A separate 102,400-transition stage is supported but was not automatically launched. Inspect the initial screen before extending budgets or promoting to longer-distance goals. `pokemon_game/tile_goal_weight_audit_v1.py` measures checkpoint changes to each goal input column; parameter changes are indirect evidence of updates, not recorded historical per-step gradients or proof of goal following.

All four 16K training runs completed. The checkpoint audit found changes to the null, reach-map, map-1, x-offset, and y-offset input columns in every condition. Paired rollout evaluation is in progress; no comparison of the four resulting policies should be drawn until it finishes. The audit is saved at `pokemon_game/data/tile-goal-screen-v1-20261202/weight-audit-16384.json`.

```bash
MPLCONFIGDIR=/tmp/pokemon-5m-mpl .venv/bin/python -m pokemon_game.tile_goal_screen_v1 status \
  --root pokemon_game/data/tile-goal-screen-v1-20261202
journalctl --user -u pokemon-tile-goal-screen-16k-20261202.service -f
```

## RAG citation constraint

`pokemon_game/strict_citation_executive_v2.py` constrains generated evidence IDs to the supplied documents and revalidates them in application code. RAG-required plans may cite retrieved IDs, not generated memory IDs; abstention remains possible. This is separate from the frozen/running executive. In a two-case unreviewed local pilot, both calls used supplied citation IDs and were accepted, but the generated plans still contained route/prerequisite mistakes. Citation syntax does not prove that evidence supports the goal. The pilot is `pokemon_rag/data/citation-constrained-pilot-v2-20261202/`.
