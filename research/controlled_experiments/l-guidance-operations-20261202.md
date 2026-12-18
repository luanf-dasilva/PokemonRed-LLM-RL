# Goal-conditioned guidance: staged investigation

This investigation is separate from the completed B0–B7 matrix and the existing oracle queue. Its 16,384-transition runs are integration tests; they do not establish that LLM guidance improves gameplay.

## Monitor the queues

From the repository root:

```bash
MPLCONFIGDIR=/tmp/pokemon-5m-mpl .venv/bin/python -m pokemon_game.l_guidance_suite_v2 status \
  --root pokemon_game/data/l-guidance-smoke-v2-20261202
MPLCONFIGDIR=/tmp/pokemon-5m-mpl .venv/bin/python -m pokemon_game.oracle_bonus_suite_v1 status \
  --root pokemon_game/data/oracle-bonus-v1-20261202
journalctl --user -u pokemon-l-guidance-smoke-v2-20261202.service -f
journalctl --user -u pokemon-oracle-bonus-100k-20261202.service -f
```

Per-condition logs are under `pokemon_game/data/l-guidance-smoke-v2-20261202/logs/`. The `selection/worker-*.jsonl` files record decisions, rejected goals, sampled null episodes and explicit null fallbacks; `traces/worker-*.jsonl` records executive outputs and supporting context. These may not exist for a condition that has not started. `queue-status.json` records failures and the current phase. Evaluate checkpoints and null goals before deciding whether to progress beyond the smoke stage.

The first L0–L5 smoke attempt was interrupted after a process-queue defect was found. Its outputs remain in `pokemon_game/data/l-guidance-smoke-v1-20261202`. Version 2 uses a process-safe executive broker and has a cross-process test. No existing run was replaced.

## Conditions and safeguards

L0 uses a null goal, L1 a heuristic, L2 Qwen alone, L3 Qwen plus top-4 RAG, L4 Qwen plus trained memory, and L5 Qwen plus memory and RAG. Every arm uses the same B2 initialization for its seed, observations, unshaped B2 reward, start-state sampler, battle handoff and transition budget. Guided conditions sample null-goal episodes, and failed or rejected plans are explicitly logged and fall back to a null goal, never an unreported heuristic. All LLM arms share the same permitted goal vocabulary and state-dependent prerequisite checks; L2 therefore also receives this common interface information.

The strict interface validates canonical IDs, some local prerequisites and completed goals. It does not prove that every accepted objective is reachable or strategically correct. A four-call draft-case pilot compiled all plans, but one result was questionable for the parcel state. Retrieved document IDs are checked; generated memory answers are unverified.

The separate oracle reward study compares R0, B2 rewards without a goal bonus, with R1, the same setup plus a 1.0 completion bonus. It uses three matched seeds, verified sampled objectives and null-goal episodes. Goal completion terminates both oracle conditions' goal episodes; null episodes retain the ordinary episode endings. This differs from historical B2 training and is shared by R0/R1. The older oracle investigation remains separate.

Both studies use 16,384, 102,400 and 1,003,520 transition stages. The currently launched L0–L5 smoke uses seed 0 and is scheduled only through 16,384. The oracle bonus smoke completed seeds 0–2 and advanced to 102,400. Across those six 16K evaluations the control completed one of 108 goal-supplied rollouts, which also happened in the matching null rollout; the bonus condition completed zero of 108. These short runs verify the bonus wiring but do not demonstrate goal-responsive behavior. Checkpoint continuation restores the policy, optimizer and worker sampler states but starts fresh emulator episodes. Source and inputs are pinned per suite. Review each stage before advancing; do not interpret a destination visited under both a goal and the matching null goal as goal-responsive behavior. The full 5M L0–L5 suite remains gated on reliable causal evidence.

The shared battle controller remains limited. Preserve raw interruption/outcome data and do not count a handoff ending as a verified win. Held-out snapshots come from one save lineage, and unknown graph distances are not proof of unreachability.

## Larger executives and memory

`l-guidance-review-packet-20261202.json` contains eight draft cases for independent review. It records zero exact question matches against the specified memory-training file, but that does not rule out paraphrase or topic leakage. A reviewer must independently verify state consistency, factual references, acceptable canonical goals and overlap, then freeze the reviewed cases and produce the case-hash attestation expected by `pokemon_rag.controlled_knowledge.check_cases`. The packet does not constitute completed review.

`python -m pokemon_rag.compare_strict_executives_v1 --help` describes a paired local-model comparison. It requires reviewed cases and two different installed, digest-pinned models; it records decisions, errors, latency and Ollama token/duration telemetry, and creates blank review labels. Goal validity is separate from factual correctness and execution. The existing controlled-knowledge harness provides the separate memory comparison. Model installation and scoring have not yet occurred; the active smoke currently uses the installed Qwen 4B model. Avoid changing the local model service in a way that interrupts an active queue.
