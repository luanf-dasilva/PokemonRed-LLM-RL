# Oracle goal-conditioning investigation

This investigation tests whether changing the objective changes a fixed policy's behavior from the same emulator state. It is separate from L0–L5, the B0–B7 matrix, and historical experiments. The 5M L0–L5 suite is not authorized by a successful launch of this investigation.

## Conditions and budget

| Condition | Initialization | Goal-distance shaping coefficient |
| --- | --- | --- |
| O0 | Scratch | 0 |
| O1 | Scratch | 0.25 |
| O2 | B2 checkpoint | 0 |
| O3 | B2 checkpoint | 0.25 |

Each condition uses training seeds 0, 1 and 2, with checkpoints at 16,384, 102,400 and 1,003,520 transitions. B2 initialization carries 5M transitions of prior training and uses a fresh optimizer; comparisons with scratch are not equal-total-compute comparisons. All conditions use the same B2 reward configuration and oracle environment. Goal completion ends an oracle episode, so this environment is not identical to historical B2 training. Null-goal episodes have no shaping and preserve the unguided navigation task. Initial policies and all three stages are evaluated; the final stage additionally uses 300- and 1,000-action horizons. Intermediate checkpoints support recovery but are not all scheduled for evaluation.

The queue pins the protocol, source files, runtime, foundation and dataset. Checkpoints include the model, optimizer, learner RNG and per-worker sampler state. Resuming starts fresh emulator episodes; it is not a bit-for-bit continuation. The four conditions are independent of L0–L5. The queue runs one oracle condition at a time and leaves existing experiments alone.

## States, goals and measurements

Five emulator snapshots derived from one Viridian save have been replay-validated against all three navigation destinations: Pokémon Center, Pallet and Poké Mart. Three snapshots are used for training; two positions are held out. Center and Pallet are sampled as training goals and have conflicting shortest first actions; Mart is reserved as a held-out goal. These snapshots share save history and nearby geography, so they do not establish generalization across independent game histories or regions. Real emulator replay checked every edge of the verified paths, not merely the map labels.

For each held-out state, the evaluator runs Center, Pallet, Mart and a null goal with the same policy and initial observation. Each goal has one deterministic and five matched stochastic action-seed rollouts. The action-level output records all counterfactual action distributions, policy entropy, pairwise Jensen–Shannon divergence in nats, trajectories, graph distances to each destination, battle information, goal completion and visited destinations. Identical initial observation hashes are checked across goals. Battle handoff `ended` is not evidence of a verified victory.

The acceptance question is whether goals reliably and appropriately alter behavior with policy parameters and emulator state held fixed, including improvements over null-goal behavior and consistency across independent training seeds. A change in probabilities alone, or arrival at a place already preferred under the null goal, does not establish that behavior. These held-out positions and action seeds are limited evidence and should be supplemented with independent states before broad claims.

## Potential shaping

The directed graph is assembled from verified real-emulator transitions. For known graph distance d, the potential is 1/(1+d); unknown graph locations and null goals have potential zero. The independently configurable shaping increment is coefficient × (0.997 × next potential − current potential). True termination uses zero next potential; time-limit truncation retains the observed next potential for bootstrapping. Goal changes reset the goal context without a separate bonus, and invalid or graph-unknown destination requests are rejected. A missing graph path is unknown, not proof that a destination is unreachable. Dynamic game state and incomplete graph coverage can affect the quality of the distances and are recorded.

Potential shaping is not itself a success reward: under the usual assumptions its discounted terms telescope, and it need not cause a policy to prefer reaching the requested goal. The controlled experiment tests what actually happens rather than assuming it will create goal-directed behavior.

## Baseline and retrieval results

The earlier initial-policy held-out diagnostic evaluated 48 episodes and observed identical initial Center versus Pallet action distributions and no goal completions within 120 actions. The earlier scratch pilot is exploratory; its first-episode sampler did not guarantee a null episode. The corrected v2 control explicitly includes null episodes, successfully trained to 16,384 transitions, and resumed in a new process to 102,400 transitions. This verifies recovery mechanics, not the goal-conditioning acceptance criterion.

An independent seven-query navigation retrieval development set compared existing top-4, existing multi-query, and the new opt-in metadata filter. Hit Rate@4 was respectively 2/7, 3/7 and 2/7; MRR was approximately 0.286, 0.357 and 0.286. Labels are small and non-exhaustive, so these are diagnostic results, not evidence of a superior retriever. The filter can omit useful combat knowledge and does not replace either existing method. Raw results are in `pokemon_rag/data/navigation-metadata-evaluation-20261202.json`.

## Operations

From the repository root:

```bash
.venv/bin/python -m pokemon_game.oracle_investigation_suite_v2 status \
  --root pokemon_game/data/oracle-investigation-v2

cat pokemon_game/data/oracle-investigation-v2/queue-status.json

journalctl --user -u pokemon-oracle-investigation-20261202.service -f

tail -f pokemon_game/data/oracle-investigation-v2/logs/O1-seed0.log
```

Substitute the active run name from the status command in the last command. Each run directory holds `progress.jsonl`, checkpoints, and `evaluation-*` summaries and step records. An incomplete evaluation or incompatible source stops the queue for inspection rather than silently mixing results. Restore the pinned sources and investigate incomplete artifacts before restarting. The systemd service is thermally supervised and limited to CPUs 16–31; it does not promise a particular temperature or throughput.
