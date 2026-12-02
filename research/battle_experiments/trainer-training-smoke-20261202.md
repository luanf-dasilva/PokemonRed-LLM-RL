# Trainer-handoff training smoke tests

These isolated GPU tests use the experimental trainer controller. They do not modify the frozen oracle or 5M suites and do not train the hand-coded battle controller. Both start from a copy of the O2 seed-0 checkpoint after 102,400 oracle transitions; that checkpoint was initialized from a B2 policy with 5M earlier transitions. Each ran one additional 512-transition PPO rollout with one worker and a null objective. Emulator and worker state restarted. They are pipeline checks, not independent performance comparisons.

| Test | Start | PPO transitions | Observed outcomes |
| --- | --- | ---: | --- |
| Encounter | Immediately before the captured Route 22 trainer battle | 512 | 512 trainer defeats, each on a one-transition episode |
| Overworld | Verified `train-03` state | 512 | Six episode endings: two trainer defeats and four wild-controller timeouts |

The encounter test repeatedly reloads the same snapshot and does not provide 512 independent battles. The original handoff's `unsupported_battle` event remains in the log as provenance; for these attempts the opt-in trainer wrapper continued from it and recorded the subsequent defeat.

The overworld test performed a deterministic, 120-action-limit evaluation from `heldout-08` before and after training. Both rollouts followed the same recorded trajectory: 59 actions, 58 distinct positions, ending truncated on Route 22. The evaluation record did not classify the cause of that truncation. The state is held out from this smoke test but shares a game-save lineage with the training state. One 512-transition update and one repeated rollout cannot establish learning or generalization.

Both models loaded the CUDA device and were saved separately. Reloading the outputs confirmed that the PPO update counter advanced from 25 to 26 and parameters differed from the source checkpoint. Thermal supervisors used the existing 98°C pause and 90°C resume thresholds. The smoke tests used CPU affinity 24–27, while emulator work continued on CPU.

Artifacts and commands from the repository root:

```bash
cat pokemon_game/data/trainer-battle-investigation-20261202/world-smoke-512-seed0/summary.json
tail -f pokemon_game/data/trainer-battle-investigation-20261202/world-smoke-512-seed0/progress.jsonl
```

Per-test directories contain a protocol with input and source hashes, training progress, trainer-battle decision records, a new model, and summary. The overworld test also contains full before/after trajectories. The handoff currently cannot win either natural captured battle; strategic combat, party and item workflows, more encounter types, independent states and verified battle outcomes remain open work.
