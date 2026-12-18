# L2 50M continuation with trainer battles and recovery

This exploratory run replaces the previous L2 service; the previous run and its checkpoints remain intact. The new run loads the old 327,680-transition checkpoint and targets 50,003,968 L2 transitions. The parent model was initialized from the 5,001,216-transition B2 checkpoint. The old run had last logged 442,368, so the 114,688 logged transitions after its last checkpoint were not restored.

The new protocol uses 32 workers, 512 steps per worker, CUDA PPO, the same local Qwen executive, natural wild/trainer battle handoff, blackout recovery, and per-worker game snapshots across qualifying episode resets. It restores the previous PPO optimizer, learner RNG and 32 worker sampler RNGs; emulator episodes start afresh when switching versions. Later checkpoints include qualifying per-worker world snapshots. Resets still reset episode reward and exploration history, and the snapshot's battle-flag/party checks do not prove every game script is safe. This is a changed experimental environment; results must not be presented as an uninterrupted controlled comparison with the parent.

For throughput, identical state-and-trigger requests may reuse an accepted deterministic Qwen response from a bounded in-memory cache. Failures are not cached. Cache hits are explicitly marked in `traces/worker-*.jsonl`. Compact battle outcomes are logged; turn-by-turn battle records are not enabled during the long run. The trainer still only supports ordinary one-player-Pokémon menus, and the existing heuristic does not guarantee a trainer win. Unverified battle exits are not victories.

The CPU supervisor permits all logical CPUs with a 98°C pause and 90°C resume, and otherwise uses a 3,600-second on / 1-second off cycle. It logs throttle counts but does not pause merely for a counter increase. Other running processes, thermal behavior, battles and LLM latency affect throughput. The 32-worker rollout is 16,384 transitions; the first log entry has timing only, with PPO training metrics on subsequent entries. A first-rollout FPS is not a controlled performance comparison.

From the repository root:

```bash
tail -f pokemon_game/data/l2-recovery-50m-32w-cuda-20261202/run.log
tail -f pokemon_game/data/l2-recovery-50m-32w-cuda-20261202/progress.jsonl
tail -f pokemon_game/data/l2-recovery-50m-32w-cuda-20261202/battles.jsonl
tail -f pokemon_game/data/l2-recovery-50m-32w-cuda-20261202/thermal.jsonl
systemctl --user status pokemon-l2-recovery-50m-32w-cuda-20261202.service
```

`status.json` reports the starting or completed checkpoint, not a live transition counter. `progress.jsonl` has completed rollouts, while `checkpoints/` contains resumable snapshots every 163,840 transitions. Starting a separate continuation requires validating the newest checkpoint and preserving the source/protocol identity. The old service reports exit code 130 from the requested stop; this is not evidence of a training crash.
