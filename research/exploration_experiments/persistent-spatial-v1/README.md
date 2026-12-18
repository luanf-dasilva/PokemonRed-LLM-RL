# Persistent spatial exploration: opt-in experiment

This is a separate implementation and runner. It does not modify B0–B7, the frozen E0–E5 exploration matrix, existing reward wrappers or running jobs. A later, separate 64-transition PPO smoke and checkpoint restore are recorded below; neither is a performance experiment. Visual novelty is disabled. The wrapper leaves the observation and action spaces unchanged; a real four-worker test successfully loaded the existing `poke_125829120_steps.zip` policy weights into the new environment.

## Reward and memory rules

Physical identity is `(map_id, x, y)`. Global coordinates from `v2/map_data.json` are logged in `locations.jsonl` only and can overlap between floors or maps. Each worker has three separate stores:

1. **Episode memory** gates tile, map and edge discoveries to at most once per episode, with independent budgets. The starting tile and map are marked seen without reward.
2. **Worker-persistent memory** counts each eligible first occurrence in an episode across resets. It is local to that worker, not synchronized across workers. Both endpoints count as already known if found in this memory, current-episode memory, or inherited lineage *before* the traversal.
3. **Snapshot lineage** holds ancestry-specific tiles, maps and undirected edges. An adaptive snapshot is published with lineage containing the SHA-256 of the actual emulator snapshot bytes, plus a checksum of the lineage. A missing, malformed or mismatched snapshot or lineage falls back to the initial save.

Precedence for a qualifying discovery is: episode gate first; increment that worker's count for a first occurrence; suppress the reward if inherited in snapshot lineage; otherwise apply `coefficient / (previous_worker_count + 1) ** exponent`; finally apply the remaining component budget. Inherited first occurrences still increment worker counts. Repeats within an episode do not. Counts continue to record discoveries after budgets are exhausted. For an edge, the conditional known-endpoints rule must also pass; a new edge to a new tile is recorded and counted but receives no edge reward, including when reversed later in that episode. Default coefficients are tile 0.01, map 0.25, edge 0.005; budgets are 1.25, 0.50 and 0.25. The configuration supports decay exponents 0.5, 0.75 and 1.0.

Edges are undirected pairs of observed endpoints. The wrapper records observed non-rewardable displacements too, but a policy step can contain multiple emulator frames, a battle or a warp: intermediate tile-by-tile paths cannot be recovered from endpoint observations. An edge across an unobserved battle cannot be inferred. Cycles are detected from consecutive qualified movement observations, including cross-map cycles. Cycle closures can overlap; their reported reward is the spatial reward for the last cycle, not a claim that the agent was trapped.

A directional input with both endpoints in the overworld is used as a movement proxy. Battle handoffs, stationary actions, non-directional displacement and an explicit `info['scripted_displacement']` marker are excluded. **The existing environment does not automatically supply that script marker.** A naturally scripted movement that coincides with directional input may therefore still be rewarded. The tests inject script-like displacements and the marker into a real emulator, but do not establish detection of all natural game scripts. Validate a native game-script signal before treating results as a clean scripted-movement experiment.

## Checkpoint and restart

At a rollout start after the previous PPO update, and at the end of training, the new runner writes a new checkpoint directory atomically. It contains the PPO model/optimizer, a checksummed memory export for each worker, and the currently published adaptive snapshot archive and lineage. The manifest hashes every included file and pins the worker count, roles by index, config, source files, dependencies, ROM and starting save. Restore checks identities and hashes, restores worker counts before reset, loads the PPO model, and restores the snapshot archive. Changing worker count, seed, episode length, spatial config, device, key source files, dependencies, ROM or initial save rejects the restore.

**This is not an exact process continuation:** emulator episodes, RNG streams, episode memory and any partially collected PPO rollout are not restored. Workers start new episodes, selecting initial or restored adaptive snapshots by their roles. Snapshot ancestry follows the snapshot, and each worker's persistent counts follow its worker index. Checkpoints are written after completed PPO updates; unsaved work after a checkpoint is not recoverable on a process or machine failure.

`spatial_metrics.jsonl` records worker cumulative reward/loss counters and the exact union of observed tiles, maps and edges. `locations.jsonl` records first observed local and projected positions per worker. `cycles.jsonl` contains individual cycle closures. Archive ranking uses inner environment/battle-wrapper reward before the new spatial bonuses, so different spatial bonuses do not directly rank snapshot candidates. This does not make the full training conditions a controlled comparison.

## Verification and overhead

`tests/test_persistent_spatial.py` covers count decay for all exponents, independent budgets, conditional edges using persistent knowledge, explicit script markers, corrupted memory and lineage, and a separate-process worker count restart. Real PyBoy checks cover movement, map transition, battle handoff, snapshot hash binding and adaptive restore. A four-worker forkserver test saved and reloaded a real PPO model and worker counts without performing PPO training. Script cases use injected memory/markers; they are not a naturally occurring in-game script test. Existing V2 and V3 reward tests also pass.

A short, sequential single-worker CPU benchmark used 10 real-emulator episodes and 160 transitions per condition, with Python `tracemalloc` enabled. [Final results](benchmark-v3.json): baseline 4.496 ms/transition, spatial 4.778 ms/transition (about 0.282 ms, or 6.3%, more in this sample); traced peak Python memory 508,238 vs 518,435 bytes; whole-process peak RSS 122,252 vs 122,308 KiB. The worker-memory export was 2,051 bytes for this short repeated route. These numbers are noisy, omit PPO and battles, and do not predict 32-worker overhead or long-run count growth. The earlier benchmark files are superseded.

## Prepared launch

Run from the repository root **only when ready to start a new experiment**:

```bash
.venv/bin/python -m pokemon_game.spatial_experiment_v4 \
  --output pokemon_game/data/persistent-spatial-v1-seed0 \
  --config configs/persistent_spatial_v1.yaml \
  --start-state pokemon_game/data/cache-benchmark-20261127/pallet-post-starter.state \
  --initialize v2/runs/poke_125829120_steps.zip \
  --workers 8 --n-steps 512 --batch-size 512 --rollouts 245 \
  --max-steps 300 --checkpoint-every 25 --seed 0 --device cuda
```

This uses 1,003,520 total transitions and a separate output directory. CUDA is required by that command; use `--device cpu` for a CPU run. The pretrained model supplies initial policy weights only; it does not enable teacher imitation. The original coordinate exploration reward and visual reward are disabled. The wild battle controller is enabled; unsupported battles may truncate episodes.

To resume a completed checkpoint, choose a **new** output directory, replace `--initialize` with `--resume <checkpoint-directory>`, and retain all identity settings including device and the same total rollout target. For example, resume `.../checkpoint-000025` with `--rollouts 245`; this requests the remaining 220 rollouts. Do not restart the prior paused runs with this command.

Run validation with:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR=/tmp/pokemon-mpl \
  .venv/bin/python -m unittest discover -s tests -p test_persistent_spatial.py -v
```

The forkserver part requires a host that permits Unix-domain multiprocessing sockets. Only the tiny PPO smoke described below has been performed; validate natural scripted movement before using this condition for a formal comparison.

## Subsequent tiny PPO integration smoke

The opt-in runner later completed two eight-step rollouts with four workers (64 transitions), saving both checkpoints and a real adaptive snapshot archive. A separate process restored `checkpoint-000001` at 32 transitions and completed the second rollout to 64 transitions. Tile, map and edge visitation counts matched for all four workers at restore. The [original smoke output](../../../pokemon_game/data/spatial-v4-smoke-20261130/) and [restored output](../../../pokemon_game/data/spatial-v4-smoke-resume-20261130/) were run under the 95°C thermal supervisor on CPUs 24–27. This validates the runner's basic PPO/checkpoint path, not its learning behavior or exact trajectory replay. Natural scripted-movement detection remains unresolved; do not treat the smoke as clearing that limitation.
