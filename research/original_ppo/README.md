# Bounded upstream PPO run

The queued seed-0 run uses the unmodified v2 environment files exported from upstream commit `5fa47ef0575f35a22b1b50367b7f317bcf815747`, the original `init.state`, and the upstream reward calculation. It initializes a new policy, with no teacher, curriculum, battle controller, planner, or reward shaping. The [local launcher](baseline.py) is an adapter, not the original training script.

The adapter records necessary differences in the run's `protocol.json`: 8 instead of 64 workers, 1,003,520 transitions instead of the much larger upstream budget, CPU instead of automatic device selection, no online broadcast wrapper, explicit seed/checkpoints, and the locally installed dependencies. These differences affect throughput and potentially learning; the run is an upstream-environment baseline, not a byte-for-byte reproduction of the complete upstream training process.

The original queue waited for the existing teacher and its controlled smoke suite. On November 30 the user explicitly stopped the teacher, so the independent upstream run instead uses a recorded intentional-stop prerequisite. This does not mark the B0–B7 smoke suite as complete; the separate controlled matrix still needs its own smoke tests. Afterward a thermal supervisor waits for 60 seconds at or below 80°C, pauses at 85°C, and limits its process group to one CPU with a duty cycle. This is sampled monitoring, not a guarantee of an absolute peak temperature. It runs a 128-transition smoke first and launches the full run only if that succeeds. Both must have completion markers. The queue rechecks the frozen source, ROM, save, launcher, and dependency hashes/versions before each phase. A host restart or session termination may interrupt the queue; an incomplete run must not be mistaken for a completed experiment.

Paths for this specific run:

- Status: `pokemon_game/data/upstream-original-1m-seed0-20261130/status.json`
- Protocol and source hashes: `pokemon_game/data/upstream-original-1m-seed0-20261130/protocol.json`
- Logs: `smoke.log`, `run.log`, and the corresponding `*-thermal.jsonl` files in that directory, once each phase starts.
- Training progress and checkpoints: `run/progress.jsonl` and `run/ppo-rollout-*.zip`, once the full run starts.
- Completed model: `run/final_model.zip`, with `run/complete.json` as the completion marker.

A successful unit test of the queue is not evidence of gameplay progress; the emulator smoke and full run are still pending. The launcher does not produce the controlled common scorecard, so fixed-start evaluation of the final model is a separate step.

## 50-million-transition run

The 1M attempt was stopped by user request after the short smoke succeeded and its eight-worker trainer initialized; it did not finish a full rollout. The replacement from-scratch run is in `pokemon_game/data/upstream-original-50m-seed0-20261130/`. Its requested 50M budget rounds up to 50,012,160 transitions (2,442 rollouts of 8 × 2,560). It repeats its own smoke test and thermal gate. The `status.json` reports its stage and `run/heartbeat.json` reports progress every 1,024 transitions once training starts. Its logs, protocol, checkpoints and eventual final model are under that same directory. Single-CPU 20% duty-cycle supervision makes this a potentially very long run; do not project a completion time from the short smoke test.

## 32-worker CUDA run and reward reporting

The 8-worker CPU run was stopped at the user's request. Its replacement is the from-scratch `pokemon_game/data/upstream-original-50m-32w-cuda-seed0-20261130/` run: 32 emulator workers, explicitly requested CUDA with no CPU fallback, and a 50,053,120-transition budget (611 complete rollouts of 32 × 2,560). The environment and rewards are the pinned upstream versions. The emulators still use CPU; CUDA is for the PPO policy and optimization. The process group affinity was later adjusted to eight lower-frequency CPU cores. The existing supervisor still enforces a 20% duty cycle and an 85°C sampled pause; see the run’s guard-adjustments.jsonl for the recorded changes. Thus 32 workers do not imply 32 continuously available CPU cores.

The run saves `run/progress.jsonl` each rollout, including mean return per worker over the rollout, mean reward per transition, mean current partial episode return, completed episode count and mean completed-episode return, plus per-worker original environment reward components (`event`, `heal`, `badge`, `explore`, `stuck`) and agent statistics including map, coordinates, levels and badges. `run/episodes.jsonl` records each completed episode's return and final original environment statistics. Partial episode returns and rollout returns are distinct from completed episode returns. Because the original episode limit is 163,840 actions per worker, completed-episode metrics can remain unavailable for a long time. GPU training and PPO metrics are also logged to `run/tensorboard/` and stdout in `run.log`; the original upstream callback's exact charts and histograms are not reproduced. Returns are not directly comparable to groups with different rewards.

For a dashboard before the first full rollout, `python -m pokemon_game.ppo_live_progress <bundle>` publishes the existing heartbeat as separate `progress/*` TensorBoard scalars. This observer does not control training or invent reward values; the actual PPO return and reward-component charts remain unavailable until the first rollout completes. It exits on a terminal run status and may need to be restarted after a host or session restart.

## Checkpoint restart and throughput comparison

A restart was queued at the user's request after the active run produces its first scheduled checkpoint, `run/ppo-rollout-0010.zip` at 819,200 transitions. `upstream-original-50m-32w-cuda-resume1-20261130/restart-wait.json` records the handoff. The watcher verifies the archive, saved policy/optimizer entries, and PPO settings before stopping the original supervisor. It resumes with the same 32-worker CUDA settings, eight lower-frequency CPU cores, thermal thresholds and duty cycle. The resumed run has a separate output directory and TensorBoard path.

This is a checkpoint continuation, not exact process restoration. PPO policy weights, optimizer and cumulative transition count come from the saved checkpoint, but emulator and RNG states reset. The original checkpoint is saved after collecting a rollout and before its PPO optimization update, and the rollout buffer is not saved; consequently that collected rollout is not optimized during the continuation. Work after the checkpoint may also be discarded during shutdown. Logs must identify the restart and must not imply one uninterrupted trajectory.

The handoff writes `throughput-comparison.json` with the five-minute wall-clock rate before restart, and adds a five-minute rate after the resumed run starts. Windows can contain different proportions of PPO updates, episode resets and thermal pauses; these figures alone do not establish that restarting caused a speed change. Stable Baselines3's displayed `fps` is cumulative over each process lifetime and should not be directly compared across the restart.
