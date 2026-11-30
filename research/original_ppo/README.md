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
