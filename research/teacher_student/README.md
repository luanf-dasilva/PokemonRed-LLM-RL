# Concurrent CUDA teacher–student run

`pokemon_game/data/teacher-student-50m-gpu-concurrent-20261130/` contains a frozen copy of candidate commit `d2f2df0` and an independent CUDA adapter. It trains a student initialized from `v2/runs/poke_125829120_steps.zip` and imitates that fixed teacher on learner states every five PPO rollouts. The CUDA adapter explicitly fails if CUDA is unavailable; the emulator workers still use CPU. PPO and imitation updates, GPU memory, fixed-start scorecards, checkpoints and TensorBoard data are recorded.

The requested 50M budget rounds to 50,003,968 transitions (8 workers × 512 steps × 12,208 rollouts). Adaptive starts, the reward package and wild-battle handoff are also enabled. This is an **exploratory concurrent** run: it uses CUDA while the B0–B7 matrix pins CPU, and runs beside the original PPO job. It must not be presented as controlled B6 evidence or as an isolated imitation comparison. Trainer battles are unsupported, and a battle handoff marked `ended` is not a verified victory.

Before the full run, the queue runs a 16,384-transition emulator smoke test on the same device and verifies teacher updates, PPO diagnostics, scorecards and saved models. It rechecks frozen source and input hashes, available RAM, free VRAM and disk. The two supervisors run separately on the same CPU package and GPU, so they can contend and may both pause for cooling; peak temperatures can exceed a sampled threshold between polls.

Run directory files:

- `status.json` records queue stage. During full training it can still read `initializing_train`; use the logs below for current progress. It changes to `complete` or `failed` when the process exits.
- `train.log` shows PPO tables, training returns, teacher agreement and scorecard events.
- `train/training.jsonl` records rollout counts, timesteps and cumulative frame metrics.
- `train/teacher_updates.jsonl` records imitation loss and agreement.
- `train/ppo_diagnostics.jsonl` records PPO losses, KL, clipping, update count and GPU memory after every PPO update.
- `train/scorecard.jsonl` contains initial, checkpoint and final evaluations on the three pinned starts.
- `train/tensorboard/` contains PPO scalar logs. Final and checkpoint `.zip` files are paired with `.teacher.pt` optimizer sidecars.

The first attempt's standard-library naming conflict and its logs are preserved under `attempt-01-launcher-name-conflict/`. The retry passed the emulator smoke before full training.
