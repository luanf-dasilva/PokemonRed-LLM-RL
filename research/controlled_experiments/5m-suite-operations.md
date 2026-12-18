# Five-million-transition controlled suite

Suite: `pokemon_game/data/controlled-5m-20261130`. The queue executes G0, B0–B7, and the exploratory persistent-spatial S condition for seeds 0, 1, and 2, in that order for each seed. Every run is assigned 5,001,216 transitions (5 million rounded up to a full 4,096-transition rollout), with eight emulator workers and a 5,000-action episode limit. Up to six conditions run concurrently, with policy training on CUDA and emulator workers sharing CPU cores 16–31 under one thermal supervisor. Earlier segments ran on CPU; see the device revision below. G0 uses the pinned original upstream environment with the matched start, episode length, and PPO schedule; it is not a reproduction of every original training setting. S uses pretrained initialization, wild battle handoff and XP rewards, and replaces hash novelty with spatial novelty; scripted displacement remains a limitation.

Run the following commands from the repository root.

## Status and logs

```bash
.venv/bin/python -m pokemon_game.experiment_suite_5m status \
  --root pokemon_game/data/controlled-5m-20261130 --watch 10
```

The registry is `pokemon_game/data/controlled-5m-20261130/registry.json`; individual logs are `logs/G0-seed-0.log`, `logs/B0-seed-0.log`, etc. For example:

```bash
tail -f pokemon_game/data/controlled-5m-20261130/logs/G0-seed-0.log
.venv/bin/tensorboard --logdir pokemon_game/data/controlled-5m-20261130/runs
```

Training outputs, checkpoint manifests, and evaluations are stored separately under each run in `runs/`. The full scorecard is evaluated initially, at 102,400 transitions, approximately every 1,024,000 transitions, and at the end of each requested stage. It uses three validated saves, deterministic and five stochastic seeds, and horizons of 300 and 1,000 actions. These evaluation actions are additional to the training budgets. The independent experimental guidance and trainer-battle conditions are listed as blocked in the registry; they are not running.

## Resume an interrupted queue

Inspect the status and the last run's log first. If it failed, address the failure before restarting. Each run's last complete checkpoint is automatically selected and verified; incomplete checkpoint or evaluation directories require inspection instead of automatic deletion. Use a terminal to run:

```bash
SUITE="$PWD/pokemon_game/data/controlled-5m-20261130"
cd "$SUITE/source"
taskset -c 16-31 /home/lderahdo/ai-workspace/benchmark/PokemonRedExperiments/.venv/bin/python -u \
  /home/lderahdo/sys-adm/monitors/amonitor/thermal_supervisor.py \
  --log "$SUITE/thermal.jsonl" --cpus 16 --hot 98 --cool 90 \
  --stable-seconds 3 --on-seconds 300 --off-seconds 1 --temperature-only -- \
  /home/lderahdo/ai-workspace/benchmark/PokemonRedExperiments/.venv/bin/python -u \
  -m pokemon_game.experiment_suite_5m run --root "$SUITE"
```

The supervisor pauses work at 98°C until the package has cooled to 90°C for three seconds; sampled readings cannot guarantee an absolute temperature ceiling. The queue verifies its frozen source, dependencies, experiment specifications, and power settings before running each condition.

## Continue to 50 million

After the queue has stopped or completed, select any 5M-completed run for continuation. For example, from the repository root:

```bash
.venv/bin/python -m pokemon_game.experiment_suite_5m extend \
  --root pokemon_game/data/controlled-5m-20261130 \
  --target 50000000 --runs B0-seed-0
```

Omit `--runs ...` to select all runs after they have completed 5M. This only prepares the continuation; launch the queue with the supervisor command above. The new total target is 50,003,968 transitions, rounded to a full rollout.

A continuation restores the policy, PPO optimizer, learner random states, adaptive snapshot archive, teacher optimizer where used, and spatial worker counts for S. Emulator workers, worker random states and episode histories restart, so it is not a bitwise continuation of the exact original trajectory. Preserve the suite directory and its frozen source and input copies when moving or archiving it.

## Evaluator and scheduling revision

The first G0 run stopped at 102,400 transitions because the evaluator read an incompletely initialized starter party slot. The repaired v4.1 evaluator records its HP and XP as unknown until initialized. Both G0 initial and 102,400-transition scorecards were re-evaluated, each with all 36 episodes. Previous evaluator files and scorecards are preserved in `evaluator-v41-review/previous/`, with hashes and the scheduling change recorded in `evaluator-v41-review/revision.json` and `registry.json`.

At the user's request, the queue now runs up to two conditions at once on shared CPU cores 16–31. The first 102,400 G0 transitions ran alone on cores 24–27; wall-time and throughput for that segment are not directly comparable to the parallel regime.

The queue was restarted at the user's request on December 1 to increase concurrency from two to three. B3 resumed at 4,915,200 transitions and B4 at 3,379,200; their discarded post-checkpoint progress and the scheduler version are recorded under `concurrency-3-revision-*` and in the registry scheduling history. Progress logs retain the superseded pre-restart records.

The queue was restarted at the user's request to trial four concurrent runs. The three resumed checkpoint boundaries and discarded post-checkpoint transitions are recorded under `concurrency-4-revision-*` and in the registry scheduling history. Thermal thresholds and CPU affinity were not changed.

On December 1 the user requested relaxed thermal limits. The supervisor now pauses at 98°C and resumes at or below 90°C after three stable seconds; the scheduled duty cycle is 300 seconds on and one second off. Sensor errors pause the supervised process group. The restart, prior settings, source hashes, and discarded post-checkpoint transitions are recorded in `thermal-relax-revision-*` and the registry scheduling history.

At the user's request the queue was restarted to run up to five concurrent experiments. Checkpoint boundaries and discarded post-checkpoint transitions are recorded under `concurrency-5-revision-*` and in the registry scheduling history. CPU affinity and thermal settings remain unchanged.

After the December 1 power outage, the queue was restarted at the user's request with up to six concurrent runs. The affected checkpoint hashes, observed discarded transitions, source changes, and incomplete B7 final evaluation are preserved in `power-outage-recovery-*`. B7's complete 5M checkpoint is evaluated again without additional training. The balanced power profile and previous thermal settings were restored. All interrupted workers and episodes restart.

The user subsequently requested GPU training. The queue was restarted from validated checkpoints using a CUDA execution-device override while preserving the original specification and checkpoint identities. `gpu-switch-revision-*` records the source hashes, checkpoint boundaries and discarded work. Completed runs and earlier segments used CPU; later segments use GPU, so device-dependent timing and trajectories are not directly matched across the suite. Emulator workers remain on CPU and evaluation remains on its existing device. A CUDA request fails if CUDA is unavailable.
