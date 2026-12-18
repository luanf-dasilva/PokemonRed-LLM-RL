# Common evaluation v4 and the prepared 100K screen

The [Experiment 0 record](experiment-0-pipeline-validation.md) preserves the earlier micro screen as pipeline validation and initial-policy behavior. It is not a performance ranking.

The new `pokemon_game.common_scorecard_v4` evaluates saved checkpoints in a separate, common local environment. It does not change training settings or the existing B0–B7 and E matrices. The default protocol runs each of the three validated fixed saves at horizons 300 and 1,000, with one deterministic episode and five stochastic action-sampling seeds (0–4) at each horizon. Each evaluation resets from the same pinned save. Python, NumPy, torch and the environment reset receive the seed; the emulator's in-game RNG is loaded from the save and is **not independently reseeded**. Results from different action seeds do not substitute for independent training runs.

The scorecard retains v3's event flags, conservative milestones, positions, battle frames, health and XP. It adds all seven action frequencies; mean/min/max policy entropy in nats; repeated tile and undirected edge entries; overlapping movement-cycle closures by length, including cross-map cycles; and explicit local-objective predicates with applicability and first-completion transition. Movement cycles use observed endpoints, exclude battle handoffs, and can include scripted movement. Stationary observations may reflect menus or dialogue. T13 is marked unavailable; starts for several other objectives have not yet been validated. A result of `null` means not applicable or unknown, not failure.

For the existing one-opponent wild handoff only, the scorecard calls a victory verified when the handoff ends in the overworld, a valid enemy record has zero HP, and identity-checked party experience increased during the handoff. Loss mode and explicit timeout/unsupported outcomes are also recorded; other endings remain unknown. A saved real wild-battle fixture met these conditions, and fail-closed tests cover missing or contradictory evidence. This does not verify trainer battles, unseen handoffs, or all possible endings. The victory evidence reflects the pinned game's [battle and experience logic](https://github.com/pret/pokered/blob/master/engine/battle/core.asm).

A real-emulator smoke of the evaluator used the existing B5 checkpoint, Oak's Lab, horizon 8, one deterministic and five stochastic seeds: [scorecard](../../pokemon_game/data/common-v4-smoke-b5-20261130-v2/scorecard.json). This checks the pipeline only; it does not replace the main 300/1,000-action evaluations. Nine scorecard tests passed, including seeded-repeat consistency, initial model capture, cycle detection and the real wild-battle fixture. The final evaluator adds source hashes to that smoke's equivalent behavior.

An additional [single-save horizon smoke](../../pokemon_game/data/common-v4-horizon-smoke-20261130.json) ran the B5 micro checkpoint deterministically from Oak's Lab for both requested horizons. It completed 300 actions in Pallet and 1,000 actions in Viridian City; the latter recorded three wild wins under the corroborated-evidence rule. This demonstrates that both horizon paths and the victory probe execute; one checkpoint and seed do not establish a success rate or comparative improvement. The highest intermittently sampled package temperatures were 68°C and 70°C, respectively.

## Prepared training screen

The selected budget is **102,400 transitions per run**, rounded from 100K to 25 complete 8-worker × 512-step rollouts. [The prepared plan](b-screen-100k-common-v4-v3.json) has B0–B7 × training seeds 0, 1 and 2: **24 runs and 2,457,600 total training transitions**. All existing B-condition definitions, PPO settings, 5,000-action maximum training episode, start save, wild battle behavior and reward package settings remain as in the frozen matched candidate. The plan saves an exact initial policy before any training and evaluates it and the final policy with v4. If a future budget spans additional 25-rollout intervals, the existing B runner saves the post-update checkpoint at the next rollout start. A 25-rollout screen itself provides only **two evaluation points**, 0 and 102,400; it cannot establish the shape of a learning curve. Extend a separately budgeted run for more points rather than presenting this as a full curve.

The plan also contains **three optional G0 runs** (another 307,200 transitions). A separate upstream instrumentation wrapper saves its initial policy and post-update interval policies. The upstream environment is a separate baseline, not a matched single-factor B control. Earlier Experiment 0 G0 did not save an initial checkpoint; its initial policy cannot be retrospectively asserted. Pretrained policies inherit substantial earlier training, which must be reported separately.

Two separately supervised 32-transition smokes verified the capture paths: [B0](../../pokemon_game/data/b0-initial-capture-smoke-20261130/) saved policies at 0 and 32 transitions, and [G0](../../pokemon_game/data/g0-initial-capture-smoke-20261130/) saved policies at 0 and after the 32-transition PPO update. The captured G0 initial model also passed a six-episode, 8-action common-evaluator smoke. These tiny checks do not establish model performance. The G0 smoke's generic bundle description mentions a 5,000-action episode limit, but its actual smoke protocol and execution used 8; the prepared 100K plan uses 5,000 as intended.

The default v4 evaluation is substantial: 36 episodes per checkpoint, or **1,728 episodes** for the initial and final checkpoints of the 24 B runs, excluding existing trainer-native evaluations. Optional G0 adds 216 more episodes. Evaluate the two horizons and stochastic seeds separately; do not collapse them into one nominal success rate. Measure training and evaluation time separately and avoid ranking reward curves from different reward functions.

## Scheduling and launch

The planned sequential scheduler requires CPUs 24–27 and the existing thermal supervisor with 95°C pause, 85°C resume threshold, 3-second stable period, 30-second on/1-second off duty cycle, and temperature-only throttle policy. It checks the parent supervisor's arguments and CPU affinity; records accessible platform profile, turbo, governor and energy-preference settings; and stops before the next phase if those settings or pinned source/input hashes change. This observes available power settings rather than changing them. Sensor failure causes the supervisor to pause until its gate permits work. Sampling cannot prevent transient overshoot, and different external workload can still affect comparisons. The Experiment 0 timing is not comparable because its affinity changed mid-run.

No 100K screen is started by preparing the plan. When explicitly ready to launch the 24 B runs, from the repository root:

```bash
taskset -c 24-27 env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python /home/lderahdo/sys-adm/monitors/amonitor/thermal_supervisor.py \
  --log pokemon_game/data/b-screen-100k-common-v4-thermal.jsonl \
  --cpus 4 --hot 95 --cool 85 --stable-seconds 3 --on-seconds 30 --off-seconds 1 --temperature-only -- \
  /home/lderahdo/ai-workspace/benchmark/PokemonRedExperiments/.venv/bin/python \
  -m pokemon_game.run_screening_plan_v4 \
  --plan research/controlled_experiments/b-screen-100k-common-v4-v3.json
```

Add `--include-g0` to the final scheduler command to include the optional upstream runs. The output root must be new. The scheduler records status and individual train/evaluation logs, runs conditions sequentially, and stops on command failure, source/input change or observed power-setting change. It has not been exercised through a full 100K training cycle. To revise the plan or its source, generate a new named plan and new output root; existing source hashes deliberately reject silent changes.

The persistent-spatial track is separate from B0–B7. A subsequent [64-transition spatial PPO and restart smoke](../exploration_experiments/persistent-spatial-v1/README.md) succeeded, including worker count restore and snapshot lineage. It is not a comparative result. Natural scripted-movement detection remains unverified, so the spatial condition is not included in this screen. Visual novelty remains an offline research track. The earlier paused training jobs were not resumed.
