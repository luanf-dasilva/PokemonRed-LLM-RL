# Matched 20M / 5,000-action candidate

This candidate gives every training condition the same requested length:
8 workers, 512 actions per worker per rollout, 4,883 rollouts, and therefore
**20,000,768 world-policy transitions**. The maximum episode length is 5,000
world-policy actions; episodes can end earlier, including on battle handoff
failure, and an episode may cross rollout boundaries. The shared seed is 0,
the shared training save is the pinned post-starter Pallet save in
`states-v1.json`, and shared PPO settings are CPU, batch size 512, one epoch,
gamma 0.997, learning rate 0.0003 and entropy coefficient 0.01. Identical
random seeds do not guarantee identical trajectories.

The conditions are B0–B7 from the approved B matrix, the upstream E0 baseline,
and the exploration variants E1–E5. E0 uses a different environment, so it is
not a single-factor control for E1–E5. The B and E matrices and their
limitations remain in their original documents. The differences intended by
those matrices, including B5/B6 teacher initialization, are preserved. B4
and E1 have substantially overlapping behavior and are included because they
belong to different existing protocols; do not treat them as independent
replicates. None of these entries is a continuation of the stopped 47M teacher
run: it lacks the saved imitation optimizer sidecar and the existing runner
does not implement an exact resume. Adding such a warm start would be a
separate initialization condition and would not have the same prior training
history as a freshly initialized condition.

The B and E1–E5 commands schedule checkpoints and scorecards every 100
rollouts (409,600 transitions), plus initial and final scorecards. Short
scorecards use 300 actions on the three pinned starts in a common evaluation
environment. E0 checkpoints every 10 rollouts and has no integrated common
scorecard: evaluate its checkpoints separately at the same 100-rollout marks
and final checkpoint using `pokemon_game.controlled_scorecard` with the same
manifest and horizon, after checking compatibility in an emulator smoke test.
Native reward totals differ across conditions; compare fixed-environment
gameplay metrics and verified progression, not raw reward alone. Neither
initializing from a pretrained teacher nor matching nominal action counts
equalizes prior experience or battle-controller frames.

Render candidate commands without creating bundles or starting training:

```sh
.venv/bin/python -m pokemon_game.matched_comparison_plan \
  --output-root pokemon_game/data/matched-20m-5k-seed0
```

The E0 command only prepares a new frozen upstream bundle. It does not run it.
The B and E commands are actual trainer commands if executed; rendering them
does not execute them. All runs require new output paths. The E0 adapter's
protocol includes the matched save and rollout settings, while preserving the
upstream environment and its rewards. Checkpoint provenance, ROM and save
hashes must be validated before launch. The exploratory E1–E5 implementation
and upstream adapter still require real-emulator smoke testing and a frozen
source revision; the existing B-matrix launch gates also remain open. There is
no queue or thermal supervisor started by these commands. Apply the existing
95°C thermal restriction with a validated supervisor before any future run;
sampled temperature monitoring cannot prevent every transient overshoot.

Fourteen runs require **280,010,752 transitions** in total. At the earlier
teacher run's roughly 240 transitions/second, a purely illustrative serial
estimate is about 324 hours (13.5 days), excluding scorecards, checkpoints,
thermal pauses and contention. Throughput differs by condition, and parallel
execution does not guarantee a proportional speedup. Completion by December 4
is therefore not established and appears unlikely at that historical rate.
All conditions should be compared at the same completed transition counts if
the deadline arrives before all runs finish. One seed is exploratory, not
evidence of statistical reliability.

The original `ppo-matrix-v1.json` and existing runs are unchanged. Preparing
this candidate does not start, stop or alter any training process.
