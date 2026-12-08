# Pokémon reinforcement learning (`pokemon_rl`)

This package contains the project's PPO experiments, game-state and battle
interfaces, executive guidance, evaluation, and operational tools. It shares
the emulator environment in [`../v2/`](../v2/) and the knowledge system in
[`../pokemon_rag/`](../pokemon_rag/).

The flat collection includes both current entry points and older, versioned
experiments. A version suffix identifies an implementation; it does **not**
mean it is interchangeable with another version or is the one a checkpoint
used. Follow the experiment's recorded protocol when reproducing or resuming it.

The former package path, `pokemon_game`, is a compatibility symlink to this
directory. Existing imports and stored experiment paths still use that name;
keep the symlink with the package when copying or committing the project.

## Run an experiment

Use [`experiments.py`](experiments.py) as the common entry point for G0,
B1–B7 and L0–L5. B0 remains in the historical matrix and its existing data,
but is no longer selectable for new runs. The launcher freezes the required
inputs and records the chosen seed, device and transition target. For
example, from the repository root:

```bash
.venv/bin/python -m pokemon_rl.experiments start \
  --condition L5 --seed 0 --transitions 100000 --device cuda \
  --reward g0 --initialization scratch \
  --workers 4 --rollout-steps 256 \
  --output pokemon_rl/data/experiments/l5-seed0-100k
```

Replace `L5` with `G0` or any condition from `L0`–`L5` or `B1`–`B7`.
Run `.venv/bin/python -m pokemon_rl.experiments conditions` to see what each
condition enables; add `--json` for machine-readable output.
For an L condition, `--reward g0 --initialization scratch` selects the frozen
G0 reward and start state, while retaining the wild-battle handoff and a random
initial policy. Scratch runs accept any seed from 0 through 2^32−1; pretrained
and B/G runs require a matching checkpoint or configuration in the source suite.
Omit these options to use the original guidance configuration.
`--workers` and `--rollout-steps` configure guidance PPO; by default they are
8 and 512. `--batch-size` can override the automatically chosen minibatch size,
and must divide the total rollout. `--checkpoint-every` configures the
L-condition checkpoint interval, which must be a multiple of the rollout size;
the default is four rollouts. G0/B runs retain their frozen settings.
`--guidance-suite` and
`--baseline-suite` select alternative frozen source suites when available.
Targets round up to a full rollout: workers multiplied by rollout steps. The
default thermal supervisor uses eight CPU cores, pauses at 98°C, and resumes
below 90°C; `--cpus`, `--hot` and
`--cool` can be set explicitly. Keep these settings matched across runs when
comparing throughput. The command runs in the foreground and saves output to
the experiment's `run.log`.

To inspect or resume the same experiment:

```bash
.venv/bin/python -m pokemon_rl.experiments status --output pokemon_rl/data/experiments/l5-seed0-100k
.venv/bin/python -m pokemon_rl.experiments run --output pokemon_rl/data/experiments/l5-seed0-100k
```

Resume restores the latest complete checkpoint; emulator episodes restart.
For L conditions, `evaluate --output ... --checkpoint initial` or
`--checkpoint latest` runs a held-out goal/null policy evaluation. This checks
policy behavior, not the executive's decisions. Use `--states`,
`--stochastic-seeds`, `--horizon` and `--evaluation-output` to configure a
particular evaluation; omit them to retain the original defaults. B runs perform their existing
initial and final scorecard evaluations. Preparation alone is available through
`prepare` with the same selection arguments as `start`. Use `--help` for all
options. Existing frozen experiments, including the running L5, are not changed.
Their snapshot copies retain their original filenames. In the working package,
older 5M module paths are compatibility links for historical commands; the
reusable implementations are [`ppo_training.py`](ppo_training.py) and
[`experiment_registry.py`](experiment_registry.py).

## Watch an experiment

Use the same interactive command for a prepared G0 or L0–L5 experiment. It
validates the experiment and its latest checkpoint and uses the experiment's
frozen environment. For example:

```bash
.venv/bin/python -m pokemon_rl.interactive --experiment pokemon_rl/data/g0-reward-comparison-20261205/G0-seed0
.venv/bin/python -m pokemon_rl.interactive --experiment pokemon_rl/data/g0-reward-comparison-20261205/L5-seed0
```

Use `--checkpoint` to select a checkpoint directory, `--start-state` to select
a save, `--speed` to change display speed, `--seed` for action sampling, and
`--deterministic` for the highest-probability actions. Guidance experiments
use their configured executive and knowledge; `--null-goal` disables the
executive for that viewing session. `--validate-only` checks the frozen inputs
without opening a window. Viewing uses a separate session and does not change
the training run. Older resilient L2 continuations and B1–B7 experiments are
not yet supported by this entry point; the legacy L2 viewer remains available.

## Where to start

| Task | Entry point | Supporting files |
| --- | --- | --- |
| Historical B0–B7 PPO suite | [`historical_suite.py`](historical_suite.py) | [`controlled_matrix.py`](controlled_matrix.py), [`curriculum_experiment.py`](curriculum_experiment.py), [`experiment_registry.py`](experiment_registry.py) |
| Watch a G0 or L0–L5 experiment | [`interactive.py`](interactive.py) | Uses the selected experiment's frozen source and checkpoint |
| L0–L5 guidance smoke suite | [`l_guidance_suite_v2.py`](l_guidance_suite_v2.py) | [`l_guidance_runner_v2.py`](l_guidance_runner_v2.py), [`executive_goals.py`](executive_goals.py) |
| L2 resilient continuation | [`l2_resilient_continuation_v1.py`](l2_resilient_continuation_v1.py) | [`resilient_executive_v1.py`](resilient_executive_v1.py), [`persistent_world_v1.py`](persistent_world_v1.py), [`battle_recovery_handoff_v1.py`](battle_recovery_handoff_v1.py) |
| View the L2 policy | [`run_l2_interactive_v1.py`](run_l2_interactive_v1.py) | Uses the L2 executive, battle recovery, and a pinned checkpoint |
| Monitor L2 | [`experiment_status.py`](experiment_status.py) | Read-only report; see the [monitoring guide](../research/controlled_experiments/monitoring.md) |
| Evaluate fixed-start milestones | [`milestone_evaluation_v1.py`](milestone_evaluation_v1.py) | [`milestone_analysis_v1.py`](milestone_analysis_v1.py), [`milestone_executive_v1.py`](milestone_executive_v1.py), [`trainer_verification_v1.py`](trainer_verification_v1.py) |

See the [controlled experiment records](../research/controlled_experiments/)
for condition definitions, evaluation limitations, and operating procedures.
The L0–L5 smoke suite is a staged integration investigation; it should not be
described as a completed, matched 5M comparison.

## Code by responsibility

- **Environment and state:** [`emulator_simulator.py`](emulator_simulator.py),
  [`state_encoder.py`](state_encoder.py), and the emulator environment in
  [`../v2/red_gym_env_v2.py`](../v2/red_gym_env_v2.py).
- **PPO training and rewards:** [`curriculum_experiment.py`](curriculum_experiment.py),
  [`adaptive_curriculum.py`](adaptive_curriculum.py),
  [`reward_features.py`](reward_features.py), and
  [`demonstrations/teacher_training.py`](demonstrations/teacher_training.py).
  The matrix defines which features each B condition uses.
- **Guidance:** [`executive_goals.py`](executive_goals.py),
  [`heuristic_executive.py`](heuristic_executive.py),
  [`strict_goal_executive_v1.py`](strict_goal_executive_v1.py), and
  [`resilient_executive_v1.py`](resilient_executive_v1.py). The RAG and memory
  implementations live in [`../pokemon_rag/`](../pokemon_rag/).
- **Battles:** [`battle_handoff.py`](battle_handoff.py),
  [`battle_recovery_handoff_v1.py`](battle_recovery_handoff_v1.py),
  [`strategic_battle_v1.py`](strategic_battle_v1.py), and
  [`trainer_verification_v1.py`](trainer_verification_v1.py). A battle ending
  is not by itself evidence of a victory.
- **Evaluation and reporting:** [`common_scorecard_v4.py`](common_scorecard_v4.py),
  [`controlled_milestones.py`](controlled_milestones.py),
  [`milestone_analysis_v1.py`](milestone_analysis_v1.py), and
  [`experiment_status.py`](experiment_status.py).
- **Separate investigations:** `oracle_*`, `tile_goal_*`, `exploration_*`,
  `spatial_*`, and `visual_novelty*` are experimental tracks. Their presence
  does not mean they are enabled in the B0–B7 or L0–L5 definitions.
- **Run artifacts:** [`data/`](data/) holds local checkpoints, logs, snapshots,
  and evaluations. It is ignored by Git and is not a source directory. Keep
  experiment protocols and their data together when backing up or moving them.

## Read-only status commands

From the repository root:

```bash
# The B0–B7 / G0 5M suite registry
.venv/bin/python -m pokemon_rl.historical_suite status \
  --root pokemon_rl/data/controlled-5m-20261130

# L0–L5 integration suite
.venv/bin/python -m pokemon_rl.l_guidance_suite_v2 status \
  --root pokemon_rl/data/l-guidance-smoke-v2-20261202

# L2 continuation: rollout, checkpoint, and optional service state
.venv/bin/python -m pokemon_rl.experiment_status \
  pokemon_rl/data/l2-resilient-50m-32w-cuda-20261203 \
  --service pokemon-l2-resilient-50m-32w-cuda-20261203.service
```

The L2 monitor distinguishes the last completed rollout from the last complete
checkpoint and from the status recorded at restart. Per-segment counters reset
after a restart. The service check may be unavailable without access to the user
systemd bus.

## Why the files remain at these paths

Existing run protocols pin source paths and hashes, and checkpoint continuation
verifies them. The compatibility symlink preserves those original paths after
the rename; changing module contents can still prevent an experiment from
resuming. Introduce changes to frozen runners as separately versioned code and
protocols.
