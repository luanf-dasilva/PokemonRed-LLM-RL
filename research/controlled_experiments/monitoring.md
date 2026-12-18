# Read-only training and evaluation reports

Run commands from the repository root. These commands read existing artifacts;
they do not launch, resume, stop, or change an experiment.

For the L2 resilient continuation:

```bash
.venv/bin/python -m pokemon_game.experiment_status \
  pokemon_game/data/l2-resilient-50m-32w-cuda-20261203 \
  --service pokemon-l2-resilient-50m-32w-cuda-20261203.service
```

The JSON output distinguishes the last complete rollout, the most recent
structurally complete checkpoint, the recorded restart status, and the service
state. The status file may still name the checkpoint used at the last restart;
it is not an up-to-date progress indicator. A service query can be unavailable
if the user systemd bus is not accessible. The last thermal event is a sample,
not proof that workers are currently running or paused. Rollout counters and
wall time are cumulative only since the most recent restart; do not sum rows.
Checkpoint structural checks do not verify file contents. Add
`--verify-checkpoint` to check SHA-256 hashes; this reads the checkpoint files
and may consume disk bandwidth while training. If newer checkpoints are skipped,
inspect their reported errors: the frozen runner selects the highest checkpoint
directory and may refuse to resume even when the report finds an older one.

To refresh periodically, wrap the same command with `watch -n 30`, or pipe its
JSON output to `jq`. The run's original logs remain available; this report
does not change logging or training behavior.

For the fixed-start milestone evaluation:

```bash
.venv/bin/python -m pokemon_game.milestone_analysis_v1 \
  --output pokemon_game/data/milestone-evaluation-v1b-20261203
```

The report matches episodes to the frozen state, condition, action mode and
seed matrix. An incomplete final JSONL record is ignored and prevents a complete
status. Duplicates, off-protocol episodes, inconsistent horizons and malformed
completed records produce errors. Partial runs may be unbalanced; compare
matched pairs only. Battle outcomes use the evaluation's verification rules,
and inherited achievements are not new milestones.

The training and evaluation runners and their pinned source files are kept
separate from these reporting helpers. Before changing a runner for a new
experiment, prepare a new version and protocol; do not edit sources pinned by a
running or resumable experiment.
