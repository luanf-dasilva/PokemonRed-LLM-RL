# Pretrained-policy teacher for PPO

`curriculum_experiment --teacher-checkpoint PATH` enables imitation of a fixed
PPO checkpoint without human demonstration data. With `--teacher-initialize`,
the learner starts from the teacher's policy weights; its PPO optimizer and
training counters are new. Observation and action spaces must match exactly.
Add `--teacher-no-imitation` to initialize without periodic teacher updates.

The learner samples stochastic actions and collects its own on-policy
rollouts. After every configured number of completed PPO updates, the teacher
labels up to a configured number of observations sampled from the most recent
learner rollout, using deterministic actions. A separate Adam optimizer makes
one pass over those labels; no PPO update reuses a rollout after its policy
has been changed by imitation. The teacher is frozen and no human or recorded
demonstration is loaded. PPO's and the imitation optimizer's independent
momentum estimates are an experimental tradeoff.

The protocol records the teacher checkpoint SHA-256 and hyperparameters;
`teacher_updates.jsonl` logs sample counts, label distributions, agreement
before and after updates on the same complete sample, and loss. New guided
checkpoints save an adjacent `.teacher.pt` file with the imitation optimizer,
rollout and update counters, and teacher hash. PPO checkpoints exclude the
teacher and can be loaded as ordinary PPO policies. There is currently no
automatic loader for the sidecar, and emulator, worker and random states are
not restored, so this is not exact teacher-assisted training resumption.
Existing checkpoints made before this change have no sidecar.

The selected `poke_125829120_steps.zip` checkpoint previously reached
Viridian zero times in three deterministic 300-action trials from the same
post-starter Pallet save. It is therefore a source of policy guidance, not a
validated navigation expert. Accuracy on the learner's own sampled states is
not a measure of game progress. Evaluate the resulting policy on fixed starts
and compare it with a matched PPO-only control before claiming improvement.

## Fixed-save evaluation on 2026-11-28

The teacher and the existing combined student checkpoint after 400 rollouts
(1,638,400 autonomous transitions) were each evaluated for 300 deterministic
actions from the same three saves, with wild-battle handoff and the reward
features enabled. The policies were evaluated without a fixed navigation goal.

| Start | Teacher visited | Student visited |
| --- | --- | --- |
| Original save | Red's room only | Red's room only |
| Post-starter Pallet | Pallet only | Viridian City and its Pokémon Center |
| Oak's Lab | Oak's Lab only | Viridian City and its Pokémon Center |

On each of the latter two tests the student gained 155 battle XP and its
party level went from 6 to 8; no badges were gained. Four raw event-flag bits
were newly set in each, but these are not verified story completions. Both
starts lead to related trajectories, so they are not independent trials.
Each teacher run accounted for 7,200 action frames; the latter two student
runs each accounted for 7,200 action frames plus 14,720 battle-controller
frames. The reports contain hashes, visited maps and timing:
[teacher](teacher-fixed-save-evaluation.json) and
[student](student-rollout-400-fixed-save-evaluation.json).
The student started with the teacher weights and also used teacher imitation,
adaptive resets, battle handoff and additional rewards. This is evidence of
different behavior on these starts, not attribution to teacher guidance or
evidence of performance from the original save.

The optional adaptive reset curriculum, exploration and experience rewards,
and heuristic wild-battle handoff retain their documented limitations. In
particular, the heuristic does not switch Pokémon or train a battle policy.

## Comparison protocol

Run the following from the repository root when the machine is available.
The 245 rollouts of 8 workers x 512 steps correspond to 1,003,520 transitions
per condition. These commands run sequentially, consume substantial compute,
and fail rather than overwrite an existing output directory. Repeat the loop
for seeds 0, 1, and 2 as shown. All four conditions use the same start,
held-out saves, rewards, battle handoff, curriculum and PPO hyperparameters.

```bash
for seed in 0 1 2; do
  for condition in control transfer distillation combined; do
    extra=()
    case "$condition" in
      transfer) extra=(--teacher-checkpoint v2/runs/poke_125829120_steps.zip --teacher-initialize --teacher-no-imitation) ;;
      distillation) extra=(--teacher-checkpoint v2/runs/poke_125829120_steps.zip) ;;
      combined) extra=(--teacher-checkpoint v2/runs/poke_125829120_steps.zip --teacher-initialize) ;;
    esac
    .venv/bin/python -m pokemon_game.curriculum_experiment \
      --condition adaptive --battle-handoff --reward-features \
      --start-state pokemon_game/data/cache-benchmark-20261127/pallet-post-starter.state \
      --eval-state init.state --eval-state has_pokedex.state \
      --workers 8 --n-steps 512 --batch-size 512 --rollouts 245 \
      --max-steps 300 --eval-every 25 --checkpoint-every 25 --seed "$seed" \
      --output "pokemon_game/data/teacher-ablation-${condition}-seed${seed}" "${extra[@]}" || break 2
  done
done
```

Evaluate each final policy and the unmodified teacher with the same saves and
wrapper settings, replacing `CHECKPOINT` and choosing a new output path:

```bash
.venv/bin/python -m pokemon_game.evaluate_teacher \
  --checkpoint CHECKPOINT --teacher-checkpoint v2/runs/poke_125829120_steps.zip --start-state init.state \
  --start-state pokemon_game/data/cache-benchmark-20261127/pallet-post-starter.state \
  --start-state has_pokedex.state --battle-handoff --reward-features \
  --max-steps 300 --output pokemon_game/data/eval-CHOOSE-NEW-NAME
```

The evaluation records visited maps, a limited early-route milestone, raw
event-flag changes, levels, battle outcomes and battle experience, action and
battle-controller frames, and wall time. Raw event flags are not verified story
events; the milestone ordering does not cover the whole game. Frame accounting
excludes resets, evaluation setup, and training update computation. Per-rollout
training records separately count world-action and battle-controller frames.
Adaptive archives will diverge as policies learn; the common curriculum rule,
not the exact sampled starts, is controlled across conditions. Deterministic
single-rollout evaluations cannot establish a success rate.
When `--teacher-checkpoint` is supplied, action agreement is measured against
the teacher on all states visited by the evaluated policy, including the two
conditions that did not use teacher imitation during training.
