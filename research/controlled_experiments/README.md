# Controlled Pokémon experiment preparation

Status: **approved B0–B7 design, launch checks in progress**. These definitions
were newly specified and explicitly approved on November 30; historical B0–B7
names alone did not establish them. Existing runs and the MeMo queue remain
exploratory and are not entries in the controlled matrix.

## Provenance and working tree

The reproducible historical training-code baseline is Git commit
`518707bedf3ab9a7020e0ea2852ff8fc94a4a82f` on `feature/rag`. An isolated
`git archive` of that exact commit passed 10 battle and memory tests using the
current local virtual environment. This verifies a clean source baseline; it
does **not** freeze the newly added scorecard, matrix generator or knowledge
comparison, which remain uncommitted in the shared working tree. Those files
need a reviewed clean candidate revision before controlled experiments.

At the start of this work, modified files were `pokemon_rag/memo_data.py`,
`pokemon_rag/memo_train.py`, `tests/test_memo.py`, and
`v2/run_pretrained_interactive.py`. Untracked work included `clawtron/`, MeMo
preparation, overfit and audit tools/results, the exploratory MeMo curriculum
and queue, recovery tools, and their tests. They were preserved. This work adds
the scorecard, proposed matrix, knowledge comparison and tests, and modifies
`pokemon_rag/memo.py` plus the already-modified memory tests for an explicit
untuned-model control. Nothing was silently committed.

The manager's `experiment-inventory-snapshot.json` is a November 28 point-in-time
record, not proof of current process status. Fresh checks on November 30 found:

| Exploratory run | Artifact at inspection | SHA-256 | Status at inspection |
|---|---|---|---|
| Original adaptive battle | `ppo-rollout-0850.zip` | `67ca70eb643b046db0cfdf033b2701f7ac5d18d23e829fbab6b52432a3273d79` | stopped earlier |
| Adaptive, reward features | `final_model.zip` | `3505109ca8b9420e65741e091518b43a6c86389ca6e5d69490b5c1d6aa230923` | completed at 50,003,968 transitions |
| Teacher-assisted | `ppo-rollout-11250.zip` | `49f0e5e1402d7a2d14e636a8c4bb90d2e5bc1e8f06f173c9b248f9ee7d659fbd` | active; checkpoint lags live log |

For the historical protocols, individual recorded file hashes match tracked
versions, not necessarily a single launch commit: the reward run's curriculum
runner hash matches `aff083784277`, and the teacher run's runner and teacher
training hashes match `a275da602287`. The older battle run's recorded curriculum
runner and battle handoff hashes did not match any reachable commit inspected;
its exact launch source is unresolved. Other shared recorded source hashes
match `518707bedf3a`. These observations do not establish clean whole-tree
provenance or justify matched comparisons. The checkpoint once described as
approximately five million transitions remains unclassified.

The teacher command observed in the process list used eight workers, teacher
initialization and periodic distillation, adaptive starts, battle handoff and
the reward package. Those changes are bundled; results cannot isolate imitation.
The active process's observed command was:

```sh
nice -n 10 .venv/bin/python -u -m pokemon_game.curriculum_experiment \
  --condition adaptive --battle-handoff --reward-features \
  --teacher-checkpoint v2/runs/poke_125829120_steps.zip --teacher-initialize \
  --teacher-interval 5 --teacher-samples 2048 --teacher-batch-size 512 \
  --teacher-learning-rate 0.00003 --checkpoint-every 50 \
  --output pokemon_game/data/curriculum-teacher-50m-seed0-20261128 \
  --start-state pokemon_game/data/cache-benchmark-20261127/pallet-post-starter.state \
  --eval-state has_pokedex.state --workers 8 --n-steps 512 --batch-size 512 \
  --rollouts 12208 --max-steps 300 --eval-every 50
```

Its shell redirected output to the correspondingly named `.log` file. This is a
process snapshot and may be stale; the original run commands for the other
experiments were not recovered in this audit.

The earlier MeMo queue now records `memory_rejected`; the completed memory
preparation did not pass its gate and gameplay training did not launch. Its
existing queue and results were left unchanged. The earlier 33-example memory
pilot is an unscored, visibly unreliable functional experiment.

At the November 30 inspection the host had 32 logical CPUs, load averages
3.03/2.41/2.67, 45 GiB available RAM, a sampled package temperature of 91°C,
and the teacher run was active. The separate earlier MeMo diagnostic logged
transient sampled temperatures up to 99°C despite its duty-cycle supervisor;
other jobs can heat the machine and sampled monitoring cannot prevent brief
overshoots. This is insufficient basis for dispatching another long run.

## Evaluation scorecard

`states-v1.json` pins the ROM and three starting saves, their hashes, expected
map and mode, and provenance limitations. The original save is Red's upstairs
room; `has_pokedex.state` is Oak's Lab; the derived benchmark artifact is
post-parcel Pallet. Each was loaded and remained in overworld mode after 60
no-input frames. That is a liveness check, not a proof of recoverability. The
two later saves both begin with a level-6 Squirtle and parcel/Pokédex flags;
their relationship is unknown, so they are not independent replicates.
Additional locations require separate validation and hashes before inclusion.

`pokemon_game.controlled_scorecard` checks the manifest and ROM hashes, then
records one deterministic episode per save with an explicit step limit. It
separates world-policy transitions, transitions begun in battle mode, base action
frames and controller frames; inherited versus final state; raw event-bit
changes; named RAM flags; badge bits; party XP snapshots; map visits; action
counts; error/truncation reasons; battle handoff outcomes; sampled resources and
temperature; and source/dependency hashes. Raw event bits are not automatically
story milestones. `pokemon-red-milestones-v1` uses pinned pret/pokered event
definitions and observed map transitions, recording inherited and newly achieved
progress separately. When prior map visitation cannot be determined from a
save, the scorecard records an observed visit and leaves historical/new credit
unknown. `ended` is never labeled a victory. A lost-battle
RAM mode is recorded as defeat evidence, not inferred from reward. A recorded
error makes frame accounting explicitly incomplete.

The milestone evidence was checked against pret/pokered revision
`1982c0c7c5fee5ce28c6e3406cca1f4dc6b2b9c7`, notably `scripts/OaksLab.asm`,
`scripts/ViridianMart.asm`, `scripts/PewterGym.asm`,
`constants/event_constants.asm` and `constants/ram_constants.asm`. M02, M03,
M05, M06, M07 and M11 use named event bits; M12 uses Boulder Badge ownership
bit 0. M01 and M04/M08/M09/M10 use observed house or map transitions. A missing
historical visit flag is not evidence that the save has never visited the map:
such `newly_achieved` values remain unknown. Inherited starter and delivered
parcel flags establish M01 and M04 respectively. Predicates validate event and
map IDs against the lookup table, and the runner validates the exact ROM hash.
Repeated-coordinate statistics are descriptive: dialogue and menus can also
leave the player still.

An exploratory 16-step real-emulator smoke test on all three pinned saves ran
successfully using an existing completed checkpoint, with 384 base frames per
episode and explicit episode-limit truncation. The training callback now writes
native and common-environment 300-action scorecards at each checkpoint and at
the initial and final policy. When both environments are identical, the common
row is explicitly marked as reusing the native episode. It validates the exact
save/ROM hashes before training. An eight-worker,
128-transition integration test exercised initial, checkpoint and final phases
before the common-environment callback extension; that extension has unit tests
but still needs an end-to-end smoke test.
Neither test is a controlled comparison. Detailed results from the existing
checkpoints are in `exploratory-results-20261130.md`.

## PPO screening proposal

`ppo-matrix-v1.json` specifies the approved B0–B7 conditions and intended contrasts. Each seed-0
screen uses 8 workers × 512 steps × 245 rollouts = **1,003,520 transitions**,
with checkpoints and evaluation every 25 rollouts. `controlled_matrix.py`
renders candidate commands and tests that each condition maps to supported
runner switches. The command generator does not launch jobs or bypass gates.
Each smoke run uses 16,384 transitions and 16-action scorecards; teacher-guided
smokes use an imitation interval of one rollout so the update path is exercised.
These changes apply only to smoke tests, not the screening protocol.
Seed 0 is exploratory. Predefined promising contrasts must be repeated with
matched seeds, identical saved states and a frozen environment before inference.

In particular B3 versus B4 is a **reward-package** comparison: enabling novelty
and XP features also disables baseline coordinate exploration. B4/B5 isolate
teacher initialization; B5/B6 isolate distillation given that initialization;
B4/B7 test distillation from scratch. Demonstration imitation and a trainer
battle controller are separate capability tracks. Changing trainer-battle
behavior requires a new environment version and rerunning affected baselines.

## Knowledge comparison

`knowledge-matrix-v1.json` records K0–K8 and the separate original and expanded
corpus tracks. `pokemon_rag.controlled_knowledge` prepares five paired conditions: executive
alone, top-4 RAG, multi-query RAG, untuned memory and trained memory. It uses
the same case state, objective and fixed per-state questions in the executive
prompt for all conditions, and asks those questions of both memory models. It
uses the same executive model; context and the memory-specific warning
necessarily differ. It records trial errors and abstentions in the denominator,
leaves factual and executability judgments for review, and labels memory IDs as
generated answers rather than source citations.

The new `UntunedMemoryModel` uses the same memory prompt and decoding as the
trained loader and refuses a checkpoint carrying a MeMo training manifest.
That absence alone does not establish provenance. The comparison requires a
locally pinned base model matching the trained manifest, matching training-data
hash, pinned executive digest, pinned index and embedding snapshot, and a case
review attesting independent review and training-overlap checks. Source files,
model files, tokenizer/index artifacts and timing boundaries are recorded.
No controlled knowledge trials have been run; independently reviewed held-out
cases, a verified embedding snapshot and model digest are still required.

## Launch blockers

1. Select and review a clean candidate revision containing the scorecard and
   runner integration; current uncommitted work is not one.
2. Verify the full B0–B7 pipeline with eight 16,384-transition smoke tests;
   pin source/dependencies, output destinations and restart rules.
3. Confirm training and evaluation saves, ROM, teacher artifact and all hashes
   in the target runtime; complete independent knowledge-case review separately.
4. Measure a resource/thermal policy against the still-active workload. The
   one-second supervisor cannot guarantee an absolute temperature ceiling while
   other jobs are active. Establish appropriate stop/resume behavior before a
   competing controlled job. Exact resume is not required: interrupted screen
   runs are incomplete and restart from zero under the same frozen protocol.
