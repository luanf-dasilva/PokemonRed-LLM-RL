# Report-level experiment framework

This is an inventory and planning layer over the existing, unchanged [B0–B7 matrix](../controlled_experiments/ppo-matrix-v1.json). It keeps the proposed G groups separate from the controlled conditions. The framework prints plans; it never starts, schedules, stops, or modifies training. The existing [knowledge matrix](../controlled_experiments/knowledge-matrix-v1.json) remains a separate track. No G8 is specified.

## Inspect and prepare

Run from the repository root with the project virtual environment:

```bash
.venv/bin/python -m pokemon_game.report_experiments list
.venv/bin/python -m pokemon_game.report_experiments compare
.venv/bin/python -m pokemon_game.report_experiments plan \
  --family B --groups B0 B1 B2 B3 B4 B5 B6 B7 \
  --stage smoke --seeds 0 --output-root pokemon_game/data/report-smoke-v1
.venv/bin/python -m pokemon_game.report_experiments plan \
  --family B --groups B0 B1 B2 B3 B4 B5 B6 B7 \
  --stage screening --seeds 0 1 2 --output-root pokemon_game/data/report-screen-v1
.venv/bin/python -m pokemon_game.report_experiments plan \
  --family G --groups G5 G6 --stage screening --seeds 0 \
  --output-root pokemon_game/data/report-proxies-v1 --allow-proxy
```

Each JSON plan records the actual rollout-rounded transition count, command arguments, run directory, seed, definition and renderer hashes, and checked source and input hashes. Save the reviewed JSON output with the experiment records; it is a snapshot, so repeat the checks at launch. The text `command` is for review; the `argv` array avoids shell quoting ambiguity. G plans are blocked by default. `--allow-proxy` only prints clearly labeled B commands where an approximate mapping exists; it does not turn those runs into exact G conditions. A `candidate_only` command is not authorization or evidence that a run is safe or ready. The preflight is informational and does not start a thermal supervisor or inspect concurrent jobs. Do not run a command into an existing output directory.

The approved B protocol currently covers screening up to 1,003,520 transitions, with its smoke and operational gates. Longer stages print candidate schedules only and need a separately frozen protocol before launch. Training budgets round up to full PPO rollouts (8 workers × 512 steps):

| Stage | Requested | Actual transitions |
| --- | ---: | ---: |
| Smoke | 16,384 | 16,384 |
| Screening | 1,000,000 | 1,003,520 |
| Main | 5,000,000 | 5,001,216 |
| Extended | 10,000,000 | 10,002,432 |
| Final | 50,000,000 | 50,003,968 |

Smoke also changes the evaluation horizon and teacher update frequency: use it for pipeline validation, not comparisons. Freeze the code, complete the existing smoke and operational checks, verify hashes and record provenance before screening. Matched seed labels are a design tool, not a guarantee of identical random trajectories. The three saves are fixed evaluation starts, not independent seeds.

## What is actually supported

- B0 is a local PPO control, not a validated reproduction of Whidden's original environment and rewards. B0/B1 and B0/B2 test curriculum and wild-battle handoff within the local setup. Trainer battles remain unsupported.
- B3/B4 compare a reward package in the shared adaptive-curriculum and battle-handoff context. The package adds novelty and XP and disables the original coordinate-exploration reward. The runner cannot currently isolate G1's updated reward package from battle handoff.
- B4/B5 test initialization, and B5/B6 test imitation after initialization, within the shared adaptive-curriculum and handoff context. B7 is imitation from scratch. None is an exact stand-alone G condition.
- G4, G7, and G10 require reliable, matched PPO guidance implementations before comparison. The existing knowledge tools and exploratory memory pilot do not establish those integrations. G10's reward setting is unspecified in the proposal: create and explicitly label an updated-rewards LLM-only variant to match G4/G7, then keep executive, retrieval access, prompts, budgets, evaluation, and all other factors fixed. Compare knowledge correctness and executable goals separately from PPO outcomes.
- G9 needs a controlled shaping adapter and frozen parameters. G11 needs a frozen definition after the individual comparisons. Historical integrated 50M runs are exploratory, not matched controls.

## Read completed results

```bash
.venv/bin/python -m pokemon_game.report_results pokemon_game/data/your-completed-run
```

The summary requires a complete run, final checkpoint, matching state manifest, and one error-free final common scorecard for each fixed start. It provides per-save milestones, badges, visited maps, comparable party XP, battle outcomes, and training versus evaluation frames. Completion and hashes alone do not establish provenance. A handoff marked `ended` is not evidence of victory; win rate remains unavailable if any battle outcome is unverified. Training wall time includes evaluation overhead; frame accounting excludes reset frames. Map IDs do not establish maximum geographical progression, and checkpoint evaluations only bound when a milestone first became possible. Report those limits, training time and other costs; do not compare raw reward curves across differing reward functions. The scorecard does not yet supply every requested report metric or verified trainer-battle wins.

The registry's factor comparisons are checks of the **proposed descriptions**, not proof that a group is implemented or that its actual protocol is matched. For G0/G11, multiple changed factors are intentional and prevent attributing the combined effect to a single intervention.
