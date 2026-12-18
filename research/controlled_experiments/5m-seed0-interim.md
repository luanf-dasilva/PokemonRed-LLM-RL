# Controlled 5M comparison — seed-0 preliminary evidence

Snapshot generated 2026-12-03 13:59 UTC. Queue state: **complete**. 10/10 seed-0 current checkpoints have complete, verified common evaluations. This report intentionally uses one training seed per condition even if further seeds have finished. It is preliminary descriptive evidence, not a multi-seed estimate or a definitive ranking.

The table reports the 1,000-action horizon. Deterministic cells show whether the local objective was completed; stochastic cells count completions over five action seeds for the same trained model and save. The three fixed saves are not independent training runs, and emulator RNG is loaded from each save. Different checkpoint steps indicate unequal training budgets.

| Condition | Configuration | Checkpoint transitions | House det.; stochastic | Lab det.; stochastic | Pallet → Viridian det.; stochastic |
| --- | --- | ---: | --- | --- | --- |
| G0 | Upstream PPO baseline | 5,001,216 | No; 1/5 | No; 5/5 | No; 2/5 |
| B0 | Local PPO control | 5,001,216 | No; 5/5 | Yes; 5/5 | No; 1/5 |
| B1 | B0 + adaptive starts | 5,001,216 | No; 3/5 | Yes; 4/5 | No; 0/5 |
| B2 | B0 + wild-battle handoff | 5,001,216 | No; 3/5 | Yes; 5/5 | Yes; 4/5 |
| B3 | B2 + adaptive starts | 5,001,216 | No; 4/5 | Yes; 5/5 | Yes; 5/5 |
| B4 | B3 + revised reward package | 5,001,216 | No; 0/5 | Yes; 5/5 | Yes; 4/5 |
| B5 | B4 + pretrained initialization | 5,001,216 | No; 0/5 | Yes; 5/5 | Yes; 4/5 |
| B6 | B5 + continued teacher imitation | 5,001,216 | No; 0/5 | Yes; 5/5 | Yes; 5/5 |
| B7 | B4 + teacher imitation from scratch | 5,001,216 | No; 5/5 | Yes; 5/5 | Yes; 5/5 |
| S | Exploratory spatial variant of B5 | 5,001,216 | No; 0/5 | Yes; 5/5 | No; 2/5 |

House means leaving Red’s house; lab means exiting Oak’s Lab; Pallet means reaching Viridian from the post-starter save. A failure within the horizon does not establish that the objective is impossible. Episodes may terminate early, including after unsupported battles.

B3–B4 changes the reward package and coordinate-exploration weight together. B5, B6 and S start from a pretrained teacher, so their total prior training exceeds the 5M stage. S is exploratory. The common evaluation uses wild-battle handoff and reward features for every condition. Verified wild victories require corroborating evidence; an `ended` handoff alone is not a win. CPU/GPU changes, concurrent load and resumed emulator episodes prevent meaningful speed comparisons.

## Coverage and provenance

Only a complete scorecard for the **registry’s current checkpoint** is used. The generator verifies the checkpoint model hash, scorecard identity, evaluator provenance, input hashes and the complete save × horizon × policy-seed episode matrix. A missing or failed evaluation is unavailable, not zero. No progress-log records or superseded checkpoint evaluations are used. During training a newer checkpoint without an evaluation can temporarily make a condition unavailable.

Included scorecards:

- G0: `runs/G0-seed-0/evaluations/step-005001216/scorecard.json`; checkpoint SHA-256 `df479c6167f2f4d3cce8a13e9017a7ffad1b1fbf452a3fd6e50ff900f2d06714`.
- B0: `runs/B0-seed-0/evaluations/step-005001216/scorecard.json`; checkpoint SHA-256 `76c975a6474c006b22f01631b2e2ecef87cfd3c4a31d29810eba7407256cbe0f`.
- B1: `runs/B1-seed-0/evaluations/step-005001216/scorecard.json`; checkpoint SHA-256 `2137de835b1e561f9a9363fa82fd855c3e14b13e5bd72f45bd31f8dcd3582882`.
- B2: `runs/B2-seed-0/evaluations/step-005001216/scorecard.json`; checkpoint SHA-256 `c4fbc271e5b378feccf19a6703780b4b33ea8a637f6a19e72d4b859ea76ed382`.
- B3: `runs/B3-seed-0/evaluations/step-005001216/scorecard.json`; checkpoint SHA-256 `932ce447b96a970a2d1e5c3a83447f35eed43fce7218f58f8fdf0fdd725f25df`.
- B4: `runs/B4-seed-0/evaluations/step-005001216/scorecard.json`; checkpoint SHA-256 `8eb6a3f04319cf7a90f53e7663f23525ef233a77d8bc0e0cc4902256f744ce82`.
- B5: `runs/B5-seed-0/evaluations/step-005001216/scorecard.json`; checkpoint SHA-256 `e3cc0ccea71a2b5adea4bc8cc93dea4c709223cc633637e70d42c546bb5954e7`.
- B6: `runs/B6-seed-0/evaluations/step-005001216/scorecard.json`; checkpoint SHA-256 `dc97306af10fc41d8d56f2f4f99048053d8ea8638f3c407e592096863ce57271`.
- B7: `runs/B7-seed-0/evaluations/step-005001216/scorecard.json`; checkpoint SHA-256 `d66aa9f3d3a10778821d35a56f1f330c9c9497ece04f867245c9e97863c414a2`.
- S: `runs/S-seed-0/evaluations/step-005001216/scorecard.json`; checkpoint SHA-256 `5def8c83fd882c9e236995e75afef3794b4fe1fdc9ac9e50eed44c8e7218cce8`.

Registry reports completed training runs: seed 0 10/10, seed 1 10/10, seed 2 10/10. These are registry states, not additional results in this table. The broader completed-suite analysis is in `final-analysis-20261202.md`.

Regenerate from the repository root after the queue advances:

```bash
python3 -m pokemon_game.interim_comparison_5m --output research/controlled_experiments/5m-seed0-interim.md
```

The suite directory defaults to `pokemon_game/data/controlled-5m-20261130`; use `--root` to select another copy.
