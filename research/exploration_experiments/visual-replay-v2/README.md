# Offline visual novelty investigation

This is an offline prototype and replay, not a training result. It does not change an existing reward wrapper, launch a PPO job, or modify the B0–B7 or previously defined exploration E0–E5 conditions. The V labels below are local to this investigation; they do not replace those matrices. The earlier `visual-replay-v1` outputs are superseded by these outputs, which add global-coordinate reporting.

Whidden's [repository](https://github.com/PWhiddy/PokemonRedExperiments) describes the change from frame similarity in V1 to coordinate exploration in V2. The [Tang et al. paper](https://papers.nips.cc/paper_files/paper/2017/file/3a20f62a0af1aa152670bab3c602feed-Paper.pdf) studies SimHash and count-based exploration; it does not validate this particular encoder or threshold.

## What was scored

| Local label | Replay calculation |
| --- | --- |
| V0 | Recorded environment `explore` reward component. It is not a new execution of the upstream agent. |
| V1 | Existing coordinate-plus-BLAKE2 rule approximated from the recorded 72×80 grayscale observation, including the four-hash-per-coordinate limit. It cannot reproduce the full-resolution screen hash exactly. |
| V2 | First tile per episode, 0.01, tile budget 1.0. |
| V3 | V2 plus per-map difference hash, visual reward 0.005 and budget 0.25. |
| V4 | V2 plus frozen convolutional SimHash with the same visual settings. |
| V5 | V4 plus per-instance inverse-square-root decay across episodes. |
| V6 | V5 plus undirected edge novelty, 0.005 and budget 0.25. |
| Combined | V6 plus first map per episode, 0.25 and budget 0.5. |
| V7 | Frontier-directed exploration is not defined or implemented. |

V2–V6 suppress the map bonus to keep the V5/V6 edge comparison isolated; the separate combined configuration has all four proposed components. V0 and V1 use different original weights and movement rules, so their sums are not a matched measure of method quality. The prototype has no loop penalty or progression reward. It gates novelty on a directional action changing coordinates between two overworld observations. Scripted displacements can still pass that proxy. Nonqualifying displacements are not remembered by this prototype, and menu state is not independently decoded: resolve these limitations before any training use.

The feature encoder applies fixed, hand-designed 3×3 filters and spatial pooling to obtain 64 features, then uses a seeded frozen 64-bit random projection. It is not trained or an established semantic encoder. The eight-bit threshold is illustrative and **uncalibrated**; class representatives are matched greedily within each map, which is order-dependent and not transitive. A bounded class index drops visual rewards for overflow rather than treating them as novelty. Counts persist for the scorer instance across episode resets, not across process restarts or among workers. This replay does not reconstruct snapshot ancestry. Local `(map_id, x, y)` identifies tiles and undirected edges; the separate global projection is only descriptive and may collide between maps/floors. Component budgets cap total positive reward at 2.0 per episode.

## Recorded results

Four existing demonstrations were replayed separately with fresh memory. Each has one episode, so they **cannot measure cross-episode decay or adaptive-reset lineage**. The saved observations are downsampled temporal grayscale stacks; channel 0 is the newest recorded 72×80 image, not a full-resolution RGB screenshot. The sources include greedy demonstrations and one human demonstration; they are not sampled PPO policy evaluations.

| Demonstration | Transitions | Distinct local positions | Maps | V3 dHash classes | V4 SimHash classes | SimHash adjacent-distance median |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Pallet → Viridian, greedy](greedy-pallet-viridian/summary.json) | 76 | 77 | 3 | 67 | 7 | 3 |
| [Pallet → Viridian, human](human-pallet/summary.json) | 266 | 77 | 3 | 69 | 7 | 2 |
| [Viridian → Center, greedy](greedy-center/summary.json) | 16 | 17 | 2 | 11 | 2 | 3 |
| [Viridian → Mart, greedy](greedy-mart/summary.json) | 28 | 29 | 2 | 22 | 3 | 3.5 |

For the greedy Pallet-to-Viridian replay, V3 reached its 0.25 visual budget while V4 assigned 0.03 visual reward. Their 67 versus 7 classes show substantial sensitivity differences at the *same arbitrary threshold*, not that either approach is correct. The combined scorer paid 0.76 tile, 0.03 visual, 0.50 map and 0.25 edge reward. Edge budget was exhausted before all 76 distinct edges could be paid. Reward sums across configurations are not comparable policy-performance metrics.

The Center and Mart trajectories record a change of map ID on their final step. Visual inspection of those recorded before/after frames shows both still depict the exterior. The simultaneous coordinate/map metadata and screen are therefore not guaranteed to represent the same settled scene during these transitions. Since visual classes are conditioned on map, the prototype will call the exterior on the new map a new visual class. This is a concrete false-discovery risk and blocks a training recommendation until capture timing and transition gating are addressed.

Each directory contains `summary.json` with source and manifest hashes, the digest of the ordered input files, code and projection hashes, component settings and aggregate diagnostics, plus `steps.jsonl` with per-transition positions, approximate global positions, Hamming distances and assigned rewards. Adjacent frame distances are **not labeled similarity judgments**. The input demonstrations are local, ignored data; their hashes establish which inputs were used but do not make them available to another machine.

## Diagnostic status and next steps

- Ladder reversal and movement into a new corridor are covered by a synthetic unit test, including A→B→A→B. No real Diglett's Cave replay is available in this sample, and zero reward alone does not prove a policy will escape the loop.
- Two real building-door map changes were inspected, but their captured screens have not settled indoors. Record settled entry/exit frames and verify screen/state synchronization before evaluating visual classification.
- Collect and manually label pairs for NPC movement, player orientation, walking through grass, distinct cave corridors, actual floor changes, and newly reached territory. Include lookalike but distinct rooms and same room at different frames. Preserve full-resolution frames and IDs; avoid treating map change alone as visual ground truth.
- Measure false-new and false-match rates and runtime over these labeled pairs across thresholds and encoder variants. Compare collision rates, memory and worker CPU overhead on the intended hardware. Freeze encoder, preprocessing, projection and threshold before any future training.
- Obtain replay with multiple real episodes and adaptive snapshot ancestry to test count decay, repeated starts, and lineage. Implement safe persistence, process-restart behavior and inherited state handling before considering trainer integration.
- A separate matched smoke test would be necessary after these checks. Policy progress, battle outcomes and sample efficiency require controlled training and evaluation; none can be inferred from this replay.

To reproduce one replay in a **new** output directory:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 nice -n 19 \
  .venv/bin/python -m pokemon_game.visual_novelty_replay \
  --demo pokemon_game/data/demonstrations/greedy-pallet-viridian-v2 \
  --output /tmp/pokemon-visual-replay --threshold 8
```

Run the lightweight unit and replay tests with:

```bash
.venv/bin/python -m unittest discover -s tests -p test_visual_novelty.py -v
```
