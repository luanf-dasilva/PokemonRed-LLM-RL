# Visual novelty: offline follow-up

**Decision: do not integrate visual novelty into PPO yet.** A conservative transition gate rejects the known problematic transition frame, but it also remains pending throughout the following moving portion of the route. The gate therefore has not solved screen/state synchronization. The eight-bit visual threshold also merges most distinct pairs in a very small preliminary sample.

Everything here is an opt-in offline diagnostic. Existing training environments, reward code, active runs, B0–B7 and the previously defined E0–E5 matrix are unchanged. No new training was launched. The earlier `results` and `results-v2` directories are superseded; the final reproducible outputs are in [results-v3](results-v3/summary.json).

## Screen settling

`TransitionSettlingGate` detects a map change and immediately makes visual credit pending. It accepts only a later valid observation after a sufficiently changed, nonblank image is followed by a second similar image. The defaults are mean absolute grayscale changes of at least 3 from the old screen and at most 4 between subsequent frames, with pixel standard deviation at least 5. They are uncalibrated heuristic values. Invalid observations reset the candidate; another map change replaces the pending transition; episode end discards it. The gate takes observations from existing actions and adds no emulator ticks.

Spatial/map/edge rewards can be assigned at movement time. When the gate accepts an observation, the scorer may give the visual reward to the **current action**, including a stationary action; no retroactive reward is silently assigned. It uses the current map and coordinate. This design has not been connected to an emulator or PPO and does not prove that accepted images correspond to the recorded location.

On the 76-action Pallet-to-Viridian recording, the gate rejects the map-change frame at step 16. While the player keeps moving, consecutive screens differ by more than the 4-level stability threshold, so the gate never accepts a subsequent Route 1 frame. It is still pending when a second map change occurs at step 75. See [per-step gate decisions](results-v3/gate-steps.jsonl). This is a clear false-rejection failure, not a verified synchronization fix. Subsequent work must examine actual emulator transition flags and paired rendered frames at the same emulator tick, obtain labeled settled and unsettled observations, handle walking/camera scroll and non-overworld screens, and validate any replacement against real building and floor transitions. Do not simply increase the threshold until the gate passes.

## Labeled image pairs and thresholds

The [pair specification](visual-pairs.json) contains 12 hand-selected pairs of 72×80 grayscale observations, with six labeled visually similar and six visually distinct after reviewing the [contact sheet](contact-sheet.png). The labels describe visible appearance, **not** map identity, physical connectivity, or whether metadata and screen are synchronized. Some samples were taken near known map transitions. There is one reviewer, no held-out split and substantial selection/reuse of images; three similar pairs have identical SimHash values. This is a diagnostic sample, not a basis for choosing a production threshold. Local demonstration NPZs are required to reproduce it; hashes in the specification detect changed source files.

For a direct *visual-only pair comparison* (match if Hamming distance ≤ threshold), the preliminary SimHash errors were:

| Threshold | Similar pairs called novel | Distinct pairs called familiar |
| ---: | ---: | ---: |
| 0 | 3/6 | 0/6 |
| 2 | 3/6 | 0/6 |
| 4 | 2/6 | 2/6 |
| 6 | 0/6 | 3/6 |
| 8 | 0/6 | 5/6 |
| 12 | 0/6 | 6/6 |
| 16 | 0/6 | 6/6 |

Both difference-hash and SimHash results, including pairwise distances, are in the [summary](results-v3/summary.json) and [pairs output](results-v3/pairs.json). These visual-only error rates do **not** evaluate the spatially bounded classifier: its intended definition of distinct includes local distance and map identity. Collect independent, balanced pair labels for both appearance and place identity across multiple maps and floors before measuring spatial false-novelty/familiarity rates or selecting parameters.

## Spatial conditioning and edge rewards

`SpatialNoveltyScorer` matches a representative only when its map ID is the same, local **Manhattan distance** is within the configured radius, and Hamming distance is within threshold. Floors/maps remain distinct; projected global coordinates are not identity keys. Representatives are greedy, order-dependent and non-transitive, with a bounded per-map index that fails closed on overflow. The [grid](results-v3/grid.json) tests all 28 combinations of radii 2, 4, 8, 16 and thresholds 0, 2, 4, 6, 8, 12, 16 on one route using the gate. It reports class counts, not spatial classification accuracy. Since the gate is stuck for most of that route, these counts should not be interpreted as meaningful coverage comparisons.

Both edge modes track undirected traversals. `all` rewards every first edge; `known_endpoints` rewards a first edge only if both endpoints were already known before traversal. Entering a new tile still records the edge so its immediate reversal cannot earn a delayed edge bonus. On the simple route, ordinary edges paid 0.25 (the episode cap) and conditional edges paid 0, with 76 edges tracked in both cases. A synthetic square-path unit test verifies a new connection between already known tiles can pay once. Neither result demonstrates reduced looping or better policy behavior, and no real Diglett's Cave trajectory was available.

## Repeated episodes and lineage

The same 76-action recording was replayed 100 times with one worker-local scorer, resetting only episode memory. As expected with inverse-square-root counts and the 0.01 tile weight, route tile rewards were 0.7600, 0.5374, 0.4388, 0.3399, 0.2403, 0.1520 and 0.0760 for replays 1, 2, 3, 5, 10, 25 and 100. On replay 25, the first 15 actions of a separately recorded Viridian-to-Center demonstration were appended after the route: the familiar route paid 0.002 per tile and the previously unseen branch paid 0.010 per tile. The recordings join by map and local coordinates only; full emulator-state continuity between them was not verified. Repetition is an offline test of the formula, not 100 independent agent episodes.

The prototype can export snapshot-bound lineage containing tiles, maps, undirected edges and visual observations, and rejects checksum mismatch, wrong snapshot hash and malformed fields. Synthetic tests check inheritance, branch isolation, decay and tampering. The caller must independently hash and verify the actual loaded emulator snapshot; this prototype does not publish or load real snapshot files, persist worker counts across process restarts, synchronize counts across workers, or integrate with the existing E-matrix lineage wrapper. Visual lineage currently retains observed position/hash pairs and can grow; bound and benchmark it before any live use. No real adaptive-curriculum restore was exercised here.

## CPU microbenchmark

On this machine, one low-priority single-process run over 228 preloaded 72×80 frames measured roughly 0.033 ms/frame for dHash, 0.155 ms/frame for the frozen convolutional SimHash, and 0.200 ms/transition for the combined gate, encoding and scorer path. These are short mixed-load process-CPU measurements, not a 32-worker PPO throughput test. They exclude emulator execution, disk reads, interprocess overhead and large accumulated indices; the gate remains pending for much of the sample. Profile realistic long runs and memory sizes before making a resource decision.

## Reproduce

From the repository root, choose a new output directory:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 nice -n 19 \
  .venv/bin/python -m pokemon_game.visual_novelty_investigation \
  --pairs research/exploration_experiments/visual-followup-v1/visual-pairs.json \
  --route pokemon_game/data/demonstrations/greedy-pallet-viridian-v2 \
  --branch pokemon_game/data/demonstrations/greedy-center-v2 \
  --output /tmp/pokemon-visual-followup

.venv/bin/python -m unittest discover -s tests -p 'test_visual_novelty*.py' -v
```
