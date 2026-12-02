# Exploration memory and reward experiment, v2

This is an opt-in experiment. Existing `ExplorationReward`, `RewardFeatures`, B0–B7 definitions and active trainers are unchanged. No E-matrix training job has been launched. The fixed proposed conditions are in [e-matrix-v2.json](e-matrix-v2.json); they are not replacements for B0–B7.

`ExplorationRewardV2` maintains three distinct memories:

- **Episode:** an overworld tile and map can qualify only once per episode. The starting location is already visited and gives no reward. A directional action must actually change position, and battle handoffs do not qualify. Scripted or battle displacements are remembered but give no bonus. Directional overworld displacement remains a proxy: it cannot prove that every movement was voluntary.
- **Snapshot lineage:** an adaptive snapshot carries its visited tiles, maps, verified milestone IDs and parent snapshot metadata in the same atomically published manifest entry as its checksummed emulator state. Lineage metadata has its own checksum. Descendants inherit that history, including when another worker loads the snapshot. Missing, malformed or mismatched metadata fails back to the original save instead of silently discarding lineage. A root save only seeds its current location; its prior history cannot be reconstructed from emulator state alone.
- **Persistent:** each worker counts a tile or map on its first qualifying entry per episode, including an inherited entry that receives no reward. Counts continue across that worker's episode resets. An eligible entry receives `beta / sqrt(previous_count + 1)` when decay is enabled. Counts are not shared across workers and are not restored after process restart.

Tile and map budgets are independent; discovery continues to be counted after a budget is exhausted. E5 uses 0.01 per tile, 0.25 per map, a 1.5 tile budget and a 0.5 map budget. The existing level-matched battle-XP calculation is retained. Base coordinate exploration and the old screen-hash bonus are disabled in E2–E5, preventing double reward. The repetition penalty and additional milestone reward are deliberately not implemented in this initial experiment.

## Conditions and comparisons

| Condition | Active difference |
| --- | --- |
| E0 | Original upstream PPO, handled by the separate upstream runner. It does not share the local adaptive environment or reward context. |
| E1 | Existing 0.025 coordinate-and-screen hash novelty with the existing XP reward. |
| E2 | Coordinate-only 0.025, no lineage or count decay. |
| E3 | E2 plus snapshot lineage. |
| E4 | E3 plus worker-local inverse-square-root decay. |
| E5 | E4 with 0.01 tile reward, 0.25 map reward and separate episode budgets. |

E2/E3 tests lineage, E3/E4 tests decay, and E4/E5 changes a package of three reward settings. E1/E2 compares existing hash-based novelty to coordinate-only novelty; it does **not** isolate only a visual coefficient, because keying, repeat eligibility and movement gating differ. E0 is not a matched control for E1–E5. Keep seeds, starts, PPO settings and evaluation conditions identical within comparisons; do not compare raw return between reward schemes as the primary outcome.

## Run an opt-in smoke test later

The runner uses the existing CPU curriculum implementation with adaptive starts, wild-battle handoff and fixed XP context. It creates a new output directory and does not alter existing experiments. Complete the smoke and review resource conditions before running a longer matrix.

```bash
.venv/bin/python -m pokemon_game.exploration_experiment_v2 \
  --exploration-condition E5 --condition adaptive \
  --output pokemon_game/data/exploration-e5-smoke \
  --start-state init.state --eval-state has_pokedex.state \
  --eval-state pokemon_game/data/cache-benchmark-20261127/pallet-post-starter.state \
  --workers 8 --n-steps 512 --batch-size 512 --rollouts 4 \
  --max-steps 300 --eval-every 1 --checkpoint-every 1 \
  --scorecard-manifest research/controlled_experiments/states-v1.json \
  --scorecard-max-steps 16 --scorecard-common
```

The runner adds `--battle-handoff` and `--reward-features` to select the common base/XP context, but uses an XP-only wrapper in E2–E5. The flags do not activate the existing novelty reward in those conditions. A full 1,003,520-transition screening candidate uses `--rollouts 245 --eval-every 25 --checkpoint-every 25 --scorecard-max-steps 300`, a new output directory and a separately reviewed launch protocol. Smoke uses a short evaluation horizon and is not a comparison result.

To experiment with the proposed settings without changing the fixed E1–E5 definitions, use `--exploration-condition CUSTOM --exploration-config configs/exploration_v2.yaml`. The loader rejects unsupported visual rewards, repetition penalties, non-square-root decay and unknown keys rather than silently ignoring them. Other PPO runner options are the same as the existing curriculum runner; teacher guidance and fixed goals are intentionally rejected here to avoid accidental confounding.

## Metrics and limits

`training.jsonl` includes an `exploration_v2` block with the exact union of **observed overworld positions** across training workers, visited map IDs, cumulative new tiles per 1,000 transitions and maps per million transitions, qualified revisits, rewards and amounts lost to decay, cap and lineage, inherited counts, and verified milestone IDs. This union is used only for reporting: it does not synchronize or affect worker rewards. Each worker's local counts are separately reported. `exploration_episodes.jsonl` records per-episode coverage and inheritance, and `exploration_tensorboard/` contains the corresponding scalar summaries.

Maximum geography is a deliberately partial observed ordering: Pallet Town → Route 1 → Viridian City → Route 2 → Viridian Forest → Pewter City. It does not rank Route 22, later areas or optional branches and does not claim a location was first discovered. Event-backed milestones use the existing conservative tracker; map visits with unknown prior history are not called newly achieved milestones. No reward is assigned to milestones by this module.

Unit tests use deterministic fake environments and cover decay, caps, movement gating, per-worker counts, inheritance through snapshot publication, corrupt metadata fallback, milestone handling and cross-worker coverage. The new runner and real-emulator integration still need a dedicated smoke test; no new emulator training was started while the existing jobs were active.
