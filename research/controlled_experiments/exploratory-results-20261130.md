# Descriptive checkpoint evaluations

These are deterministic single-episode observations on three fixed saves, not
controlled comparisons or estimates of reliability. All selected checkpoints
were produced by previous exploratory runs with different training histories.
The original and Oak's Lab saves are particularly far from some training starts.

The three native systems used wild-battle handoff. The completed reward model
and teacher checkpoint used the reward-feature package; the older adaptive
checkpoint did not. For the common setting, all three were evaluated with wild
handoff and reward features. Consequently, the first two native results are
identical to their common evaluations; the older checkpoint was evaluated in
both settings. A handoff outcome of `ended` is not evidence of victory.

| Checkpoint | Evaluation | Start | Actions | Final map | Battle handoff outcomes | End reason |
|---|---|---|---:|---|---|---|
| Reward 50M final | Native/common, 300 | Original | 300 | Red's house 2F | None | Episode limit |
| Reward 50M final | Native/common, 300 | Oak's Lab | 300 | Oak's Lab | None | Episode limit |
| Reward 50M final | Native/common, 300 | Post-starter Pallet | 300 | Route 22 | 8 ended | Episode limit |
| Teacher rollout 11350 | Native/common, 300 | Original | 300 | Red's house 2F | None | Episode limit |
| Teacher rollout 11350 | Native/common, 300 | Oak's Lab | 203 | Route 1 | 8 ended, 1 timeout | Battle handoff timeout |
| Teacher rollout 11350 | Native/common, 300 | Post-starter Pallet | 98 | Route 1 | 3 ended, 1 timeout | Battle handoff timeout |
| Old adaptive rollout 850 | Native, 300 | Original | 300 | Red's house 2F | None | Episode limit |
| Old adaptive rollout 850 | Native, 300 | Oak's Lab | 300 | Oak's Lab | None | Episode limit |
| Old adaptive rollout 850 | Native, 300 | Post-starter Pallet | 300 | Viridian City | 5 ended | Episode limit |
| Old adaptive rollout 850 | Common, 300 | Original | 300 | Red's house 2F | None | Episode limit |
| Old adaptive rollout 850 | Common, 300 | Oak's Lab | 300 | Oak's Lab | None | Episode limit |
| Old adaptive rollout 850 | Common, 300 | Post-starter Pallet | 300 | Viridian City | 5 ended | Episode limit |
| Reward 50M final | Native/common, 1,000 | Original | 1,000 | Red's house 2F | None | Episode limit |
| Reward 50M final | Native/common, 1,000 | Oak's Lab | 1,000 | Oak's Lab | None | Episode limit |
| Reward 50M final | Native/common, 1,000 | Post-starter Pallet | 1,000 | Route 1 | 8 ended | Episode limit |
| Reward 50M final | Native/common, 5,000 | Original | 5,000 | Red's house 2F | None | Episode limit |
| Reward 50M final | Native/common, 5,000 | Oak's Lab | 5,000 | Oak's Lab | None | Episode limit |
| Reward 50M final | Native/common, 5,000 | Post-starter Pallet | 5,000 | Route 1 | 8 ended | Episode limit |

No newly achieved event-backed milestones or new badges were detected in these
episodes. On the Pallet start, the two non-teacher checkpoints both visited
Viridian City and Route 2 during the 300-action episode; Viridian is already
known to have been visited because the parcel was delivered in the start save.
For other visited maps, earlier visit history is unknown, so the scorecard does
not call a later observed map entry a newly acquired milestone. The 50M model
also visited Route 22. The model later being on Route 1 does not establish why
it returned there.

Results and full hashes are in the ignored local directory
`pokemon_game/data/exploratory-scorecards-v2-20261130/`. These runs use
`controlled-scorecard-v2` and `pokemon-red-milestones-v1`.
