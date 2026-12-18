# Milestone-aware L2 fixed-start evaluation — final results

The fixed-start comparison completed all 90 episodes on December 3, 2026. The evaluated policy is the frozen resilient L2 checkpoint at 3,112,960 transitions. It is one policy, not multiple independent training seeds. Each arm uses five fixed starts, deterministic action selection and five stochastic action-sampling seeds (30 episodes per arm); each rollout yields 300- and 1,000-action results. The original L2 50M training was stopped by the user at checkpoint 3,276,800 and is not running.

## Main results at 1,000 actions

| Starting state and outcome | Null | Existing L2 | Milestone-aware |
|---|---:|---:|---:|
| Original save: visited Oak's Lab | 5/6 | 5/6 | 5/6 |
| Original save: obtained starter | 0/6 | 0/6 | 0/6 |
| Post-starter Pallet: visited Viridian Forest | 5/6 | 5/6 | 5/6 |
| Pre-Brock Pewter: obtained Boulder Badge | 1/6 | 1/6 | 1/6 |
| Post-Brock Route 3: entered Mt. Moon | 4/6 | 4/6 | 5/6 |
| Mt. Moon 1F: visited B1F or B2F | 2/6 | 4/6 | 2/6 |
| Mt. Moon 1F: cleared Mt. Moon | 0/6 | 0/6 | 0/6 |

Each denominator is one deterministic rollout plus five sampled-action rollouts from one starting save and one model. The advanced saves were drawn from the L2 training lineage; the pre-Brock, post-Brock and Mt. Moon starting Pokémon were approximately level 24, 24 and 25 respectively. These are controlled continuations from fixed saves, not six independently trained agents or six independent original-save playthroughs. A visit is not a completion, and inherited milestones are not credited as newly achieved.

The same stochastic seed achieved Brock's event and Boulder Badge in all three pre-Brock arms; the trainer-specific verification independently recorded `EVENT_BEAT_BROCK` as a newly set flag after the fight. This reproduces that milestone from the advanced pre-Brock save, including under null guidance. None obtained the starter from the original save, so the full historical progression was not reproduced from that start.

At 1,000 actions, the existing L2 arm and its matched null trajectory achieved the same sets of new tracked strategic milestones in **30/30 pairs**. The milestone-aware arm matched null in **29/30 pairs**; in the remaining pair (post-Brock, stochastic seed 4), the milestone-aware arm entered Mt. Moon and its null counterpart did not. It selected Mt. Moon as a goal and reached it at action 823. This is a useful preliminary counterfactual, not a demonstrated reliable effect from one trained model and one discordant pair. At 300 actions, both guided arms matched null in all 30 pairs. The evaluation cannot separately attribute the milestone-arm contrast to strategic tracking versus citation-schema changes because both changed together.

Fifteen existing-executive goal completions all corresponded to the same target being reached at some point by the paired null trajectory; nine of ten milestone-aware goal completions had a matching null arrival. These are goal occurrences, not independent successes, and the null arrival can occur at a different time. Completion of an already preferred destination alone is not evidence of causal goal following.

## Executive performance

| Measure | Existing L2 | Milestone-aware |
|---|---:|---:|
| Recorded selection attempts | 117 | 111 |
| Rejected selections | 24 (20.5%) | 78 (70.3%) |
| Recorded goal completions | 15 | 10 |

All 24 existing-arm rejections in completed episode records were `Unknown evidence ID`. The separately implemented citation-only L2 fix was not one of these three evaluated arms. The milestone-aware arm correctly rejects malformed outputs, but rejected 59 invalid abstentions and received 19 HTTP 400 responses. The 400 responses occurred when no map goal was available and one event goal was available; the response body was not preserved, so a schema/backend cause is plausible but not established. High rejection means many steps received an explicit null fallback rather than usable milestone guidance. Fix and separately retest the schema and model output before interpreting a low guidance effect as definitive evidence against the executive approach.

## Battles, interruptions and costs

| Outcome across 30 episodes | Null | Existing L2 | Milestone-aware |
|---|---:|---:|---:|
| Verified trainer victories, including deferred confirmation | 19 | 19 | 21 |
| Trainer endings still unverified | 4 | 4 | 4 |
| Trainer defeats recovered | 9 | 9 | 9 |
| Wild verified victories | 140 | 139 | 129 |
| Episodes ending before 1,000 actions | 7 | 8 | 9 |

Battle counts repeat correlated trainer encounters across paired rollouts. A trainer exit is confirmed only when the mapped trainer's new defeat flag and stable living overworld are observed. XP and opponent progression are retained as corroboration, not proof by themselves. Some event flags appear after the initial battle result: the analysis resolves deferred confirmations without counting one battle twice.

From the Mt. Moon start, five of six null and milestone-aware rollouts and four of six existing-L2 rollouts truncated early. Many of these were wild-battle decision limits, and one matched encounter was an unsupported trainer; they must not be read solely as navigation failures. Two guided original-save rollouts hit the invalid-party-state quarantine during starter acquisition, so the protection avoided a crash but the episode was truncated. No two-badge outcome was observed.

Median episode wall times were approximately 4.7 seconds for null, 14.0 seconds for existing L2 and 19.2 seconds for milestone-aware; these include emulator and executive work, thermal pauses and shared-machine/model-server effects. They are diagnostics, not controlled efficiency benchmarks. Exact emulator frames, action trajectories, selection and battle records, and per-episode timings are in `pokemon_game/data/milestone-evaluation-v1b-20261203/episodes.jsonl`.

## Prepared but not trained controls

The clean B2-resilient null, existing-L2 and citation-fixed L2 arms share a fresh goal-aware initialization from the same B2 policy, 32-worker resilient environment, rewards and PPO protocol. They have not been launched. A second matched pair branches from the 3,112,960-step L2 checkpoint and can test continued guidance, but its common policy has already received L2 guidance. Neither supplies an experimental training comparison yet.

## Evidence and reproduction

Frozen policy, save checksums, conditions, seeds and code hashes: `pokemon_game/data/milestone-evaluation-v1b-20261203/protocol.json`. Raw episode records: `episodes.jsonl`; raw episode-level output: `summary.json`; detailed executive requests: `executive/*.jsonl`. The summary's battle outcomes preserve the initial classifications; run the analysis command to include later trainer confirmations:

```bash
MPLCONFIGDIR=/tmp/pokemon-5m-mpl .venv/bin/python -m pokemon_game.milestone_analysis_v1 \
  --output pokemon_game/data/milestone-evaluation-v1b-20261203
```

Code: `pokemon_game/milestone_executive_v1.py`, `pokemon_game/milestone_evaluation_v1.py` and `pokemon_game/trainer_verification_v1.py`. The real-emulator trainer-verification positive regression used deliberately boosted test-fixture stats; that confirms the verifier mechanism rather than natural learned battle skill.
