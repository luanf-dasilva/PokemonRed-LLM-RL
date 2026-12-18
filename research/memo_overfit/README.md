# MeMo knowledge diagnostic: November 2026

The 50-million-transition MeMo-guided PPO run remains blocked. The existing
437-example memory model's eight development answers were reviewed by the user:
0/8 fully correct, six incorrect including one hallucination, and two incomplete
or uninformative. The user's individual assessments are in `m1_user_review.json`.
These previously seen questions are development data, not a future independent
launch gate. Mean inference was 112.39 ms for the memory answer versus 7.11 ms
for retrieval alone; the latter excludes interpretation, so these are not
equivalent end-to-end measurements.

## Controlled memorization experiment

Sixteen manually source-checked facts are in `verified_facts.jsonl`; each has a
separately worded paraphrase. `unseen_questions.jsonl` contains six unseen factual
questions and four save-specific questions that cannot be answered from the
prompt. Source chunk IDs are recorded. The exact training questions are distinct
from the paraphrases, the unseen questions and the old development questions.
Neither this tiny dataset nor any of these development evaluations is a
validated independent gameplay launch gate.

Starting from Qwen2.5-0.5B-Instruct, the diagnostic used the existing answer-only
masking, 16 examples, full-model AdamW, learning rate 2e-5, BF16 parameters and
one example per update. It saved a checkpoint after each of 10 epochs. Model
answers were recorded at epochs 0, 1, 3, 5 and 10. The earlier generated-data M1
checkpoint is a different training trajectory; its original comparison loaded
the checkpoint separately and may differ in inference precision and generation
length. The old eight-question comparisons therefore are not a matched numerical
experiment.

| Epoch | Mean training loss | Exact question: strict match | Paraphrase: strict match |
|---:|---:|---:|---:|
| 0 | Not trained | 0/16 | 0/16 |
| 1 | 1.765 | 5/16 | 2/16 |
| 3 | See `training.jsonl` | 12/16 | 9/16 |
| 5 | 0.0617 | 14/16 | 12/16 |
| 10 | 0.0453 | 14/16 | 11/16 |

Strict string matching is conservative: semantically correct answers can use
different wording. At epoch 10, all nonmatching exact and paraphrased answers
were also inspected against the references. The two exact errors answered
"Route 2" for both the west and south routes from Viridian City, instead of
Route 22 and Route 1. Five paraphrases were wrong, including those two route
questions. None of the six unseen factual questions was answered sufficiently,
and the model gave invented answers to all four save-specific unanswerable
questions. The reviewed epoch-10 records are in `epoch-10-review.jsonl` under
the output directory. These are tiny, non-independent diagnostic samples, not
population accuracy estimates.

The encoding check verified that the chat-template generation prefix is an
exact prefix of the supervised sequence, with prompt labels masked and the
answer plus end marker supervised: 803 masked prompt tokens and 117 supervised
tokens across the 16 examples. This does not prove the entire training pipeline
correct. Gradient norms were finite and parameter updates were nonzero. The
sampled first attention-projection weight changed in 14.6% of its elements on
the first update, versus 1.1% on the sampled first update of epoch 10; these are
individual samples, not whole-model statistics. AdamW's `exp_avg` and
`exp_avg_sq` were BF16, while the step counter was FP32. BF16 rounding and the
high pre-clipping gradient norms are reasons for a controlled precision
comparison, not evidence that either caused the knowledge failure.

The actual output files, models and complete protocol are under
`pokemon_rag/data/memo/overfit-verified-20261130/`. Full answers include the
pretrained baseline and the original eight development questions. At epoch 10,
the model answered the old parcel and healing questions correctly, while still
inventing a dragon for the Viridian northward-block question. As those topics
overlap the tiny training facts, this is not an independent knowledge evaluation.

## Generated-reflection audit

The full 437-row dataset references 72 distinct source chunks: 351 records are
labelled `verified` and 86 `entity`. The preparation processed chunks separately,
so this particular dataset has **no cross-document synthesis**, despite the
general generator supporting it. Normalization found 437 unique question-answer
pairs and no exact normalized duplicate rows; this does not rule out semantic
duplicates. Two normalized questions had differently worded but equivalent
answers. All source IDs resolved. A broad pronoun/deictic scan flagged 176 rows;
this is a review queue, not a measured ambiguity rate. No answers matched the
small abstention-phrase list, which alone does not establish the count of
appropriate unanswerable examples.

A deterministic 32-row source-linked review sample is saved in
`pokemon_rag/data/memo/full-preparation-20261128/audit/manual-review.jsonl`.
Thirteen selected rows were inspected and recorded in `reflection_audit_notes.json`;
the sample identified both supported facts and context-dependent or unsupported
questions. For example, one invents a requirement to have a Rare Candy before
battling Trainers, while another calls an S.S. Anne B1F location the first floor.
This partial inspection is not a factual-accuracy or contradiction-rate
estimate for all 437 records. Those metrics, completeness, and early-game
coverage need a fuller source review before producing a reviewed training set.

## Follow-up

Continue independent PPO and RAG evaluation. Review the 437 reflections and
construct an independently reviewed 110-question benchmark with a separate
critical-fact subset and explicit unanswerable cases. Then compare the specified
generated and reviewed-data trajectories, retaining epoch checkpoints. Test
FP32 optimizer/master-state training in a controlled comparison before drawing
conclusions about precision. A larger model is a later capacity test, not yet a
diagnosed requirement. Passing the proposed factual, hallucination and
abstention thresholds must be followed by state-conditioned planner evaluation
before MeMo guides PPO.
