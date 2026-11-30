# Pokémon Red early-game knowledge benchmark: draft

`knowledge-benchmark-draft-v1.json` contains 40 independently phrased questions:
8 each in geography, story progression, battle facts, conditional/relational
reasoning, and unanswerable current-save questions. It focuses on the path to
the Boulder Badge. This is a **draft**: the same author assembled the corpus
and cases, and the references have not received independent human review.
Do not report benchmark accuracy or use the examples as a launch gate yet.

The validation at `pokemon_rag/data/knowledge-benchmark-draft-v1-review-v3/`
checked all answerable references against Canonical Red v1, checked the
unanswerable cases have no asserted source answer, and found no exact question
matches against the 3,104 canonical examples, the earlier 437 reflections,
the eight earlier RAG evaluation questions, or the overfit-diagnostic exact,
paraphrase and unseen questions. Its SHA-256 is
`b43f776c2d1ff7e199c2b10e6b21f154d96c8f20a6586609ff5c2a38366ee789`.
Exact text matching cannot detect semantic paraphrases, topical leakage, or
incorrect reference answers; an independent reviewer must check those.

`review.jsonl` in the validation directory contains the source records,
reference answers and empty review fields. Reviewers should independently
check each question, expected answer, source, Gen I/version scope and
answerability, and record ambiguities or unsupported assumptions. Avoid
looking at candidate models' responses while checking the reference answer.
Record reviewer identity and version any corrections; do not quietly edit the
test set after inspecting model results.

For later K0–K8 comparisons, keep these questions and the executive prompt
fixed, with the expected answers and source record IDs hidden from the model.
Score answer correctness, incomplete answers, contradictions, unwarranted
claims and appropriate abstention separately. Save full prompts, responses,
timing and retrieved/source provenance; apply source-grounding judgments only
where actual source passages are present. Report each case and reviewed counts,
not just an aggregate percentage. Dynamic state questions require exactly the
state stated in the prompt, with no access to the user's live emulator state.

`early-relational-qa-draft.json` is a separate set of 14 candidate training
examples, not part of the frozen corpus. It includes ten answerable and four
unanswerable examples. Some topics intentionally overlap this draft benchmark;
exact string differences do not eliminate semantic leakage. Independently
review and split the cases before any training or benchmark promotion.

To repeat the automated checks and create a new review directory:

```sh
python -m pokemon_rag.knowledge.benchmark \
  --benchmark research/pokered/knowledge-benchmark-draft-v1.json \
  --corpus pokemon_rag/data/canonical-red-v1 \
  --exclude-questions pokemon_rag/evaluation_cases.json \
  --exclude-questions research/memo_overfit/verified_facts.jsonl \
  --exclude-questions research/memo_overfit/unseen_questions.jsonl \
  --exclude-questions pokemon_rag/data/memo/full-preparation-20261128/reflections.jsonl \
  --output pokemon_rag/data/knowledge-benchmark-review-NEW
```
