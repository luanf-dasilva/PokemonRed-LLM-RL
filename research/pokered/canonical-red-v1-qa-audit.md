# Canonical Red v1: QA distribution and initial review

The integrity snapshot is `pokemon_rag/data/canonical-red-v1/`; its manifest
records the exact artifact hashes and copies the relevant source code. The
working tree was dirty at freeze time, so the listed Git commit alone is not a
complete source-code reference. No existing corpus files were overwritten.

The machine audit checked all 3,104 rows for valid record references,
duplicate or conflicting identical questions, regeneration from canonical
records, and source-file hashes. It found no exact duplicate questions, no
conflicting identical questions, and no mismatches among 418 distinct local
source files referenced by the records. These checks cannot establish factual
correctness; they reuse the parser and generator, and they do not detect
semantic duplicates. The full local results and an unscored 45-row
stratified review queue are in `pokemon_rag/data/canonical-red-v1-audit/`.

| Record category used to generate QA | Questions | Share |
| --- | ---: | ---: |
| Species | 1,057 | 34.05% |
| Learnsets | 728 | 23.45% |
| Moves | 660 | 21.26% |
| Trainer-party tables | 391 | 12.60% |
| Type matchups | 82 | 2.64% |
| Map connections | 78 | 2.51% |
| Wild encounters | 57 | 1.84% |
| Item prices | 45 | 1.45% |
| Story progression | 6 | 0.19% |

These labels are record types, not a validated classification of learning
capabilities. The current templates have no explicit unanswerable examples and
do not generate the requested multi-record strategic or conditional examples.
The original walkthrough and PokéAPI records are present in the shared corpus,
but the deterministic generator currently produces no direct QA from them.
Balancing by copying or paraphrasing facts would not add new verified coverage.

The corpus author inspected a small source-linked sample, including Ultra Ball
pricing, Rattata's Hyper Fang learnset, the Viridian west connection, Pin
Missile's base-data value, Abra's type, Brock's party, Water versus Fire,
and the Red branch of Viridian Forest. These matched the cited source bytes.
This is not an independently reviewed or statistically representative sample.
The inspection identified two practical quality concerns:

- Cave and tower encounter questions call the internal land table a “grass
  encounter table,” even where no grass appears in gameplay. The data is
  source-attributed, but the wording can mislead the model.
- Questions such as “Youngster party 1” use the disassembly's internal class
  and index; without a verified trainer/location mapping they are not useful
  player-facing guidance and may include unused entries.

Do not silently repair the frozen baseline. Review and fix such wording in a
new dataset version, and independently review a representative source-linked
sample before treating any accuracy estimate as reliable. The independently
phrased early-game benchmark in `knowledge-benchmark-draft-v1.json` is a draft,
not independently human-reviewed; it has no exact-question overlap with the
3,104 training questions. A lack of exact overlap does not rule out paraphrase
or topic overlap.
