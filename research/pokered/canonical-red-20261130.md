# Canonical Pokémon Red corpus: initial build

The local artifact `pokemon_rag/data/canonical-red-1982c0c7-v4-20261130` was
built on November 30, 2026. Raw snapshots and generated datasets are ignored by
Git; this document, the source hash manifest, implementation, and small
retrieval development cases are tracked. Existing corpora and checkpoints were
not overwritten.

## Sources and boundaries

- pret/pokered revision `1982c0c7c5fee5ce28c6e3406cca1f4dc6b2b9c7`;
  SHA-256 of the downloaded source archive:
  `6f1333e842786d4ed71a8c8adb4938b08dd1dc419eb92df30984bdd931e15cbe`.
  The extractor verifies all 665 consumed or scanned source files against
  [canonical_source_manifest.json](canonical_source_manifest.json).
- Bulbapedia Pokémon Red/Blue walkthrough parts 1–17, downloaded HTML cached
  locally; records retain page revision when available and cached HTML hashes.
- Four previously curated progression/geography/gym records, with a hash of
  the curated source file; the underlying upstream revision is unknown.
- 151 PokéAPI Pokémon endpoint snapshots, each hashed individually. Import is
  restricted to explicitly tagged `red-blue` positive-level level-up moves;
  modern types, abilities, base stats, and unrelated version groups are omitted.
- StrategyWiki returned HTTP 403 and is not included. No attempt was made to
  bypass that access control.

The result contains **1,555 records**: 151 species, 165 moves, 151
disassembly learnsets, 391 trainer-party table entries, 82 explicit type
matchups, 78 static directional map connections, 57 land/water wild encounter
tables, 97 item price-table entries, 228 walkthrough sections, four curated
records, and 151 API learnsets. It also contains 152 candidate wiki tables
quarantined for human version and semantic review, 3,104 deterministic
training QA pairs, and 1,635 indexed chunks. The maximum indexed length was
checked at 220 tokenizer tokens, including headings and special tokens.

An audit compares level-up entries above level one between the two structured
sources. It reports one apparent spelling difference: pret `HI_JUMP_KICK`
versus PokéAPI `high-jump-kick`, both on Hitmonlee's level-48 entry. This has
not been automatically resolved; the audit does not compare level-one moves,
TM/HM compatibility, evolution, trainer moves, or initial moves.

The index and deterministic QA are generated from the canonical records, but
the QA currently covers structured disassembly facts and curated story facts,
not every fact in the prose or API snapshots. QA provenance is stored outside
the model's question/answer inputs. No memory model was trained for this build.
Source attribution and machine parsing are not equivalent to human or
emulator verification. Map connections ignore collision and story locks;
the extractor intentionally excludes 561 static warps and 244 dynamic warps.
Encounter slot weights are conditional on an encounter and fishing and static
encounters are omitted. Special move effects and nominal accuracy require
separate mechanics; listed item prices do not prove purchase availability.

## Retrieval development check

On [eight record-labelled independently phrased queries](canonical-retrieval-cases.json),
dense retrieval achieved Hit Rate@4 **7/8** and MRR@4 **0.688**; hybrid
retrieval achieved **7/8** and **0.729**. Hybrid missed the labelled Brock
trainer-party record; dense missed the labelled Geodude species record. Other
relevant material may be returned even when the single expected record is not.
These are small development checks of retrieval, not an answer-accuracy or
gameplay benchmark. Full raw results are stored with the local artifact in
`retrieval-evaluation.json`.

## Rebuild source data

From the repository root, download the pinned source archive and extract it to
a **new** directory. Verify the archive hash against the value above. The
existing ingestion commands separately cache the walkthrough and build its
sections; they respect robots.txt and stop on access errors.

```sh
curl -fL https://codeload.github.com/pret/pokered/tar.gz/1982c0c7c5fee5ce28c6e3406cca1f4dc6b2b9c7 \
  -o pokemon_rag/data/pret-1982c0c7.tar.gz
sha256sum pokemon_rag/data/pret-1982c0c7.tar.gz
mkdir pokemon_rag/data/pret-pokered-full-1982c0c7
tar -xzf pokemon_rag/data/pret-1982c0c7.tar.gz --strip-components=1 \
  -C pokemon_rag/data/pret-pokered-full-1982c0c7
python -m pokemon_rag.ingest
python -m pokemon_rag.ingest_expanded --site bulbapedia --include-later \
  --output pokemon_rag/data/full-walkthrough-new
python -m pokemon_rag.knowledge.pokeapi --output pokemon_rag/data/pokeapi-new
python -m pokemon_rag.knowledge.build \
  --source-dir pokemon_rag/data/pret-pokered-full-1982c0c7 \
  --legacy-sections pokemon_rag/data/full-walkthrough-new/sections.json \
  --pokeapi-dir pokemon_rag/data/pokeapi-new \
  --output pokemon_rag/data/canonical-red-new
python -m pokemon_rag.build_index --data-dir pokemon_rag/data/canonical-red-new
python -m pokemon_rag.knowledge.audit_pokeapi \
  --canonical pokemon_rag/data/canonical-red-new/canonical.jsonl \
  --source-dir pokemon_rag/data/pret-pokered-full-1982c0c7 \
  --output pokemon_rag/data/canonical-red-new/pokeapi-audit.json
python -m pokemon_rag.knowledge.evaluate_retrieval \
  --data-dir pokemon_rag/data/canonical-red-new \
  --output pokemon_rag/data/canonical-red-new/retrieval-evaluation.json
```

The paths above are examples; choose new paths when the originals already
exist. PokéAPI data is a current content-hashed snapshot, so downloading it
later can produce a different corpus hash. Reusing the same cached HTML and
API snapshots, source archive, and software versions gives a more meaningful
rebuild than assuming a current web response matches an older one.
