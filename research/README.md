# Research and test scope

The active research material supports the B0–B7 controlled PPO comparisons and
the L0–L5 guidance comparisons: experiment definitions, scorecards and fixed
states, the original PPO launcher, battle and curriculum evidence, and the
RAG and MeMo knowledge sources. Related goal-conditioning investigations and
the separate spatial condition in the completed 5M suite remain for context.
Frozen exploration matrices are retained at their existing paths to preserve
their identities and references; they do not change B0–B7 or L0–L5.

Separate visual-novelty, exploratory spatial, older navigation and concurrent
teacher-run tests and research were moved into
`archive/non-matrix-research-20261204.zip`. Its `MANIFEST.json` lists original
paths, sizes and SHA-256 hashes. The archive includes previously untracked
material and should be preserved if these changes are committed or copied.
To inspect the contents from the repository root:

```bash
unzip -l archive/non-matrix-research-20261204.zip
```

To restore a particular file without overwriting a newer copy:

```bash
unzip -n archive/non-matrix-research-20261204.zip 'tests/test_visual_novelty.py'
```

Training outputs, checkpoints and the active run's pinned sources remain in
their existing locations. See [experiment monitoring](controlled_experiments/monitoring.md)
for read-only status and evaluation commands.
