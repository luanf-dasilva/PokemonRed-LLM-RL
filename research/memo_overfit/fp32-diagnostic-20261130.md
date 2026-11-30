# FP32 precision diagnostic: initial attempt

The matched full-FP32 diagnostic has **not completed**. The first attempt used
the same 16 source-checked facts, seed, learning rate, question sets and
10-epoch protocol as the earlier BF16 overfit diagnostic. It used FP32 CUDA
parameters and AdamW with foreach disabled. On the first optimizer step it
ran out of GPU memory: the 8,188 MiB RTX 4060 had approximately 5 MiB free
when another 20 MiB allocation was requested. No FP32 epoch completed and no
training comparison can be reported.

The attempt did record 50 FP32 baseline answers before training under
`pokemon_rag/data/memo/overfit-fp32-20261130/`. Sixteen decoded answers differ
from the earlier BF16 baseline's 50 answers. Both baselines had 0/16 strict
matches on the exact training questions and 0/16 on the paraphrases; strict
text equality is not semantic grading, and no new independent human review has
been conducted. These baseline observations do not diagnose whether precision
caused the prior memory-model failures.

`pokemon_rag.knowledge.fp32_diagnostic --offload-optimizer` is a lower-GPU-memory
retry: the model and gradients remain FP32 on CUDA, while FP32 master weights
and AdamW state are held on CPU. A two-step CPU unit test matches ordinary
FP32 AdamW on a small tensor. It is not a complete validation of the 0.5B-model
training path. The CPU optimizer placement and non-foreach implementation
differ from the earlier BF16 CUDA run, so any comparison must report this
confound. Check actual optimizer-state dtypes in `training.jsonl`.

The retry is guarded by a temperature supervisor which only signals its own
child process group and waits for a sustained cool start. Its current output
and event log are `pokemon_rag/data/memo/overfit-fp32-offload-20261130/` and
`pokemon_rag/data/memo/overfit-fp32-offload-20261130-thermal.jsonl`. During
preparation the active PPO run continued and CPU temperatures repeatedly
exceeded the guard's threshold; the retry had not yet started. Do not treat
the absence of results as a negative model result. Once the run actually
finishes, compare loss, gradient/parameter changes, optimizer-state dtype,
exact and paraphrased answers, held-out responses, unanswerable responses,
latency and resource use. All semantic accuracy must be manually reviewed.
