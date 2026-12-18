# L1–L5 executive-only draft-case pilot

This is a wiring diagnostic, not the six-condition L0–L5 PPO experiment. It uses two unreviewed draft states: P02 (Viridian, parcel not obtained) and P03 (Viridian, parcel held but not delivered). The cases and outputs have not been independently reviewed for correctness or checked for memory-training overlap. L0 has no executive and is not represented here. Each L1–L5 executive arm received the same fixed state, objective and factual questions for each case. The Qwen executive, RAG index, memory checkpoint, source files and input cases were hashed in the local protocol.

| Arm | Executive context | Valid output schema | Compiles to current goal interface | Abstentions |
| --- | --- | ---: | ---: | ---: |
| L1 | Heuristic rules | 2/2 | 2/2 | 0 |
| L2 | LLM only | 2/2 | 0/2 | 0 |
| L3 | LLM + top-4 RAG | 2/2 | 0/2 | 0 |
| L4 | LLM + trained memory | 2/2 | 0/2 | 1 |
| L5 | LLM + trained memory + top-4 RAG | 2/2 | 0/2 | 0 |

The seven noncompiling LLM responses used natural-language `COMPLETE_EVENT` targets that the current goal compiler does not accept. The heuristic outputs compiled to the Viridian Mart and Oak's Lab map goals. The memory-only P02 response abstained. The two L3 responses supplied no evidence IDs, which the current RAG goal selector would also reject. Valid JSON is not evidence of factual correctness or executability; for example, one combined-memory response tells the player to deliver the parcel to a nonexistent Viridian "Gym Shop." Generated memory IDs are not source citations. No fallback was silently applied.

The pilot took about 63 seconds excluding model loading, while the oracle queue remained active. These timings and two cases are not meaningful estimates of model quality or performance. Full raw responses and retrieved/memory contexts, hashes and settings are in `pokemon_rag/data/l-guidance-executive-pilot-20261202/{protocol.json,results.jsonl,summary.json,goal-compilation-audit.json}`.

The remaining integration work includes a shared checkpointable multiworker runner, common goal lifecycle and explicit rejection handling for all L0–L5 arms; validation of memory and plan correctness; and evidence that the fixed policy changes behavior appropriately when the objective changes. The current oracle study has not yet established that acceptance criterion. Do not treat this pilot as justification for a 5M L0–L5 launch.

To reproduce with the local Qwen model, pinned RAG data and memory checkpoint available, choose a fresh output path:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python \
  -m pokemon_rag.llm_guidance_pilot --case-ids P02 P03 \
  --output pokemon_rag/data/l-guidance-executive-pilot-replay
```
