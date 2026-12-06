# 30+ Open-Source Agent Memory Frameworks — Comparative Study & Honest Ablations

This document summarizes our source-level audit of 12 flagship open-source agent memory systems (out of 178 deduplicated repositories swept) and the exact ablation results that shaped `asir-memory`.

## 1. Core Mechanisms Adopted vs. Rejected

| Framework | Key Idea | Status in `asir-memory` | Real Ablation Outcome |
| :--- | :--- | :---: | :--- |
| **MemOS** | L1 Trajectory → L2 Policy → L3 Worldview distillation | Adopted | ~5:1 compression with preserved answerability |
| **mem0** | ADD / UPDATE / DELETE / NOOP write reconciliation | Adopted (`reconcileWrite`) | Prevents near-duplicate clutter |
| **Graphiti** | Bi-temporal `validFrom` / `invalidAt` | Adopted (stricter) | Guards both main recall and 2-hop graph diffusion |
| **OpenBiliClaw** | Layered promotion thresholds (`signals × interval × cap`) | Adopted (`LADDER`) | Eliminates single-turn noise promotion |
| **agentmemory** | 3-stream recall + Ebbinghaus + sketch→crystallize | Adopted (`graphPull` + `crystallizeChain`) | Surfaces zero-lexical-overlap neighbors |
| **dsh-memory** | Tiered write review (`direct / review / verify / human`) | Adopted (`REVIEW_TIER`) | Protects core constraints from silent drift |
| **LightRAG** | Dual-level entity + theme boost | **Disabled by default** | Zero gain (`0.929 → 0.929`) on untagged natural queries |
| **RRF Rank Fusion** | Reciprocal Rank Fusion across lexical + hash semantic + graph | **Disabled by default** | Net negative (`MRR 0.869 → 0.833`) without a dense neural embedding arm |

## 2. Key Engineering Pitfalls Uncovered by Testing

1. **Same-skeleton duplicates sneaking back via graph neighbors**: After deduplicating lexical results with `seenSig`, graph expansion initially pulled the duplicate back in as a neighbor. Fixed by sharing `seenSig` across both lexical and graph stages.
2. **Stale & future facts leaking through 2-hop diffusion**: `validFrom > now` and `invalidAt` checks must run inside both the primary scoring loop AND the `graphPull` loop.
3. **Graph arm killed by score floor**: Newly pulled graph neighbors initially carried lexical `score = 0` and got pruned by the minimum floor. Fixed with a dedicated graph score `0.35 × activation × strengthFactor`.
4. **Honest held-out discipline**: Improvements measured on the tuning set (`eval1: 0.929 → 1.000`) are never counted as generalization proof; only un-tuned hard cross-lingual queries (`eval3: 0.375 → 0.625`, **+25pp**) are reported as real lift.

Reproduce the core verification & cross-lingual ablation suite locally:

```bash
npm test
```
