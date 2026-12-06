# Architecture Deep Dive

## 1. Cognitive Layers & Promotion Ladder (`src/layers.mjs`)

Instead of treating every sentence equally, `asir-memory` enforces a strict promotion ladder (`LADDER`):

| Source Kind | Target Kind | Min Signals (`max(reps, hits)`) | Min Elapsed Time | Min Sessions | Buffer Cap |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `episode` | `fact` | 3 | 10 min | 1 | 200 |
| `artifact` | `fact` | 3 | 1 hour | 1 | 100 |
| `fact` / `decision` | `core` | 5 | 24 hours | 2 | 50 |
| `policy` | `world` | 2 | 6 hours | 1 | 40 |

Write review tiers (`REVIEW_TIER`):
- `direct` (`contextual`, `episode`, `artifact`): stored immediately as active.
- `review` (`fact`, `decision`): enters pending review when audit mode is enabled.
- `verify` (`policy`, `world`): requires supporting source IDs.
- `human` (`core`): requires explicit human approval.

## 2. Retrieval Pipeline (`src/memory.mjs`)

1. **Query Tokenization & Expansion**:
   - CJK unigrams + bigrams + ASCII word tokens (`tokenizeRich`).
   - Query-only technical bilingual synonym expansion (`expandQuery`) — keeps document TF/DF clean.
   - Optional Chinese pinyin similarity (`src/pinyin.mjs`) for homophone resilience.
2. **Lexical BM25 + Retention Scoring**:
   - Filters `recycle`, `invalidAt`, and `validFrom > now` before scoring.
   - Modulates relevance by Ebbinghaus retention $R(t) = e^{-t/S}$ and importance.
3. **Same-Skeleton Deduplication & Question Downweighting**:
   - Collapses structurally identical paraphrases via `skeleton(text)` (`seenSig`).
   - Downweights pure interrogative memories (`0.55×`) so unanswered questions do not crowd out answers.
4. **2-Hop Synaptic Graph Diffusion (`graphPull`)**:
   - Expands from the top-5 lexical seeds along weighted synaptic edges (`hops = 2`, `damp = 0.5`).
   - Applies the exact same `seenSig`, `invalidAt`, and `validFrom > now` guards so zero-lexical-overlap neighbors can be surfaced safely without leaking duplicates or future/stale facts.

## 3. Sleep Consolidation & Distillation (`src/distill.mjs`, `src/induce.mjs`)

Running `mem.sleep()` + distillation executes:
- Ebbinghaus decay & `active → asleep` dormancy transitions.
- Spaced-repetition `dueQueue` scheduling.
- `L1 (episodes) → L2 (policies) → L3 (worldview)` distillation + action-chain crystallization (`crystallizeChain`).
- Synaptic edge relinking and capacity enforcement (`cap = 800` default).
