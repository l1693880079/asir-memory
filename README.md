<div align="center">

# 🧠 阿sir Memory (`asir-memory`)

**Zero-Dependency Bionic Cognitive Memory Engine & MCP Server for AI Agents**

*Ebbinghaus forgetting curve · 4-layer promotion ladder · Cross-lingual CJK recall · 2-hop synaptic graph diffusion · Built-in 3D Nebula Brain UI*

[English](./README.md) · [简体中文](./README.zh-CN.md) · [Architecture](./docs/ARCHITECTURE.md) · [30+ Frameworks Ablation](./docs/BENCHMARKS-30.md)

[![Node.js](https://img.shields.io/badge/Node.js-%E2%89%A520-339933?logo=node.js&logoColor=white)](#quickstart)
[![Dependencies](https://img.shields.io/badge/Dependencies-0-brightgreen)](#why-asir-memory)
[![Protocol](https://img.shields.io/badge/MCP-JSON--RPC%202.0-blue)](#mcp-integration-claude-code--cursor--claude-desktop)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](./LICENSE)

</div>

---

## Why `asir-memory`?

Most AI agent memory frameworks ask you to deploy Docker, Neo4j, Qdrant/Postgres, and pay for LLM extraction + embedding calls on every turn — only to return duplicate questions, stale facts, or zero hits when you query English codebases in Chinese.

**`asir-memory`** takes the opposite engineering philosophy: **zero external dependencies, pure local CPU execution, neuroscience-inspired consolidation, and ruthless ablation discipline.**

### Core Selling Points

1. **Zero Dependencies, Runs Anywhere (Even on Android Phones)**
   - Pure Node.js ESM (`>= 20`), `dependencies: {}`. No Docker, no vector DB daemon, no Python venv, no external embedding API required.
   - Atomic disk writes (`tmp + rename`) + built-in `scrypt + AES` encrypted backup & restore.
2. **A Truly Living Bionic Brain (Not an Append-Only Dump)**
   - **Ebbinghaus Forgetting Curve** $R(t) = e^{-t/S}$ + `dueQueue` spaced-repetition review + automatic merge & reinforcement when similarity `> 0.82`.
   - **4-Layer Promotion Ladder (`LADDER`)**: Memories must earn promotion from `episode → fact → core` or `policy → world` by passing **minimum signals + minimum elapsed time + cross-session recurrence** gates — preventing one-off noise from polluting long-term identity.
   - **4-Tier Write Review Gate (`REVIEW_TIER`)**: `direct` (contextual/episode) → `review` (fact/decision) → `verify` (policy/world with sources) → `human` (core constraints).
   - **L1 → L2 → L3 Sleep Distillation & Action-Chain Crystallization**: Compresses repetitive trajectories into reusable policies and worldview rules (`5:1` compression).
3. **Battle-Tested Chinese / English Cross-Lingual Recall**
   - **Query-only technical bilingual synonym expansion** (never pollutes document TF/DF): proved **+25pp** Recall@3 lift on hard held-out queries ("Chinese colloquial query → English code identifier").
   - **Chinese Pinyin normalization** + CJK unigram/bigram tokenization (zero external segmenters).
   - **Same-skeleton query deduplication** + pure-question downweighting (`0.55×`), enforced across **both** lexical retrieval and 2-hop synaptic diffusion so duplicates never sneak back through neighbors.
   - **Strict Bi-Temporal Guard**: Filters both invalidated (`invalidAt`) **and** not-yet-effective (`validFrom > now`) facts in main scoring AND 2-hop graph expansion.
4. **Honest Negative Results (Anti-Hype Engineering)**
   - We audited 30+ open-source memory systems and kept only what survived ablation tests — explicitly documenting why **RRF fusion** (net negative when semantic arm is hash-projected, `0.869 → 0.833`) and **LightRAG dual-level boost** (zero gain on untagged natural queries) are disabled by default.
5. **Drop-in MCP Server + Built-in 3D Nebula Brain UI**
   - Ready-to-use stdio **MCP Server** (`bin/mcp-server.mjs`) for Claude Code, Cursor, Claude Desktop, Windsurf, and Antigravity.
   - Interactive **3D Nebula Brain Web UI** (`npm run ui`) to visualize neurons, synaptic links, retention decay, and trigger sleep consolidation.

---

## How `asir-memory` Differs from Mainstream Frameworks

| Capability | **asir-memory** | Mem0 | Graphiti (Zep) | LightRAG | MemOS |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **External Dependencies** | **0 (Pure Node ESM)** | Python + Vector DB + LLM | Neo4j + LLM | Python + Graph/Vector DB | Heavy stack |
| **Runs Offline / Edge / Mobile** | **Yes (ms latency)** | Requires DB + API | Requires Neo4j + API | Requires LLM | Partial |
| **LLM Cost per Recall** | **$0** | Embedding/LLM calls | LLM entity extraction | LLM query + graph | LLM pipeline |
| **Ebbinghaus Decay + Review Queue** | **Native** | No | No | No | Partial |
| **4-Layer Promotion + Write Gate** | **Signal × Time × Session** | ADD/UPD/DEL/NOOP | Temporal edges | Dual-level only | L1/L2/L3 |
| **Strict Bi-Temporal Guard (Past + Future)** | **Main + 2-Hop Graph** | No | Valid/Invalid | No | Partial |
| **Chinese Colloquial → English Code Recall** | **Native (+25pp proved)** | Depends on embedding | Depends on LLM | Depends on embedding | Good |
| **Same-Skeleton Dedup + Question Penalty** | **Native (Lex + Graph)** | Partial | No | No | No |
| **Zero-Dep MCP Server + 3D Brain UI** | **Built-in** | Separate / Cloud | Separate | Separate | Separate |
| **Publishes Honest Negative Ablations** | **Yes** | Rare | Rare | Rare | Rare |

---

## Architecture

```mermaid
flowchart LR
    U[Agent / MCP Client] --> R[Remember / Reconcile]
    R --> G{4-Tier Write Gate}
    G -->|direct| N[(Neurons + Synapses)]
    G -->|review / verify / human| P[Pending Audit Queue]
    P -->|approve| N

    Q[Query] --> L1[Lexical BM25 + CJK Bi-gram + Bilingual + Pinyin]
    L1 --> S1[Top-5 Seeds]
    S1 --> L2[2-Hop Synaptic Graph Diffusion]
    L1 --> M[Bi-Temporal & Same-Skeleton Dedup Filter]
    L2 --> M
    M --> OUT[Ranked Top-K Memories]

    N --> SL[Sleep Consolidation]
    SL --> D1[Ebbinghaus Decay & DueQueue]
    SL --> D2[LADDER Promotion + Action Crystallization]
    SL --> D3[L1 → L2 → L3 Distillation & Relink]
```

---

## Quickstart

```bash
git clone https://github.com/l1693880079/asir-memory.git
cd asir-memory

# Run reproducible cross-lingual & integrity benchmarks
npm test

# Store & recall memories via CLI
node bin/asir-memory.mjs remember "Provider gateway missing timeoutMs caused upstream requests to hang" --kind fact --tags network
node bin/asir-memory.mjs recall "为什么请求老是超时"
node bin/asir-memory.mjs sleep
node bin/asir-memory.mjs stats

# Launch interactive 3D Nebula Brain Web UI -> http://127.0.0.1:8765
npm run ui
```

---

## MCP Integration (Claude Code / Cursor / Claude Desktop)

Add `asir-memory` to your MCP config (`~/.claude.json`, `.cursor/mcp.json`, or `claude_desktop_config.json`):

```json
{
  "mcpServers": {
    "asir-memory": {
      "command": "node",
      "args": ["/absolute/path/to/asir-memory/bin/mcp-server.mjs"],
      "env": {
        "ASIR_MEMORY_DIR": "/path/to/your/memory-data"
      }
    }
  }
}
```

Exposed MCP Tools:
- `memory_remember` — Store/merge durable memories with kind, tags, and importance
- `memory_recall` — Cross-lingual BM25 + pinyin + 2-hop graph diffusion recall
- `memory_sleep` — Trigger Ebbinghaus decay, L1→L3 distillation, induction & relinking
- `memory_forget` — Reversible soft-delete to recycle bin
- `memory_due` — Spaced-repetition review queue
- `memory_stats` — Brain telemetry & retention distribution

---

## SDK Usage

```js
import { createMemory } from "./src/index.mjs";

const mem = createMemory({ dir: "./my-brain" });

mem.remember("Prefer 555nm warm sage paper UI theme over pure black.", {
  kind: "preference",
  tags: ["ui", "theme"],
  imp: 0.9,
});

const hits = mem.recall("护眼 主题 颜色", 5, { bilingual: true, graphPull: true });
console.log(hits);

mem.sleep();
mem.flush();
```

---

## Repository Layout

```text
asir-memory/
├── bin/
│   ├── asir-memory.mjs      # Standalone zero-dep CLI
│   └── mcp-server.mjs       # Standard stdio JSON-RPC 2.0 MCP Server
├── src/
│   ├── index.mjs            # Public SDK exports
│   ├── memory.mjs           # Core bionic engine (Ebbinghaus, BM25, 2-hop graphPull, encrypted I/O)
│   ├── layers.mjs           # LADDER promotion gates, REVIEW_TIER & action-chain crystallization
│   ├── embeddings.mjs       # Character n-gram cosine similarity
│   ├── pinyin.mjs           # Chinese pinyin normalizer
│   ├── distill.mjs          # L1 -> L2 -> L3 policy & worldview distillation
│   ├── induce.mjs           # Candidate clustering & induction
│   └── memory-seed.mjs      # External Markdown seed loader
├── ui/
│   ├── server.mjs           # Zero-dep HTTP server for 3D Nebula Brain UI
│   └── index.html           # Interactive 3D Nebula Brain canvas
├── benchmarks/
│   └── run-eval.mjs         # Reproducible cross-lingual & invariant test suite (`npm test`)
└── docs/
    ├── ARCHITECTURE.md      # Deep-dive cognitive design
    └── BENCHMARKS-30.md     # 30+ open-source memory frameworks comparison & negative ablations
```

---

## License

[MIT](./LICENSE)
