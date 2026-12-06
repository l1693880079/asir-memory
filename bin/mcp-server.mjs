#!/usr/bin/env node
/**
 * asir-memory MCP Server (Model Context Protocol, JSON-RPC 2.0 over stdio).
 * Zero external dependencies — works out-of-the-box with Claude Code, Claude Desktop,
 * Cursor, Windsurf, Cline, and any MCP-compatible AI agent.
 */
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import readline from "node:readline";
import { createMemory, retention } from "../src/memory.mjs";

const DATA_DIR = process.env.ASIR_MEMORY_DIR || path.join(os.homedir(), ".asir-memory");
fs.mkdirSync(DATA_DIR, { recursive: true });
const mem = createMemory({ dir: DATA_DIR });

const TOOLS = [
  {
    name: "memory_remember",
    description:
      "Store a durable memory neuron. Automatically deduplicates/reinforces when similarity > 0.82 and links synaptic edges.",
    inputSchema: {
      type: "object",
      properties: {
        text: { type: "string", description: "Memory content to store" },
        kind: {
          type: "string",
          enum: ["fact", "episode", "policy", "preference", "decision", "working"],
          default: "fact",
        },
        tags: { type: "array", items: { type: "string" }, description: "Topic tags" },
        importance: { type: "number", minimum: 0, maximum: 1, default: 0.7 },
      },
      required: ["text"],
    },
  },
  {
    name: "memory_recall",
    description:
      "Recall top relevant memories using BM25 + bilingual tech synonym expansion + Chinese pinyin + 2-hop synaptic graph diffusion + same-skeleton deduplication.",
    inputSchema: {
      type: "object",
      properties: {
        query: { type: "string", description: "Search query (supports Chinese, English, or mixed)" },
        limit: { type: "integer", minimum: 1, maximum: 30, default: 6 },
        includeAsleep: { type: "boolean", default: false },
      },
      required: ["query"],
    },
  },
  {
    name: "memory_sleep",
    description:
      "Run a full sleep consolidation cycle: Ebbinghaus decay, L1->L2->L3 distillation, induction, action-chain crystallization, synaptic relinking, and capacity enforcement.",
    inputSchema: { type: "object", properties: {} },
  },
  {
    name: "memory_forget",
    description: "Soft-delete a memory neuron by ID into the reversible recycle bin.",
    inputSchema: {
      type: "object",
      properties: { id: { type: "string" } },
      required: ["id"],
    },
  },
  {
    name: "memory_due",
    description: "List memories currently due for spaced-repetition review.",
    inputSchema: { type: "object", properties: {} },
  },
  {
    name: "memory_stats",
    description: "Return bionic memory telemetry (neuron count, retention buckets, edges, layers).",
    inputSchema: { type: "object", properties: {} },
  },
];

function handleToolCall(name, args = {}) {
  const now = Date.now();
  switch (name) {
    case "memory_remember": {
      const n = mem.remember(args.text, {
        kind: args.kind || "fact",
        tags: Array.isArray(args.tags) ? args.tags : [],
        imp: typeof args.importance === "number" ? args.importance : 0.7,
        src: "mcp",
      });
      try { mem.relink(); } catch (_) {}
      mem.flush();
      return { stored: n || { merged: true } };
    }
    case "memory_recall": {
      const hits = mem.recall(args.query || "", args.limit || 6, {
        includeAsleep: Boolean(args.includeAsleep),
        bilingual: true,
        graphPull: true,
      });
      mem.flush();
      return {
        query: args.query,
        results: hits.map((h) => {
          const n = h.n || h;
          return {
            id: n.id,
            text: n.text,
            kind: n.kind,
            tags: n.tags || [],
            retention: Number(retention(n, now).toFixed(3)),
            score: Number((h.score ?? h.final ?? 1).toFixed(4)),
          };
        }),
      };
    }
    case "memory_sleep": {
      const safe = (fn) => { try { return fn(); } catch (e) { return { error: String(e?.message || e) }; } };
      const out = {
        ok: true,
        decay: safe(() => mem.decayTick()),
        hippo: safe(() => mem.consolidateHippo()),
        conflicts: safe(() => mem.autoResolveConflicts()),
        distilled: safe(() => mem.distillNow()),
        induced: safe(() => mem.induceNow()),
        crystallized: safe(() => mem.crystallizeNow()),
        relinked: safe(() => mem.relink()),
        capacity: safe(() => mem.enforceCapacity()),
        patrol: safe(() => mem.patrol()?.stats),
      };
      mem.flush();
      return out;
    }
    case "memory_forget": {
      const ok = Boolean(mem.forget(args.id));
      mem.flush();
      return { ok, id: args.id };
    }
    case "memory_due":
      return { due: mem.dueQueue() };
    case "memory_stats":
      return mem.stats();
    default:
      throw new Error(`Unknown tool: ${name}`);
  }
}

function send(msg) {
  process.stdout.write(JSON.stringify(msg) + "\n");
}

const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
rl.on("line", (line) => {
  const trimmed = line.trim();
  if (!trimmed) return;
  let req;
  try {
    req = JSON.parse(trimmed);
  } catch {
    return;
  }
  const { id, method, params } = req;
  if (method === "notifications/initialized") return;

  try {
    if (method === "initialize") {
      send({
        jsonrpc: "2.0",
        id,
        result: {
          protocolVersion: "2024-11-05",
          capabilities: { tools: {} },
          serverInfo: { name: "asir-memory", version: "1.0.0" },
        },
      });
    } else if (method === "tools/list") {
      send({ jsonrpc: "2.0", id, result: { tools: TOOLS } });
    } else if (method === "tools/call") {
      const out = handleToolCall(params?.name, params?.arguments || {});
      send({
        jsonrpc: "2.0",
        id,
        result: { content: [{ type: "text", text: JSON.stringify(out, null, 2) }] },
      });
    } else if (id !== undefined) {
      send({
        jsonrpc: "2.0",
        id,
        error: { code: -32601, message: `Method not found: ${method}` },
      });
    }
  } catch (err) {
    if (id !== undefined) {
      send({
        jsonrpc: "2.0",
        id,
        error: { code: -32000, message: err?.message || String(err) },
      });
    }
  }
});
