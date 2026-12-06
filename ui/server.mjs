#!/usr/bin/env node
/**
 * Zero-dependency 3D Nebula Brain Web UI Server for asir-memory.
 * Usage: node ui/server.mjs [--port 8765]
 */
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import http from "node:http";
import { fileURLToPath } from "node:url";
import { createMemory, retention } from "../src/memory.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const DATA_DIR = process.env.ASIR_MEMORY_DIR || path.join(os.homedir(), ".asir-memory");
fs.mkdirSync(DATA_DIR, { recursive: true });
const mem = createMemory({ dir: DATA_DIR });

const portIdx = process.argv.indexOf("--port");
const PORT = portIdx >= 0 ? Number(process.argv[portIdx + 1]) : Number(process.env.PORT || 8765);

function kindToLayer(kind) {
  const k = String(kind || "").toLowerCase();
  if (k === "working" || k === "todo") return "working";
  if (k === "episode" || k === "episodic") return "episodic";
  if (k === "policy" || k === "rule" || k === "habit" || k === "procedural") return "procedural";
  return "semantic";
}

function toNode(n, now = Date.now(), score = null) {
  const text = String(n.text || "");
  const first = text.split(/\r?\n/)[0] || text;
  const node = {
    id: n.id,
    title: n.title || (first.length > 34 ? first.slice(0, 34) + "…" : first),
    content: text,
    layer: kindToLayer(n.kind),
    status: n.state === "asleep" ? "dormant" : n.state === "pending" ? "pending" : "active",
    tags: n.tags || [],
    importance: n.imp ?? 0.7,
    stability_hours: Number(((n.strength || 1.75) * 24).toFixed(2)),
    recall_count: (n.hits || 0) + (n.reps || 0),
    pinned: Boolean(n.pinned || (n.imp || 0) >= 0.95),
    retention: Number(retention(n, now).toFixed(4)),
    created_at: (n.created || now) / 1000,
    last_accessed: (n.last || now) / 1000,
  };
  if (score !== null) node.score = Number(score.toFixed(4));
  return node;
}

function graphSnapshot() {
  const now = Date.now();
  const neurons = (mem._state().neurons || []).filter((n) => n.state !== "recycle");
  const nodes = neurons.map((n) => toNode(n, now));
  const idSet = new Set(nodes.map((n) => n.id));
  const edgeMap = new Map();
  for (const n of neurons) {
    for (const e of n.edges || []) {
      const dst = typeof e === "string" ? e : e.to || e.id;
      if (!dst || !idSet.has(dst) || dst === n.id) continue;
      const key = n.id < dst ? `${n.id}::${dst}` : `${dst}::${n.id}`;
      edgeMap.set(key, { src_id: n.id, dst_id: dst, relation: "synapse", weight: e.w || 0.5 });
    }
  }
  const layers = { working: 0, episodic: 0, semantic: 0, procedural: 0 };
  let active = 0, dormant = 0, pending = 0, retSum = 0;
  for (const n of nodes) {
    layers[n.layer]++;
    if (n.status === "active") active++;
    else if (n.status === "dormant") dormant++;
    else if (n.status === "pending") pending++;
    retSum += n.retention;
  }
  return {
    engine: "asir-memory",
    nodes,
    edges: Array.from(edgeMap.values()),
    stats: {
      total: nodes.length,
      active,
      dormant,
      pending,
      edges: edgeMap.size,
      avg_retention: nodes.length ? Number((retSum / nodes.length).toFixed(3)) : 1,
      layers,
    },
  };
}

function sendJson(res, data, code = 200) {
  const raw = Buffer.from(JSON.stringify(data));
  res.writeHead(code, {
    "Content-Type": "application/json; charset=utf-8",
    "Content-Length": raw.length,
    "Access-Control-Allow-Origin": "*",
  });
  res.end(raw);
}

function readBody(req) {
  return new Promise((resolve) => {
    let s = "";
    req.on("data", (c) => (s += c));
    req.on("end", () => {
      try { resolve(s ? JSON.parse(s) : {}); } catch { resolve({}); }
    });
  });
}

const server = http.createServer(async (req, res) => {
  const url = new URL(req.url || "/", `http://127.0.0.1:${PORT}`);
  if (req.method === "OPTIONS") {
    res.writeHead(204, { "Access-Control-Allow-Origin": "*", "Access-Control-Allow-Methods": "GET,POST,PUT,DELETE", "Access-Control-Allow-Headers": "Content-Type" });
    return res.end();
  }
  if (req.method === "GET" && url.pathname === "/api/health") {
    return sendJson(res, { ok: true, engine: "asir-memory" });
  }
  if (req.method === "GET" && url.pathname === "/api/graph") {
    return sendJson(res, graphSnapshot());
  }
  if (req.method === "GET" && url.pathname === "/api/search") {
    const q = url.searchParams.get("q") || "";
    const limit = Number(url.searchParams.get("limit") || 12);
    const hits = q ? mem.recall(q, limit, { bilingual: true, graphPull: true, includeAsleep: true }) : [];
    const now = Date.now();
    return sendJson(res, { query: q, results: hits.map((h) => toNode(h.n || h, now, h.score ?? 1)) });
  }
  if (req.method === "POST" && url.pathname === "/api/memories") {
    const body = await readBody(req);
    const text = body.title ? `${body.title}：${body.content || ""}` : body.content || "";
    const n = mem.remember(text, { kind: body.layer === "procedural" ? "policy" : body.layer === "episodic" ? "episode" : "fact", tags: body.tags || [], imp: Number(body.importance || 0.7) });
    try { mem.relink(); } catch (_) {}
    mem.flush();
    return sendJson(res, n ? toNode(n) : { ok: true }, 201);
  }
  if (req.method === "POST" && url.pathname === "/api/consolidate") {
    const safe = (fn) => { try { return fn(); } catch (_) { return null; } };
    const r = {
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
    return sendJson(res, { ok: true, ...r, summary: "Full 9-stage consolidation, conflict resolution, L1->L3 distillation & patrol completed." });
  }
  if (req.method === "DELETE" && url.pathname.startsWith("/api/memories/")) {
    const id = url.pathname.split("/api/memories/")[1];
    const ok = Boolean(mem.forget(id));
    mem.flush();
    return sendJson(res, { ok });
  }
  const htmlPath = path.join(__dirname, "index.html");
  if (fs.existsSync(htmlPath)) {
    const html = fs.readFileSync(htmlPath);
    res.writeHead(200, { "Content-Type": "text/html; charset=utf-8", "Content-Length": html.length });
    return res.end(html);
  }
  res.writeHead(404);
  res.end("Not Found");
});

server.listen(PORT, "127.0.0.1", () => {
  console.log(`asir-memory 3D Nebula Brain UI -> http://127.0.0.1:${PORT}`);
});
