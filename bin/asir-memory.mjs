#!/usr/bin/env node
/**
 * asir-memory CLI — Zero-dependency bionic cognitive memory tool.
 */
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { spawn } from "node:child_process";
import { fileURLToPath } from "node:url";
import { createMemory, retention } from "../src/memory.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const DATA_DIR = process.env.ASIR_MEMORY_DIR || path.join(os.homedir(), ".asir-memory");
fs.mkdirSync(DATA_DIR, { recursive: true });

const args = process.argv.slice(2);
const cmd = args[0] || "help";

if (cmd === "mcp") {
  const child = spawn(process.execPath, [path.join(__dirname, "mcp-server.mjs")], { stdio: "inherit" });
  child.on("exit", (code) => process.exit(code ?? 0));
} else if (cmd === "ui") {
  const child = spawn(process.execPath, [path.join(__dirname, "..", "ui", "server.mjs"), ...args.slice(1)], { stdio: "inherit" });
  child.on("exit", (code) => process.exit(code ?? 0));
} else {
  const mem = createMemory({ dir: DATA_DIR });
  const getFlag = (name, fb = "") => {
    const i = args.indexOf("--" + name);
    return i >= 0 && i + 1 < args.length ? args[i + 1] : fb;
  };
  const positional = () =>
    args.slice(1).filter((a, i, arr) => !a.startsWith("--") && !(i > 0 && arr[i - 1].startsWith("--"))).join(" ");

  if (cmd === "remember" || cmd === "add") {
    const text = positional();
    const tags = getFlag("tags", "").split(",").map((s) => s.trim()).filter(Boolean);
    const n = mem.remember(text, {
      kind: getFlag("kind", "fact"),
      tags,
      imp: Number(getFlag("imp", "0.75")),
      src: "cli",
    });
    try { mem.relink(); } catch (_) {}
    mem.flush();
    console.log(JSON.stringify(n || { merged: true }, null, 2));
  } else if (cmd === "recall" || cmd === "search") {
    const query = positional();
    const k = Number(getFlag("k", "6"));
    const hits = mem.recall(query, k, { bilingual: true, graphPull: true, includeAsleep: args.includes("--all") });
    mem.flush();
    const now = Date.now();
    console.log(
      JSON.stringify(
        hits.map((h) => {
          const n = h.n || h;
          return {
            id: n.id,
            kind: n.kind,
            text: n.text,
            tags: n.tags || [],
            retention: Number(retention(n, now).toFixed(3)),
            score: Number((h.score ?? h.final ?? 1).toFixed(4)),
          };
        }),
        null,
        2
      )
    );
  } else if (cmd === "sleep" || cmd === "consolidate") {
    if (args[1] && !args[1].startsWith("--")) {
      const ok = Boolean(mem.sleep(args[1]));
      mem.flush();
      console.log(JSON.stringify({ ok, id: args[1], state: "asleep" }, null, 2));
    } else {
      const safe = (fn) => { try { return fn(); } catch (e) { return { error: String(e?.message || e) }; } };
      const res = {
        decay: safe(() => mem.decayTick()),
        hippo: safe(() => mem.consolidateHippo()),
        conflicts: safe(() => mem.autoResolveConflicts()),
        distilled: safe(() => mem.distillNow()),
        induced: safe(() => mem.induceNow()),
        crystallized: safe(() => mem.crystallizeNow()),
        relinked: safe(() => mem.relink()),
        capacity: safe(() => mem.enforceCapacity()),
        patrol: safe(() => mem.patrol()),
      };
      mem.flush();
      console.log(JSON.stringify(res, null, 2));
    }
  } else if (cmd === "patrol") {
    const r = mem.patrol();
    mem.flush();
    console.log(JSON.stringify(r, null, 2));
  } else if (cmd === "stats") {
    console.log(JSON.stringify(mem.stats(), null, 2));
  } else if (cmd === "due") {
    console.log(JSON.stringify(mem.dueQueue(), null, 2));
  } else if (cmd === "forget") {
    const ok = Boolean(mem.forget(args[1]));
    mem.flush();
    console.log(JSON.stringify({ ok, id: args[1] }));
  } else if (cmd === "restore") {
    const ok = Boolean(mem.restore(args[1]));
    mem.flush();
    console.log(JSON.stringify({ ok, id: args[1] }));
  } else if (cmd === "trash") {
    console.log(JSON.stringify(mem.recycleBin(), null, 2));
  } else {
    console.log(`asir-memory v1.0.0 — Zero-dependency Bionic Agent Memory

Usage:
  asir-memory remember "<text>" [--kind fact|episode|policy|preference] [--tags a,b] [--imp 0.8]
  asir-memory recall "<query>" [--k 6] [--all]
  asir-memory sleep                Run decay, L1->L3 distillation & synaptic relink
  asir-memory stats | due | trash  Inspect brain telemetry, review queue & recycle bin
  asir-memory forget <id>          Move neuron to recycle bin
  asir-memory restore <id>         Restore neuron from recycle bin
  asir-memory mcp                  Start stdio JSON-RPC 2.0 MCP Server
  asir-memory ui [--port 8765]     Start interactive 3D Nebula Brain Web UI`);
  }
}
