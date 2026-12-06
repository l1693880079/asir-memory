// memory-seed.mjs — Seed external Markdown notes into asir-memory (idempotent).
//
// Usage:
//   node memory-seed.mjs            # Import markdown notes
//   node memory-seed.mjs --dry      # Dry run without writing
//   node memory-seed.mjs --stats    # Print current memory stats
import { createMemory } from "./memory.mjs";
import { readFileSync, existsSync, writeFileSync } from "node:fs";
import { join, basename } from "node:path";
import { homedir } from "node:os";

const HOME = process.env.ASIR_MEMORY_HOME || homedir();
const WS = join(HOME, "workspaces");
const dry = process.argv.includes("--dry");
const onlyStats = process.argv.includes("--stats");
const exportPack = process.argv.includes("--export");
const mem = createMemory({ dir: process.env.ASIR_MEMORY_DIR || join(HOME, ".asir-memory") });

const DOMAIN_TAGS = [
  [/web|http|html|css|react|vue|vite|nginx|api|rest|graphql/i, "web"],
  [/node|python|rust|go|java|typescript|backend|server|grpc/i, "backend"],
  [/android|ios|kotlin|swift|apk|flutter|mobile/i, "mobile"],
  [/\bk8s\b|kube|docker|aws|azure|ci|cd|linux|container/i, "devops"],
  [/llm|agent|memory|rag|mcp|embedding|prompt|model/i, "ai"],
  [/sql|sqlite|postgres|redis|mongo|index|schema/i, "database"],
  [/test|bench|eval|ci|lint|debug|trace/i, "testing"],
  [/npm|pip|cargo|git|cli|build|compile/i, "tooling"],
  [/session|context|compaction|history|summary/i, "session"],
];

function tagsOf(text) {
  const out = new Set();
  for (const [re, tag] of DOMAIN_TAGS) if (re.test(text)) out.add(tag);
  return [...out].slice(0, 3);
}
function impOf(text) {
  if (/结论|负结果|必须记|坑|阻塞|纠正|作废|推翻|不可用|失败/.test(text)) return 0.85;
  if (/版本|端口|路径|命令|参数|PID|R=|token|http|www\.|/i.test(text) || /`/.test(text)) return 0.7;
  if (/^[-*|]|清单|表/.test(text)) return 0.6;
  return 0.5;
}
function kindOf(text) {
  if (/决定|改用|定下|选型|采用|方案是/.test(text)) return "decision";
  if (/工具|命令|参数|用法/.test(text)) return "artifact";
  if (/偏好|不要|必须|禁止|要求/.test(text)) return "pref";
  return "fact";
}

// ---- 切段：标题 → 段落 → 句子 ----
function unitsOfMd(src, path) {
  const out = [];
  const lines = src.split("\n");
  let head = basename(path);
  let buf = [];
  const flush = () => {
    const body = buf.join("\n").trim();
    buf = [];
    if (!body) return;
    const chunks = [];
    if (body.length <= 320) chunks.push(body);
    else {
      let cur = "";
      for (const piece of body.split(/(?<=[。；;！？.\n])/)) {
        if ((cur + piece).length > 300) { if (cur.trim()) chunks.push(cur.trim()); cur = piece; }
        else cur += piece;
      }
      if (cur.trim()) chunks.push(cur.trim());
    }
    for (const c of chunks) {
      const clean = c.replace(/```[a-z]*\n?/g, "").replace(/\s+/g, " ").trim();
      if (clean.length < 12) continue;
      // 只丢真正的噪声：分隔行（|---|---|）与纯数字行；带内容的表格行要留（工具清单就是表格）
      if (/^[-\s|:]+$/.test(clean)) continue;
      if ((clean.match(/[0-9]/g) || []).length > clean.length * 0.6) continue;
      const prose = clean.replace(/[|\-\s]/g, "");
      if (!/[A-Za-z\u4e00-\u9fa5]{2}/.test(prose)) continue;
      out.push({ text: `[${head}] ${clean.slice(0, 300)}`, src: path });
    }
  };
  for (const ln of lines) {
    const m = ln.match(/^(#{1,4})\s+(.*)$/);
    if (m) { flush(); head = m[2].trim().slice(0, 40); continue; }
    if (/^\s*$/.test(ln)) { flush(); continue; }
    buf.push(ln);
  }
  flush();
  return out;
}

const cliFiles = process.argv.slice(2).filter((a) => !a.startsWith("--"));
if (onlyStats) {
  console.log(JSON.stringify(mem.stats(), null, 2));
  process.exit(0);
}
if (!cliFiles.length) {
  console.log("Usage: node src/memory-seed.mjs <notes.md> [more.md ...] [--dry] [--stats]");
  process.exit(0);
}

const before = mem.stats();
let total = 0;
const per = [];
for (const filePath of cliFiles) {
  if (!existsSync(filePath)) { per.push({ file: basename(filePath), units: 0, note: "missing" }); continue; }
  const src = readFileSync(filePath, "utf8");
  let units = unitsOfMd(src, filePath);
  units.sort((a, b) => impOf(b.text) - impOf(a.text));
  units = units.slice(0, 200);
  if (!dry) {
    for (const u of units) {
      mem.remember(u.text, { kind: kindOf(u.text), tags: tagsOf(u.text), imp: impOf(u.text), src: { file: basename(u.src) } });
    }
  }
  total += units.length;
  per.push({ file: basename(filePath), units: units.length, note: "imported" });
}

if (!dry) mem.save();
const after = mem.stats();
console.log(dry ? "(dry-run, not written)" : "Seeded successfully:");
for (const p of per) console.log(`  ${String(p.units).padStart(4)}  ${p.file.padEnd(30)} ${p.note}`);
console.log(`\nNeurons: ${before.neurons} -> ${after.neurons} (candidates=${total}, merged=${total - (after.neurons - before.neurons)})`);
console.log("Stats:", JSON.stringify(after.buckets), "avgRetention=", after.avgRetention, "edges=", after.edges);
