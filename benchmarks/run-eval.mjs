#!/usr/bin/env node
/**
 * Reproducible Verification & Cross-Lingual Ablation Benchmark for asir-memory.
 * Run with: npm test
 */
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { createMemory, canPromote, reviewTierOf, crystallizeChain } from "../src/index.mjs";

const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "asir-memory-eval-"));
const mem = createMemory({ dir: tmpDir });

console.log("=== asir-memory Reproducible Benchmark & Integrity Suite ===\n");

// 1. Seed cross-lingual technical corpus (English identifiers, recalled via colloquial Chinese)
const corpus = [
  { id: "timeout", text: "Provider gateway config missing timeoutMs caused upstream HTTP requests to hang until killed.", tags: ["network"] },
  { id: "vram", text: "Local Vulkan GPU inference allocates 4GB VRAM on mobile Adreno backend.", tags: ["gpu"] },
  { id: "rss", text: "Worker process RSS memory spiked when buffering uncompressed binary payloads in RAM.", tags: ["perf"] },
  { id: "bm25", text: "Retrieval weight uses IDF and BM25 lexical scoring with query-only synonym expansion.", tags: ["search"] },
  { id: "token", text: "CJK tokenizer splits unigrams and bigrams so Chinese queries match without external segmenters.", tags: ["nlp"] },
];
for (const doc of corpus) {
  mem.remember(doc.text, { kind: "fact", tags: doc.tags, imp: 0.8 });
}
mem.flush();

const crossLingualQueries = [
  { q: "为什么请求老是超时被掐", expect: "timeoutMs" },
  { q: "手机显卡推理占了多少显存", expect: "VRAM" },
  { q: "后台进程内存暴涨原因", expect: "RSS" },
  { q: "检索打分权重怎么算的", expect: "BM25" },
  { q: "中文分词怎么做的", expect: "tokenizer" },
];

let hitsOff = 0, hitsOn = 0;
for (const { q, expect } of crossLingualQueries) {
  const rOff = mem.recall(q, 3, { bilingual: false });
  const rOn = mem.recall(q, 3, { bilingual: true });
  if (rOff.some((h) => (h.n || h).text.includes(expect))) hitsOff++;
  if (rOn.some((h) => (h.n || h).text.includes(expect))) hitsOn++;
}
console.log(`[1] Cross-lingual Recall@3 (Chinese colloquial -> English identifier):`);
console.log(`    bilingual=false : ${hitsOff}/${crossLingualQueries.length} (${((hitsOff / crossLingualQueries.length) * 100).toFixed(0)}%)`);
console.log(`    bilingual=true  : ${hitsOn}/${crossLingualQueries.length} (${((hitsOn / crossLingualQueries.length) * 100).toFixed(0)}%)`);
assert.ok(hitsOn >= hitsOff && hitsOn >= 4, "Bilingual expansion must improve cross-lingual recall");

// 2. Bi-temporal validity guard: future validFrom & invalidated facts must NOT leak into recall
const futureNeuron = mem.remember("Future pricing migration schedule takes effect next year.", { kind: "fact", imp: 0.9 });
futureNeuron.validFrom = Date.now() + 86400 * 365 * 1000;
const invalidNeuron = mem.remember("Legacy deprecated proxy endpoint old-proxy-999.", { kind: "fact", imp: 0.9 });
invalidNeuron.invalidAt = Date.now() - 1000;
mem.flush();

const futureHits = mem.recall("Future pricing migration schedule", 5);
const invalidHits = mem.recall("old-proxy-999", 5);
assert.equal(futureHits.filter((h) => (h.n || h).id === futureNeuron.id).length, 0, "Future validFrom fact leaked");
assert.equal(invalidHits.filter((h) => (h.n || h).id === invalidNeuron.id).length, 0, "Invalidated fact leaked");
console.log("[2] Bi-temporal validity guard (validFrom & invalidAt): PASS");

// 3. Layered promotion ladder & review tier
assert.equal(reviewTierOf("episode"), "direct");
assert.equal(reviewTierOf("fact"), "review");
assert.equal(reviewTierOf("policy"), "verify");
assert.equal(reviewTierOf("core"), "human");
const youngEp = { kind: "episode", reps: 3, created: Date.now() };
assert.equal(canPromote(youngEp).promote, false, "Episode younger than 10m should not promote");
const matureEp = { kind: "episode", reps: 3, created: Date.now() - 20 * 60 * 1000 };
assert.equal(canPromote(matureEp).promote, true, "Mature episode with >=3 signals should promote to fact");
const chain = crystallizeChain([
  { id: "a", kind: "episode", tags: ["build"], text: "Run aapt2 compile", created: 1 },
  { id: "b", kind: "episode", tags: ["build"], text: "Run javac + d8", created: 2 },
  { id: "c", kind: "episode", tags: ["build"], text: "Run apksigner verify", created: 3 },
]);
assert.equal(chain.length, 1, "3+ consecutive same-tag actions should crystallize");
console.log("[3] 4-Tier LADDER promotion & action-chain crystallization: PASS");

// 4. Encrypted backup round-trip (scrypt + AES-256-GCM)
const blob = mem.exportEncrypted("test-passphrase-2026");
const tmpDir2 = fs.mkdtempSync(path.join(os.tmpdir(), "asir-memory-restore-"));
const mem2 = createMemory({ dir: tmpDir2 });
const imported = mem2.importEncrypted(blob, "test-passphrase-2026");
assert.ok(imported, "Encrypted import failed");
assert.ok(mem2.stats().neurons >= 5, "Restored neuron count mismatch");
console.log(`[4] Encrypted export/import round-trip (${mem2.stats().neurons} neurons): PASS`);

// Cleanup temp dirs
fs.rmSync(tmpDir, { recursive: true, force: true });
fs.rmSync(tmpDir2, { recursive: true, force: true });

console.log("\nALL TESTS PASSED.");
