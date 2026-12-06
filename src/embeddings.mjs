// v9.5.0 · Dense Semantic Arm: local bge-small-zh (f16/q8) via llama-embedding JSON output.
// Adapted natively for Antigravity Android ARM64 ($PREFIX/bin/llama-embedding) and standard POSIX environments.
import { execFileSync } from "node:child_process";
import { existsSync } from "node:fs";
import os from "node:os";
import path from "node:path";

const HOME = process.env.ASIR_MEMORY_HOME || process.env.HOME || os.homedir();
const PREFIX = process.env.PREFIX || path.join(HOME, "usr");

function resolveBin() {
  const candidates = [
    process.env.NEKO_LLAMA_BIN,
    path.join(PREFIX, "bin", "llama-embedding"),
    "/usr/local/bin/llama-embedding",
    "/usr/bin/llama-embedding",
  ].filter(Boolean);
  for (const c of candidates) {
    if (existsSync(c)) return c;
  }
  return candidates[0] || "llama-embedding";
}

function resolveModel() {
  const candidates = [
    process.env.NEKO_EMBED_MODEL,
    path.join(HOME, ".gemini", "config", "neko-memory", "models", "bge-small-zh-f16.gguf"),
    path.join(HOME, ".asir-memory", "models", "bge-small-zh-f16.gguf"),
    path.join(HOME, "models", "bge-small-zh-f16.gguf"),
  ].filter(Boolean);
  for (const c of candidates) {
    if (existsSync(c)) return c;
  }
  return candidates[0];
}

export const BIN = resolveBin();
export const MODEL = resolveModel();
export const SEP = "<#sep#>";
export const DIM = 512;

export function available() {
  try {
    return Boolean(MODEL && BIN && existsSync(MODEL) && existsSync(BIN));
  } catch {
    return false;
  }
}

/** Batch compute normalized 512-dim embeddings; returns Float32Array[] or null on fallback. */
export function embedBatch(texts) {
  if (!available()) return null;
  const list = (texts || []).map((t) => String(t || "").replace(/\s+/g, " ").slice(0, 400)).filter(Boolean);
  if (!list.length) return null;
  let out;
  try {
    const libPath = path.join(PREFIX, "lib");
    out = execFileSync(
      BIN,
      [
        "-m", MODEL,
        "-p", list.join(SEP),
        "--embd-separator", SEP,
        "--embd-output-format", "json",
        "--embd-normalize", "2",
        "--pooling", "cls",
        "-c", "1024",
        "-t", "4",
        "--no-warmup",
      ],
      {
        env: {
          ...process.env,
          LD_LIBRARY_PATH: existsSync(libPath)
            ? (process.env.LD_LIBRARY_PATH ? `${libPath}:${process.env.LD_LIBRARY_PATH}` : libPath)
            : process.env.LD_LIBRARY_PATH,
        },
        encoding: "utf8",
        maxBuffer: 64 * 1048576,
        timeout: 120000,
        stdio: ["ignore", "pipe", "ignore"],
      }
    );
  } catch {
    return null;
  }
  try {
    const j = JSON.parse(out);
    const arr = (j.data || []).map((x) => Float32Array.from(x.embedding));
    return arr.length === list.length ? arr : null;
  } catch {
    return null;
  }
}

export function cosine(a, b) {
  if (!a || !b || a.length !== b.length) return 0;
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return Math.max(-1, Math.min(1, s));
}

export function pack(vec) {
  const i8 = new Int8Array(vec.length);
  for (let i = 0; i < vec.length; i++) i8[i] = Math.max(-127, Math.min(127, Math.round(vec[i] * 127)));
  return Buffer.from(i8.buffer).toString("base64");
}

export function unpack(b64) {
  const buf = Buffer.from(String(b64 || ""), "base64");
  if (!buf.length) return null;
  const i8 = new Int8Array(buf.buffer, buf.byteOffset, buf.length);
  const f = new Float32Array(i8.length);
  for (let i = 0; i < i8.length; i++) f[i] = i8[i] / 127;
  return f;
}
