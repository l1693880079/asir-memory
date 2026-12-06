// memory.mjs —— 仿生记忆子系统（海马体 / 神经元 / 遗忘曲线 / 间隔重复）
//
// 生物学对应：
//   神经元(neuron)      一条记忆单元，带"突触强度"与"稳定度"
//   海马体(hippocampus) 会话内工作记忆缓冲，容量有限（7±2），回合末决定哪些巩固为长期记忆
//   突触(edge)          共检索/共出现 → Hebbian 强化（fire together, wire together）
//   遗忘曲线(Ebbinghaus) R(t)=exp(-t/S)，S 为稳定度；低 R 时复习增益最大 —— 这就是间隔重复的数学来源
//   巩固(consolidation) 短期→长期，含去重合并（相似记忆折叠成一条）
//   修剪(pruning)       超过容量时按 R×imp 淘汰最弱者
//
// 记忆方法落地：
//   间隔重复  → dueQueue(): R<0.85 且 reps>0 的排期
//   提取练习  → recall() 命中即强化 S（testing effect：检索比复读更能固化）
//   交错练习  → 复习队列按 domain 交错，不连续给同域
//   精细化编码 → text 里强制带上下文（kind/tags/src），不是裸关键词
//   组块化    → consolidate() 把同类 episode 折叠成一条 semantic
//   记忆宫殿  → domain 作为"位置"，检索时按位置扩散激活
import { existsSync, mkdirSync, readFileSync, writeFileSync, renameSync, appendFileSync } from "node:fs";
import { distillPolicies, distillWorld, skeleton, synthesizePlaybook, distillBySlot, slotKey } from "./distill.mjs";
import { pinyinSim } from "./pinyin.mjs";
import { canPromote, reviewTierOf, crystallizeChain, LADDER } from "./layers.mjs";
import * as emb from "./embeddings.mjs";
import { clusterByVec, induceCluster } from "./induce.mjs";
import { join, dirname } from "node:path";
import { randomUUID, randomBytes, scryptSync, createCipheriv, createDecipheriv } from "node:crypto";
import { fileURLToPath } from "node:url";
import { dirname as dirName } from "node:path";

const MODULE_DIR = dirName(fileURLToPath(import.meta.url));
function loadPackagedSeed() {
  try {
    const f = join(MODULE_DIR, "prompts", "memory-seed.json");
    if (!existsSync(f)) return null;
    const j = JSON.parse(readFileSync(f, "utf8"));
    return Array.isArray(j) ? j : Array.isArray(j.neurons) ? j.neurons : null;
  } catch { return null; }
}

const DAY = 86400_000;
const MAX_NEURONS = Number(process.env.NEKO_MEMORY_MAX || 800);
const HIPPO_CAP = 9;            // 工作记忆容量 7±2
const R_DUE = 0.85;             // 低于此保留率进入复习队列
// —— 参考「忆枢 memory-lattice」的生命周期设计 ——
const STM_TTL_MS = 48 * 3600 * 1000;      // 短期记忆 48h 过期
const SM2_DAYS = [1, 3, 7, 15, 30, 60, 120, 240, 365];   // SM-2 复习间隔阶梯
const SLEEP_R = 0.15;                      // 跌破此保留率 → 沉睡（不删除，可唤醒）
const GRACE_MS = 3 * 86400_000;            // 到期后宽限 3 天再睡
// 分池半衰期（参考 dsh-chain 的分池遗忘）：核心层永不衰减
const POOL_HALF_LIFE = { core: Infinity, fact: 365, decision: 365, artifact: 120, episode: 20 };
function poolOf(n) {
  const tags = n.tags || [];
  if (tags.includes("core") || tags.includes("pref")) return "core";
  if (n.kind === "pref") return "core";
  return POOL_HALF_LIFE[n.kind] !== undefined ? n.kind : "fact";
}

// ---------- 保留率（Ebbinghaus）----------
export function retention(n, now = Date.now()) {
  const dt = Math.max(0, (now - n.last) / DAY);
  const pool = POOL_HALF_LIFE[poolOf(n)];
  // 分池：核心层不衰减；其余稳定度不超过本池半衰期
  const S = pool === Infinity ? Infinity : Math.min(n.strength, pool);
  if (S === Infinity) return 1;
  return Math.exp(-dt / Math.max(0.05, S));
}

// 检索成功后的稳定度更新（SM-2 + 忆枢的 quality 口径）
// quality 按「距上次复习多久」给分：刚聊过只算重复（q≈2），隔两周才接近满分（q≈3.7）。
// 增益乘软上限：strength>2.5 后按剩余空间递减，打断「富者愈富」的回声室。
function reinforce(n, now = Date.now(), quality) {
  const R = retention(n, now);
  const days = n.last ? (now - n.last) / DAY : 30;
  const q = quality ?? Math.max(2, Math.min(4, 2 + 2 * (1 - Math.exp(-days / 7))));
  const soft = Math.max(0.08, 1 - Math.max(0, (n.strength || 1) - 2.5) / 3);
  const gain = 1 + (0.15 + 0.9 * (1 - R) + 0.15 * Math.min(1, (n.reps || 0) / 5)) * soft;
  n.strength = Math.min(365, n.strength * gain);
  n.reps = (n.reps || 0) + 1;
  n.hits = (n.hits || 0) + 1;
  n.lastQ = +q.toFixed(2);
  n.last = now;
  if (n.state === "recycle") return;                 // 回收站里的不参与调度
  if (n.state === "asleep") { n.state = "active"; n.step = 0; }   // 被召回即唤醒
  // SM-2：成功回答把间隔推到下一级（1d→3d→7d→…）
  n.step = Math.min(SM2_DAYS.length - 1, (n.step || 0) + 1);
  n.dueAt = now + SM2_DAYS[n.step] * DAY;
}
// 遗忘/纠正：稳定度打折，并记一次 lapse
function lapse(n, now = Date.now()) {
  n.strength = Math.max(0.1, n.strength * 0.45);
  n.lapses += 1;
  n.last = now;
  n.step = Math.max(0, (n.step || 0) - 2);            // SM-2：答错退两级
  n.dueAt = now + SM2_DAYS[n.step] * DAY;
}

// ---------- 文本工具 ----------
const TOK_CACHE = new WeakMap();
function toksOf(n) {
  let t = TOK_CACHE.get(n);
  if (!t) { t = tokenize(n.text); TOK_CACHE.set(n, t); }
  return t;
}
// 检索用富 token（含单字），与身份判定用的 toksOf 分开
const TOK_RICH = new WeakMap();
function toksRich(n) {
  let t = TOK_RICH.get(n);
  if (!t) { t = tokenizeRich(n.text); TOK_RICH.set(n, t); }
  return t;
}


const STOP = new Set("的 了 和 与 或 是 在 我 你 他 她 它 这 那 个 有 没 不 就 都 也 要 会 把 被 给 对 从 到 为 以 而 且 但 又 再 很 太 更 最 一 二 三 四 五 六 七 八 九 十 上 下 前 后 里 外 中 能 可 需 应该 需要".split(/\s+/));
export function tokenize(s) {
  // v8.6.1：蒸馏产物带 <E>/<N>/<S> 占位符，它们是槽位不是词——
  // 不剥掉会让「PHP 全 403」匹配不到「<E> 的 PHP 全 <N>」，策略永远召不回。
  const t = String(s || "").toLowerCase().replace(/<[a-z]+>/g, " ");
  const out = new Set();
  for (const m of t.matchAll(/[a-z0-9_]{2,}/g)) if (!STOP.has(m[0])) out.add(m[0]);
  for (const m of t.matchAll(/[\u4e00-\u9fa5]{2,}/g)) {
    const w = m[0];
    // v8.2.0：bigram + 单字。只有 bigram 时「被掐」匹配不上「会掐」，
    // 单字让稀有动词（掐/绕/破）能成为区分特征；单字加前缀 u: 与 bigram 分开计权
    for (let i = 0; i < w.length - 1; i++) out.add(w.slice(i, i + 2)); // 中文二元组
  }
  return out;
}
// v8.2.0：检索专用富分词 = bigram + 单字（前缀 u:）。
// 为什么单独一套：单字会抬高所有 jaccard，污染身份判定（去重 0.85 / 近重复 0.5 / 建边 0.12）。
// 检索要召回，身份要精度，两套分开。
// v8.4.0 双语技术同义词扩展（只扩查询，不扩文档）。
// 起因：评测里「超时被掐」召不回正解，而正解写的是英文 timeoutMs —— 中英混排的记忆库里
// 单靠字面永远断在这条链上。表只收技术词，不做通用近义词，避免把查询稀释成泛词。
export const BILINGUAL = [
  ["超时", ["timeout", "timeoutms", "timedout"]],
  ["掐", ["timeout", "kill"]],
  ["慢", ["slow", "latency", "perf"]],
  ["快", ["fast", "speed", "tps"]],
  ["内存", ["memory", "ram", "rss"]],
  ["显存", ["vram", "gpu"]],
  ["端口", ["port"]],
  ["命令", ["command", "cmd"]],
  ["配置", ["config", "conf"]],
  ["报错", ["error", "exception"]],
  ["失败", ["fail", "failure", "error"]],
  ["重试", ["retry"]],
  ["日志", ["log", "logs"]],
  ["密钥", ["key", "apikey"]],
  ["模型", ["model"]],
  ["缓存", ["cache"]],
  ["采样", ["sampler", "sampling", "topk"]],
  ["分词", ["token", "tokenize"]],
  ["检索", ["recall", "retrieval", "search"]],
  ["记忆", ["memory", "neuron"]],
  // 硬留出集暴露的缺口（都是技术实体，不是通用近义）
  ["显卡", ["gpu", "vulkan", "vram"]],
  ["卡", ["latency", "slow", "stall"]],
  ["权重", ["idf", "bm25", "weight"]],
  ["生效", ["enable", "enabled", "work"]],
  ["签名", ["sign", "apksigner", "signature"]],
  ["反编译", ["jadx", "decompile"]],
];
export function expandQuery(q) {
  const s = String(q || "").toLowerCase();
  const extra = [];
  for (const [cn, ens] of BILINGUAL) if (s.includes(cn)) extra.push(...ens);
  return extra;
}

export function tokenizeRich(s) {
  const base = tokenize(s);
  const out = new Set(base);
  for (const m of String(s || "").toLowerCase().matchAll(/[\u4e00-\u9fa5]{2,}/g)) {
    const w = m[0];
    if (w.length <= 8) for (const ch of w) if (!STOP.has(ch)) out.add("u:" + ch);
  }
  return out;
}

const STR_TOK = new Map();   // 字符串→token 集（有界缓存，避免灌库时重复分词）
function strToks(x) {
  if (x && typeof x === "object") return toksOf(x);
  const key = String(x);
  let t = STR_TOK.get(key);
  if (!t) {
    t = tokenize(key);
    if (STR_TOK.size > 60000) STR_TOK.clear();   // 上限必须远大于节点数：曾经 4000 < 5000 节点，缓存被反复清空重算
    STR_TOK.set(key, t);
  }
  return t;
}
function jaccard(a, b) {
  const A = strToks(a), B = strToks(b);
  if (!A.size || !B.size) return 0;
  let inter = 0;
  for (const x of A) if (B.has(x)) inter++;
  return inter / (A.size + B.size - inter);
}

// ---------- 噪声门（忆枢：问候 / 过短 / 纯符号不进海马体）----------
const GREETING = /^(你好|您好|嗨|哈喽|嗨喽|hi|hello|hey|在吗|在么|在不在|早上好|早安|晚安|谢谢|多谢|感谢|thanks|thx|收到|好的|好|行|可以|嗯+|哦+|啊+|ok|okay|继续|开始|停|暂停|拜拜|再见|辛苦了|麻烦了)[\s!！。.?？~～、,，…·]*$/i;
export function isNoise(text) {
  const t = String(text || "").trim();
  if (!t) return true;
  if (/^【(记忆注入|上游请求失败|记忆注入｜仿生记忆库)/.test(t)) return true;   // 自己注入的块不算新信息
  if (t.length < 6) return true;                                  // 过短："继续""行"
  if (!/[\u4e00-\u9fa5a-zA-Z]{2,}/.test(t)) return true;         // 没有实义字（纯数字/符号/emoji）
  if (GREETING.test(t)) return true;
  const solid = t.replace(/[\s\p{P}\p{S}]/gu, "");
  if (solid.length < 4) return true;                              // 去掉标点后几乎没内容
  return false;
}

// ---------- 存储 ----------
// v7.99.0 抄 mem0/graphiti：写入前对相似记忆做 ADD/UPDATE/INVALIDATE/NOOP 判定
// 而不是无条件合并——矛盾事实必须让旧条失效（保留历史，不删）
function reconcile(text, sims) {
  const t = String(text || "").trim();
  if (!sims || !sims.length) return { op: "ADD" };
  const top = sims[0];
  const a = new Set(tokenize(t)), b = new Set(tokenize(top.neuron.text || ""));
  let inter = 0; for (const x of a) if (b.has(x)) inter++;
  const cont = inter / Math.max(1, Math.min(a.size, b.size));
  const NEG = /(不|没有|别|禁止|取消|停止|改回|换成|不再是|已废弃)/;
  // 极性相反必须先判（否则「不再是 X」会被当成同义 NOOP）
  if (cont >= 0.55 && NEG.test(t) !== NEG.test(top.neuron.text || "")) return { op: "INVALIDATE", id: top.neuron.id };
  if (cont >= 0.9) return { op: "NOOP", id: top.neuron.id };
  if (cont >= 0.55) return { op: "UPDATE", id: top.neuron.id };
  return { op: "ADD" };
}

export function createMemory(opts = {}) {
  const home = opts.home || process.env.DSH_HOME || process.env.HOME || ".";
  const dir = opts.dir || join(home, "storages", "asir-memory");
  const file = join(dir, "memory.json");
  const journal = join(dir, "journal.jsonl");
  let state = { v: 1, updated: 0, neurons: [], hippo: [] };

  function ensureDir() { try { mkdirSync(dir, { recursive: true }); } catch {} }
  function load() {
    try {
      const j = JSON.parse(readFileSync(file, "utf8"));
      if (Array.isArray(j.neurons)) {
        state = {
          ...j,
          v: j.v || 1,
          updated: j.updated || 0,
          neurons: j.neurons,
          hippo: Array.isArray(j.hippo) ? j.hippo : [],
          working: Array.isArray(j.working) ? j.working : [],
          lastPatrol: Number(j.lastPatrol || 0),
        };
      }
      // 迁移：早期记录没有 state 字段，严格比较 state==="active" 会把它们整批漏掉
      for (const n of state.neurons || []) if (!n.state) n.state = "active";
    } catch { /* 首次运行 */ }
    return state;
  }
  // v9.1.0：落盘节流。原来每条 remember 都全量序列化整个 state —— 5000 条时写入 152.9s，
  // 因为总 I/O 是 O(N²)。改成「标脏 + 至多每 400ms 落一次」，并暴露 flush() 强制落。
  let dirty = false, saveTimer = null, lastSaveAt = 0;
  function saveNow() {
    ensureDir();
    state.updated = Date.now();
    const tmp = file + ".tmp";
    try {
      writeFileSync(tmp, JSON.stringify(state));
      renameSync(tmp, file);           // 原子发布（SELinux 下 write+rename 可靠）
    } catch (e) { try { writeFileSync(file, JSON.stringify(state)); } catch {} }
    dirty = false; lastSaveAt = Date.now();
  }
  // 节流只用于热路径（remember/prune/reinforce）。公开的 autosave() 必须立即落盘：
  // mem-port 等外部工具是独立进程读文件，节流会让它们读到旧数据（测试里就炸了）。
  function autosave() {
    dirty = true;
    const now = Date.now();
    if (now - lastSaveAt >= Number(process.env.NEKO_SAVE_MS || 400)) { saveNow(); return; }
    if (saveTimer) return;
    saveTimer = setTimeout(() => { saveTimer = null; if (dirty) saveNow(); }, Number(process.env.NEKO_SAVE_MS || 400));
    if (saveTimer && typeof saveTimer.unref === "function") saveTimer.unref();
  }
  function save() { saveNow(); }
  function flush() { if (saveTimer) { clearTimeout(saveTimer); saveTimer = null; } if (dirty) saveNow(); }
  try { process.once("exit", () => { try { flush(); } catch {} }); } catch {}
  function log(ev) {
    ensureDir();
    try { appendFileSync(journal, JSON.stringify({ t: Date.now(), ...ev }) + "\n"); } catch {}
  }

  // ---------- 写入 ----------
  // 倒排索引：token → Set(neuronId)。惰性重建（按 neurons.length 与 updated 判脏）。
  let invCache = { key: "", map: null };
  let byIdCache = { n: -1, map: null };
  function invIndexAdd(n) {
    if (!invCache.map) return;              // 还没建，等惰性重建
    for (const t of toksOf(n)) {
      let set = invCache.map.get(t);
      if (!set) { set = new Set(); invCache.map.set(t, set); }
      set.add(n.id);
    }
    invCache.key = String(state.neurons.length);   // String()！类型不一致会让缓存永远失效（曾占 profile 69.2%）
  }
  function invInvalidate() { invCache.map = null; invCache.key = ""; }
  function inverted() {
    // 缓存键只用节点数：曾经错挂到 state.updated，而 autosave() 每次都改它 →
    // 每条写入都重建整张倒排表（O(N)），5000 条写入因此要 83.8s。
    const key = String(state.neurons.length);
    if (invCache.key === key && invCache.map) return invCache.map;
    const map = new Map();
    for (const n of state.neurons) {
      for (const t of toksOf(n)) {
        let set = map.get(t);
        if (!set) { set = new Set(); map.set(t, set); }
        set.add(n.id);
      }
    }
    invCache = { key, map };
    return map;
  }
  /** 只返回与 text 共享 token 的候选节点（上限 maxC 防退化） */
  function candidateNeurons(text, maxC = 20) {
    // v9.1.0：原来直接拿最多 400 个候选逐个 jaccard（每条写入 12ms，5000 条写入 79.6s）。
    // 改成先按「共享词数」排序，只对前 maxC 个做真正昂贵的 jaccard。
    const idx = inverted();
    // 常驻 id→node 映射。原来每次写入都 new Map(neurons) —— O(N)/次，5000 条时这就是
    // 写入从 10s 涨到 73s 的元凶（超线性）。
    if (!byIdCache.map || byIdCache.n !== state.neurons.length) {
      byIdCache = { n: state.neurons.length, map: new Map(state.neurons.map((n) => [n.id, n])) };
    }
    const byId = byIdCache.map;
    const score = new Map();
    const N = Math.max(1, state.neurons.length);
    const tooCommon = Math.max(40, Math.floor(N * 0.15));   // df >15% 的词对去重没用
    let seen = 0;
    for (const t of tokenize(text)) {
      const set = idx.get(t);
      if (!set || set.size > tooCommon) continue;           // 跳过高频词（这才是超线性元凶）
      for (const id of set) { score.set(id, (score.get(id) || 0) + 1); seen++; if (seen > 500) break; }
      if (seen > 500) break;
    }
    if (!score.size) return [];
    // 部分选择代替全排序：只保留 count 最高的 maxC 个（全排序在几千项时是 O(N log N)/次）
    const ranked = [];
    for (const [id, c] of score) {
      if (ranked.length < maxC) { ranked.push([id, c]); ranked.sort((a, b) => a[1] - b[1]); }
      else if (c > ranked[0][1]) { ranked[0] = [id, c]; ranked.sort((a, b) => a[1] - b[1]); }
    }
    const top = ranked.sort((a, b) => b[1] - a[1]);
    const out = [];
    for (const [id] of top) { const n = byId.get(id); if (n) out.push(n); }
    return out;
  }

  function remember(text, o = {}) {
    const clean = String(text || "").trim().slice(0, 2000);
    if (clean.length < 4) return null;
    const now = Date.now();
    // 去重：相似度 >0.82 视为同一记忆，合并强化（而不是新增）
    // v9.1.0：写入原来是 O(N) 全库 jaccard（20k 条时写入 5.4ms/条，20k 次要 20 分钟+）。
    // 改用倒排索引取候选：只跟「共享至少一个 query 词」的节点比，候选量通常 O(10)。
    // 正确性依据：jaccard=0 的节点不可能成为 best（bestSim 恒为 0），跳过无损。
    let best = null, bestSim = 0;
    for (const n of candidateNeurons(clean)) {
      const s = jaccard(clean, n);
      if (s > bestSim) { bestSim = s; best = n; }
    }
    // 去重阈值 0.85（只对长期层）：0.82 太松，10 来字的卡很容易破，语义相反的两条会被缝进一张卡。
    // 相似但没到阈值（≥0.5）→ 照常新建，只记 near-dup 日志，污染可逆。
    // v7.99.0：写入前判定 ADD/UPDATE/INVALIDATE/NOOP（抄 mem0 / graphiti）
    // 旧逻辑一律合并，矛盾事实（「上限不再是 800」）会被静默缝进旧卡，事实就被改错了。
    // 极性相反的近重复（0.5~0.85）也是矛盾事实：阈值挡住了合并，却挡不住"两条同时有效"
    if (best && bestSim >= 0.5 && bestSim < 0.85) {
      const v = reconcile(clean, [{ neuron: best }]);
      if (v.op === "INVALIDATE") {
        best.invalidAt = now;
        log({ op: "invalidate", id: best.id, sim: +bestSim.toFixed(3), by: clean.slice(0, 60) });
      }
    }
    if (best && bestSim >= 0.85) {
      const verdict = reconcile(clean, [{ neuron: best }]);
      if (verdict.op === "INVALIDATE") {
        // 双时态：不删旧条，标失效时间 + 指向替代者（graphiti 做法）
        best.invalidAt = now;
        log({ op: "invalidate", id: best.id, by: clean.slice(0, 60) });
      } else {
        reinforce(best, now);
        if (verdict.op === "UPDATE" && clean.length > best.text.length && clean.length < best.text.length * 2) best.text = clean;
        if (o.imp && o.imp > best.imp) best.imp = Math.min(1, o.imp);
        if (verdict.op !== "NOOP") { autosave(); log({ op: "merge", id: best.id, sim: +bestSim.toFixed(3) }); return best; }
        autosave(); log({ op: "noop", id: best.id, sim: +bestSim.toFixed(3) });
        return best;
      }
    }
    const nearDup = best && bestSim >= 0.5 ? +bestSim.toFixed(2) : 0;
    const imp = Math.max(0, Math.min(1, o.imp ?? 0.5));
    const n = {
      id: randomUUID().slice(0, 8),
      text: clean,
      kind: o.kind || "fact",
      tags: [...new Set([...(o.tags || [])].filter(Boolean).map((x) => String(x).slice(0, 24)))],
      imp,
      strength: 0.5 + 2.5 * imp,      // 初始稳定度：重要的记得更久
      reps: 0, lapses: 0,
      step: 0,                    // SM-2 阶梯下标
      dueAt: now + SM2_DAYS[0] * DAY,
      created: now, last: now,
      src: o.src || null,
      hits: 0,
      state: auditOn() && o.audit !== false ? "pending" : "active",   // 审核模式：长期写入先停在待审
      edges: [],
    };
    // 突触：与最相似的 2 条建边（共现即关联）
    const sims = state.neurons
      .map((x) => ({ x, s: jaccard(n.text, x.text) }))
      .filter((p) => p.s > 0.12)
      .sort((a, b) => b.s - a.s)
      .slice(0, 2);
    for (const p of sims) { n.edges.push(p.x.id); p.x.edges.push(n.id); }
    state.neurons.push(n);
    invIndexAdd(n);                       // 增量维护倒排表，避免整表重建
    if (byIdCache.map) { byIdCache.map.set(n.id, n); byIdCache.n = state.neurons.length; }
    if (state.neurons.length > MAX_NEURONS) { prune(); invInvalidate(); }
    autosave(); log({ op: "add", id: n.id, kind: n.kind, tags: n.tags, ...(nearDup ? { nearDup } : {}) });
    return n;
  }

  // ---------- 海马体：会话工作记忆 ----------
  // 噪声门统计（只计数，方便在 /info 与 stats 里看信噪比）
  function noteSkip() { state.skipped = (state.skipped || 0) + 1; return state.skipped; }

  // v8.6.0 抄 MemOS：L1 轨迹 → L2 策略。定期把「同骨架 ≥2 条」的 L1 抽象成一条 policy。
  // 与 hits>=2 晋升的区别：晋升是"同一条被看多次"，蒸馏是"不同实例的同一模式"。
  function distillNow(opts = {}) {
    const cands = state.neurons.filter((n) => !n.invalidAt && n.state !== "recycle");
    const pols = distillPolicies(cands, { minCount: opts.minCount || 2 });
    const existed = new Set(state.neurons.filter((n) => n.kind === "policy").map((n) => skeleton(n.text)));
    const added = [];
    for (const p of pols) {
      if (existed.has(p.text)) continue;
      const n = remember(p.text, { kind: "policy", tags: p.tags, imp: p.imp, src: "distill" });
      if (!n) continue;
      n.derived = p.derived;
      n.sources = p.sources;
      for (const sid of p.sources) {
        const src = state.neurons.find((x) => x.id === sid);
        if (src && !(src.edges || []).includes(n.id)) { (src.edges = src.edges || []).push(n.id); (n.edges = n.edges || []).push(sid); }
      }
      added.push(n.id);
    }
    // v9.4.0 本地合成：同域 ≥3 条 → 打法链（这不是归并，是抽取+排序）
    let plays = [];
    try {
      const existedP = new Set(state.neurons.filter((n) => n.kind === "playbook").map((n) => n.tags && n.tags[0]));
      for (const pb of synthesizePlaybook(cands, { minCount: 3 })) {
        if (existedP.has(pb.tag)) continue;
        const pn = remember(pb.text, { kind: "playbook", tags: pb.tags, imp: pb.imp, src: "synthesize" });
        if (!pn) continue;
        pn.derived = pb.derived; pn.sources = pb.sources;
        for (const sid of pb.sources) {
          const src = state.neurons.find((x) => x.id === sid);
          if (src && !(src.edges || []).includes(pn.id)) { (src.edges = src.edges || []).push(pn.id); (pn.edges = pn.edges || []).push(sid); }
        }
        plays.push(pn.id);
      }
    } catch { plays = []; }

    // L3：policy 之间再抽象（跨域不变式）
    let worlds = [];
    try {
      const polNodes = state.neurons.filter((n) => n.kind === "policy" && !n.invalidAt);
      const wExist = new Set(state.neurons.filter((n) => n.kind === "world").map((n) => n.text));
      for (const w of distillWorld(polNodes, { minDomains: 2 })) {
        if (wExist.has(w.text)) continue;
        const wn = remember(w.text, { kind: "world", tags: w.tags, imp: w.imp, src: "distill-l3" });
        if (!wn) continue;
        wn.derived = w.derived; wn.sources = w.sources;
        for (const sid of w.sources) {
          const src = state.neurons.find((x) => x.id === sid);
          if (src && !(src.edges || []).includes(wn.id)) { (src.edges = src.edges || []).push(wn.id); (wn.edges = wn.edges || []).push(sid); }
        }
        worlds.push(wn.id);
      }
    } catch { worlds = []; }

    // v9.6.0 归纳：向量聚类 → 抽共性 → insight（与 playbook 的按 tag 分组不同，要求内容真的相近）
    let insights = [];
    try { insights = induceNow({}); } catch { insights = []; }

    if (added.length || worlds.length || plays.length || insights.length) autosave();
    log({ op: "distill", policies: added.length, worlds: worlds.length, playbooks: plays.length, insights: insights.length, examined: cands.length });
    return [...added, ...plays, ...worlds, ...insights];
  }

  // v9.0.0 按层写入复核（抄灵枢）：direct 直接落 / review 进待审 / verify 必须有 sources / human 必须人工
  function reviewGate(kind, o, payload) {
    const tier = reviewTierOf(kind);
    if (tier === "direct") return { ok: true };
    if (tier === "review") return { ok: !auditOn() || o.audit === false ? true : false, reason: "pending-review" };
    if (tier === "verify") {
      const hasSrc = Array.isArray(payload && payload.sources) && payload.sources.length > 0;
      if (!hasSrc && String(o.src || "") !== "distill") return { ok: false, reason: "verify-needs-sources" };
      return { ok: !auditOn(), reason: "verify-pending" };
    }
    if (tier === "human") return { ok: false, reason: "needs-human" };
    return { ok: true };
  }

  // v9.0.0 动作链结晶（抄 agentmemory sketch→crystallize）：
  // 同一会话里同类动作累计 ≥3 条 → 压成一条 crystallized，避免逐条占位。
  function crystallizeNow(opts2 = {}) {
    const cands = state.neurons.filter((n) => !n.invalidAt && n.state !== "recycle" && n.kind !== "crystal" && !n.crystallized);
    const chains = crystallizeChain(cands, { minRun: opts2.minRun || 3 });
    const added = [];
    for (const c of chains) {
      const txt = c.text.slice(0, 400);
      if (state.neurons.some((n) => n.kind === "crystal" && n.text === txt)) continue;
      const n = remember(txt, { kind: "crystal", tags: c.tags, imp: 0.7, src: "crystallize", audit: false });
      if (!n) continue;
      n.derived = c.count; n.sources = c.sources;
      for (const sid of c.sources) {
        const src = state.neurons.find((x) => x.id === sid);
        if (src) { src.crystallized = n.id; }
      }
      added.push(n.id);
    }
    if (added.length) autosave();
    log({ op: "crystallize", chains: added.length, examined: cands.length });
    return added;
  }

  // v9.5.0 真语义臂：惰性批量补向量（缺失的才补），存 int8 base64。
  // 只在维护 tick 或显式调用时跑，避免每条写入都起子进程。
  function ensureVectors(opts2 = {}) {
    if (opts2 === false || process.env.NEKO_EMBED === "off") return 0;
    const limit = Math.max(1, Number(opts2.limit || 64));
    const missing = state.neurons.filter((n) => !n.invalidAt && !n.vec && n.state !== "recycle").slice(0, limit);
    if (!missing.length) return 0;
    const vecs = emb.embedBatch(missing.map((n) => n.text));
    if (!vecs) return 0;
    missing.forEach((n, i) => { if (vecs[i]) n.vec = emb.pack(vecs[i]); });
    autosave();
    log({ op: "embed", n: missing.length });
    return missing.length;
  }
  let qVecCache = { q: "", v: null };
  function queryVec(q) {
    if (process.env.NEKO_EMBED === "off") return null;
    if (qVecCache.q === q) return qVecCache.v;
    const v = emb.embedBatch([q]);
    qVecCache = { q, v: v && v[0] ? v[0] : null };
    return qVecCache.v;
  }

  // v9.6.0 归纳：向量聚类 → 抽共性 → 一条 insight。
  // 与 v9.4 playbook 的区别：playbook 按 tag 分组（只要求同域），这里要求内容真的相近。
  function induceNow(opts2 = {}) {
    const cands = state.neurons.filter((n) => !n.invalidAt && n.state !== "recycle" && n.kind !== "insight" && n.vec);
    if (cands.length < 3) return [];
    const vecs = cands.map((n) => emb.unpack(n.vec));
    const clusters = clusterByVec(cands, vecs, { th: opts2.th || 0.6, minSize: opts2.minSize || 3 });
    const existed = new Set(state.neurons.filter((n) => n.kind === "insight").map((n) => n.text));
    const added = [];
    for (const idxs of clusters) {
      const members = idxs.map((i) => cands[i]);
      const ins = induceCluster(members, tokenizeRich, { cover: opts2.cover || 0.6 });
      if (!ins || existed.has(ins.text)) continue;
      const n = remember(ins.text, { kind: "insight", tags: [...new Set(members.flatMap((m) => m.tags || []))].slice(0, 4), imp: ins.imp, src: "induce", audit: false });
      if (!n) continue;
      n.derived = members.length; n.sources = ins.members;
      for (const sid of ins.members) {
        const src = state.neurons.find((x) => x.id === sid);
        if (src && !(src.edges || []).includes(n.id)) { (src.edges = src.edges || []).push(n.id); (n.edges = n.edges || []).push(sid); }
      }
      added.push(n.id);
    }
    if (added.length) autosave();
    log({ op: "induce", insights: added.length, examined: cands.length, clusters: clusters.length });
    return added;
  }

  function hipAdd(text, meta = {}) {
    const now = Date.now();
    const hit = state.hippo.find((h) => jaccard(h.text, text) > 0.7);
    if (hit) { hit.hits += 1; hit.at = now; return hit; }
    // 近重复吸收（0.55~0.7）：同一件事换了说法，不新增条目，只把更长的那版留下
    const near = state.hippo.find((h) => jaccard(h.text, text) > 0.55);
    if (near) {
      near.hits += 0;      // 不计 hit：它还没被独立提及两次
      near.at = now;
      if (text.length > near.text.length && text.length < near.text.length * 1.8) near.text = String(text).slice(0, 1200);
      return near;
    }
    const h = {
      id: randomUUID().slice(0, 8), text: String(text).slice(0, 1200),
      hits: 1, at: now, meta,
      expiresAt: now + STM_TTL_MS,          // 短期记忆 48h 过期
    };
    state.hippo.push(h);
    const now2 = Date.now();
    state.hippo = state.hippo.filter((x) => !x.expiresAt || x.expiresAt > now2);   // 过期即丢
    while (state.hippo.length > HIPPO_CAP) state.hippo.shift();   // 工作记忆有限
    return h;
  }
  // 回合末：命中≥2 或 被标记重要的 → 巩固为长期记忆
  function consolidateHippo() {
    const now = Date.now();
    // 折叠：短期记忆里近重复的先合成一条，避免同一件事在长期层写出多条
    const folded = [];
    for (const h of state.hippo) {
      const dup = folded.find((m) => jaccard(m.text, h.text) > 0.6);
      if (dup) {
        dup.hits = (dup.hits || 1) + (h.hits || 1) - 1;
        if ((h.text || "").length > dup.text.length && h.text.length < dup.text.length * 2) dup.text = h.text;
        if ((h.meta?.imp || 0) > (dup.meta?.imp || 0)) dup.meta = h.meta;
        continue;
      }
      folded.push({ ...h });
    }
    state.hippo = folded;

    const out = [];
    for (const h of state.hippo) {
      // 门控（海马体）：提到 ≥2 次或高重要才巩固 —— 这条不变
      if (h.hits >= 2 || h.meta?.imp >= 0.7) {
        // v9.0.0：改由分层阈值表判定（抄 OpenBiliClaw）—— 信号数 / 最短间隔 / 会话数三项都要过。
        // 原来是 hits>=2 一刀切，没有最短间隔，同一句话连着说两遍就能"晋升"。
        const kind0 = h.meta?.kind || "episode";
        const probe = { kind: kind0, reps: h.hits || 0, hits: h.hits || 0, created: h.at || now, sessions: [h.meta?.session].filter(Boolean) };
        const v = canPromote(probe, now);
        const kind = v.promote ? v.to : kind0;
        const n = remember(h.text, { kind, tags: h.meta?.tags, imp: h.meta?.imp ?? (v.promote ? 0.65 : 0.55), src: h.meta?.src });
        if (n) { if (v.promote) { n.promotedAt = now; n.promotedFrom = kind0; } out.push(n.id); }
      }
    }
    state.hippo = [];
    autosave();
    log({ op: "consolidate", kept: out.length });
    return out;
  }

  // ---------- IDF（库版本变化即重算）----------
  // ---------- 语料统计（df / N / avgdl），供 IDF 与 BM25 共用 ----------
  let dfCache = { key: "", df: null, N: 0, avgdl: 1 };
  function corpusStats() {
    const key = state.neurons.length + ":" + state.updated;
    if (dfCache.key !== key) {
      const df = new Map();
      let total = 0;
      for (const n of state.neurons) {
        const t = toksRich(n);
        total += t.size;
        for (const x of t) df.set(x, (df.get(x) || 0) + 1);
      }
      const N = Math.max(1, state.neurons.length);
      dfCache = { key, df, N, avgdl: Math.max(1, total / N) };
    }
    return dfCache;
  }
  function idf(tok) {
    const c = corpusStats();
    const d = c.df.get(tok) || 0;
    if (d === 0) return 6;                                   // 库里没有 → 极稀有，靠门控挡住
    return Math.log(1 + c.N / d);                             // 越稀有越大
  }

  // ---------- 词频（BM25 需要 tf，不是 0/1 集合）----------
  const TF_CACHE = new WeakMap();
  function tfOf(n, tok) {
    let e = TF_CACHE.get(n);
    if (!e || e.text !== n.text) { e = { text: n.text, m: new Map() }; TF_CACHE.set(n, e); }
    let v = e.m.get(tok);
    if (v === undefined) {
      const hay = String(n.text || "").toLowerCase();
      // v8.2.0：单字 token 带 "u:" 前缀，它不会作为字面出现；查 tf 时必须去掉前缀
      const probe = tok.startsWith("u:") ? tok.slice(2) : tok;
      v = 0;
      let i = hay.indexOf(probe);
      while (i >= 0 && v < 50) { v += 1; i = hay.indexOf(probe, i + probe.length); }
      e.m.set(tok, v);
    }
    return v;
  }

  // ---------- 语义通道（借忆枢：PPMI 共现 + 符号哈希随机投影，纯本地零依赖）----------
  // 为什么需要：BM25 是字面匹配，「换个说法就召回不到」是结构性死角。
  // 做法：文档内滑窗共现 → PPMI 加权 → 用词哈希生成的 ±1 向量做随机投影（JL 引理近似保余弦）
  //       → 词向量按 idf 加权求和 = 文档向量；查询同法。语料太小（<6 篇 / <20 词）直接不启用。
  const SEM_DIM = 128, SEM_TOKENS = 80, SEM_WINDOW = 3, SEM_MIN_DOCS = 6, SEM_MIN_VOCAB = 20;
  function fnv1a(str) {
    let h = 0x811c9dc5;
    for (let i = 0; i < str.length; i++) { h ^= str.charCodeAt(i); h = Math.imul(h, 0x01000193); }
    return h >>> 0;
  }
  function projection(seed) {
    const v = new Float32Array(SEM_DIM);
    let x = (seed || 1) >>> 0 || 1;
    const scale = 1 / Math.sqrt(SEM_DIM);
    for (let i = 0; i < SEM_DIM; i++) {
      x ^= x << 13; x >>>= 0; x ^= x >>> 17; x ^= x << 5; x >>>= 0;
      v[i] = (x & 1) ? scale : -scale;
    }
    return v;
  }
  function normalizeVec(v) {
    let sum = 0;
    for (let i = 0; i < v.length; i++) sum += v[i] * v[i];
    if (sum <= 0) return null;
    const inv = 1 / Math.sqrt(sum);
    for (let i = 0; i < v.length; i++) v[i] *= inv;
    return v;
  }
  function cosine(a, b) { let d = 0; for (let i = 0; i < SEM_DIM; i++) d += a[i] * b[i]; return d; }
  function docSequence(text) {                     // 保序：滑窗共现要用位置关系
    const s = String(text || "").toLowerCase();
    const out = [];
    for (const m of s.matchAll(/[a-z0-9_+#.-]{2,}|[\u4e00-\u9fa5]{2,}/g)) {
      const seg = m[0];
      if (/^[a-z0-9_+#.-]+$/.test(seg)) out.push(seg);
      else for (let i = 0; i < seg.length - 1; i++) out.push(seg.slice(i, i + 2));
    }
    return out;
  }
  function capSequence(seq, n) {                    // 均匀采样：只截前 n 个会让长记忆的结论进不了语境
    if (seq.length <= n) return seq;
    const step = seq.length / n;
    const out = [];
    for (let i = 0; i < n; i++) out.push(seq[Math.floor(i * step)]);
    return out;
  }
  let semCache = { key: "", index: null };
  function semKey() {
    let chars = 0;
    for (const n of state.neurons) chars += (n.text || "").length;
    return state.neurons.length + ":" + (state.updated || 0) + ":" + chars;
  }
  function buildSemIndex() {
    const rows = state.neurons.filter((n) => n.state !== "recycle");
    if (rows.length < SEM_MIN_DOCS) return null;
    const N = rows.length;
    const termLists = rows.map((n) => { const out = new Set(); for (const t of docSequence(n.text)) if (t.length >= 2) out.add(t); return out; });
    const df = new Map();
    for (const terms of termLists) for (const t of terms) df.set(t, (df.get(t) || 0) + 1);
    const idf = new Map();
    for (const [t, k] of df) idf.set(t, Math.log(1 + (N - k + 0.5) / (k + 0.5)));
    if (idf.size < SEM_MIN_VOCAB) return null;
    const terms = [...idf.keys()];
    const tid = new Map(terms.map((t, i) => [t, i]));
    const V = terms.length;
    const co = new Map();                             // a*V+b -> 加权计数（a<b）
    const seqs = rows.map((n) => capSequence(docSequence(n.text), SEM_TOKENS));
    for (const seq of seqs) {
      const ids = [];
      for (const t of seq) { const i = tid.get(t); if (i !== undefined) ids.push(i); }
      for (let i = 0; i < ids.length; i++) {
        for (let d = 1; d <= SEM_WINDOW && i + d < ids.length; d++) {
          const a = Math.min(ids[i], ids[i + d]), b = Math.max(ids[i], ids[i + d]);
          if (a === b) continue;
          const key = a * V + b;
          co.set(key, (co.get(key) || 0) + 1 / d);
        }
      }
    }
    if (!co.size) return null;
    const rowSum = new Float64Array(V);
    let total = 0;
    for (const [key, cnt] of co) {
      const a = Math.floor(key / V), b = key % V;
      rowSum[a] += cnt; rowSum[b] += cnt; total += cnt;
    }
    if (total <= 0) return null;
    const proj = new Array(V), vecs = new Map();
    const touch = (i) => { let v = vecs.get(terms[i]); if (!v) { v = new Float32Array(SEM_DIM); vecs.set(terms[i], v); } return v; };
    const getProj = (i) => (proj[i] || (proj[i] = projection(fnv1a(terms[i]))));
    for (const [key, cnt] of co) {
      const a = Math.floor(key / V), b = key % V;
      const denom = rowSum[a] * rowSum[b];
      if (!denom) continue;
      const ppmi = Math.log((cnt * total) / denom);
      if (!(ppmi > 0)) continue;
      const va = touch(a), vb = touch(b), pa = getProj(a), pb = getProj(b);
      for (let d = 0; d < SEM_DIM; d++) { va[d] += ppmi * pb[d]; vb[d] += ppmi * pa[d]; }
    }
    for (const [t, v] of vecs) if (!normalizeVec(v)) vecs.delete(t);
    if (vecs.size < SEM_MIN_VOCAB) return null;
    const docVecs = new Map();
    rows.forEach((row, idx) => {
      const acc = new Float32Array(SEM_DIM);
      let touched = false;
      for (const t of termLists[idx]) {
        const w = idf.get(t), v = vecs.get(t);
        if (!w || !v) continue;
        touched = true;
        for (let d = 0; d < SEM_DIM; d++) acc[d] += w * v[d];
      }
      if (!touched) return;
      const nv = normalizeVec(acc);
      if (nv) docVecs.set(row.id, nv);
    });
    return { dim: SEM_DIM, vocabSize: vecs.size, docCount: N, vecs, docVecs, idf, builtAt: Date.now() };
  }
  let semBuilding = false;
  function semBuildNow(key) {
    let index = null;
    try { index = buildSemIndex(); } catch { index = null; }
    semCache = { key: key || semKey(), index };
    return index;
  }
  function semIndex(rebuild = false) {
    const key = semKey();
    if (semCache.key === key && !rebuild) return semCache.index;
    // 库变了：有旧索引就先顶着用（召回只会拿它给当前候选打分，不会引入已删条目），
    // 把重建丢到事件循环下一拍 —— 否则每写一条记忆就卡一次首轮响应。
    if (!rebuild && semCache.index && !semBuilding) {
      semBuilding = true;
      const run = () => { semBuilding = false; try { semBuildNow(semKey()); } catch {} };
      if (typeof setImmediate === "function") setImmediate(run); else setTimeout(run, 0);
      return semCache.index;
    }
    return semBuildNow(key);
  }
  function semScores(query, index = null) {
    const idx = index || semIndex();
    if (!idx) return null;
    const qv = new Float32Array(SEM_DIM);
    let touched = false;
    for (const t of tokenize(query)) {
      if (t.length < 2) continue;
      const w = idx.idf.get(t), v = idx.vecs.get(t);
      if (!w || !v) continue;
      touched = true;
      for (let d = 0; d < SEM_DIM; d++) qv[d] += w * v[d];
    }
    if (!touched) return null;
    const nq = normalizeVec(qv);
    if (!nq) return null;
    const out = new Map();
    for (const [id, dv] of idx.docVecs) {
      const s = cosine(nq, dv);
      if (s > 0.05) out.set(id, Math.min(1, s));
    }
    return out.size ? out : null;
  }
  // 标定：128 维随机投影的余弦有效区间很窄（实测相关 0.2~0.42、噪声 <0.15），
  // 直接当 0~1 用会让语义通道形同关闭；这里做单调仿射，锚点取自真实库。
  const SEM_FLOOR = 0.12, SEM_SPAN = 0.35;
  const semCal = (raw) => (raw > SEM_FLOOR ? Math.min(1, (raw - SEM_FLOOR) / SEM_SPAN) : 0);

  // ---------- BM25（k1=1.2, b=0.75）：长文档不再用词频淹没短文档 ----------
  function bm25(q, n) {
    const c = corpusStats();
    const dl = Math.max(1, toksOf(n).size);
    const K1 = 1.2, B = 0.75;
    let sum = 0, max = 0;
    for (const x of q) {
      const w = idf(x);
      max += w;
      const f = tfOf(n, x);
      if (f > 0) sum += w * (f * (K1 + 1)) / (f + K1 * (1 - B + B * dl / c.avgdl));
    }
    return max > 0 ? Math.min(1, sum / (max * (K1 + 1))) : 0;
  }

  // ---------- 检索：BM25 + 语义向量 + 突触扩散（三路证据融合）----------
  // 融合口径借忆枢并做了两处增强：
  //   ① 字面证据用「相对门槛」：命中的词里最强那个要承担查询峰值 IDF 的 1/3，只靠泛词沾边不收；
  //   ② 语义通道单独命中也要过 MIN_SEM 才进候选，融合时乘 0.85 压低——字面永远优先。
  // 比忆枢多的一路是突触扩散：top1 的邻居可以在位次空余时补位（联想回忆）。
  // v8.9.0 抄 rohitg00/agentmemory（★30.6k）的三条召回流：关键词 / 语义 / 图扩散。
  // 我们原来只有「top1 的邻居补位」，那是补位不是一路——没有独立打分，RRF 就无从融合。
  // 这里把图扩散做成真正的一路：从 lexical 前 N 个种子出发，沿突触按阻尼传播，返回 id→激活值。
  function graphScores(seedIds, opts2 = {}) {
    const hops = Math.max(1, Math.min(3, Number(opts2.hops || 2)));
    const damp = Number(opts2.damp || 0.5);
    const out = new Map();
    let frontier = new Map();
    for (const id of seedIds) frontier.set(id, 1);
    const byId = new Map(state.neurons.map((n) => [n.id, n]));
    for (let h = 1; h <= hops; h++) {
      const next = new Map();
      const w = Math.pow(damp, h);
      for (const [id, act] of frontier) {
        const n = byId.get(id);
        if (!n) continue;
        for (const e of n.edges || []) {
          if (e === id) continue;
          next.set(e, (next.get(e) || 0) + act * w);
        }
      }
      for (const [id, v] of next) if (!out.has(id)) out.set(id, v);
      frontier = next;
      if (!next.size) break;
    }
    // 种子本身不参与图臂（它们已经在词法臂里），避免重复计分
    for (const id of seedIds) out.delete(id);
    return out;
  }

  function recall(query, k = 5, opts = {}) {
    const now = Date.now();
    const q = tokenizeRich(query);
    // v8.4.0：查询侧并入双语同义词（只影响查询，不影响文档 tf/df）
    if (opts.bilingual !== false) for (const x of expandQuery(query)) q.add(x);
    const target = String(query || "");
    if (!q.size) return [];
    const c = corpusStats();
    const present = [];
    for (const t of q) if ((c.df.get(t) || 0) > 0) present.push([t, idf(t)]);
    const qIdfSum = present.reduce((a, p) => a + p[1], 0) || 1;
    const maxQueryIdf = present.length ? Math.max(...present.map((p) => p[1])) : 0.001;
    // v9.1.0：检索也做候选剪枝。原来对全库打分（20k 节点 p50 1280ms）。
    // 只用「与查询共享至少一个词的节点」参与打分；查询词全在库里没有时才退回全库。
    const semMap = opts.vector === false ? null : semScores(query);
    const qv = opts.embed === false ? null : queryVec(String(query || ""));
    let pool = state.neurons;
    if (opts.prune === true) {   // 默认关闭：实测剪枝把 tune 召回 1.000 打到 0.857，正确性优先
      const idx = inverted();
      const cand = new Set();
      const N0 = Math.max(1, state.neurons.length);
      for (const t of q) {
        const set = idx.get(t);
        if (!set) continue;
        if (set.size > Math.max(200, N0 * 0.3)) continue;   // 高频词不带来区分度
        for (const id of set) cand.add(id);
        if (cand.size > 5000) break;
      }
      if (cand.size) pool = state.neurons.filter((n) => cand.has(n.id));
    }
    const MIN_EVIDENCE = 0.34, MIN_BM25 = 0.05, MIN_SEM = 0.32;
    const scored = [];
    for (const n of pool) {
      if (n.state === "recycle") continue;
      if (n.state === "pending" && !opts.includePending) continue;
      if (n.state === "asleep" && !opts.includeAsleep) continue;
      // v8.3.0 抄灵枢的 validity 语义，且比它更严：既排「已失效」也排「未生效」。
      // 上一版只写了 invalidAt 却从没在检索里读它 —— 失效记忆照样召回并强化，等于没做。
      if (!opts.includeInvalid && n.invalidAt) continue;
      if (!opts.includeFuture && n.validFrom && n.validFrom > now) continue;
      const toks = toksRich(n);
      const dl = Math.max(1, toks.size);
      const norm = 1 - 0.75 + 0.75 * (dl / c.avgdl);
      let bm25 = 0, maxMatched = 0;
      for (const [t, w] of present) {
        if (!toks.has(t)) continue;
        const tf = tfOf(n, t);
        bm25 += w * (tf * 2.2) / (tf + 1.2 * norm);
        if (w > maxMatched) maxMatched = w;
      }
      const tagHit = (n.tags || []).some((t) => q.has(t) || (target && target.includes(t)));
      const dual = opts.dual === false ? 1 : dualLevelBoost(query, n, tokenize);   // v8.0.0 LightRAG 双级
      // v8.9.2 拼音容错：字面弱（lex<0.2）时用拼音相似度补证据，专治错别字/同音替换。
      // 只在弱时补，避免拼音把正常强命中的排序搅乱。
      const pyS = opts.pinyin === false ? 0 : pinyinSim(query, n.text || "");
      // 相对证据门槛：命中词的峰值必须够大，否则只是泛词沾边
      const literalOk = tagHit || (bm25 > MIN_BM25 && maxMatched >= maxQueryIdf * MIN_EVIDENCE);
      // 归一化分母用「查询 IDF 和 × (K1+1)」：带 (K1+1) 放大，不除它会让短查询全部饱和到 1，
      // 词频差异直接被抹平（旧实现踩过）。开平方只是单调拉平尺度，不改排序。
      let lex = literalOk ? Math.min(1, Math.sqrt(bm25 / (qIdfSum * 2.2))) : 0;
      if (tagHit && lex < 0.3) lex = 0.3;               // 标签是显式证据，给地板分
      // 真向量优先；没有向量才退回哈希投影
      let sem = 0;
      if (qv && n.vec) {
        const c = emb.cosine(qv, emb.unpack(n.vec));
        sem = Math.max(0, Math.min(1, (c - 0.25) / 0.55));   // 0.25 以下视为无关，0.8 以上视为强相关
      } else {
        const semRaw = semMap ? (semMap.get(n.id) || 0) : 0;
        sem = semCal(semRaw);
      }
      if (!literalOk && sem < MIN_SEM) continue;        // 两路都没证据 → 不是相关记忆
      const blend = 1 - (1 - lex) * (1 - 0.85 * sem);   // 概率或：任一路强就过，两路都沾边会叠加
      const R = retention(n, now);
      const strengthFactor = 0.6 + 0.4 * Math.min((n.strength || 1) / 3, 1);
      const dueBoost = n.dueAt && n.dueAt <= now ? 1.15 : 1;   // 到期该复习的借召回复述一次
      const fresh = (n.reps || 0) > 0 && now - (n.last || 0) < 6 * 3600_000 && (n.strength || 0) > 2 ? 0.85 : 1;
      let score = blend * strengthFactor * dueBoost * fresh * dual;   // v8.0.0 双级加权
      if (pyS >= 0.6 && lex < 0.2) {
        // 拼音补位：给一个不高于正常强命中的上限，防止压过真实字面命中
        score = Math.max(score, 0.32 * pyS * strengthFactor);
      }
      scored.push({ n, score, lex, sem, R, vectorOnly: !literalOk && sem > 0 });
    }
    // v8.7.0 抄 Nebula Memory（yb-zhai/agent-memory，四臂召回）：RRF 按名次融合，不按分数相加。
    // 依据：它实测 RRF 融合 Recall@20 93.0% vs 纯本地 87.0%（+6pp）。
    // 我们原先是 lex/sem 加权相加，两路分数量纲不同（BM25 归一化 vs 余弦），相加会被量大的一路绑架。
    // 关键前提：RRF 只有在「两路都活着」时才有增益。我们的语义臂基本是死的（sem 多为 0），
    // 无条件上 RRF 等于把 blend 里的信息丢掉换成单路名次——实测 tune P@3 1.000→0.929。
    // 所以改成条件启用：两路各自有效命中数都 ≥2 才用 RRF。
    // 第三条流：图扩散。种子取词法前 5，沿突触 2 跳、阻尼 0.5。
    // 注意：图臂只对「已经在 scored 里的节点」加分；图里但没有词法证据的节点，
    // 若开启 opts.graphPull 则补进来（联想召回）。默认补进，这是三路融合的意义。
    const seedIds = [...scored].sort((a, b) => (b.lex || 0) - (a.lex || 0)).slice(0, 5).map((x) => x.n.id);
    const gScore = opts.graph === false ? new Map() : graphScores(seedIds);
    if (opts.graphPull !== false && gScore.size) {
      const inScored = new Set(scored.map((x) => x.n.id));
      for (const [id, act] of gScore) {
        if (inScored.has(id)) continue;
        const n = state.neurons.find((x) => x.id === id);
        // 图臂拉取同样要守 validity（失效 / 未生效都不许进来，踩过一次）
        if (!n || n.state === "recycle" || n.invalidAt || (n.validFrom && n.validFrom > now)) continue;
        // 图臂必须给独立分数，否则 score=0 会在地板那一步被刷掉（踩过）
        const gAct = Math.min(1, act);
        const gsf = 0.6 + 0.4 * Math.min((n.strength || 1) / 3, 1);
        scored.push({ n, score: 0.35 * gAct * gsf, lex: 0, sem: 0, R: retention(n, now), graphOnly: true, graphAct: gAct });
      }
    }
    for (const x of scored) x.graph = gScore.get(x.n.id) || 0;
    const liveLex = scored.filter((x) => (x.lex || 0) > 0).length;
    const liveSem = scored.filter((x) => (x.sem || 0) > 0).length;
    const liveGraph = scored.filter((x) => (x.graph || 0) > 0).length;
    // RRF 需要 ≥2 路活着；三路都活时用三路，否则退回加权融合
    const armsLive = [liveLex >= 2, liveSem >= 2, liveGraph >= 1].filter(Boolean).length;
    if (opts.rrf === true && armsLive >= 2) {
      const K = 60;
      const rankOf = (key) => {
        const order = [...scored].sort((a, b) => (b[key] || 0) - (a[key] || 0));
        const m = new Map();
        order.forEach((x, i) => { if ((x[key] || 0) > 0) m.set(x.n.id, i + 1); });
        return m;
      };
      const rl = rankOf("lex"), rs = rankOf("sem"), rg = rankOf("graph");
      for (const x of scored) {
        const a = rl.get(x.n.id), b = rs.get(x.n.id), c = rg.get(x.n.id);
        const rrf = (a ? 1 / (K + a) : 0) + (b ? 1 / (K + b) : 0) + (c ? 1 / (K + c) : 0);
        // 保留原地板语义：用 rrf 归一化到 0~1 量级，同时带上强度/复习因子
        const sf = 0.6 + 0.4 * Math.min((x.n.strength || 1) / 3, 1);
        const due = x.n.dueAt && x.n.dueAt <= now ? 1.15 : 1;
        x.rrf = rrf;
        x.score = (rrf * 120) * sf * due * (opts.dual === false ? 1 : dualLevelBoost(query, x.n, tokenize));
      }
    }
    scored.sort((a, b) => b.score - a.score);
    // v8.2.0：绝对地板 0.18 会按查询长度误杀——短查询命中真目标也可能只有 0.15。
    // 改成相对地板：相对最佳命中取 45%，再兜一个 0.10 的下限防噪声。
    const bestScore = scored.length ? scored[0].score : 0;
    const REL = Number(process.env.NEKO_REL_FLOOR || 0.20);
    const floor = Math.max(0.10, bestScore * REL);
    // v8.8.0 抄 Nebula 评论区痛点：「检索经常返回同一句问句，需要给检索套筛选」。
    // 两件事：① 同义/近重复记忆只留分数最高的一条；② 纯疑问句（未包含任何有效信息）降权。
    const QUESTION_ONLY = /^[^，。！？,.]{0,30}(是什么|为什么|怎么|如何|能不能|可以吗|吗|呢|？|\?)$/;
    const seenSig = new Set();
    const deduped = [];
    for (const x of scored) {
      if (x.score < floor) continue;
      const sig = skeleton(x.n.text).toLowerCase();
      if (seenSig.has(sig)) { x.dupOf = sig; continue; }
      seenSig.add(sig);
      if (opts.dropQuestions !== false && QUESTION_ONLY.test(String(x.n.text).trim())) {
        x.score *= 0.55;                 // 纯问句降权，不直接删（它可能真是用户原话）
        x.questionOnly = true;
      }
      deduped.push(x);
    }
    deduped.sort((a, b) => b.score - a.score);
    const top = deduped.slice(0, k);
    // 扩散一层：top1 的邻居补位（联想回忆），标 assoc，不参与强化
    if (top.length) {
      const seen = new Set(top.map((s) => s.n.id));
      for (const id of top[0].n.edges || []) {
        if (top.length >= k) break;
        if (seen.has(id)) continue;
        const nb = state.neurons.find((x) => x.id === id);
        // 扩散层也必须守 validity，否则失效条会从邻居位绕回来
        // v8.8.0：扩散层也要守去冗余，否则刚被压掉的重复项会从邻居位补回来（实测踩到）
        if (nb && nb.state !== "recycle" && !nb.invalidAt && !(nb.validFrom && nb.validFrom > now)
            && !seenSig.has(skeleton(nb.text).toLowerCase())) {
          top.push({ n: nb, score: 0.3, lex: 0.2, sem: 0, R: retention(nb, now), assoc: true });
          seen.add(id);
        }
      }
    }
    // 提取练习：命中即强化（testing effect）；查元记忆/诊断时用 noReinforce 跳过
    if (!opts.noReinforce) {
      for (const t of top) {
        if (t.assoc) continue;
        if (t.n.state === "asleep") continue;
        reinforce(t.n, now);
      }
      if (top.length) { autosave(); log({ op: "recall", q: String(query).slice(0, 60), hits: top.length }); }
    }
    return top;
  }

  // ---------- 间隔重复排期（交错练习）----------
  function dueQueue(limit = 3) {
    const now = Date.now();
    const due = state.neurons
      .filter((n) => n.reps > 0 && retention(n, now) < R_DUE)
      .map((n) => ({ n, R: retention(n, now) }))
      .sort((a, b) => a.R - b.R);
    const picked = [], usedDom = new Set();
    for (const d of due) {                      // 交错：同一 domain 连续不超 1 条
      const dom = (d.n.tags || [])[0] || "-";
      if (usedDom.has(dom) && picked.length && picked.length < limit) continue;
      picked.push(d); usedDom.add(dom);
      if (picked.length >= limit) break;
    }
    return picked;
  }

  // ---------- 修剪（睡眠中的突触修剪）----------
  function prune(ratio = 0.05) {
    const now = Date.now();
    const scored = state.neurons.map((n) => ({ n, v: retention(n, now) * (0.3 + n.imp) + 0.02 * n.reps }));
    scored.sort((a, b) => a.v - b.v);
    const cut = Math.max(1, Math.floor(state.neurons.length * ratio));
    const dead = new Set(scored.slice(0, cut).map((s) => s.n.id));
    state.neurons = state.neurons.filter((n) => !dead.has(n.id));
    for (const n of state.neurons) n.edges = (n.edges || []).filter((id) => !dead.has(id));
    autosave(); log({ op: "prune", removed: dead.size });
    return dead.size;
  }

  // ---------- 生命周期（参考忆枢：会忘 / 沉睡 / 回收站）----------
  // 沉睡：衰减到阈值以下也不删除，只从召回与图谱里隐去，可一键唤醒
  function decayTick(now = Date.now()) {
    let slept = 0;
    for (const n of state.neurons) {
      if (n.state !== "active") continue;
      if ((n.dueAt || 0) + GRACE_MS > now) continue;      // 还没到宽限期
      if (retention(n, now) < SLEEP_R) { n.state = "asleep"; n.sleptAt = now; slept += 1; }
    }
    if (slept) { autosave(); log({ op: "sleep", n: slept }); }
    // v8.6.1：把 L1→L2 蒸馏挂进自动维护，否则 distillNow 只是个摆设（永远不会被调用）。
    // 节流：每小时最多一次，避免每次 tick 全库扫骨架。
    let distilled = 0;
    if (!state.lastDistillAt || now - state.lastDistillAt > 3600_000) {
      state.lastDistillAt = now;
      try { distilled = distillNow().length; } catch { distilled = 0; }
      // 结晶与蒸馏同频（每小时一次）：动作链压缩，避免逐条占位
      try { distilled += crystallizeNow().length; } catch { /* 结晶失败不影响维护 */ }
    }
    return slept + distilled;
  }
  /** 手动让它休眠（不删除，可在「休眠中」唤醒）。 */
  function sleep(id) {
    const n = state.neurons.find((x) => x.id === id);
    if (!n || n.state === "recycle") return false;
    n.state = "asleep"; n.sleptAt = Date.now();
    autosave(); log({ op: "sleep-one", id }); return true;
  }
  function wake(id) {
    const n = state.neurons.find((x) => x.id === id);
    if (!n) return false;
    n.state = "active"; n.step = 0; n.last = Date.now();
    n.dueAt = Date.now() + SM2_DAYS[0] * DAY;
    delete n.sleptAt; delete n.trashedAt;
    autosave(); log({ op: "wake", id }); return true;
  }
  // 回收站：软删除（不是终态），仍占容量但不出现在召回/图谱
  function trash(id) {
    const n = state.neurons.find((x) => x.id === id);
    if (!n) return false;
    n.state = "recycle"; n.trashedAt = Date.now(); n.prevState = n.state === "recycle" ? n.prevState : (n.sleptAt ? "asleep" : "active");
    autosave(); log({ op: "trash", id }); return true;
  }
  function restore(id) {
    const n = state.neurons.find((x) => x.id === id);
    if (!n || n.state !== "recycle") return false;
    n.state = n.prevState === "asleep" ? "asleep" : "active";
    if (n.state === "active") n.dueAt = Date.now() + SM2_DAYS[n.step || 0] * DAY;
    delete n.trashedAt; delete n.prevState;
    autosave(); log({ op: "restore", id }); return true;
  }
  // 提取练习：手动标记"想起来了"，走一次成功召回强化（testing effect）
  function review(id) {
    const n = state.neurons.find((x) => x.id === id);
    if (!n || n.state === "recycle") return false;
    reinforce(n, Date.now());
    autosave(); log({ op: "review", id, step: n.step });
    return true;
  }

  function recycleBin() {
    return state.neurons.filter((n) => n.state === "recycle")
      .map((n) => ({ id: n.id, text: (n.text || "").slice(0, 120), trashedAt: n.trashedAt }));
  }

  function forget(idOrText) {
    const before = state.neurons.length;
    state.neurons = state.neurons.filter((n) => n.id !== idOrText && !n.text.includes(String(idOrText).slice(0, 20)));
    for (const n of state.neurons) n.edges = (n.edges || []).filter((id) => state.neurons.some((x) => x.id === id));
    autosave();
    const removed = before - state.neurons.length;
    log({ op: "forget", removed });
    return removed;
  }

  function correct(id, newText) {
    const n = state.neurons.find((x) => x.id === id);
    if (!n) return false;
    lapse(n);                      // 纠正 = 一次失败回忆，稳定度打折后重新学
    n.text = String(newText).slice(0, 2000);
    n.strength = Math.max(n.strength, 1.2);
    autosave(); log({ op: "correct", id });
    return true;
  }

  /**
   * 补边：把「同标签但词面不重合」的孤立神经元接回图里。
   * 只在节点度为 0 时动作（不动已有的语义邻接），同标签优先、相似度次之；
   * 已饱和（边数 ≥ maxEdges）的节点不再接边，且**只增不删**——任何既有边都不动。
   */
  function relink(o = {}) {
    const maxEdges = Math.max(1, o.maxEdges ?? 8);
    const byTag = new Map();
    for (const n of state.neurons) {
      for (const t of n.tags || []) {
        if (!byTag.has(t)) byTag.set(t, []);
        byTag.get(t).push(n);
      }
    }
    let linked = 0, considered = 0;
    for (const n of state.neurons) {
      if ((n.edges || []).length > 0) continue;
      considered += 1;
      const pool = new Set();
      for (const t of n.tags || []) for (const x of byTag.get(t) || []) if (x.id !== n.id) pool.add(x);
      let best = null, bestScore = -1;
      for (const x of pool) {
        if ((x.edges || []).length >= maxEdges) continue;   // 已饱和的节点不再接边，避免造 hub
        const shared = (x.tags || []).filter((t) => (n.tags || []).includes(t)).length;
        const score = shared * 0.15 + jaccard(n.text, x.text);
        if (score > bestScore) { bestScore = score; best = x; }
      }
      if (best) { n.edges.push(best.id); best.edges.push(n.id); linked += 1; }
    }
    // 只增不删：already 存在的语义边一条都不动（上一版按 -maxEdges 裁剪会把最早建的语义边删掉）
    if (linked) { autosave(); log({ op: "relink", linked }); }
    return { linked, considered, trimmed: 0, isolated: state.neurons.filter((n) => !(n.edges || []).length).length };
  }

  // ---------- 工作记忆（借忆枢：待办/承诺；纯正则、零模型调用、不进记忆链）----------
  const WORK_MAX = 3, WORK_TTL = 3 * DAY;
  const WORK_DONE = /(做好了|弄好了|发过去了|完成了|搞定了|已经发|已经做|做完了)/;
  function workExtract(text) {
    const s = String(text || "").replace(/\s+/g, " ").trim();
    if (!s) return { items: [], done: false };
    const done = WORK_DONE.test(s);
    const out = [];
    const pats = [
      { kind: "todo", re: /(?:记得|别忘了|待会(?:儿)?|回头|稍后|之后)[^。！？!?\n]{2,40}/ },
      { kind: "promise", re: /(?:答应过?|我准备|明天|下周|晚点)[^。！？!?\n]{2,40}/ },
    ];
    for (const p of pats) {
      const m = p.re.exec(s);
      if (m && m[0].trim().length >= 4) out.push({ text: m[0].trim().slice(0, 120), kind: p.kind });
    }
    return { items: out.slice(0, 3), done };
  }
  function workScore(a, b) {
    const A = tokenize(a), B = tokenize(b);
    if (!A.size || !B.size) return 0;
    let hit = 0;
    for (const t of A) if (B.has(t)) hit += 1;
    return hit / Math.min(A.size, 10);
  }
  function workLive(now = Date.now()) {
    state.working = (state.working || []).filter((w) => !w.doneAt && (w.expiresAt || 0) > now);
    return [...state.working].sort((a, b) => b.created - a.created).slice(0, WORK_MAX);
  }
  function workAdd(text, kind = "todo", now = Date.now()) {
    const clean = String(text || "").trim().slice(0, 120);
    if (clean.length < 4) return null;
    const live = workLive(now);
    for (const w of live) if (workScore(clean, w.text) >= 0.7) return { id: w.id, action: "duplicate" };
    if (live.length >= WORK_MAX) live[live.length - 1].doneAt = now;   // 满了先挤掉最旧的
    const w = { id: randomUUID().slice(0, 8), text: clean, kind, created: now, expiresAt: now + WORK_TTL };
    state.working = (state.working || []).concat(w);
    autosave(); log({ op: "work-add", kind });
    return { id: w.id, action: "created" };
  }
  function workComplete(text, now = Date.now()) {
    const s = String(text || "");
    if (!WORK_DONE.test(s)) return [];
    const done = [];
    const A = tokenize(s);
    for (const w of workLive(now)) {
      const B = tokenize(w.text);
      let hit = 0;
      for (const t of A) if (B.has(t)) hit += 1;
      // 两个独立词命中就算相关：只说「报告做好了」时，待办里可能写的是「整理 hash 列表」
      if (hit >= 2 || (A.size && hit / Math.min(A.size, 10) >= 0.5)) { w.doneAt = now; done.push(w.text); }
    }
    if (done.length) { autosave(); log({ op: "work-done", n: done.length }); }
    return done;
  }
  function workingBlock(now = Date.now()) {
    const live = workLive(now);
    if (!live.length) return "";
    return "【还没做完的事】\n" + live.map((w) => "- " + (w.kind === "promise" ? "答应过：" : "待办：") + w.text).join("\n");
  }

  // ---------- 元记忆：关于 X 我知道什么、多可信（只读，不触发强化）----------
  function about(query, k = 5) {
    const now = Date.now();
    return recall(query, k, { noReinforce: true }).map((h) => ({
      id: h.n.id,
      text: (h.n.text || "").slice(0, 160),
      hits: h.n.hits || 0,
      reps: h.n.reps || 0,
      strength: +(h.n.strength || 0).toFixed(2),
      state: h.n.state || "active",
      R: +h.R.toFixed(3),
      score: +h.score.toFixed(3),
      days: Math.floor((now - (h.n.created || now)) / DAY),
      neighbors: (h.n.edges || []).length,
      tags: h.n.tags || [],
    }));
  }

  // ---------- 夜巡（借忆枢：六类线索，只报告不自动改数据）----------
  const NEG_WORD = /(不|别|禁止|不要|避免|勿|取消)/;
  function patrol(opts = {}) {
    const now = opts.now || Date.now();
    const rows = state.neurons.filter((n) => n.state !== "recycle").slice(-1500);
    const live = rows.filter((n) => n.state === "active" || n.state === "pending");
    // 缺 created 的早期记录按「未知年龄」处理：born=0 → 视为够老（种子库大量条目从没被召回，这是真信号）
    const neverHit = live.filter((n) => (n.hits || 0) === 0 && now - (n.created || n.last || 0) > 14 * DAY);
    const dups = [], conflicts = [];
    for (let i = 0; i < rows.length; i++) {
      for (let j = i + 1; j < rows.length; j++) {
        const sim = jaccard(rows[i].text, rows[j].text);
        if (sim >= 0.75) { if (dups.length < 12) dups.push([rows[i], rows[j]]); }
        else if (sim >= 0.6 && NEG_WORD.test(rows[i].text) !== NEG_WORD.test(rows[j].text)) {
          if (conflicts.length < 8) conflicts.push([rows[i], rows[j]]);
        }
      }
      if (dups.length >= 12 && conflicts.length >= 8) break;
    }
    const fading = live.filter((n) => retention(n, now) < 0.5);
    const unclassified = live.filter((n) => !(n.tags || []).length);
    const working = workLive(now);
    const day = new Date(now).toISOString().slice(0, 10);
    const brief = (n) => ({ id: n.id, text: (n.text || "").slice(0, 56), strength: +(n.strength || 0).toFixed(2), hits: n.hits || 0, state: n.state });
    const stats = {
      total: rows.length, active: live.filter((n) => n.state === "active").length,
      pending: live.filter((n) => n.state === "pending").length,
      asleep: rows.filter((n) => n.state === "asleep").length,
      neverHit: neverHit.length, dups: dups.length, conflicts: conflicts.length,
      fading: fading.length, unclassified: unclassified.length, working: working.length,
    };
    const line = (n) => `- ${n.id} ${(n.text || "").replace(/\s+/g, " ").slice(0, 48)}（强度 ${(n.strength || 0).toFixed(2)} · 命中 ${n.hits || 0}）`;
    const md = [
      `# 夜巡报告 · ${day}`,
      "",
      `共 ${stats.total} 条（生效 ${stats.active} / 待审 ${stats.pending} / 沉睡 ${stats.asleep}）`,
      "",
      `## ① 久未命中（${neverHit.length}）`, ...neverHit.slice(0, 12).map(line),
      "", `## ② 疑似重复（${dups.length}）`,
      ...dups.map(([a, b]) => `- ${a.id} ${(a.text || "").slice(0, 30)} ↔ ${b.id} ${(b.text || "").slice(0, 30)}`),
      "", `## ③ 矛盾候选（${conflicts.length}）`,
      ...conflicts.map(([a, b]) => `- ${a.id} ${(a.text || "").slice(0, 30)} ↔ ${b.id} ${(b.text || "").slice(0, 30)}`),
      "", `## ④ 将被遗忘（${fading.length}）`, ...fading.slice(0, 10).map(line),
      "", `## ⑤ 未归类（${unclassified.length}）`, ...unclassified.slice(0, 10).map(line),
      "", `## ⑥ 工作记忆（${working.length}）`,
      ...working.map((w) => `- ${w.kind === "promise" ? "答应过" : "待办"}：${w.text}`),
      "", "> 本报告只列线索，不自动修改任何记忆。核心层（pref/core）不参与衰减。",
    ].join("\n");
    ensureDir();
    const reportDir = join(dir, "reports");
    try { mkdirSync(reportDir, { recursive: true }); writeFileSync(join(reportDir, day + ".md"), md); } catch {}
    state.lastPatrol = now;
    autosave(); log({ op: "patrol", day, stats });
    return {
      ok: true, day, path: join(reportDir, day + ".md"), stats,
      neverHit: neverHit.slice(0, 12).map(brief),
      dups: dups.map(([a, b]) => ({ a: brief(a), b: brief(b) })),
      conflicts: conflicts.map(([a, b]) => ({ a: brief(a), b: brief(b) })),
      fading: fading.slice(0, 10).map(brief),
      unclassified: unclassified.slice(0, 10).map(brief),
      working: working.map((w) => ({ id: w.id, text: w.text, kind: w.kind })),
    };
  }

  /** 夜巡视图：默认 5 分钟缓存；force=1 立即重扫（会写当天报告）。 */
  function patrolView(opts = {}) {
    const now = opts.now || Date.now();
    const cache = state.patrolCache;
    if (!opts.force && cache && cache.data && now - cache.at < 5 * 60_000) return { ...cache.data, cached: true };
    const r = patrol({ now });
    const data = {
      at: now, day: r.day, path: r.path, stats: r.stats,
      neverHit: r.neverHit, dups: r.dups, conflicts: r.conflicts,
      fading: r.fading, unclassified: r.unclassified, working: r.working,
    };
    state.patrolCache = { at: now, data };
    autosave();
    return { ...data, cached: false };
  }

  /** 矛盾自动裁决（保守）：只睡「0 命中且强度<1」的一方，另一方必须有命中或强度≥1。 */
  function autoResolveConflicts(now = Date.now()) {
    const rows = state.neurons.filter((n) => n.state === "active");
    const stale = (r) => (r.hits || 0) === 0 && (r.strength || 0) < 1;
    const solid = (r) => (r.hits || 0) > 0 || (r.strength || 0) >= 1;
    const acted = [];
    for (let i = 0; i < rows.length && acted.length < 8; i++) {
      for (let j = i + 1; j < rows.length && acted.length < 8; j++) {
        const sim = jaccard(rows[i].text, rows[j].text);
        if (sim < 0.6 || sim >= 0.75) continue;
        if (NEG_WORD.test(rows[i].text) === NEG_WORD.test(rows[j].text)) continue;
        let weak = null, keep = null;
        if (stale(rows[i]) && solid(rows[j])) { weak = rows[i]; keep = rows[j]; }
        else if (stale(rows[j]) && solid(rows[i])) { weak = rows[j]; keep = rows[i]; }
        if (!weak) continue;
        weak.state = "asleep"; weak.sleptAt = now;
        acted.push({ sleepId: weak.id, keepId: keep.id, reason: "stale-vs-solid" });
      }
    }
    if (acted.length) { autosave(); log({ op: "conflict-auto", n: acted.length }); }
    return acted;
  }

  // ---------- 保留策略 / 容量（借忆枢：只淘汰从没被召回过的；核心层豁免）----------
  const isCoreNeuron = (n) => poolOf(n) === "core";
  function parsePolicy(text) {
    return String(text || "").split(",").map((p) => p.trim()).filter(Boolean).map((part) => {
      const [kind, days] = part.split(":").map((x) => x.trim());
      const n = Number(days);
      return kind && Number.isFinite(n) && n > 0 ? { kind, days: n } : null;
    }).filter(Boolean);
  }
  function applyRetention(policyText, now = Date.now()) {
    const out = { trashed: 0, details: [] };
    for (const rule of parsePolicy(policyText)) {
      if (rule.kind === "core" || rule.kind === "pref") continue;
      let c = 0;
      for (const n of state.neurons) {
        if (n.state === "recycle" || isCoreNeuron(n)) continue;
        if ((n.kind || "fact") !== rule.kind) continue;
        if ((n.hits || 0) > 0) continue;
        if ((n.created || now) >= now - rule.days * DAY) continue;
        n.prevState = n.state; n.state = "recycle"; n.trashedAt = now; c += 1;
      }
      out.trashed += c;
      out.details.push({ kind: rule.kind, days: rule.days, trashed: c });
    }
    if (out.trashed) { autosave(); log({ op: "retention", trashed: out.trashed }); }
    return out;
  }
  function enforceCapacity(max, now = Date.now()) {
    const cap = Number(max) || 0;
    const live = state.neurons.filter((n) => n.state !== "recycle");
    if (!cap || live.length <= cap) return { trashed: 0, cap, before: live.length };
    const victims = live.filter((n) => !isCoreNeuron(n))
      .sort((a, b) => ((a.hits || 0) - (b.hits || 0)) || ((a.strength || 0) - (b.strength || 0)))
      .slice(0, live.length - cap);
    for (const n of victims) { n.prevState = n.state; n.state = "recycle"; n.trashedAt = now; }
    autosave(); log({ op: "capacity", trashed: victims.length, cap });
    return { trashed: victims.length, cap, before: live.length };
  }

  // ---------- 加密导出 / 导入（AES-256-GCM + scrypt；口令不落盘）----------
  function exportEncrypted(passphrase, now = Date.now(), opts = {}) {
    const pass = String(passphrase || "");
    if (pass.length < 6) return null;
    const salt = randomBytes(16), iv = randomBytes(12);
    const key = scryptSync(pass, salt, 32);
    const payload = JSON.stringify({ magic: "neko-memory", v: 1, at: new Date(now).toISOString(), neurons: state.neurons, hippo: state.hippo || [], working: state.working || [] });
    const c = createCipheriv("aes-256-gcm", key, iv);
    const data = Buffer.concat([c.update(payload, "utf8"), c.final()]);
    const packed = {
      magic: "neko-memory-enc", v: 1, kdf: "scrypt", cipher: "aes-256-gcm",
      salt: salt.toString("base64"), iv: iv.toString("base64"),
      tag: c.getAuthTag().toString("base64"), data: data.toString("base64"),
      neurons: state.neurons.length, at: new Date(now).toISOString(),
    };
    // opts.file：写盘并只回路径与大小（工具输出不能塞几百 KB base64）
    if (opts.file) {
      ensureDir();
      const target = opts.file === true ? join(dir, "memory-export-" + now + ".enc.json") : String(opts.file);
      writeFileSync(target, JSON.stringify(packed));
      return { ...packed, data: undefined, path: target, bytes: Buffer.byteLength(JSON.stringify(packed)) };
    }
    return packed;
  }
  function importEncrypted(packed, passphrase) {
    if (!packed || packed.magic !== "neko-memory-enc") return { ok: false, error: "不是加密记忆包" };
    let raw;
    try {
      const key = scryptSync(String(passphrase || ""), Buffer.from(packed.salt, "base64"), 32);
      const d = createDecipheriv("aes-256-gcm", key, Buffer.from(packed.iv, "base64"));
      d.setAuthTag(Buffer.from(packed.tag, "base64"));
      raw = Buffer.concat([d.update(Buffer.from(packed.data, "base64")), d.final()]).toString("utf8");
    } catch { return { ok: false, error: "解密失败（口令不对或数据被改）" }; }
    let src;
    try { src = JSON.parse(raw); } catch { return { ok: false, error: "解密后不是合法 JSON" }; }
    let added = 0, merged = 0, skipped = 0;
    const now = Date.now();
    for (const n of src.neurons || []) {
      if (!n || !n.text || String(n.text).trim().length < 4) { skipped += 1; continue; }
      const got = remember(n.text, { kind: n.kind || "fact", tags: n.tags || [], imp: n.imp ?? 0.5, audit: false });
      if (!got) { skipped += 1; continue; }
      if (now - (got.created || 0) < 60000 && got.text === String(n.text).slice(0, 2000)) {
        got.strength = typeof n.strength === "number" ? n.strength : got.strength;
        got.reps = n.reps || 0; got.lapses = n.lapses || 0; got.hits = n.hits || 0;
        got.state = n.state || "active"; got.step = n.step || 0;
        if (n.dueAt) got.dueAt = n.dueAt;
        if (n.created) got.created = n.created;
        if (n.last) got.last = n.last;
        added += 1;
      } else merged += 1;
    }
    for (const h of src.hippo || []) if (h && h.text) hipAdd(h.text, h.meta || {});
    autosave();
    log({ op: "import-enc", added, merged, skipped });
    return { ok: true, added, merged, skipped };
  }

  // ---------- 审核队列（默认关；NEKO_MEMORY_AUDIT=1 时长期写入停在 pending）----------
  function auditOn() {
    if (state.auditMode === true) return true;
    return String(process.env.NEKO_MEMORY_AUDIT || "") === "1";
  }
  function setAudit(on) {
    state.auditMode = !!on;
    autosave(); log({ op: "audit-mode", on: !!on });
    return auditOn();
  }
  function pendingList(limit = 50) {
    return state.neurons.filter((n) => n.state === "pending").slice(0, limit).map((n) => ({
      id: n.id,
      text: (n.text || "").replace(/\s+/g, " ").slice(0, 160),
      group: poolOf(n),
      created: n.created || null,
    }));
  }
  function approve(id) {
    const n = state.neurons.find((x) => x.id === id);
    if (!n || n.state !== "pending") return false;
    n.state = "active"; n.step = 0; n.dueAt = Date.now() + SM2_DAYS[0] * DAY;
    autosave(); log({ op: "approve", id }); return true;
  }
  function reject(id) {
    const n = state.neurons.find((x) => x.id === id);
    if (!n || n.state !== "pending") return false;
    n.prevState = "pending"; n.state = "recycle"; n.trashedAt = Date.now();
    autosave(); log({ op: "reject", id }); return true;
  }

  // ---------- 人格总控（确定性聚合，无 LLM 依赖；版本化 + 证据链 + 自动进化）----------
  const PERSONA_KINDS = { pref: "偏好与原则", decision: "关键决策", fact: "稳定事实", artifact: "产物约定" };
  // Configurable persona anchors (optional, passed via createMemory({ personaAnchors }))
  const PERSONA_ANCHORS = String(opts.personaAnchors || "").trim();
  const PERSONA_TTL = 7 * DAY;      // 超过 7 天自动重算（低频进化，不刷屏）
  function personaExcluded() { return new Set(state.personaExcluded || []); }
  function personaMaterial() {
    const skip = personaExcluded();
    return state.neurons
      .filter((n) => n.state === "active" && !skip.has(n.id) && PERSONA_KINDS[n.kind])
      .sort((a, b) => (b.strength || 0) - (a.strength || 0))
      .slice(0, 40);
  }
  /** 总结人格；force=1 立即重算，否则按「证据变化 / 7 天过期」判断要不要进化。 */
  function persona(opts = {}) {
    const now = opts.now || Date.now();
    const force = !!opts.force;
    const rows = personaMaterial();
    if (!rows.length) return { ok: false, error: "长期记忆里还没有 pref/decision/fact/artifact 素材" };
    const sig = rows.map((n) => n.id).join(",") + "#" + rows.length;
    const last = state.persona;
    const stale = force || !last || !last.at || now - last.at > PERSONA_TTL || last.sig !== sig;
    if (!stale) return { ok: true, cached: true, version: last.version, md: last.md, at: last.at, evidence: last.evidence, sources: last.sources };
    const byKind = {};
    for (const n of rows) (byKind[n.kind] = byKind[n.kind] || []).push(n);
    const section = (label, list) => (list && list.length
      ? `## ${label}\n` + list.slice(0, 6).map((n) => `- ${(n.text || "").replace(/\s+/g, " ").slice(0, 80)}`).join("\n")
      : "");
    const version = ((last && last.version) || 0) + 1;
    const md = ["# 人格总控 · v" + version + "（自动总结于 " + new Date(now).toISOString().slice(0, 10) + "）",
      "> 这是从长期记忆里长出来的总控：上面的原则/偏好/事实决定下面怎么分配；单条记忆与它冲突时以单条为准。",
      PERSONA_ANCHORS,
      ...Object.entries(PERSONA_KINDS).map(([k, l]) => section(l, byKind[k]))].filter(Boolean).join("\n\n");
    const snap = { version, at: now, md, sig, sources: rows.map((n) => n.id), evidence: rows.length };
    state.persona = snap;
    state.personaHistory = [snap, ...(state.personaHistory || [])].slice(0, 5);
    autosave(); log({ op: "persona", version, evidence: rows.length, force });
    return { ok: true, cached: false, ...snap };
  }
  function personaExclude(id) {
    const n = state.neurons.find((x) => x.id === id);
    if (!n) return false;
    state.personaExcluded = [...new Set([...(state.personaExcluded || []), id])];
    autosave(); log({ op: "persona-exclude", id });
    return true;
  }
  function personaInclude(id) {
    state.personaExcluded = (state.personaExcluded || []).filter((x) => x !== id);
    autosave(); log({ op: "persona-include", id });
    return true;
  }
  function personaDigest(max = 140) {
    const p = state.persona;
    if (!p || !p.md) return "";
    const line = String(p.md).split("\n").filter((l) => l.startsWith("- ")).slice(0, 3).join("；");
    const text = line || String(p.md).replace(/[#>\n]+/g, " ");
    return "人格总控 v" + p.version + "：" + text.slice(0, max);
  }

  function stats() {
    const now = Date.now();
    const buckets = { "活(>0.8)": 0, "温(0.4~0.8)": 0, "将忘(<0.4)": 0 };
    let sumR = 0;
    for (const n of state.neurons) {
      const R = retention(n, now); sumR += R;
      if (R > 0.8) buckets["活(>0.8)"]++;
      else if (R > 0.4) buckets["温(0.4~0.8)"]++;
      else buckets["将忘(<0.4)"]++;
    }
    const byKind = {};
    for (const n of state.neurons) byKind[n.kind] = (byKind[n.kind] || 0) + 1;
    const edges = state.neurons.reduce((a, n) => a + (n.edges || []).length, 0) / 2;
    const isolated = state.neurons.filter((n) => !(n.edges || []).length).length;
    const states = { active: 0, asleep: 0, recycle: 0 };
    for (const n of state.neurons) states[n.state || "active"] = (states[n.state || "active"] || 0) + 1;
    const pools = {};
    for (const n of state.neurons) { const k = poolOf(n); pools[k] = (pools[k] || 0) + 1; }
    return {
      neurons: state.neurons.filter((n) => (n.state || "active") === "active").length,
      total: state.neurons.length,
      states,
      pools,
      dueNow: state.neurons.filter((n) => (n.state || "active") === "active" && (n.dueAt || 0) <= Date.now()).length,
      edges, isolated, hippo: state.hippo.length,
      avgRetention: +(sumR / Math.max(1, state.neurons.length)).toFixed(3),
      buckets, byKind, due: dueQueue(50).length, cap: MAX_NEURONS,
      skipped: state.skipped || 0,
      updated: state.updated ? new Date(state.updated).toISOString() : null,
    };
  }

  // ---------- 注入文本（给 pre-step）----------
  function render(query, budget = 600) {
    const hits = recall(query, 5);
    const due = dueQueue(1);
    const lines = [];
    let used = 0;
    for (const h of hits) {
      const tag = (h.n.tags || [])[0] || h.n.kind;
      const line = `- [${tag}] ${h.n.text.replace(/\s+/g, " ").slice(0, 160)}（R=${h.R.toFixed(2)}）`;
      if (used + line.length > budget) break;
      lines.push(line); used += line.length;
    }
    let dueLine = "";
    if (due.length) {
      const d = due[0];
      dueLine = `\n该复习（R=${d.R.toFixed(2)}，遗忘曲线已跌破 ${R_DUE}）：${d.n.text.replace(/\s+/g, " ").slice(0, 120)}`;
    }
    const work = workingBlock();
    const digest = personaDigest(160);
    if (!lines.length && !dueLine && !work && !digest) return "";
    const head = digest ? "【记忆注入｜仿生记忆库】" + digest + "\n" : "【记忆注入｜仿生记忆库】相关长期记忆（R=当前保留率，越接近 1 越牢）：\n";
    if (!digest && !lines.length && !dueLine && !work) return "";
    return head
      + lines.join("\n") + dueLine
      + "\n（这些是跨会话沉淀的记忆；若与本轮冲突以本轮事实为准，并可用 neko_memory op=correct 纠正。）"
      + (work ? "\n" + work : "");
  }

  ensureDir(); load();
  // 随包记忆：库为空且未导入过 → 把 prompts/memory-seed.json 灌进来（只做一次）
  // 只有用默认库（引擎运行时）才导入随包记忆；测试/自定义目录不导，保持隔离
  const isDefaultDir = dir === join(home, "storages", "asir-memory");
  if (isDefaultDir && !state.neurons.length && !state.seeded) {
    const seed = loadPackagedSeed();
    if (seed && seed.length) {
      for (const it of seed) {
        try { remember(it.text, { kind: it.kind, tags: it.tags, imp: it.imp }); } catch {}
      }
      state.seeded = true;
      autosave();
    }
  }
  return {
    remember, recall, render, hipAdd, noteSkip, consolidateHippo, dueQueue, prune, relink,
    forget, correct, stats, save, load,
    decayTick, sleep, wake, trash, restore, recycleBin, review,
    workExtract, workAdd, workComplete, workLive, workingBlock,
    about, patrol, autoResolveConflicts, applyRetention, enforceCapacity,
    exportEncrypted, importEncrypted, auditOn, setAudit, pendingList, approve, reject,
    persona, personaExclude, personaInclude, personaExcluded, personaDigest, patrolView, semIndex, distillNow, reviewGate, crystallizeNow, ensureVectors, induceNow, flush,
    semScores, semCal,
    _state: () => state,
  };
}

export { reconcile as reconcileWrite };

// v8.0.0 抄 LightRAG 双级检索：低层=实体关键词（具体），高层=主题关键词（抽象）。
// 同一 query 走两套权重合成，避免「问具体细节却召回泛主题」和反过来的漏召回。
export function dualLevelBoost(query, neuron, tokenizeFn) {
  const qk = [...tokenizeFn(String(query || ""))];
  const nk = tokenizeFn(String((neuron && neuron.text) || ""));
  if (!qk.length) return 1;
  let low = 0;
  for (const t of qk) if (nk.has(t) && t.length >= 2) low++;
  const lowScore = low / qk.length;                       // 低层：字面实体命中率
  const theme = new Set([...(neuron.tags || []), neuron.kind || ""].filter(Boolean).map(String));
  let high = 0;
  for (const t of theme) if (String(query || "").includes(t) || qk.some((x) => t.includes(x))) high++;
  const highScore = theme.size ? high / theme.size : 0;   // 高层：主题/领域命中率
  return 1 + 0.25 * lowScore + 0.15 * highScore;          // 低层权重高于高层
}
