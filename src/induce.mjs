// v9.6.0 · 跨条目归纳（靠向量聚类，不靠字面）
// 与前几版的区别：
//   v9.4 的 playbook 按 tag 分组 → 只要求同域，不要求内容相近，容易拼出无关链
//   这里先按向量聚类（内容真的相近才归一堆），再抽「共同特征 + 共同动作 + 工具集」
import { cosine } from "./embeddings.mjs";

/** 贪心聚类：cos ≥ th 的归一堆，堆大小 ≥minSize 才留下 */
export function clusterByVec(items, vectors, opts = {}) {
  const th = Number(opts.th || 0.6);
  const minSize = Math.max(2, Number(opts.minSize || 3));
  const used = new Set();
  const clusters = [];
  for (let i = 0; i < items.length; i++) {
    if (used.has(i)) continue;
    if (!vectors[i]) continue;
    const group = [i];
    used.add(i);
    for (let j = i + 1; j < items.length; j++) {
      if (used.has(j) || !vectors[j]) continue;
      if (cosine(vectors[i], vectors[j]) >= th) { group.push(j); used.add(j); }
    }
    if (group.length >= minSize) clusters.push(group);
  }
  return clusters;
}

const TOOL_RE = /\b(git|node|npm|python|docker|kubectl|curl|rg|grep|sqlite3|cmake|cargo|go|javac|gradle|pytest|vite|tsc|eslint|nginx|redis|postgres|llama-cli|llama-server)\b/gi;
const ACT_RE = /(侦察|枚举|探活|爆破|注入|读取|上传|提权|横向|持久化|免杀|脱壳|反编译|重打包|抓包|定位|验证|复现|绕过|提取|解密|伪造|比对|确认|复测|归档)/g;

/** 从一个簇里抽出共性，生成一条可读的归纳结论 */
export function induceCluster(members, tokFn, opts = {}) {
  if (!members || members.length < 2) return null;
  const cover = Number(opts.cover || 0.6);          // 至少在 60% 成员里出现才算共性
  const df = new Map();
  const tools = new Set();
  const acts = new Set();
  for (const m of members) {
    const seen = new Set();
    for (const t of tokFn(m.text)) {
      if (t.length < 2 || t.startsWith("u:")) continue;   // 单字不进共性，噪声太大
      if (seen.has(t)) continue;
      seen.add(t);
      df.set(t, (df.get(t) || 0) + 1);
    }
    for (const x of String(m.text).match(TOOL_RE) || []) tools.add(x.toLowerCase());
    for (const x of String(m.text).match(ACT_RE) || []) acts.add(x);
  }
  const need = Math.ceil(members.length * cover);
  let common = [...df.entries()].filter(([, c]) => c >= need).sort((a, b) => b[1] - a[1]).map(([t]) => t);
  // 二元组链合并（确定性）：从一个 bigram 出发，向左右两侧扩展，得到极大短语；
  // 然后丢掉被更长短语包含的项。之前按「首个匹配就合并」会合出「录爆破」这种半个词。
  // 不再看频次：候选本身已是「同簇内 ≥60% 覆盖」的共同词，位置相邻就足够强。
  // 之前加频次约束反复搞错方向，反而合不出「目录爆破」。
  const sameDf = () => true;
  const usedT = new Set();
  const phrases = [];
  const sortedT = [...common].sort((a, b) => b.length - a.length);
  for (const t of sortedT) {
    if (usedT.has(t) || t.length !== 2) continue;
    let cur = t; usedT.add(t);
    let grew = true;
    while (grew) {
      grew = false;
      for (const o of common) {
        if (usedT.has(o) || o.length !== 2) continue;
        if (o[0] === cur[cur.length - 1] && sameDf(o, t)) { cur = cur + o[1]; usedT.add(o); grew = true; break; }
        if (o[1] === cur[0] && sameDf(o, t)) { cur = o[0] + cur; usedT.add(o); grew = true; break; }
      }
    }
    phrases.push(cur);
  }
  for (const t of common) if (!usedT.has(t)) phrases.push(t);
  common = phrases.filter((x, i2) => !phrases.some((o, j2) => j2 !== i2 && o.length > x.length && o.includes(x))).slice(0, 6);
  if (!common.length && !acts.size) return null;          // 抽不出共性 → 不产出，避免造垃圾
  const parts = [];
  if (common.length) parts.push("共同特征：" + common.join("、"));
  if (acts.size) parts.push("常见动作：" + [...acts].slice(0, 5).join(" → "));
  if (tools.size) parts.push("涉及工具：" + [...tools].slice(0, 6).join("、"));
  return {
    text: "归纳（" + members.length + " 条相近经验）" + parts.join("；"),
    kind: "insight",
    members: members.map((m) => m.id),
    common, acts: [...acts], tools: [...tools],
    imp: Math.min(0.92, 0.62 + 0.05 * members.length),
  };
}
