// v8.6.0 · 抄 MemOS 的 L1→L2 蒸馏（★12.5k，唯一官方接入 DSH 的记忆插件）
// L1 = 单次轨迹（带具体实体）；L2 = 去掉实体的策略；L3 = 跨域元规则（本版只留接口）
// 关键：L2 不是 L1 的计数晋升（我们原来 hits>=2 那种），而是**抽象**——把实体换成占位符。
const ENTITY = [
  [/https?:\/\/\S+/g, "<URL>"],
  [/\b\d+(?:\.\d+){1,3}\b/g, "<IP>"],
  [/\b[0-9a-f]{7,}\b/gi, "<HASH>"],
  [/\b\d+(?:\.\d+)?(?:ms|s|MB|GB|KB|条|个|次|倍|%|t\/s)?\b/g, "<N>"],
  [/[A-Za-z0-9_.-]+\.(?:com|cn|net|io|dev|local)\b/gi, "<HOST>"],
  [/TARGET|PAYLOAD|OFFSET|APP|SAMPLE/g, "<T>"],
];
export function skeleton(text) {
  let s = String(text || "");
  for (const [re, to] of ENTITY) s = s.replace(re, to);
  s = s.replace(/[，,。；;：:、!！？?（）()【】\[\]「」"'`]/g, " ").replace(/\s+/g, " ").trim();
  // 关键：<T>/<HOST>/<IP>/<HASH> 本质是同一个槽位「目标实体」，必须收敛成同一个占位符，
  // 否则「TARGET 的 PHP 全 403」与「某域名 的 PHP 全 403」骨架不同，永远聚不到一起。
  return s.replace(/<T>|<HOST>|<IP>|<HASH>/g, "<E>");
}
/** 从一组 L1 记忆里抽 L2 策略：同骨架出现 ≥minCount 次才成立 */
export function distillPolicies(neurons, opts = {}) {
  const minCount = Math.max(2, Number(opts.minCount || 2));
  const groups = new Map();
  for (const n of neurons) {
    if (!n || n.invalidAt) continue;
    if (n.kind === "policy" || n.kind === "world") continue;
    const k = skeleton(n.text);
    if (k.length < 12) continue;                       // 太短没有抽象价值
    if (!groups.has(k)) groups.set(k, []);
    groups.get(k).push(n);
  }
  const out = [];
  for (const [k, list] of groups) {
    if (list.length < minCount) continue;
    out.push({
      text: k,
      kind: "policy",
      derived: list.length,
      sources: list.map((n) => n.id),
      tags: [...new Set(list.flatMap((n) => n.tags || []))].slice(0, 6),
      imp: Math.min(0.95, 0.55 + 0.1 * list.length),
    });
  }
  return out;
}

// v8.6.1 · L3 world model：把 policy 里剩余的领域名词也换成 <S>，得到纯结构模板。
// 当同一模板在 ≥2 个不同领域出现，说明它不是某个域的技巧，而是跨域不变式。
export const DOMAIN_WORDS = [
  "php", "jwt", "sql", "sqlite", "postgres", "redis", "apk", "docker",
  "smali", "vulkan", "llama", "nginx", "redis", "mysql", "ssh", "rdp", "smb", "dns",
  "windows", "linux", "android", "docker", "k8s", "etcd", "ldap", "tls", "aes", "rsa",
  "xss", "sqli", "ssrf", "xxe", "csrf", "rce", "waf", "cdn", "gpu", "cpu",
];
export function templateOf(text) {
  let s = skeleton(text).toLowerCase();
  for (const w of DOMAIN_WORDS) s = s.replace(new RegExp("\\b" + w + "\\b", "g"), "<S>");
  return s.replace(/\s+/g, " ").trim();
}
/** 从 policy 集合抽 L3：同模板且来自 ≥2 个不同 tag → world */
export function distillWorld(policies, opts = {}) {
  const minDomains = Math.max(2, Number(opts.minDomains || 2));
  const groups = new Map();
  for (const p of policies) {
    if (!p || p.invalidAt) continue;
    const t = templateOf(p.text);
    if (t.length < 12) continue;
    if (!groups.has(t)) groups.set(t, []);
    groups.get(t).push(p);
  }
  const out = [];
  for (const [t, list] of groups) {
    const domains = new Set(list.flatMap((p) => p.tags || []));
    if (domains.size < minDomains || list.length < 2) continue;
    out.push({
      text: t, kind: "world", derived: list.length,
      sources: list.map((p) => p.id), tags: [...domains].slice(0, 6),
      imp: Math.min(0.98, 0.7 + 0.08 * list.length),
    });
  }
  return out;
}

// v9.3.0 · 本地语义槽位（替代整句骨架，不用云端模型）
// 问题：整句骨架要求「字几乎一样」，真实记忆措辞各异 → 触发率 0。
// 解法：抽成 (主体, 谓词, 值) 三元组，谓词用同义词表归一 —— 判据从「字面」升到「结构」。
const PRED = [
  [/返回|报了|抛了|出现|等于|是|为|全|都是|显示/, "be"],
  [/扫描|枚举|爆破|跑目录|探测|扫出/, "scan"],
  [/取|拿|提取|读出|获得|dump|抓/, "fetch"],
  [/绕过|规避|Bypass/i, "bypass"],
  [/提权|拿到.{0,4}权限|成为.{0,4}权限|拿到.{0,4}管理员/, "escalate"],
  [/失败|报错|超时|被拒|不通|挂|崩/, "fail"],
  [/成功|通过|可用|生效|跑通|拿到/, "ok"],
  [/写入|存储在|落到|保存/, "write"],
  [/解析|反编译|解包|脱壳/, "parse"],
];
const VALUE = /(\d{3}|\d+%|\d+\s*(?:ms|s|MB|GB|KB|条|个|次|倍|t\/s)|true|false|开放|关闭|空|无|存在|不存在)/i;
export function slotKey(text) {
  const raw = String(text || "");
  const sk = skeleton(raw).toLowerCase();
  let pred = null;
  for (const [re, name] of PRED) if (re.test(raw) || re.test(sk)) { pred = name; break; }
  // 值必须从原文抽：skeleton 已把数字换成 <N>，从它那里抽永远是空（踩过）
  const v = (raw.match(VALUE) || [])[0] || "";
  // 主体优先技术名词，<e> 只是兜底
  const tech = raw.match(/php|jwt|sql|apk|vulkan|nginx|redis|mysql|postgres|ssh|tls|cdn|gpu|cpu|docker|k8s|node|python|rust|go|android|mcp/i);
  const subj = tech ? tech[0].toLowerCase() : (sk.includes("<e>") ? "<e>" : "");
  if (!pred && !v) return null;              // 两个都没抽到 → 不参与归并，避免乱聚
  return [subj || "?", pred || "?", v || "?"].join("|");
}
/** 用槽位归并（替代骨架归并）：同槽位 ≥minCount 条 → 一条 policy */
export function distillBySlot(neurons, opts = {}) {
  const minCount = Math.max(2, Number(opts.minCount || 2));
  const groups = new Map();
  for (const n of neurons) {
    if (!n || n.invalidAt) continue;
    if (n.kind === "policy" || n.kind === "world" || n.kind === "crystal") continue;
    const k = slotKey(n.text);
    if (!k) continue;
    if (!groups.has(k)) groups.set(k, []);
    groups.get(k).push(n);
  }
  const out = [];
  for (const [k, list] of groups) {
    if (list.length < minCount) continue;
    out.push({
      text: "槽位策略 " + k + " ← " + list.slice(0, 3).map((x) => String(x.text).slice(0, 20)).join(" / "),
      slot: k, kind: "policy", derived: list.length, sources: list.map((x) => x.id),
      tags: [...new Set(list.flatMap((x) => n2t(x)))].slice(0, 6), imp: Math.min(0.95, 0.55 + 0.1 * list.length),
    });
  }
  return out;
}
const n2t = (n) => n.tags || [];

// v9.4.0 · 本地合成（不是归并）：同域 ≥3 条记忆 → 抽工具与动作，排出「打法链」。
// 为什么这是本地能做的最接近"智能"的事：归并要求条目重复（真实库没有），
// 而合成只要求同域，能把互不相同的信息压成一条可执行序列。云端 LLM 做同样的事更会措辞，
// 但它做的核心动作也是"抽取+排序"，规则可以复现个七八成。
const TOOLS = /\b(git|node|npm|python|docker|kubectl|curl|rg|grep|sqlite3|cmake|cargo|go|javac|gradle|pytest|vite|tsc|eslint|nginx|redis|postgres|llama-cli|llama-server)\b/gi;
const CN_ACT = /(侦察|枚举|探活|爆破|注入|读取|上传|提权|横向|持久化|免杀|脱壳|反编译|重打包|抓包|定位|验证|复现|绕过|提取|解密|伪造|比对)/g;
export function synthesizePlaybook(neurons, opts = {}) {
  const minCount = Math.max(2, Number(opts.minCount || 3));
  const groups = new Map();
  for (const n of neurons) {
    if (!n || n.invalidAt || n.kind === "policy" || n.kind === "world" || n.kind === "crystal") continue;
    const tag = (n.tags || [])[0];
    if (!tag) continue;
    if (!groups.has(tag)) groups.set(tag, []);
    groups.get(tag).push(n);
  }
  const out = [];
  for (const [tag, list] of groups) {
    if (list.length < minCount) continue;
    const tools = [];
    const acts = [];
    for (const n of list) {
      for (const m of String(n.text).matchAll(TOOLS)) if (!tools.includes(m[1].toLowerCase())) tools.push(m[1].toLowerCase());
      for (const m of String(n.text).match(CN_ACT) || []) if (!acts.includes(m)) acts.push(m);
    }
    if (!tools.length && !acts.length) continue;       // 抽不到动作就不产出，避免造垃圾
    const parts = [];
    if (acts.length) parts.push("动作次序：" + acts.slice(0, 6).join(" → "));
    if (tools.length) parts.push("工具链：" + tools.slice(0, 8).join(" → "));
    out.push({
      text: "[" + tag + "] 打法链（由 " + list.length + " 条经验合成）" + parts.join("；"),
      kind: "playbook", tag, derived: list.length, sources: list.map((x) => x.id),
      tags: [tag], imp: Math.min(0.9, 0.6 + 0.05 * list.length),
    });
  }
  return out;
}
