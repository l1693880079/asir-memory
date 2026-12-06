// v9.0.0 · 分层策略（三项合成）
// 1) 晋升阈值表 —— 抄 OpenBiliClaw docs/memory-design.md：层越深越难触发
//    信号数 / 最短间隔 / 缓冲上限 / 限量 delta
// 2) 按层写入复核 —— 抄灵枢：contextual 直落 / knowledge 需复核 / structural 需 verify
// 3) 动作链结晶 —— 抄 agentmemory 的 sketch→crystallize：同会话连续同类动作压成一条

/** 层定义：越往后越难晋升 */
export const LADDER = {
  episode: { next: "fact", minSignals: 3, minIntervalMs: 10 * 60 * 1000, bufferMax: 200 },
  fact: { next: "core", minSignals: 5, minIntervalMs: 24 * 3600 * 1000, bufferMax: 50, minSessions: 2 },
  decision: { next: "core", minSignals: 5, minIntervalMs: 24 * 3600 * 1000, bufferMax: 50, minSessions: 2 },
  artifact: { next: "fact", minSignals: 3, minIntervalMs: 60 * 60 * 1000, bufferMax: 100 },
  core: { next: null },
  policy: { next: "world", minSignals: 2, minIntervalMs: 6 * 3600 * 1000, bufferMax: 40 },
  world: { next: null },
};

/** 写入复核层：按 kind 决定直接落 / 待复核 / 需 verify */
export const REVIEW_TIER = {
  contextual: "direct",   // 会话上下文、临时事实：直接落
  episode: "direct",
  artifact: "direct",
  fact: "review",         // 长期结论：需复核（进 pending）
  decision: "review",
  policy: "verify",       // 抽象策略：需 verify（必须带 sources）
  world: "verify",
  core: "human",          // 身份/硬约束：必须人工确认
};

export function reviewTierOf(kind) { return REVIEW_TIER[kind] || "direct"; }

/**
 * 判断一条记忆是否够格晋升。返回 { promote, reason, need } 。
 * signals = 被独立提及次数（reps/hits 取其大）；sessions = 出现过的会话数。
 */
export function canPromote(n, now = Date.now()) {
  const spec = LADDER[n && n.kind];
  if (!spec || !spec.next) return { promote: false, reason: "top-layer" };
  const signals = Math.max(Number(n.reps || 0), Number(n.hits || 0));
  if (signals < spec.minSignals) return { promote: false, reason: "signals", need: spec.minSignals, have: signals };
  const age = now - Number(n.created || now);
  if (age < spec.minIntervalMs) return { promote: false, reason: "interval", need: spec.minIntervalMs, have: age };
  if (spec.minSessions) {
    const ss = new Set((n.sessions || []).filter(Boolean));
    if (ss.size < spec.minSessions) return { promote: false, reason: "sessions", need: spec.minSessions, have: ss.size };
  }
  if (n.invalidAt) return { promote: false, reason: "invalid" };
  return { promote: true, to: spec.next, signals };
}

/**
 * 动作链结晶：把同一 session 内连续 N 条同类（同 kind+同 tags[0]）记忆压成一条。
 * 只在 N>=3 时产出，避免把无关动作硬拼。
 */
export function crystallizeChain(items, opts = {}) {
  const minRun = Math.max(3, Number(opts.minRun || 3));
  const byKey = new Map();
  for (const it of items) {
    if (!it || it.invalidAt) continue;
    const key = String(it.kind || "") + "|" + String((it.tags || [])[0] || "");
    if (!byKey.has(key)) byKey.set(key, []);
    byKey.get(key).push(it);
  }
  const out = [];
  for (const [key, list] of byKey) {
    if (list.length < minRun) continue;
    const sorted = [...list].sort((a, b) => (a.created || 0) - (b.created || 0));
    out.push({
      key,
      text: "动作链：" + sorted.slice(0, 5).map((x) => String(x.text || "").slice(0, 24)).join(" → "),
      count: sorted.length,
      sources: sorted.map((x) => x.id),
      tags: [...new Set(sorted.flatMap((x) => x.tags || []))].slice(0, 4),
    });
  }
  return out;
}
