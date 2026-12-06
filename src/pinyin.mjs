// v8.9.2 · 拼音容错检索（抄 Nebula Memory 的「拼音纠错」：它实测错别字档 50%→87.5%）
// 本机无法用 embedding（见 MEMORY-RESEARCH §13），中文检索的主要失败是错别字与同音替换，
// 拼音归一能把「超时」与「超时/超市/朝石」这类同音串收敛到一起。
// 做法：常用汉字 → 无声调拼音，只在「整词查不到」时退化成拼音串匹配，避免污染正常检索。
export const HANZI_PY = {
  超: "chao", 时: "shi", 被: "bei", 掐: "qia", 断: "duan", 卡: "ka", 慢: "man", 快: "kuai",
  内: "nei", 存: "cun", 显: "xian", 卡: "ka", 端: "duan", 口: "kou", 配: "pei", 置: "zhi",
  报: "bao", 错: "cuo", 失: "shi", 败: "bai", 重: "chong", 试: "shi", 日: "ri", 志: "zhi",
  密: "mi", 钥: "yao", 模: "mo", 型: "xing", 缓: "huan", 采: "cai", 样: "yang", 分: "fen",
  词: "ci", 检: "jian", 索: "suo", 记: "ji", 忆: "yi", 忘: "wang", 权: "quan", 重: "chong",
  生: "sheng", 效: "xiao", 签: "qian", 名: "ming", 反: "fan", 编: "bian", 译: "yi", 编: "bian",
  漏: "lou", 洞: "dong", 注: "zhu", 入: "ru", 绕: "rao", 过: "guo", 绕: "rao", 提: "ti",
  权: "quan", 横: "heng", 向: "xiang", 域: "yu", 管: "guan", 票: "piao", 据: "ju", 破: "po",
  解: "jie", 脱: "tuo", 壳: "ke", 免: "mian", 杀: "sha", 驱: "qu", 动: "dong", 外: "wai",
  挂: "gua", 钓: "diao", 鱼: "yu", 站: "zhan", 凭: "ping", 据: "ju", 钓: "diao", 木: "mu",
  马: "ma", 后: "hou", 门: "men", 加: "jia", 载: "zai", 器: "qi", 首: "shou", 读: "du",
  写: "xie", 文: "wen", 件: "jian", 目: "mu", 录: "lu", 命: "ming", 令: "ling", 行: "hang",
};
const pyOf = (s) => {
  const out = [];
  for (const ch of String(s || "")) {
    const p = HANZI_PY[ch];
    if (p) out.push(p);
    else if (/[a-z0-9]/i.test(ch)) out.push(ch.toLowerCase());
  }
  return out.join("");
};
/** 拼音串（无声调、去标点），用于容错比对 */
export function pinyinKey(s) { return pyOf(s); }
/** 两个字符串的拼音相似度：前缀/包含/编辑距离归一 */
export function pinyinSim(a, b) {
  const x = pyOf(a), y = pyOf(b);
  if (!x || !y) return 0;
  if (x === y) return 1;
  if (x.includes(y) || y.includes(x)) return 0.85;
  // 线性扫描的编辑距离（长度短，够用）
  const m = x.length, n = y.length;
  if (!m || !n) return 0;
  let prev = Array.from({ length: n + 1 }, (_, j) => j);
  for (let i = 1; i <= m; i++) {
    const cur = [i];
    for (let j = 1; j <= n; j++) {
      cur[j] = Math.min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x[i - 1] === y[j - 1] ? 0 : 1));
    }
    prev = cur;
  }
  return Math.max(0, 1 - prev[n] / Math.max(m, n));
}
