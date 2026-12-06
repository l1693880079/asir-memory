<div align="center">

# 🧠 阿sir Memory (`asir-memory`)

**零外部依赖的 AI Agent 仿生认知记忆引擎 & MCP Server**

*艾宾浩斯遗忘曲线 · 四层晋升门控 · 中英跨语言精准召回 · 2 跳突触图扩散 · 内置 3D 星云大脑可视化*

[English](./README.md) · [简体中文](./README.zh-CN.md) · [架构详解](./docs/ARCHITECTURE.md) · [30+ 记忆框架诚实消融报告](./docs/BENCHMARKS-30.md)

</div>

---

## 一、核心卖点：为什么做 `asir-memory`？

市面上绝大多数 AI 记忆框架都走「重基础设施路线」——动辄让你装 Docker、启 Neo4j 图数据库 + Qdrant 向量库，每轮对话还要多花几倍 Token 调 LLM 做抽取和 Embedding；结果一到真实中文工程场景，却经常出现**中文口语搜不到英文代码、重复返回同一句废话、已经过时的旧事实反复复活**等痛点。

**`asir-memory`** 走了一条完全不同的务实路线：**零依赖、纯本地 CPU 毫秒级运行、仿生认知闭环、只保留经得起消融实验验证的机制。**

### 五大核心亮点

1. **真正零依赖（`dependencies: {}`），手机端 / 树莓派 / 笔记本秒跑**
   - 纯 Node.js ESM（≥ 20），无需任何第三方包、无需向量库或图数据库常驻进程、召回零 LLM 费用。
   - 原子落盘（tmp + rename 防损坏），内置 `scrypt + AES` 加密导入导出。
2. **不是「只增不减的日志垃圾桶」，而是会遗忘、会晋升、会做梦的仿生大脑**
   - **艾宾浩斯遗忘曲线** $R(t)=e^{-t/S}$ + `dueQueue` 间隔重复复习 + 相似度 `> 0.82` 自动合并强化。
   - **四层晋升阶梯（`LADDER`）**：`episode → fact → core` / `policy → world` 必须同时满足**最少信号数 × 最短时间间隔 × 跨会话复现**三重门控，彻底杜绝单次偶然对话污染长期核心记忆。
   - **四级写入复核门控（`REVIEW_TIER`）**：临时上下文直落（`direct`）、事实/决策待复核（`review`）、抽象策略需溯源验证（`verify`）、核心身份与硬约束需人工确认（`human`）。
   - **睡眠巩固 & L1→L2→L3 蒸馏**：自动将零散轨迹压成策略与世界观（约 5:1 压缩比），并把同会话连续同类操作结晶为「动作链」。
3. **专为中文 & 跨语言代码场景打磨的召回内核**
   - **查询侧双语技术词表（不污染文档 TF/DF）**：专治「中文口语问『为什么请求老是超时被掐』，而记忆里存的是英文 `timeoutMs`」的跨语言断链，在硬留出集上实测带来 **+25pp** 召回净提升。
   - **中文拼音归一化 + 无外部依赖 CJK 单字/双字分词**。
   - **同骨架去冗余 + 纯问句 0.55 降权**：词法层与 2 跳突触图扩散层共享同一套 `seenSig` 去重守卫，杜绝重复项从邻居节点绕回来。
   - **严格双时态守卫**：主循环与 2 跳图扩散同时过滤「已失效 `invalidAt`」与「尚未生效 `validFrom > now`」的事实。
4. **反浮夸的「诚实负结果」工程纪律**
   - 横向源码级拆解 30+ 开源记忆框架（MemOS、mem0、Graphiti、LightRAG、灵枢、OpenBiliClaw、agentmemory 等），公开记录实测无效甚至负收益的方案（例如：哈希语义臂下 RRF 融合反而导致 MRR `0.869 → 0.833` 下降，因此默认关闭；LightRAG 双级加权在无标签自然语言查询上零增益）。
5. **开箱即用 MCP Server + 内置 3D 星云大脑**
   - 内置零依赖标准 stdio **MCP Server**，一行 JSON 配置接入 **Claude Code / Cursor / Claude Desktop / Windsurf**。
   - 一键 `npm run ui` 启动 **3D 星云记忆中心**，可视化观察神经元活跃度、突触连接与遗忘曲线。

---

## 二、与市面上主流记忆方案的关键区别

| 对比维度 | **asir-memory** | Mem0 | Graphiti (Zep) | LightRAG | MemOS |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **部署复杂度** | **零依赖，单行命令启动** | Python + 向量库 + LLM | Neo4j 图库 + LLM | Python + 图/向量库 | 重型服务栈 |
| **召回 Token / API 成本** | **0 元（纯本地 CPU）** | 需调 Embedding / LLM | 需调 LLM 实体抽取 | 需调 LLM + 向量 | 需调模型链路 |
| **端侧 / 离线 / 手机可用** | **原生支持（毫秒级）** | 依赖外部服务 | 依赖外部服务 | 依赖外部服务 | 部分支持 |
| **遗忘曲线 + 间隔复习队列** | **原生闭环** | 无 | 无 | 无 | 部分 |
| **多层晋升门槛 + 写入复核** | **信号×间隔×跨会话 + 4 级门控** | ADD/UPD/DEL/NOOP | 时态边 | 仅双级检索 | L1/L2/L3 |
| **双时态防泄漏（含图扩散层）** | **同时排已失效 + 未生效** | 无 | 仅部分排过期 | 无 | 部分 |
| **中文口语查英文标识符** | **原生双语扩查（实测 +25pp）** | 看向量模型质量 | 看 LLM 能力 | 看向量模型质量 | 较好 |
| **同骨架去重 + 纯问句降权** | **词法 + 图扩散双层守卫** | 部分 | 无 | 无 | 无 |
| **零依赖 MCP + 3D 可视化** | **原生自带** | 需单独部署/云端 | 需单独部署 | 需单独部署 | 需单独部署 |
| **公开诚实负结果消融报告** | **有（可 `npm test` 复现）** | 少见 | 少见 | 少见 | 少见 |

---

## 三、快速开始

```bash
git clone https://github.com/l1693880079/asir-memory.git
cd asir-memory

# 1. 运行可复现跨语言评测与核心不变量测试
npm test

# 2. 命令行写入、召回与睡眠巩固
node bin/asir-memory.mjs remember "网关配置漏掉 timeoutMs 导致上游请求一直卡死" --kind fact --tags network
node bin/asir-memory.mjs recall "为什么请求老是超时"
node bin/asir-memory.mjs sleep
node bin/asir-memory.mjs stats

# 3. 启动 3D 星云大脑可视化界面 -> http://127.0.0.1:8765
npm run ui
```

---

## 四、一行配置接入 MCP（Claude Code / Cursor / Claude Desktop）

```json
{
  "mcpServers": {
    "asir-memory": {
      "command": "node",
      "args": ["/你的绝对路径/asir-memory/bin/mcp-server.mjs"],
      "env": {
        "ASIR_MEMORY_DIR": "/你的记忆数据目录"
      }
    }
  }
}
```

接入后 Agent 自动获得 6 个标准工具：`memory_remember`、`memory_recall`、`memory_sleep`、`memory_forget`、`memory_due`、`memory_stats`。

---

## 五、开源协议

[MIT License](./LICENSE)
