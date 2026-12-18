---
title: Ontology Guided Enterprise Analytics Feedback Loop — 本体引导的企业经营分析反馈闭环
doc_type: knowledge
module: 12-ML基础
topic: ontology-guided-enterprise-analytics-feedback-loop
status: stable
created: 2026-12-05
updated: 2026-12-05
owner: self
source: arxiv:2610.23317
roadmap_phase: phase4
expert_seats:
  - AGT-045
  - AGT-003
---

# Skill Card: Ontology Guided Enterprise Analytics Feedback Loop — 本体引导的企业经营分析反馈闭环

> **论文**：AgentOnto: Ontology-Guided LLM Agents for Enterprise Data Analytics (2026)
> **arXiv**：2610.23317 | **桥梁**: 12-ML基础 ↔ 23-运营财务 | **画布机制**: `C-040 口径与数据 / C-051 知识维护` | **席位**: `AGT-045`, `AGT-003`
> **反直觉来源**：论文重点不是再做一个 Text-to-SQL，而是把数据库、文档和历史任务显式组织成企业 ontology，让分析错误能通过确认反馈写回正确位置。
> **业务桥**：经营分析 Agent 查询 GMV、广告、库存时，必须先定位业务概念、数据表、口径规则和历史范例，反馈只准写回已确认节点。

---

## ① 算法原理

### 核心思想

AgentOnto 将 heterogeneous enterprise knowledge 编成 ontology：概念、指标、数据源、规则和示例任务相互连接；分析时由 ontology 约束计划，反馈经确认后更新相应节点，并通过 iterative ontology preparation 改善覆盖。

### 数学直觉

分析计划 `plan(q)` 必须满足 `concept(q) → metric → table → rule` 四链完整；任一环节缺失即返回 `CLARIFY/REVIEW`，不得用模型猜测补链。反馈更新 `ΔK` 只有 `confirmed=true` 且能定位 owner 才可应用。

### 关键假设与迁移

- 企业指标口径必须有 owner 与数据源映射。
- 用户纠错不等于自动事实，需要确认人、影响范围和版本。
- ontology 是分析约束层，不是替代数据仓库。

## ② 母婴出海应用案例

### 场景1：GMV 归因分析

- **业务问题**：用户问 `低价带 GMV 为什么下滑`，Agent 需要知道低价带、GMV、渠道、退款口径分别对应哪些表与规则。
- **预期产出**：输出概念链路、分析计划、缺失节点和待确认反馈。
- **三轨验证**：成本是口径建模；合规上避免错用财务口径；风险是 ontology 覆盖不足时频繁澄清。

### 场景2：广告投入产出复核

- **业务问题**：广告报表中的 spend、attributed sales 与财务入账口径不同，直接合并会误导 ROI。
- **预期产出**：ontology 强制区分口径并保留反馈修订历史。
- **三轨验证**：成本是表和文档映射；合规上减少误导性经营结论；风险是反馈审批拖慢迭代。

## ③ 代码模板

```python
from dataclasses import dataclass

@dataclass(frozen=True)
class Concept:
    name: str
    metric: str
    table: str
    rule: str
    owner: str

ONTOLOGY = {
    "gmv": Concept("gmv", "gross_merchandise_value", "fct_order", "refund_exclusive", "AGT-045"),
    "ad_spend": Concept("ad_spend", "spend", "ads_report", "platform_attribution", "AGT-045"),
}
def plan(query: str):
    q = query.lower().replace(" ", "_")
    hits = [c for key, c in sorted(ONTOLOGY.items()) if key in q or c.metric in q]
    if not hits:
        return "CLARIFY", "未命中经营概念"
    missing = [c.name for c in hits if not (c.metric and c.table and c.rule and c.owner)]
    if missing:
        return "REVIEW", "ontology 链不完整:" + ",".join(missing)
    return "PLAN", " -> ".join(f"{c.name}:{c.table}:{c.rule}" for c in hits)
def apply_feedback(node: str, confirmed: bool, owner: str) -> str:
    c = ONTOLOGY.get(node)
    if c is None:
        return "REJECT:unknown_node"
    if not confirmed:
        return "QUARANTINE:unconfirmed_feedback"
    if owner != c.owner:
        return "REJECT:owner_mismatch"
    return "APPLY:versioned_update"

for query in ["gmv by channel", "unknown margin analysis"]:
    decision, detail = plan(query)
    print(f"{decision}: {detail}")
assert plan("gmv by channel")[0] == "PLAN"
assert plan("unknown margin analysis")[0] == "CLARIFY"
assert apply_feedback("gmv", False, "AGT-045").startswith("QUARANTINE")
assert apply_feedback("gmv", True, "AGT-045").startswith("APPLY")
print("[✓] 本体引导企业经营分析反馈闭环测试通过")
```

## ④ 技能关联

- **前置/可组合**：[Skill-Growth-DataAgent-Analytics](../06-增长模型/Skill-Growth-DataAgent-Analytics.md)：提供增长分析 Agent 的业务上下文。
- **前置/可组合**：[Skill-Experiment-Data-Quality-Guard](../02-A_B实验/Skill-Experiment-Data-Quality-Guard.md)：提供分析前置数据质量门禁。
- **前置/可组合**：[Skill-Model-Evaluation-Metrics](Skill-Model-Evaluation-Metrics.md)：提供指标评估与误差口径参考。
- **延伸技能**：可作为 Round 12 知识库构建闭环的一环，与本轮其他构建、验证、演化卡组合使用。

## ⑤ 商业价值评估

- **ROI 预估（业务假设，非生产事实）**：若每周减少 4 次口径返工，每次 45 分钟，约节省 3 人时/周；更重要是经营结论能说明使用了哪个口径。
- **实施难度**：⭐⭐⭐☆☆；主要成本在 schema、fixture、审计接口或流程接入，不在算法本身。
- **优先级**：⭐⭐⭐⭐☆；涉及知识污染、权限、财务或合规红线的场景优先。
