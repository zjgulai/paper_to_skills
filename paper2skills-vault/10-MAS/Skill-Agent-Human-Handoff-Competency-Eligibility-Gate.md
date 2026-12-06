---
title: Agent-Human Handoff Competency Eligibility Gate — 人机承接资格门
doc_type: knowledge
module: 10-MAS
topic: agent-human-handoff-competency-eligibility-gate
status: stable
created: 2026-12-05
updated: 2026-12-05
owner: self
source: arxiv:2506.03102
roadmap_phase: phase4
expert_seats:
  - AGT-004
  - AGT-002
---

# Skill Card: Agent-Human Handoff Competency Eligibility Gate — 人机承接资格门

> **论文**：Designing Algorithmic Delegates: The Role of Indistinguishability in Human-AI Handoff (2025)
> **arXiv**：2506.03102 | **桥梁**: 10-MAS ↔ 16-智能体工程 | **画布机制**: `C-017 承接资格` | **席位**: `AGT-004`, `AGT-002`
> **反直觉来源**：最优“可委托 Agent”可能显著优于最优“独立 Agent”，但最优委托设计在一般情况下是组合困难问题。
> **业务桥**：母婴跨境组织不能只问“AI 能不能做”，而要按可观察任务类别判断“该类任务该由人、Agent 还是双人复核承接”。

---

## ① 算法原理

### 核心思想

人类无法看到任务的全部隐藏变量，只能按可观察特征把任务归类。承接资格门把任务实例映射到类别，再按类别比较人、Agent、人机复核的期望成功率与事故成本；只有在该类别内证据满足阈值时，才允许交接。

### 数学直觉

设任务 `x` 被观察为类别 `g(x)=c`，执行者 `a` 在类别 `c` 上的错误率为 `e(a,c)`，事故成本为 `L(c)`，交接摩擦成本为 `h(a,c)`。选择：

`a* = argmin_a e(a,c)·L(c) + h(a,c)`

资格不是全局分数，而是类别条件分数。若样本不足或事故成本超过授权等级，输出 `HUMAN_REVIEW`，不是默认交给 Agent。

### 关键假设与迁移

- 任务类别必须由可观察字段定义，不能依赖不可见的“模型感觉自己会”。
- 每类任务需要最低样本量与近期有效期，避免用陈旧成功率授权。
- 思想来自人机委托与算法决策边界研究，迁移到母婴跨境用于解决“AI 做了但没人对承接资格负责”的组织空白。

## ② 母婴出海应用案例

### 场景1：婴儿用品合规文案改写交接

- **业务问题**：Listing 文案 Agent 对普通描述准确率高，但涉及“防窒息、治疗、抗菌”等敏感词时错误成本极高，不能按全局准确率放行。
- **数据要求**：文案类目、敏感词命中、历史人工改写结果、平台驳回记录、任务量。
- **预期产出**：按任务类别输出 `AUTO / HUMAN_REVIEW / HUMAN_ONLY` 和承接人资格。
- **三轨验证**：成本是增加类别统计；合规上避免医疗化宣称；风险是类别过粗会误放敏感样本，敏感词类别必须单独建桶。

### 场景2：大促库存调拨决策交接

- **业务问题**：常规补货可由 Agent 建议，但断码婴儿鞋在 Prime Day 前的跨仓调拨一旦失误会直接断货或积压。
- **数据要求**：SKU 生命周期、库存周转、活动节点、预测置信度、历史调拨效果。
- **预期产出**：高不确定或高现金占用任务自动升级给供应链负责人，普通任务保留 Agent 建议。
- **三轨验证**：成本是复核队列占用；合规上避免平台承诺时效失真；风险是过度升级造成瓶颈，需要每周回看误升级率。

## ③ 代码模板

```python
CATEGORY_RULES = [
    ("sensitive_claim", lambda x: x["sensitive_claim"]),
    ("high_cash", lambda x: x["cash_at_risk"] >= 10000),
    ("routine", lambda x: True),
]
AUTHORITY = {"agent": 3000, "senior_human": 20000}

def categorize(task):
    return next(name for name, rule in CATEGORY_RULES if rule(task))

def decide(task, stats):
    cat = categorize(task)
    s = stats.get(cat, {"n": 0, "agent_error": 1.0, "review_error": 0.2})
    if s["n"] < 5:
        return cat, "HUMAN_REVIEW", "样本不足"
    expected_agent = s["agent_error"] * task["cash_at_risk"]
    if task["cash_at_risk"] > AUTHORITY["agent"] or cat == "sensitive_claim":
        return cat, "HUMAN_REVIEW", "越权或高敏感类别"
    if expected_agent <= 150 and s["agent_error"] <= 0.08:
        return cat, "AUTO", "类别内低期望损失"
    return cat, "HUMAN_REVIEW", "期望损失超过自动阈值"

stats = {
    "routine": {"n": 20, "agent_error": 0.04, "review_error": 0.02},
    "high_cash": {"n": 12, "agent_error": 0.10, "review_error": 0.03},
}
tasks = [
    {"sensitive_claim": False, "cash_at_risk": 800},
    {"sensitive_claim": True, "cash_at_risk": 300},
    {"sensitive_claim": False, "cash_at_risk": 15000},
]
expected = [("routine", "AUTO"), ("sensitive_claim", "HUMAN_REVIEW"), ("high_cash", "HUMAN_REVIEW")]
for task, exp in zip(tasks, expected):
    cat, decision, reason = decide(task, stats)
    assert (cat, decision) == exp, (cat, decision, exp)
    print(f"{cat}: {decision} — {reason}")
print("[✓] 人机承接资格门测试通过")
```

## ④ 技能关联

- **前置技能**：[Skill-Role-Competency-Agent-Qualification-Audit](Skill-Role-Competency-Agent-Qualification-Audit.md)：提供席位资格证据，本卡把资格落到任务类别。
- **可组合**：[Skill-Dynamic-Capability-Matching-Expert-Routing](Skill-Dynamic-Capability-Matching-Expert-Routing.md)：承接资格判定后再做动态路由。
- **延伸技能**：可接入工作流引擎，在 ticket 创建时自动写入 `AUTO/HUMAN_REVIEW` 状态。

## ⑤ 商业价值评估

- **ROI 预估（业务假设，非生产事实）**：若把 20% 高风险误交接转为人工复核，每次避免 1–3 小时返工，可减少约 20–60 人时/月；同时保留低风险自动化收益。
- **实施难度**：⭐⭐⭐☆☆；关键是积累分类别结果数据。
- **优先级**：⭐⭐⭐⭐⭐；`C-017` 是“职责满配”能否转为真实承接质量的核心门槛。
