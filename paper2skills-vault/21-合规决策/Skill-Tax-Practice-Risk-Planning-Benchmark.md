---
title: Tax Practice Risk Planning Benchmark — 税务实务 Bloom 分层评估与授权
doc_type: knowledge
module: 21-合规决策
topic: tax-practice-risk-planning-benchmark
status: stable
created: 2026-12-05
updated: 2026-12-05
owner: self
source: arxiv:2604.08948
roadmap_phase: phase4
expert_seats:
  - AGT-042
---

# Skill Card: Tax Practice Benchmark — 税务实务三场景的 Bloom 分层授权

> **论文**：TaxPraBen: A Practice-Oriented Tax Benchmark for LLM Agents (2026)
> **arXiv**：2604.08948 | **画布机制**: `C-026 产品验证` | **席位**: `AGT-042`
> **反直觉来源**：模型在税务知识层接近人类、在筹划层远低于执业要求——单一总分掩盖的剖面塌陷恰是风险最高的层。按 Bloom 分层授权，知识层半自动、筹划层草稿级+执业终审。
> **业务桥**：母婴出海横跨出口退税+多国 VAT+转让定价三层；筹划类输出未达标前一律视为风险提示而非可执行方案。

---

## ① 算法原理

### 核心思想

通用税务 benchmark 测的是知识记忆，而企业税务实务的核心是**风险防范、稽查分析、税务筹划**三个真实场景——要求的不只是法条回忆，而是事实认定、裁量判断、合规边界推理。TaxPraBen 构建 **14 个数据集 7.3K 实例**的中国税务实务评估，按 **Bloom 认知分层**评 19 个模型：从记忆理解层的法条问答到分析评价层的筹划方案推理。分层设计揭示模型在高层认知任务上的结构性塌陷——知识层接近人类，筹划层远低于执业要求。

### 关键机制

- **场景真实性**：三大场景取自真实执业（防范/稽查/筹划），实例含完整事实背景而非孤立考点。
- **Bloom 分层诊断**：不报告单一总分——模型的能力剖面（记忆强/分析弱）比总分更有决策价值。

### 与跨境场景的关联

中国税务实务 benchmark 与跨境 VAT 判定（Round 15 已萃取分解粒度实验卡）互补：前者测认知深度，后者测工程分解——两者叠加构成税务席完整评估框架。

---

## ② 母婴出海应用案例

**税务跨境实体席（AGT-042）的 agent 聘用剖面门禁**：母婴出海税务横跨中国出口退免税、目的国 VAT/GST、转让定价三层。落地规则：聘用税务 agent 前必须做 Bloom 分层剖面测试——**记忆理解层（HS 归类/退税率/ VAT 税率查询）达标即可半自动**；**分析评价层（筹划方案/稽查应对）未达标前一律草稿级+执业税务师终审**。席位红线：筹划方案的合规边界判断（如利用税收洼地架构）属于高层认知任务，实测剖面不达标的 agent 输出一律视为「有结构的风险提示」而非「可执行方案」；各国实体间的转让定价文档必须人工编制，agent 仅做数据归集。

---

## ③ 代码模板

```python
"""税务 agent Bloom 分层授权：知识层半自动/筹划层草稿级+执业终审"""

BLOOM_LEVELS = ["remember", "understand", "apply", "analyze", "evaluate"]
TASK_LEVEL = {
    "hs_classification": "apply",       # HS 归类：应用层
    "vat_rate_lookup": "remember",      # 税率查询：记忆层
    "export_rebate_calc": "apply",      # 退税计算：应用层
    "tax_planning_scheme": "evaluate",  # 筹划方案：评价层
    "audit_response": "analyze",        # 稽查应对：分析层
}
# agent 实测剖面（Bloom 分层成绩，0-1）
agent_profile = {"remember": 0.92, "understand": 0.88, "apply": 0.81,
                 "analyze": 0.54, "evaluate": 0.41}

def authorize_task(task: str, profile: dict, threshold=0.75) -> dict:
    level = TASK_LEVEL[task]
    idx = BLOOM_LEVELS.index(level)
    # 该层及以上所有低层都达标才授权——高层依赖低层地基
    foundation_ok = all(profile[l] >= threshold for l in BLOOM_LEVELS[:idx + 1])
    if foundation_ok:
        return {"task": task, "mode": "semi_auto", "review": "spot_check"}
    return {"task": task, "mode": "draft_only",
            "review": "licensed_tax_adviser_final",
            "reason": f"Bloom 剖面 {level} 层未达标({profile[level]:.2f}<{threshold})"}

r1 = authorize_task("hs_classification", agent_profile)
assert r1["mode"] == "semi_auto", "应用层达标应半自动"
r2 = authorize_task("tax_planning_scheme", agent_profile)
assert r2["mode"] == "draft_only" and "evaluate" in r2["reason"], \
    "筹划层塌陷必须草稿级+执业终审"
r3 = authorize_task("audit_response", agent_profile)
assert r3["mode"] == "draft_only", "稽查应对分析层不达标"

# 转让定价红线：无论剖面如何，文档编制必须人工
def transfer_pricing_gate(doc_type: str) -> dict:
    return {"mode": "human_mandatory", "agent_role": "data_collection_only"}
assert transfer_pricing_gate("master_file")["agent_role"] == "data_collection_only"
print(f"[✓] Bloom 分层授权生效：归类/退税半自动，筹划/稽查草稿级+执业终审，"
      f"转让定价人工强制（剖面 analyze={agent_profile['analyze']}/evaluate={agent_profile['evaluate']}）")
```

---

## ④ 技能关联

- 互补：[Skill-VAT-Agent-Decomposition-Controlled-Sweep](Skill-VAT-Agent-Decomposition-Controlled-Sweep.md)——VAT 分解粒度工程实验，本卡为认知深度剖面，两者构成完整评估框架
- 治理同源：[Skill-Patent-Agent-Task-Suite-Benchmark](Skill-Patent-Agent-Task-Suite-Benchmark.md)——分级授权矩阵方法论一致
- 上游数据：[Skill-Enterprise-Analytics-Asset-Flywheel](../09-DataAgent-LLM/Skill-Enterprise-Analytics-Asset-Flywheel.md)——税务数据归集资产化

---

## ⑤ 商业价值评估

| 维度 | 评估 |
|---|---|
| 落地难度 | 低——剖面测试+授权矩阵是治理动作 |
| 效果杠杆 | 中——知识层自动化省人，核心仍是防越权事故 |
| 风险点 | 剖面测试集泄漏导致成绩虚高；法条更新后需重测 |
| 母婴适配 | 出口退税+多国 VAT 是母婴跨境标配复杂度，分层授权直接适用 |

