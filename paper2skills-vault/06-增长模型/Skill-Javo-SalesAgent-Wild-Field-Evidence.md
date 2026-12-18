---
title: Javo Sales Agent Wild Field Evidence — 销售 agent 的随机实地证据：每访客收入 +10%
doc_type: knowledge
module: 06-增长模型
topic: javo-sales-agent-wild-field-evidence
status: stable
created: 2026-12-08
updated: 2026-12-08
owner: self
source: arXiv:2610.25461
roadmap_phase: phase4
expert_seats:
  - AGT-025
---

# Skill Card: Selling in the Wild — 销售 agent 不是聊天机器人换皮：+10% 每访客收入的随机实地证据

> **论文**：Selling in the Wild: Benchmark and Randomized Field Evidence for a Sales Agent Trained on Commercial Data (2026)
> **arXiv**：2610.25461 | **画布机制**: `C-027 渠道与伙伴经营` | **席位**: `AGT-025`
> **反直觉来源**：与无 agent 对照，Javo 使**每访客收入 +10.0%（95% CI +5.1~+14.9）**；在参与互动的访客中，相比前沿模型 agent 基线转化 +21.6%（CI +16.9~+26.3）——注意这个对照不是「无 agent」而是「最强的通用模型 agent」，意味着收益来自**商业数据训练的销售专业性**而非「有个 AI 陪聊」。20 个有人工客服的站点上还与真人销售直接对比。
> **业务桥**：零售渠道与 B2B 拓展席（AGT-025 联商）的 agent 引入决策框架——销售 agent 的价值主张必须锚定「商业数据训练的专业性」，通用模型陪聊不是销售。

---

## ① 算法原理

### 核心思想

四研究设计：公开销售 benchmark（SalesLLM/SmartSalesBench）对 10 个前沿与开源模型评分；随机实地实验测量收入效应；与前沿模型 agent 的参与访客转化对比；20 站点与人工销售的直接对比。证据链的核心是随机化实地设计而非 benchmark 自嗨。

### 关键机制

- **商业数据训练**：销售话术、异议处理、促单节奏的领域专业化。
- **随机实地证据**：收入效应有 CI 区间而非点估计吹嘘。
- **对照层级分明**：无 agent / 前沿通用 agent / 人类销售三层对照，各自回答不同问题。

### 关键数字

每访客收入 +10.0%（CI 5.1-14.9）；参与访客转化 +21.6% vs 前沿模型 agent；20 站点人机对比。

**实测锚点**：参与访客转化 +21.6% 的 95% CI 为 +16.9~+26.3，区间下界仍高于前沿模型 agent 基线，收益不是抽样噪声。

---

## ② 母婴出海应用案例

**AGT-025 联商的 B2B/渠道销售 agent 规约**：母婴出海 B2B 场景（母婴店供货、区域分销、跨境批发询盘）的询盘响应质量直接决定渠道转化。操作规约：第一，**三层对照验收**——引入销售 agent 的 POC 必须设计三层对照：无 agent 基线（测绝对价值）、通用 LLM agent（测专业性增量）、人类销售（测替代/互补定位），缺一层不验收；第二，**收入锚定而非互动锚定**——验收指标是每访客收入/询盘转化，不是「回复率」「会话时长」等虚荣指标；第三，**专业数据资产盘点**——品牌的产品知识库、异议处理历史、成交话术沉淀是 agent 专业性的燃料，数据资产未盘点的 agent 上线只是通用模型换皮；第四，**人机分工**——高客单价/定制需求询盘人工兜底，标品询价/交期/起订量 agent 处理，分工边界按询盘类型显性登记。

---

## ③ 代码模板

```python
"""销售 agent 运营：三层对照验收、收入锚定、人机分工登记"""

def poc_acceptance_gate(layers: dict) -> dict:
    """三层对照缺一不可"""
    required = {"no_agent_baseline", "frontier_llm_agent", "human_sales"}
    missing = required - set(layers)
    return {"approved": not missing, "missing": sorted(missing),
            "rule": "缺层对照的 POC 结论不验收"}

def revenue_anchor(metrics: dict) -> dict:
    """收入指标锚定，虚荣指标降权"""
    core = {"revenue_per_visitor", "inquiry_conversion"}
    vanity = {"reply_rate", "session_length"} & set(metrics)
    has_core = bool(core & set(metrics))
    return {"core_present": has_core, "vanity_present": sorted(vanity),
            "verdict": "通过" if has_core else "虚荣指标不构成验收"}

def human_ai_split(inquiry_type: str) -> dict:
    """询盘类型驱动人机分工"""
    high_touch = {"custom_order", "bulk_negotiation", "exclusive_distribution"}
    if inquiry_type in high_touch:
        return {"owner": "human", "rule": "高客单/定制人工兜底"}
    return {"owner": "agent", "rule": "标品询价/交期/起订量 agent 处理"}

# 场景 1：缺层拒验
g = poc_acceptance_gate({"no_agent_baseline": 1, "frontier_llm_agent": 1})
assert not g["approved"] and g["missing"] == ["human_sales"]

# 场景 2：收入锚定
r = revenue_anchor({"reply_rate": 0.9, "session_length": 300})
assert r["verdict"] == "虚荣指标不构成验收"
assert revenue_anchor({"revenue_per_visitor": 1.1})["verdict"] == "通过"

# 场景 3：分工登记
s = human_ai_split("exclusive_distribution")
assert s["owner"] == "human"
assert human_ai_split("moq_inquiry")["owner"] == "agent"
print(f"[✓] 销售 agent：三层对照、收入锚定、人机分工（+10% RPV 证据锚）")
```


---

## ④ 技能关联

- 渠道纵深：[Skill-MAS4BE-B2B-Ecosystem-Sandbox](../10-MAS/Skill-MAS4BE-B2B-Ecosystem-Sandbox.md)——生态沙盘与单点销售 agent 的 B2B 双卡
- 售后对照：[Skill-AlibabaCS-GenAI-FieldExperiment-Aftersales](../16-智能体工程/Skill-AlibabaCS-GenAI-FieldExperiment-Aftersales.md)——售前销售与售后服务 agent 的实地证据呼应
- 实验纪律同族：[Skill-GeoExperiment-Structural-MMM-Calibration](../15-营销投放分析/Skill-GeoExperiment-Structural-MMM-Calibration.md)——随机化因果证据的方法论同构

---

## ⑤ 商业价值评估

| 维度 | 评估 |
|---|---|
| 落地难度 | 中——三层对照 POC 需要实验设计能力 |
| 效果杠杆 | 高——+10% RPV 有 CI 的实地证据是稀缺背书 |
| 风险点 | 专业数据资产不足时收益退化为通用陪聊 |
| 母婴适配 | B2B 分销是出海第二增长曲线，询盘质量痛点普遍 |
