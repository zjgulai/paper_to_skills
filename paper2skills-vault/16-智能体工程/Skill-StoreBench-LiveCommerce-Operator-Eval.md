---
title: StoreBench LiveCommerce Operator Eval — 活 commerce 环境的经营 agent 评测与训练
doc_type: knowledge
module: 16-智能体工程
topic: storebench-livecommerce-operator-eval
status: stable
created: 2026-12-08
updated: 2026-12-08
owner: self
source: arxiv:2610.10942
roadmap_phase: phase4
expert_seats:
  - AGT-024
---

# Skill Card: StoreBench — 活人感 commerce 环境里，经营 agent 离人类店长还差多远

> **论文**：StoreBench: A Live-Commerce Environment for Evaluating and Training Autonomous Operator Agents (2026)
> **arXiv**：2610.10942 | **画布机制**: `C-038 经营实验与效果评估` | **席位**: `AGT-024`
> **反直觉来源**：大多数 agentic benchmark 是静态的——agent 不动世界就不动；StoreBench 的店铺在 agent 不操作时照样运转（订单流入、库存消耗、竞争变化），模拟时间是动作数的函数而非 wall-clock 的函数，模型延迟不能作弊。人类专家用完全相同的 29 个工具和预算，综合得分 0.708 碾压所有被测模型——但 GRPO 后训练只喂 5 个不相交任务就把 Qwen3.5-27B 在留出任务上从 0.136 拉到 0.373，证明差距中相当一部分是可训练而非能力天花板。
> **业务桥**：其他平台与新市场经营席（AGT-024 拓域）评估「agent 能否独立经营新平台店铺」的准入门与训练场；独立站/新平台的试错成本直接变成仿真成本。

---

## ① 算法原理

### 核心思想

RL 环境已成为提升 LLM 能力的主要杠杆，但多数 agentic benchmark 是静态的：世界只在 agent 行动时前进。StoreBench 让 agent 经营一家虚构中型服装网店 Ostrelle，连续 30 到 365 个模拟日：世界有自己的运转节奏，agent 通过和人类运营完全相同的 29 个商家工具行动，在窗口化操作预算下工作——**模拟时间是所采取动作的函数，模型推理快慢不能影响模拟时间**，慢模型没有劣势、快模型没有作弊空间。这个世界既能评测也能产出 RL 训练信号。

### 关键机制

- **29 个真实商家工具**：与人类运营同工具同预算，消灭「agent 用超能力接口」的评估污染。
- **窗口化操作预算**：模拟时间 = f(动作数)，与 wall-clock 解耦——评测公平性的关键设计。
- **活人感世界**：订单流、库存消耗、市场变化不等待 agent，长程经营能力（30-365 天）成为硬约束。
- **可训练性验证**：GRPO 后训练用 5 个不相交任务，Qwen3.5-27B 留出任务综合分 0.136→0.373——环境同时是训练场。

### 关键数字

29 个商家工具；30-365 模拟日连续经营；人类专家综合分 0.708 超过所有被测模型；GRPO 训练后 0.136→0.373（留出任务）。

---

## ② 母婴出海应用案例

**其他平台与新市场经营席（AGT-024 拓域）的新平台 agent 准入测试**：母婴出海面对 TikTok Shop、Temu、SHEIN 半托管等新平台时，核心问题是「这个平台值不值得配人/能不能用 agent 低成本试错」。StoreBench 给出两件事：第一，**准入门槛**——候选 agent 必须在 30 天短期仿真中达到人类专家得分的约定比例（如 70%）才允许接触真实店铺，且必须用同工具同预算评测（禁止给 agent 开 API 超能力后门，否则评测结论无法外推到真实运营）；第二，**训练路径**——论文证明 5 个任务就能泛化提升留出任务，意味着可以针对母婴品类特性（尺码退货、季节波动、安全合规）构造少量定制任务做后训练，而不必全量仿真。席位红线：新平台 agent 上岗分两阶段——30 天仿真达标先试运营 1 个 SKU，365 天级长程仿真达标才谈多 SKU；任何阶段现金流为负持续超 14 天自动收回权限。

---

## ③ 代码模板

```python
"""StoreBench 新平台 agent 准入：同工具同预算门、两阶段上岗、现金流熔断"""

HUMAN_COMPOSITE = 0.708  # 人类专家综合分（论文实测）
ADMISSION_RATIO = 0.70

def admission_gate(agent_score: float, same_tools: bool, sim_days: int) -> dict:
    if not same_tools:
        return {"admit": False, "reason": "非同工具评测，结论不可外推"}
    threshold = HUMAN_COMPOSITE * ADMISSION_RATIO
    if agent_score < threshold:
        return {"admit": False, "reason": f"{agent_score} < 人类基准×{ADMISSION_RATIO}={threshold:.3f}"}
    tier = "multi-sku" if sim_days >= 365 else "single-sku"
    return {"admit": True, "tier": tier, "score_ratio": round(agent_score / HUMAN_COMPOSITE, 3)}

def cashflow_circuit_breaker(daily_cashflow: list) -> dict:
    """现金流连续负 14 天自动收权"""
    streak = 0
    for cf in daily_cashflow:
        streak = streak + 1 if cf < 0 else 0
        if streak >= 14:
            return {"trip": True, "day": daily_cashflow.index(cf) + 1, "action": "自动收回运营权限"}
    return {"trip": False, "max_negative_streak": streak}

def trainability_evidence() -> dict:
    """可训练性证据：少量任务后训练即可泛化（论文 0.136→0.373）"""
    return {"before": 0.136, "after": 0.373, "train_tasks": 5,
            "implication": "定制少量品类任务即可后训练，无需全量仿真"}

# 场景 1：超能力接口评测作废
assert not admission_gate(0.75, same_tools=False, sim_days=30)["admit"]

# 场景 2：30 天达标仅获单 SKU 权限
r = admission_gate(0.55, same_tools=True, sim_days=30)
assert r["admit"] and r["tier"] == "single-sku" and abs(r["score_ratio"] - 0.55/0.708) < 0.001

# 场景 3：365 天达标获多 SKU
r2 = admission_gate(0.60, same_tools=True, sim_days=365)
assert r2["tier"] == "multi-sku"

# 场景 4：现金流熔断
cf = [100, -50]*7 + [-30]*14
assert cashflow_circuit_breaker(cf)["trip"] is True
assert cashflow_circuit_breaker([100, -50, 200, -30])["trip"] is False

# 场景 5：可训练性证据引用
ev = trainability_evidence()
assert abs(ev["after"] - ev["before"] - 0.237) < 0.001
print(f"[✓] StoreBench 准入：超能力评测作废、两阶段上岗、14 天现金流熔断、0.136→0.373 可训练")
```


---

## ④ 技能关联

- 同席经营参照：[Skill-Crossborder-Shop-Arena-Long-Horizon-Eval](Skill-Crossborder-Shop-Arena-Long-Horizon-Eval.md)——Business Arena 15 模型净资产差 9 倍的长程证据互补，AGT-024 双卡纵深
- 同域经营仿真：[Skill-MerchantBench-Longterm-Coherence-Eval](Skill-MerchantBench-Longterm-Coherence-Eval.md)——365 天经营连贯性评测的直接对照
- B2B 侧配对：[Skill-MAS4BE-B2B-Ecosystem-Sandbox](../10-MAS/Skill-MAS4BE-B2B-Ecosystem-Sandbox.md)——新市场 B2B 渠道的生态沙盘，AGT-024 双卡闭环
- 准入评估方法：[Skill-EnterpriseBench-Strategic-Decision-Eval](Skill-EnterpriseBench-Strategic-Decision-Eval.md)——三场景分账准入的通用范式

---

## ⑤ 商业价值评估

| 维度 | 评估 |
|---|---|
| 落地难度 | 中——开源环境+代码可用，品类定制需业务输入 |
| 效果杠杆 | 高——新平台试错成本转化为仿真成本；训练路径证据直接可复用 |
| 风险点 | 超能力接口评测污染（已编码拦截）；仿真到真实的 gap 仍需小规模实测收口 |
| 母婴适配 | 尺码/季节/合规品类特性可构造定制任务，5 任务泛化证据降低训练门槛 |
