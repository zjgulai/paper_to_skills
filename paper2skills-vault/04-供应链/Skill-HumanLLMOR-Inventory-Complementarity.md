---
title: Human-LLM-OR Inventory Complementarity — 人机运筹三元互补库存决策
doc_type: knowledge
module: 04-供应链
topic: human-llm-or-inventory-complementarity
status: stable
created: 2026-12-07
updated: 2026-12-07
owner: self
source: arxiv:2602.12631
roadmap_phase: phase4
expert_seats:
  - AGT-016
---

# Skill Card: Human-LLM-OR — 库存控制三元互补架构

> **论文**：AI Agents for Inventory Control: Human-LLM-OR Complementarity (2026, Baek/Fu/Ma/Peng)
> **arXiv**：2602.12631 | **画布机制**: `C-044 需求预测与供需计划` | **席位**: `AGT-016`
> **反直觉来源**：OR 算法、LLM、人类两两组合 outperform 任何单方法——三者是互补品而非替代品；「用 LLM 替代 OR」或「用 OR 否定 LLM」都是错误问题，正确问题是分工界面在哪。
> **业务桥**：需求预测与补货计划席（AGT-016）的方法论底座；母婴需求分布漂移（大促/季节/网红带货脉冲）正是 OR 假设失效、LLM 上下文价值凸显的场景。

---

## ① 算法原理

### 核心思想

库存控制传统上由 OR 算法主导——base-stock、newsvendor、(s,S) 规则及其数据驱动变体理论扎实，但依赖刚性建模假设：需求分布漂移或相关上下文信息不可得时表现急剧退化。LLM agent 能灵活推理并融合丰富上下文信号，但如何嵌入传统决策管道一直不清。论文构造 **InventoryBench**——1000+ 库存实例横跨合成与真实需求数据——系统研究 OR、LLM、人类三方交互。核心发现：**组合方法 outperform 任一单方法，三者是互补而非替代**。并通过受控课堂实验刻画人类在回路中的真实作用。

### 关键机制

- **OR 的失效模式**：分布漂移+上下文缺失——不是算法错而是假设错。
- **LLM 的价值区**：上下文信号融合（促销计划/天气/舆情）与柔性推理。
- **人类的独特贡献**：受控实验定位——不是「监督者」而是特定决策面的优势方。

### 关键数字

InventoryBench 超 1,000 实例（合成+真实需求数据）；组合方法一致超越孤立方法——互补性获实证支持。

---

## ② 母婴出海应用案例

**需求预测与补货计划席（AGT-016 知量）的三元分工落地**：母婴补货决策三元界面设计——**OR 层**负责常态期 base-stock 计算（纸尿裤周需求稳定的品类主力）；**LLM 层**负责上下文融合调整（网红直播排期/竞品断货情报/天气异常）；**人类层**负责新方法学无法覆盖的战略判断（新品首单/退市清仓/供应商关系博弈）。席位红线：**禁止用 LLM 输出直接覆盖 OR 计算结果**——正确架构是 LLM 调整上下文参数输入、OR 重新计算，保持决策链条可审计；分布漂移检测触发三元会诊——连续两周需求偏离预测 30%+ 时必须三方会审而非单层决策；课堂实验证据提醒我们「人类在回路」的实际行为模式与设想不同，授权设计须基于实测而非假设。

---

## ③ 代码模板

```python
"""Human-LLM-OR 三元分工门禁：界面分层、漂移会审、覆盖禁止"""

def decision_route(context: dict) -> dict:
    """三元分工路由"""
    if context.get("is_new_product") or context.get("is_clearance"):
        return {"owner": "human", "reason": "新品/退市属人类战略判断面"}
    if context.get("contextual_signals"):
        return {"owner": "llm+or", "reason": "上下文信号融合后 OR 重算"}
    return {"owner": "or", "reason": "常态期 base-stock 直接计算"}

def override_forbidden_gate(proposal: dict) -> dict:
    """LLM 不得直接覆盖 OR 数值——必须经参数调整重算"""
    if proposal.get("llm_direct_override"):
        return {"allowed": False,
                "reason": "LLM 直接覆盖破坏可审计性——应调整输入参数由 OR 重算"}
    return {"allowed": True}

def drift_escalation(weekly_deviations: list, threshold: float = 0.3, weeks: int = 2) -> dict:
    """连续偏离触发三元会诊"""
    streak = 0
    for d in weekly_deviations:
        streak = streak + 1 if abs(d) >= threshold else 0
    if streak >= weeks:
        return {"escalate": True, "streak": streak, "panel": ["or", "llm", "human"]}
    return {"escalate": False, "streak": streak}

def complementarity_check(using: list) -> dict:
    if len(using) == 1:
        return {"optimal": False, "reason": "单一方法孤立使用——实证互补性被浪费"}
    return {"optimal": True}

r = decision_route({"contextual_signals": ["livestream-schedule"]})
assert r["owner"] == "llm+or"
r2 = decision_route({"is_new_product": True})
assert r2["owner"] == "human"
r3 = decision_route({})
assert r3["owner"] == "or"

assert not override_forbidden_gate({"llm_direct_override": True})["allowed"]
assert override_forbidden_gate({"adjust_input": "demand-mult-1.2"})["allowed"]

d = drift_escalation([0.35, 0.42])
assert d["escalate"] and d["panel"] == ["or", "llm", "human"]
d2 = drift_escalation([0.35, 0.1, 0.4])
assert not d2["escalate"], "中断后重计——非连续两周不应触发"

assert not complementarity_check(["llm"])["optimal"]
assert complementarity_check(["or", "llm"])["optimal"]
print(f"[✓] Human-LLM-OR 门禁：三元路由、覆盖禁止、漂移两周会审、单方法浪费告警")
```

---

## ④ 技能关联

- 同席库存链：[Skill-SabreAgent-DesignTime-Inventory-Control](Skill-SabreAgent-DesignTime-Inventory-Control.md)——设计期蒸馏是 OR+LLM 互补的另一种实现形态
- 知行差距诊断：[Skill-Stocktake-Knowing-Doing-Inventory-Audit](Skill-Stocktake-Knowing-Doing-Inventory-Audit.md)——互补架构落地后的执行层审计
- 长程经营参照：[Skill-MerchantBench-Longterm-Coherence-Eval](../16-智能体工程/Skill-MerchantBench-Longterm-Coherence-Eval.md)——补货决策的长程后果在 365 天仿真中显性化

---

## ⑤ 商业价值评估

| 维度 | 评估 |
|---|---|
| 落地难度 | 中——分工界面设计是组织工程而非纯技术 |
| 效果杠杆 | 高——互补实证意味着不替代也能拿增益，变革阻力小 |
| 风险点 | LLM 直接覆盖冲动（已编码禁止）；漂移检测阈值需品类校准 |
| 母婴适配 | 大促脉冲+网红带货+季节三重分布漂移，互补价值最高场景 |
