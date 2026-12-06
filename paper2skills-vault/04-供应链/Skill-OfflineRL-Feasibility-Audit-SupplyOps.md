---
title: Offline RL Feasibility Audit Supply Ops — 投资自动化前先审计历史日志撑不撑得住
doc_type: knowledge
module: 04-供应链
topic: offlinerl-feasibility-audit-supply-ops
status: stable
created: 2026-12-08
updated: 2026-12-08
owner: self
source: arXiv:2611.22921
roadmap_phase: phase4
expert_seats:
  - AGT-017
---

# Skill Card: Action-Outcome Coupling — 供应链运营数字化的第一道闸：日志可行性审计

> **论文**：Action–Outcome Coupling: A Feasibility Audit for Offline RL in Operations (2026)
> **arXiv**：2611.22921 | **画布机制**: `C-029 供给与交付准备` | **席位**: `AGT-017`
> **反直觉来源**：在一个广泛使用的基准数据集中，服务目标在 97.55% 的观测里就是动作的会计恒等式——这个缺陷无法补救，基于它的任何 offline RL 结论从根上无效。而在一个随机化电商日志上，审计背书了一个固定推荐策略、认证收益达理论上限的 30%。**同一套审计程序，判决截然相反——这正是投资前必须审计的原因**：off-policy evaluation 的失败方式从点估计上根本看不出来。
> **业务桥**：库存与商品生命周期席（AGT-017 衡仓）的数字化守门——在采购任何「AI 补货/next-best-action」系统前，先用自己的历史日志跑可行性审计，而不是供应商说能就能。

---

## ① 算法原理

### 核心思想

运营组织投入 offline RL/自动化决策前，隐含假设是历史日志足以支撑策略学习。论文把这个隐含假设形式化为可计算的审计问题：动作与结果之间的耦合强度决定日志的信息含量——如果动作基本由规则机械决定（会计恒等式化），日志不含任何因果信息，RL 学到的只是规则本身。

### 关键机制

- **会计恒等式缺陷**：当服务目标=动作的确定性函数时（97.55% 观测），反事实评估在数学上不可能——无解而非误差大。
- **总效应敏感度**：可计算的耦合度量，量化日志支持因果推断的上限。
- **认证而非预测**：审计输出的是「该日志能认证多大比例的理论上界收益」——30% 上界认证 vs 根本不可用，两个案例判决相反。

### 关键数字

基准数据集 97.55% 会计恒等式缺陷；随机化电商日志认证 30% 理论上界收益；80 动作场景。

---

## ② 母婴出海应用案例

**AGT-017 衡仓的数字化投资守门规约**：母婴电商的补货决策高度 rule-based——安全库存公式、MOQ 约束、大促日历，这意味着历史日志里「动作」的绝大部分变异来自规则而非经营判断，直接喂养 RL 学到的只是已有规则。操作规约：第一，**供应商 POC 前置审计**——任何 AI 补货/自动化 vendor 的 POC 验证前，先用自己的日志跑动作-结果耦合审计：动作变异中规则可解释占比超过 90% 的日志，RL 预期收益上限极低，采购决策应当转向「先改数据采集」而非「先买系统」；第二，**审计结论三分法**——认证通过（可投）、信息不足（先补随机化/探索性数据）、恒等式缺陷（停止，日志根本性不可用），三档对应不同投资决策；第三，**探索性数据的战略价值**——每周留 2-3% 的非关键 SKU 做有意变异（偏离公式的补货量/差异化安全库存），为未来自动化积累因果信息含量——**今天的有纪律「浪费」是明天自动化的入场券**。

---

## ③ 代码模板

```python
"""Offline RL 可行性审计：恒等式检测、耦合度三档判决、探索性数据预算"""

def identity_defect_check(logs: list) -> dict:
    """会计恒等式缺陷：动作是否被规则机械决定"""
    mechanical = sum(1 for l in logs if l.get("action_equals_rule_output"))
    ratio = mechanical / len(logs)
    return {"mechanical_ratio": round(ratio, 4),
            "verdict": "根本性不可用" if ratio > 0.9 else ("高污染" if ratio > 0.7 else "可用"),
            "rule": "恒等式缺陷无补救——停止而非修偏差"}

def audit_verdict(coupling: float, certified_gain: float, ceiling: float) -> dict:
    """三档判决：认证通过/信息不足/根本性不可用"""
    if coupling < 0.1:
        return {"grade": "恒等式缺陷", "decision": "停止投资，日志不可用"}
    if certified_gain / ceiling < 0.15:
        return {"grade": "信息不足", "decision": "先补探索性数据再投"}
    return {"grade": "认证通过", "decision": "可投资",
            "certified_ratio": round(certified_gain / ceiling, 3)}

def exploration_budget(skus: int, ratio: float = 0.02) -> dict:
    """探索性数据预算：非关键 SKU 有意变异"""
    n = max(1, int(skus * ratio))
    return {"exploration_skus": n,
            "rule": "有纪律的小幅偏离=未来自动化的因果信息入场券"}

# 场景 1：97.55% 恒等式缺陷判死刑
logs = [{"action_equals_rule_output": True}] * 97 + [{"action_equals_rule_output": False}] * 3
c = identity_defect_check(logs)
assert c["verdict"] == "根本性不可用"

# 场景 2：30% 上界认证 vs 低耦合停止
v1 = audit_verdict(0.5, 30, 100)   # 30% certified
assert v1["grade"] == "认证通过" and v1["certified_ratio"] == 0.3
v2 = audit_verdict(0.05, 5, 100)
assert v2["grade"] == "恒等式缺陷"
v3 = audit_verdict(0.5, 10, 100)
assert v3["grade"] == "信息不足"

# 场景 3：探索预算
e = exploration_budget(200, 0.02)
assert e["exploration_skus"] == 4
print(f"[✓] RL 可行性审计：恒等式死刑、三档判决（30% 认证案例）、探索 SKU {e['exploration_skus']} 个")
```


---

## ④ 技能关联

- 同席数字化纵深：[Skill-SabreAgent-DesignTime-Inventory-Control](Skill-SabreAgent-DesignTime-Inventory-Control.md)——设计期蒸馏的前提是日志可学，本卡审计正是前置闸
- 库存评估同族：[Skill-Stocktake-Knowing-Doing-Inventory-Audit](Skill-Stocktake-Knowing-Doing-Inventory-Audit.md)——知行差距审计与可行性审计的库存数字化双审计
- 投资纪律同族：[Skill-MAS4BE-B2B-Ecosystem-Sandbox](../10-MAS/Skill-MAS4BE-B2B-Ecosystem-Sandbox.md)——先仿真后实投的沙盒纪律同构

---

## ⑤ 商业价值评估

| 维度 | 评估 |
|---|---|
| 落地难度 | 低——审计脚本化，一次 POC 前置即可运行 |
| 效果杠杆 | 高——避免百万级错误数字化投资；探索性数据是战略资产 |
| 风险点 | 探索变异的短期成本（限定非关键 SKU+比例上限控制） |
| 母婴适配 | rule-based 补货普遍，恒等式缺陷风险高，审计价值大 |
