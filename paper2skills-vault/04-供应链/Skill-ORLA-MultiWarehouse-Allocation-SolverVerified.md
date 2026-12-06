---
title: ORLA Multi-Warehouse Allocation Solver-Verified — 多仓库存配置的 LLM 生成+求解器验证
doc_type: knowledge
module: 04-供应链
topic: orla-multiwarehouse-allocation-solver-verified
status: stable
created: 2026-12-08
updated: 2026-12-08
owner: self
source: arXiv:2606.29366
roadmap_phase: phase4
expert_seats:
  - AGT-017
---

# Skill Card: ORLA — LLM 写优化 formulation、求解器做裁判：京东多仓配置准确率 +4.5pp

> **论文**：Solver-Verified Formulation Generation and Selection for Multi-Warehouse Inventory Allocation (2026)
> **arXiv**：2606.29366 | **画布机制**: `C-029 供给与交付准备` | **席位**: `AGT-017`
> **反直觉来源**：LLM 生成的优化问题 formulation 不能直接用——用求解器可解性与解质量做验证信号筛选才可靠（SFT 后接基于二元 desirability 信号的偏好优化）。京东真实多仓配置场景：TID-based 配置准确率整体提升 4.5 个百分点，29 个评估批次中 26 个有增益。**不是每次提升都显著，而是稳定多数批次为正**——这才是可投产的改进曲线。
> **业务桥**：库存与商品生命周期席（AGT-017 衡仓）的多仓配置决策升级——区域仓之间「什么货放哪里」的结构化决策，验证信号必须来自可执行性而非语言合理性。

---

## ① 算法原理

### 核心思想

多仓库存配置决定每个仓各备什么货多少量，直接影响履约时效与成本。ORLA 让 LLM 生成多种 formulation 候选，再用求解器验证（能否解、解质量）做偏好信号筛选——语言模型负责多样性，符号求解器负责正确性。

### 关键机制

- **生成-验证分离**：LLM 生成 formulation 候选，求解器验证提供二元 desirability 信号。
- **偏好优化**：SFT 后用验证信号做偏好学习，formulation 质量持续对齐可解性。
- **批次稳定性**：26/29 批次正增益是投产证据形态——不追求单次显著而追求稳定为正。

### 关键数字

京东真实场景 TID-based 配置准确率 +4.5pp（整体）；29 批次中 26 批次正增益。

---

## ② 母婴出海应用案例

**AGT-017 衡仓的多仓配置纪律**：母婴出海典型布局是美东/美西/美中三仓（或海外仓+亚马逊 FBA 双轨）。操作规约：第一，**配置评审批次化**——每季度配置调整按 SKU 批次评估增益，验收标准是「多数批次为正」而非「总量为正」——总量为正可能靠一个爆款批次掩盖其他批次的退化；第二，**formulation 变更的可执行验证**——任何配置规则变更（如「纸尿裤美西仓安全库存上浮 20%」）必须先过可执行性检查：仓容约束、在途库存、补货周期是否支持该规则，**纸面合理但执行冲突的规则禁止下发**；第三，**配置效果归因分账**——履约时效改善中，多少来自配置、多少来自补货节奏、多少来自运价波动，分账记录防止配置贪功。

---

## ③ 代码模板

```python
"""多仓配置运营：批次增益验收、可执行性前置校验、效果归因分账"""

def batch_gain_acceptance(batches: list) -> dict:
    """26/29 式验收：多数批次为正而非总量为正"""
    positive = sum(1 for b in batches if b["gain"] > 0)
    total = len(batches)
    ratio = positive / total
    return {"positive_batches": positive, "total": total, "ratio": round(ratio, 3),
            "verdict": "可投产" if ratio >= 0.7 else "不稳定——回炉",
            "rule": "总量为正可能掩盖多数批次退化"}

def executability_precheck(rule: dict, constraints: dict) -> dict:
    """纸面合理≠可执行：仓容/在途/补货周期校验"""
    conflicts = []
    if rule.get("safety_stock_uplift", 0) > 0 and constraints.get("capacity_free", 1) < 0.1:
        conflicts.append("仓容不足")
    if constraints.get("inbound_delay_days", 0) > constraints.get("replenish_cycle_days", 30):
        conflicts.append("在途超补货周期")
    return {"executable": not conflicts, "conflicts": conflicts,
            "rule": "执行冲突的规则禁止下发"}

def attribution_split(total_improvement: float, config_effect: float, replenish_effect: float, freight_effect: float) -> dict:
    """配置/补货/运价归因分账"""
    accounted = config_effect + replenish_effect + freight_effect
    residual = total_improvement - accounted
    return {"residual": round(residual, 4),
            "verdict": "归因闭合" if abs(residual) < 0.1 * total_improvement else "存在未归因部分——防配置贪功"}

# 场景 1：批次验收
b = batch_gain_acceptance([{"gain": 1}] * 26 + [{"gain": -1}] * 3)
assert b["ratio"] == round(26/29, 3) and b["verdict"] == "可投产"
assert batch_gain_acceptance([{"gain": 1}] * 10 + [{"gain": -1}] * 19)["verdict"] == "不稳定——回炉"

# 场景 2：可执行性拦截
e = executability_precheck({"safety_stock_uplift": 0.2}, {"capacity_free": 0.05})
assert not e["executable"] and "仓容不足" in e["conflicts"]

# 场景 3：归因分账
a = attribution_split(0.10, 0.05, 0.03, 0.01)
assert abs(a["residual"] - 0.01) < 1e-9
print(f"[✓] 多仓配置：批次验收 {b['positive_batches']}/{b['total']}、可执行拦截、归因残差 {a['residual']}")
```


---

## ④ 技能关联

- 同席清仓配对：[Skill-Markdown-Perishable-Exit-Strategy](../17-价格优化/Skill-Markdown-Perishable-Exit-Strategy.md)——配置是「进」，清仓是「出」，库存生命周期两端
- 仓内下游：[Skill-JointPicking-OrderBatching-Picking-Heuristics](../18-物流履约/Skill-JointPicking-OrderBatching-Picking-Heuristics.md)——仓间配置决定仓内拣选起点
- 生成验证同族：[Skill-BRIA-Branch-Inspect-Adopt-Tool-Library](../16-智能体工程/Skill-BRIA-Branch-Inspect-Adopt-Tool-Library.md)——执行证据采纳的同构纪律

---

## ⑤ 商业价值评估

| 维度 | 评估 |
|---|---|
| 落地难度 | 低——评审与归因是运营机制；ORLA 式系统可渐进 |
| 效果杠杆 | 中高——多仓配置优化直通履约时效与尾程成本 |
| 风险点 | 总量为正掩盖批次退化（已编码批次验收） |
| 母婴适配 | 多仓/FBA 双轨是出海标配，配置决策高频高杠杆 |
