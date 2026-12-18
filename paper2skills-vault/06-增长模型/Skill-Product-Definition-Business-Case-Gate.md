---
doc_type: skill-card
module: 06-增长模型
topic: 产品定义与商业立项门禁评估
title: Skill-Product-Definition-Business-Case-Gate
domain: 06-增长模型
expert_seats: ["AGT-009"]
tags: [stage-gate, business-case, product-definition, real-options, agt-009]
source: literature-review
created: 2026-12-01
roadmap_phase: phase4
---

# 产品定义与商业立项门禁评估（Product Definition & Business Case Gate）

> **归属数字专家**：`AGT-009`（定形 · 产品定义与商业立项） | **画布定位**：新品主链 · 产品需求定义、商业案例与范围冻结

## ① 算法原理

母婴跨境新品立项常面临“高确定性伪需求”或“过度乐观的静态 NPV 测算”陷阱。依据 Stage-Gate 组合评分与 **动态预期商业价值（ECV, Expected Commercial Value）** 模型，本 Skill 将立项评审拆分为 **刚性卫生因子（Hygiene Gates）** 与 **风险调整商业价值（Risk-Adjusted ECV）**：

$$\text{ECV} = \left[\left(\text{PV}_{\text{launch}} \cdot P_{\text{comm}} - C_{\text{launch}}\right) \cdot P_{\text{tech}} - C_{\text{dev}}\right]$$

其中 $P_{\text{tech}}$ 为研发与认证成功概率，$P_{\text{comm}}$ 为渠道商业化成功概率，$C_{\text{dev}}$ 与 $C_{\text{launch}}$ 分别为研发投入与上市推广投入。同时强制校验“范围冻结清单”（核心卖点数量、目标毛利率下限、合规前置项），防止立项后需求无序蔓延（Scope Creep）。

## ② 母婴出海应用场景

1. **新品立项商业案例（Business Case）压测**：对拟立项的便携辅食机或智能看护器，结合研发认证周期与首年退货假设，计算风险调整 ECV 与回本周期。
2. **核心卖点与 MVP 范围冻结**：识别“加分项功能”对 BOM 成本和认证周期的边际拖累，强制锁定首版 SKU 的最小可行范围。
3. **多候选立项排序与止损门禁**：在资源受限下对比多个新品提案的 ECV/研发投入比（Productivity Index），淘汰伪需求项目。

## ③ 代码模板

```python
from typing import Dict, List


def evaluate_business_case_gate(
    project_id: str,
    pv_gross_margin: float,
    p_tech: float,
    p_comm: float,
    dev_cost: float,
    launch_cost: float,
    hygiene_checks: Dict[str, bool],
    min_pi: float = 1.25,
) -> Dict[str, object]:
    """计算风险调整 ECV 与立项生产力指数 (PI)，执行 Stage-Gate 门禁判定."""
    failed_hygiene = sorted(k for k, ok in hygiene_checks.items() if not ok)
    ecv = round(((pv_gross_margin * p_comm - launch_cost) * p_tech) - dev_cost, 2)
    denom = max(dev_cost + launch_cost * p_tech, 1e-6)
    productivity_index = round((pv_gross_margin * p_comm * p_tech) / denom, 4)

    if failed_hygiene:
        gate = "REJECT_HYGIENE"
    elif ecv > 0 and productivity_index >= min_pi:
        gate = "APPROVE_CHARTER"
    elif ecv > 0:
        gate = "CONDITIONAL_DESCOPING"
    else:
        gate = "KILL_OR_PIVOT"

    return {
        "project_id": project_id,
        "ecv": ecv,
        "productivity_index": productivity_index,
        "failed_hygiene": failed_hygiene,
        "gate_decision": gate,
    }


if __name__ == "__main__":
    ok = evaluate_business_case_gate(
        "SKU-WARMER-PRO",
        pv_gross_margin=420000.0,
        p_tech=0.85,
        p_comm=0.72,
        dev_cost=55000.0,
        launch_cost=65000.0,
        hygiene_checks={"compliance_path_clear": True, "scope_frozen": True},
    )
    assert ok["gate_decision"] == "APPROVE_CHARTER"
    kill = evaluate_business_case_gate(
        "SKU-OVERBUILT",
        pv_gross_margin=120000.0,
        p_tech=0.60,
        p_comm=0.50,
        dev_cost=80000.0,
        launch_cost=50000.0,
        hygiene_checks={"compliance_path_clear": True, "scope_frozen": True},
    )
    assert kill["gate_decision"] == "KILL_OR_PIVOT"
    print(f"[✓] 产品定义与商业立项门禁测试通过: approve_ecv={ok['ecv']} kill_ecv={kill['ecv']}")
```

## ④ 技能关联

- **上游组合排序**：产品组合与阶段投资建议（`MGT-001` / `AGT-008`）
- **下游工程承接**：[Skill-Industrial-Design-Ergonomic-Usability-Validation](../07-NLP-VOC/Skill-Industrial-Design-Ergonomic-Usability-Validation.md)、[Skill-DFM-BOM-Material-Reliability-Analysis](../04-供应链/Skill-DFM-BOM-Material-Reliability-Analysis.md)

## ⑤ 商业价值评估

- **避免沉没研发浪费**：在立项门禁阶段即用概率加权 ECV 替代乐观静态表，及时止损低胜率需求。
- **守住新品首版毛利与交期**：通过卫生因子强制冻结需求范围，防止中后期频繁变更导致认证与旺季窗口错过。
