---
doc_type: skill-card
module: 23-运营财务
topic: 现金流安全跑道与资源硬约束压力建模
title: Skill-Cash-Runway-Resource-Constraint-Stress-Model
domain: 23-运营财务
expert_seats: ["MGT-003"]
tags: [cash-runway, liquidity-stress-test, working-capital, resource-constraint, c-010, mgt-003]
source: literature-review
created: 2026-12-02
roadmap_phase: phase4
---

# 现金流安全跑道与资源硬约束压力建模（Cash Runway & Resource Constraint Stress Model）

> **归属数字专家**：`MGT-003`（人和 · 首席治理官） | **画布定位**：`C-010` 经营治理 · 现金与资源约束建模、极端冲击压力测试

## ① 算法原理

跨境母婴硬件与消费品是典型的 **重营运资金周转（Working Capital Intensive）** 生意：工厂定金与尾款先行垫付、海运在途 35~50 天、平台账期与滚动保证金（Rolling Reserve）冻结 14~30 天。若只看利润表盈利而忽视极端情景下的现金跑道（Cash Runway），一次旺季备货叠加海运延误或平台临时冻结即可引发流动性危机。

参考资产负债流动性压力测试（Liquidity Stress Testing）与随机营运资金约束建模，本 Skill 对未来 $H$ 周现金流执行多情景（基准 / 退货飙升+回款延迟双杀）硬约束求解：
1. **周度动态现金轨迹**：
   $$\text{Cash}_t = \text{Cash}_{t-1} + (1 - \theta_{\text{hold}}) \cdot \text{Inflow}_t(\text{lag}) - \text{PO\_Outflow}_t - \text{FixedOpex}_t - \text{AdSpend}_t$$
2. **最低生存跑道与采购封顶（Hard PO Cap）**：要求在重度压力情景下，任意周最低现金水位 $\min_{t \le H} \text{Cash}_t \ge \text{SafetyFloor}$（如 3 个月刚性固定开支）；若跌破安全垫，自动反向削减非核心采购单（PO Cap）或要求分批锁汇放款。

## ② 母婴出海应用场景

1. **Q3 黑五集中锁产备货前流动性压力测试**：模拟“海运延误 2 周 + Amazon 预留金比例临时上调 15% + 广告前置消耗”三重冲击下的最低现金谷底，锁定安全最大备货额。
2. **多币种经营资金池与账期错配预警**：核查工厂人民币付款节点与美元/欧元回款节点的周度缺口。
3. **为 CEO 全局资源再分配提供硬边界**：向 `MGT-001` 输出不可逾越的当季最大可动用现金上限。

## ③ 代码模板

```python
from typing import Dict, List


def run_cash_constraint_stress_test(
    initial_cash: float,
    weekly_expected_inflows: List[float],
    weekly_po_and_opex_outflows: List[float],
    safety_floor: float,
    stress_inflow_haircut: float = 0.25,
    stress_reserve_hold: float = 0.10,
) -> Dict[str, object]:
    """模拟基准与重度压力情景下的周度现金谷底，输出最大采购硬约束判定."""
    base_cash = initial_cash
    stress_cash = initial_cash
    min_base = initial_cash
    min_stress = initial_cash
    breach_weeks: List[int] = []

    for w, (inf, outf) in enumerate(zip(weekly_expected_inflows, weekly_po_and_opex_outflows), start=1):
        base_cash = round(base_cash + inf - outf, 2)
        stressed_inf = inf * (1.0 - stress_inflow_haircut) * (1.0 - stress_reserve_hold)
        stress_cash = round(stress_cash + stressed_inf - outf, 2)
        min_base = min(min_base, base_cash)
        min_stress = min(min_stress, stress_cash)
        if stress_cash < safety_floor:
            breach_weeks.append(w)

    max_extra_po_headroom = round(max(0.0, min_stress - safety_floor), 2)
    return {
        "min_base_cash": round(min_base, 2),
        "min_stress_cash": round(min_stress, 2),
        "breach_weeks": breach_weeks,
        "max_extra_po_headroom": max_extra_po_headroom,
        "decision": "WITHIN_CASH_CONSTRAINT" if not breach_weeks else "CAP_PO_AND_STAGE_SHIPMENTS",
    }


if __name__ == "__main__":
    inflows = [120000.0, 130000.0, 140000.0, 160000.0]
    outflows_ok = [90000.0, 95000.0, 85000.0, 90000.0]
    ok = run_cash_constraint_stress_test(500000.0, inflows, outflows_ok, safety_floor=420000.0)
    assert ok["decision"] == "WITHIN_CASH_CONSTRAINT" and ok["max_extra_po_headroom"] > 0

    outflows_heavy = [220000.0, 210000.0, 90000.0, 90000.0]
    breach = run_cash_constraint_stress_test(500000.0, inflows, outflows_heavy, safety_floor=350000.0)
    assert breach["decision"] == "CAP_PO_AND_STAGE_SHIPMENTS"
    assert 2 in breach["breach_weeks"]
    print(f"[✓] 现金流安全跑道与资源硬约束测试通过: headroom={ok['max_extra_po_headroom']} breach_w={breach['breach_weeks']}")
```

## ④ 技能关联

- **治理节拍运行**：[Skill-Governance-Cadence-Constraint-Boundary-Engine](../21-合规决策/Skill-Governance-Cadence-Constraint-Boundary-Engine.md)
- **全局预算重分配**：[Skill-Global-Portfolio-Ranking-Resource-Reallocation](../06-增长模型/Skill-Global-Portfolio-Ranking-Resource-Reallocation.md)

## ⑤ 商业价值评估

- **杜绝“账面赚钱却死于旺季备货断流”**：在签大额工厂 PO 前算清最坏回款冲击下的现金谷底。
- **把现金安全垫变成可计算的硬门禁**：让激进增长建立在打不穿的生存跑道之上。
