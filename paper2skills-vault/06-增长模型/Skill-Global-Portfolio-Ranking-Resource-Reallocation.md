---
doc_type: skill-card
module: 06-增长模型
topic: 全局组合排序与跨域资源再分配
title: Skill-Global-Portfolio-Ranking-Resource-Reallocation
domain: 06-增长模型
expert_seats: ["MGT-001"]
tags: [portfolio-ranking, resource-reallocation, restless-bandit, marginal-productivity, mgt-001]
source: literature-review
created: 2026-12-02
roadmap_phase: phase4
---

# 全局组合排序与跨域资源再分配（Global Portfolio Ranking & Resource Reallocation）

> **归属数字专家**：`MGT-001`（天時 · 首席执行官） | **画布定位**：`C-010` 经营治理 · 全局组合排序与跨主链资源再分配

## ① 算法原理

在新品主链、持续经营主链与新市场主链并行争夺有限资金与工程产能时，平均主义分摊预算会导致明星业务缺粮、低效业务空转。参考 **Restless Multi-Armed Bandit（RMAB）边际生产力指数（Marginal Productivity Index）** 与组合预算重分配理论，本 Skill 建立跨主链动态组合排序模型：

1. **风险与治理调整后的边际生产力指数**：
   $$\text{MPI}_k = \frac{\Delta \text{CF}_k(b_k + \delta) - \Delta \text{CF}_k(b_k)}{\delta} \cdot (1 - r_{\text{risk},k}) - \lambda \cdot \text{DecayCost}_k$$
   其中 $\Delta \text{CF}_k$ 为业务单元 $k$ 增加一单位预算 $\delta$ 带来的边际自由现金流贡献，同时计入若不投资源时的自然衰减损失 $\text{DecayCost}_k$（如主力 ASIN 断流掉排名成本）。
2. **底线保障与上限封顶**：先锁死合规/履约刚性安全垫预算，再将剩余机动池按 $\text{MPI}_k$ 降序从低指数单元向高指数单元动态腾挪。

## ② 母婴出海应用场景

1. **季度跨主链预算腾挪**：当北美主力喂养品类进入旺季高转化期，自动测算从慢回报新站点试水池向北美备货与拉新池再分配 20% 机动资金的净增益。
2. **工程与供应链瓶颈产能排序**：在旺季模具与安规实验室排期冲突时，按全局 MPI 对新品孵化与老品升级排序，优先保障高现金回报主力款。
3. **防止“会哭的孩子有奶吃”部门博弈**：以统一边际现金回报与不作为衰减成本作为 CEO 拍板标尺。

## ③ 代码模板

```python
from typing import Dict, List


def rank_and_reallocate_portfolio(
    initiatives: List[Dict[str, object]],
    total_discretionary_budget: float,
) -> Dict[str, object]:
    """按边际生产力指数对跨主链项目全局排序并执行机动预算再分配."""
    scored: List[Dict[str, object]] = []
    for it in initiatives:
        unit_gain = float(it["marginal_cf_per_10k"])
        risk = float(it["risk_penalty"])
        decay_guard = float(it.get("inaction_decay_cost", 0.0))
        mpi = round(unit_gain * (1.0 - risk) + 0.25 * decay_guard, 4)
        scored.append({**it, "mpi": mpi})

    scored.sort(key=lambda x: (-float(x["mpi"]), str(x["id"])))

    allocations: Dict[str, float] = {}
    remaining = total_discretionary_budget
    for item in scored:
        cap = float(item["max_ask"])
        grant = round(min(cap, max(0.0, remaining)), 2)
        allocations[str(item["id"])] = grant
        remaining = round(remaining - grant, 2)

    return {
        "ranked_ids": [str(x["id"]) for x in scored],
        "allocations": allocations,
        "unallocated_reserve": remaining,
    }


if __name__ == "__main__":
    pool = [
        {"id": "CHAIN-CONT-US-WARMER", "marginal_cf_per_10k": 2.4, "risk_penalty": 0.1, "inaction_decay_cost": 1.2, "max_ask": 60.0},
        {"id": "CHAIN-NEW-STROLLER", "marginal_cf_per_10k": 2.1, "risk_penalty": 0.2, "inaction_decay_cost": 0.4, "max_ask": 50.0},
        {"id": "CHAIN-MKT-ES-PILOT", "marginal_cf_per_10k": 1.1, "risk_penalty": 0.35, "inaction_decay_cost": 0.1, "max_ask": 40.0},
    ]
    res = rank_and_reallocate_portfolio(pool, total_discretionary_budget=100.0)
    assert res["ranked_ids"] == ["CHAIN-CONT-US-WARMER", "CHAIN-NEW-STROLLER", "CHAIN-MKT-ES-PILOT"]
    assert res["allocations"]["CHAIN-CONT-US-WARMER"] == 60.0
    assert res["allocations"]["CHAIN-NEW-STROLLER"] == 40.0
    assert res["allocations"]["CHAIN-MKT-ES-PILOT"] == 0.0
    print(f"[✓] 全局组合排序与跨域资源再分配测试通过: order={res['ranked_ids']} alloc={res['allocations']}")
```

## ④ 技能关联

- **战略停止互补**：[Skill-Strategic-Stop-Kill-Decision-Criteria](Skill-Strategic-Stop-Kill-Decision-Criteria.md)
- **治理边界约束**：[Skill-Governance-Cadence-Constraint-Boundary-Engine](../21-合规决策/Skill-Governance-Cadence-Constraint-Boundary-Engine.md)

## ⑤ 商业价值评估

- **最大化单位机动资金的全局增量现金流**：打破渠道与研发部门墙，让资源流向真实边际回报最高处。
- **兼顾进攻与防守**：把主力盘断流衰减损失显式纳入排序，防止顾此失彼。
