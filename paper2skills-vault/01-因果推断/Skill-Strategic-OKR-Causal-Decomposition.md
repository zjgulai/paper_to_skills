---
title: Strategic OKR Causal Decomposition — 年度季度经营目标拆解与方差因果归因
doc_type: knowledge
module: 01-因果推断
topic: strategic-okr-causal-decomposition
status: stable
created: 2026-12-01
updated: 2026-12-01
owner: self
source: arxiv:2608.29735
roadmap_phase: phase4
---

# Skill Card: Strategic OKR Causal Decomposition — 经营目标树拆解与方差归因

> **论文**：A Unified Approach to Interpretable Causal Root Cause Attribution (2026)
> **arXiv**：2608.29735 | **桥梁**: 01-因果推断 ↔ 23-运营财务 ↔ 06-增长模型 | **类型**: 因果归因
> **核心价值**：将年度/季度 GMV 与净利润目标沿因果指标树拆解，并在月度复盘时区分真实因果驱动与表面相关性波动，支撑 `AGT-001`（衡远）执行 `SKILL-AGT-001-01`（经营目标拆解）与 `SKILL-AGT-001-03`（月度经营复盘）。

---

## ① 算法原理

### 核心思想

传统财务 KPI 方差拆解（如简单的连环替代法或观测 Shapley）假定子指标相互独立，但在电商经营中**客单价、转化率、退货率与广告曝光存在结构性因果依赖**（如降价既提升转化率又拉低毛利率）。

```
结构因果指标树 (SCM):
  流量(Traffic) ──┐
  价格(Price)   ──┼──→ 转化率(CVR) ──→ 订单量(Orders) ──┐
                  │                                    ├──→ 净毛利(NetProfit)
                  └──→ 客单价(AOV) ──→ 毛利率(Margin) ──┘

因果根因归因步骤:
1. 建立上下游结构方程 f_j(pa(j), U_j)
2. 对比基期(Target/Plan)与当期(Actual)的结构噪声偏移 ΔU_j
3. 按拓扑序计算干预分布下各根节点的反事实增量贡献，保证 Σ 归因 = 总方差 ΔKPI
```

---

## ② 母婴出海应用场景

### 场景：季度经营目标拆解与月度利润偏差复盘（`SP-03`）

**业务痛点**：某季度母婴品牌净利润低于预算 18 万元，表面看是“客单价下降”和“广告费率上升”，但实际根因可能是核心 SKU 断货导致高毛利老客流失，进而被动拉低整体客单价。机械归因容易误导团队错砍广告或盲目涨价。

### 3+50 岗位职责边界与不越权红线

- **主责岗位**：`AGT-001`（衡远 · 经营目标与资源统筹），直接支撑 `SKILL-AGT-001-01`（经营目标拆解）与 `SKILL-AGT-001-03`（月度经营复盘）。
- **协同边界**：接收 `AGT-040`（清账）实际 P&L 口径与各业务域 KPI 快照，输出因果归因报告给 `MGT-001..003` 经营例会。
- **不越权红线（L4 人工门控）**：因果方差归因仅作为经营复盘诊断证据，**禁止直接将归因结果自动挂钩部门/个人绩效惩罚或扣减下月预算**，须经管理层复盘会确认混淆因素后裁定。

---

## ③ 代码模板

```python
"""
Strategic OKR Causal Decomposition
基于结构因果方程的反事实目标方差归因（保证可加性）
"""
from dataclasses import dataclass
from typing import Dict


@dataclass(frozen=True)
class BusinessState:
    traffic: float      # 访客数
    price_index: float  # 价格指数 (1.0=标准价)
    cvr_noise: float    # 转化率基础能力噪声
    return_noise: float # 退货率基础噪声
    unit_cost: float    # 单件采购+履约成本


def simulate_kpi(s: BusinessState) -> Dict[str, float]:
    # 结构方程：价格影响转化，转化与流量决定订单，价格与成本决定毛利
    cvr = max(0.01, min(0.25, s.cvr_noise * (1.0 - 0.35 * (s.price_index - 1.0))))
    aov = 42.0 * s.price_index
    return_rate = max(0.01, min(0.30, s.return_noise + 0.04 * max(0.0, s.price_index - 1.0)))
    orders = s.traffic * cvr
    net_orders = orders * (1.0 - return_rate)
    net_profit = net_orders * (aov - s.unit_cost)
    return {
        "cvr": round(cvr, 4),
        "aov": round(aov, 2),
        "orders": round(orders, 1),
        "net_profit": round(net_profit, 2),
    }


def causal_variance_attribution(plan: BusinessState, actual: BusinessState) -> Dict[str, float]:
    """按拓扑序逐项干预并计算边际反事实贡献（可加总等于总偏差）"""
    factors = ["traffic", "price_index", "cvr_noise", "return_noise", "unit_cost"]
    cur = BusinessState(**plan.__dict__)
    prev_profit = simulate_kpi(cur)["net_profit"]
    contrib: Dict[str, float] = {}

    for f in factors:
        nxt_dict = dict(cur.__dict__)
        nxt_dict[f] = getattr(actual, f)
        nxt = BusinessState(**nxt_dict)
        nxt_profit = simulate_kpi(nxt)["net_profit"]
        contrib[f] = round(nxt_profit - prev_profit, 2)
        cur = nxt
        prev_profit = nxt_profit
    return contrib


def run_demo():
    plan = BusinessState(traffic=100000.0, price_index=1.00, cvr_noise=0.045, return_noise=0.05, unit_cost=22.0)
    actual = BusinessState(traffic=92000.0, price_index=0.94, cvr_noise=0.043, return_noise=0.06, unit_cost=23.2)

    p_kpi = simulate_kpi(plan)
    a_kpi = simulate_kpi(actual)
    total_delta = round(a_kpi["net_profit"] - p_kpi["net_profit"], 2)
    attrib = causal_variance_attribution(plan, actual)

    print("Strategic OKR Causal Decomposition — 月度利润方差归因")
    print(f"  计划净毛利: {p_kpi['net_profit']:,.2f} | 实际净毛利: {a_kpi['net_profit']:,.2f} | 总偏差: {total_delta:,.2f}")
    for k, v in attrib.items():
        print(f"    - {k:12s}: {v:+,.2f}")
    assert abs(sum(attrib.values()) - total_delta) < 0.05
    print("[✓] Strategic OKR Causal Decomposition 测试通过")


if __name__ == "__main__":
    run_demo()
```

---

## ④ 技能关联

- **上游协作**：[[Skill-Portfolio-Channel-Resource-Allocation]]（承接已批复预算方案并拆解为月度目标树）
- **协同岗位**：`AGT-001`（衡远）↔ `AGT-040`（清账，提供真实成本与退货口径）↔ `MGT-001..003`（复盘审定）
- **延伸参考**：[[Skill-PL-Attribution-Analysis]]（财务多维 P&L 账目拆解）

---

## ⑤ 商业价值评估

- **适用优先级**：`SP-03` 零主卡硬缺口首卡，补齐 `AGT-001` 目标拆解与月度复盘双技能。
- **预期价值**：将月度经营复盘从“相关性甩锅”升级为可加总的结构因果归因，减少误判性调价或砍预算动作。
- **实施难度**：⭐⭐⭐☆☆（需先梳理各业务域统一的指标树与因果方向）。
