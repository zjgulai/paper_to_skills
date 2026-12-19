---
title: Distributor Rebate & Volume Tier Design — B2B 经销商阶梯返利与回扣合约设计
doc_type: knowledge
module: 17-价格优化
topic: distributor-rebate-volume-tier-design
status: stable
created: 2026-12-01
updated: 2026-12-01
owner: self
source: arxiv:2308.12479
roadmap_phase: phase4
expert_seats:
  - AGT-025
expert_seats_source: "biz_map.role_fallback_agt（Round 39 派生：role_basis=confirmed 且 role_node 非 UNMAPPED；显式 expert_seats 优先，本批不覆盖）"
---

# Skill Card: Distributor Rebate & Volume Tier Design — B2B 经销商阶梯返利合约设计

> **论文**：Procurement in welfare programs: Evidence and implications from WIC infant formula contracts (2023)
> **arXiv**：2308.12479 | **桥梁**: 17-价格优化 ↔ 23-运营财务 ↔ 06-增长模型 | **类型**: B2B 契约与返利优化
> **核心价值**：将传统“下单直接给永久低价折扣”替换为“标准批发价 + 达成季度/年度提货门槛后的阶梯返利（Retroactive / Incremental Rebate）”，在激励大经销商冲量的同时防止低价货串货冲击线上零售价盘，加固 `CO-08` 并支撑 `AGT-025`（联商）。

---

## ① 算法原理

### 核心思想

在母婴批发与分销体系中，直接降供货底价会导致经销商把多余低价货倒卖到线上低价乱价；而**后置阶梯返利（Target Volume Rebate）**将价格让利绑定在“真实达标且无串货/逾期记录”上：

```
增量返利契约:
  提货量 Q 落入档位 k [L_k, U_k]:
    - 仅对达成目标且回款准时的有效订单计提返利池 Rebate(Q)
    - 净实现毛利 = Q * (P_wholesale - Cost) - Rebate(Q)
  相比“全量直降 r%”，增量阶梯返利只对超额增量部分让利，显著提升品牌方净毛利留存
```

---

## ② 母婴出海应用场景

### 场景：海外母婴连锁渠道年度经销返利阶梯设计（`CO-08`）

**业务痛点**：`AGT-025`（联商）谈判海外连锁母婴店时，对方要求再降 8 个点供货价；若直接改低发票价，一旦出现部分提货或提前解约，品牌方白白损失毛利且无法追回。

### 3+50 岗位职责边界与不越权红线

- **主责岗位**：`AGT-025`（联商 · 零售渠道与 B2B 拓展），协同 `AGT-040`（清账，返利计提与冲抵）。
- **不越权红线（L4 人工门控）**：**季度/年度返利最终兑现及冲抵应收货款指令，必须经 `AGT-040` 完成回款与无串货核验并由 L4 财务负责人批准**。

---

## ③ 代码模板

```python
"""
Distributor Rebate & Volume Tier Design
比较全量直降 vs 增量阶梯返利对品牌方净毛利与激励效果的差异
"""
from dataclasses import dataclass
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class RebateContract:
    wholesale_price: float
    unit_cost: float
    tiers: List[Tuple[int, float]]  # [(起算销量阈值, 该增量档返利率)]


def eval_incremental_rebate(contract: RebateContract, qty: int, on_time_paid: bool) -> Dict[str, object]:
    gross = qty * (contract.wholesale_price - contract.unit_cost)
    rebate = 0.0
    if on_time_paid:
        sorted_tiers = sorted(contract.tiers, key=lambda x: x[0])
        for idx, (thresh, rate) in enumerate(sorted_tiers):
            if qty <= thresh:
                break
            upper = sorted_tiers[idx + 1][0] if idx + 1 < len(sorted_tiers) else qty
            tier_units = min(qty, upper) - thresh
            rebate += tier_units * contract.wholesale_price * rate
    net_profit = gross - rebate
    return {
        "qty": qty,
        "gross_profit": round(gross, 2),
        "rebate_accrued": round(rebate, 2),
        "net_profit": round(net_profit, 2),
    }


def run_demo():
    c = RebateContract(wholesale_price=30.0, unit_cost=18.0, tiers=[(1000, 0.04), (3000, 0.08)])
    print("Distributor Rebate & Volume Tier Design — 阶梯返利对比")
    r_ok = eval_incremental_rebate(c, qty=4000, on_time_paid=True)
    r_late = eval_incremental_rebate(c, qty=4000, on_time_paid=False)
    print(f"  按期回款 4000件 -> {r_ok}")
    print(f"  逾期违约 4000件 -> {r_late}")
    assert r_ok["rebate_accrued"] == round(2000 * 30.0 * 0.04 + 1000 * 30.0 * 0.08, 2)
    assert r_late["rebate_accrued"] == 0.0
    print("[✓] Distributor Rebate & Volume Tier Design 测试通过")


if __name__ == "__main__":
    run_demo()
```

---

## ④ 技能关联

- **上游报价**：[[Skill-B2B-Tiered-Contract-Quote-Optimization]]（单笔 RFQ 报价与账期联合优化）
- **协同岗位**：`AGT-025`（联商）↔ `AGT-040`（清账，返利计提与回款核验）
- **下游联动**：[[Skill-Automated-Month-End-Close-Accrual-Engine]]（月末计提未兑现返利负债）

---

## ⑤ 商业价值评估

- **适用优先级**：加固 `CO-08`（由单卡升至双卡），保护 B2B 供货底价并捆绑按期回款约束。
- **预期价值**：将无条件降价转为达标且准时回款后的后置增量返利，显著提升大单净毛利留存。
- **实施难度**：⭐⭐☆☆☆（合同条款结构化后即可自动计提）。
