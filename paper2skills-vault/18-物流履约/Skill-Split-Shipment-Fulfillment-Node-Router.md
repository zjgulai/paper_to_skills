---
title: Split Shipment Fulfillment Node Router — 多仓拆单最小运费与时效路由优化
doc_type: knowledge
module: 18-物流履约
topic: split-shipment-fulfillment-node-router
status: stable
created: 2026-12-01
updated: 2026-12-01
owner: self
source: arxiv-search:cost-to-serve-split-shipment
roadmap_phase: phase4
expert_seats:
  - AGT-020
expert_seats_source: "biz_map.role_fallback_agt（Round 39 派生：role_basis=confirmed 且 role_node 非 UNMAPPED；显式 expert_seats 优先，本批不覆盖）"
---

# Skill Card: Split Shipment Fulfillment Node Router — 多仓拆单履约路由优化

> **论文**：Learning to Minimize Cost-to-Serve for Multi-Node Multi-Product Order Fulfilment in Electronic Commerce (arXiv)
> **来源**：`arxiv-search:cost-to-serve-split-shipment` | **桥梁**: 18-物流履约 ↔ 04-供应链 ↔ 23-运营财务 | **类型**: 履约网络路由
> **核心价值**：当多件购物车订单在美西仓与美东仓库存分布不均时，权衡“就近拆成 2 个包裹发运（双倍首重费）”与“从全货远端仓整单直发（单件跨区高 Zone 运费）”的 Cost-to-Serve，在满足时效 SLA 前提下最小化总履约成本，补厚 `OL-02` 并支撑 `AGT-020`。

---

## ① 算法原理

### 核心思想

独立站或全渠道大促常出现“买 1 个推车 + 1 盒湿巾”，若美西仓只有推车、美东仓两样都有，机械按“距离最近优先”会拆成 2 个包裹多付 \$8–\$12 首重派送费：

```
候选履约方案集 F(order):
  - 方案 1 (Single_Node_Consolidated): 寻找能整单齐套的仓库 w，成本 = Base_Zone_Ship(w, dest) + PickPack
  - 方案 2 (Split_Two_Nodes): 拆成两个子包裹，成本 = Σ Base_Zone_Ship(w_k, dest) + 2*PickPack + Split_Penalty
过滤掉预计达日 > Promised_SLA_Days 的方案，取 Cost-to-Serve 最低者
```

---

## ② 母婴出海应用场景

### 场景：美东/美西/美中三仓独立站多件订单智能分仓路由（`OL-02`）

**业务痛点**：独立站推行“满 \$99 包邮”后，多件拼单比例上升；由于 WMS 只按最近仓缺省分配，拆单率高达 28%，吞噬了大量运费毛利。

### 3+50 岗位职责边界与不越权红线

- **主责岗位**：`AGT-020`（拣配发运与多仓履约路由）。
- **不越权红线（SLA 时效硬约束）**：**拆单或合并改派方案必须严格受承诺送达时效（Promised SLA）硬约束保护**，禁止为省几美元跨区运费而违约超时。

---

## ③ 代码模板

```python
"""
Split Shipment Fulfillment Node Router
在时效 SLA 硬约束下比较整单远发 vs 多仓拆单的 Cost-to-Serve
"""
from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class FulfillmentOption:
    option_name: str
    is_split: bool
    shipping_cost_usd: float
    pick_pack_usd: float
    eta_days: int


def choose_fulfillment_route(options: List[FulfillmentOption], sla_max_days: int = 4) -> Dict[str, object]:
    feasible = [o for o in options if o.eta_days <= sla_max_days]
    if not feasible:
        return {"status": "SLA_BREACH_ESCALATE", "chosen": None}
    best = min(feasible, key=lambda o: o.shipping_cost_usd + o.pick_pack_usd)
    return {
        "status": "ROUTED",
        "chosen": best.option_name,
        "is_split": best.is_split,
        "total_cts_usd": round(best.shipping_cost_usd + best.pick_pack_usd, 2),
        "eta_days": best.eta_days,
    }


def run_demo():
    opts = [
        FulfillmentOption("Split_West_Plus_East", is_split=True, shipping_cost_usd=18.5, pick_pack_usd=4.0, eta_days=2),
        FulfillmentOption("Consolidated_Central_DC", is_split=False, shipping_cost_usd=13.2, pick_pack_usd=2.2, eta_days=3),
        FulfillmentOption("Slow_Ground_Consolidated", is_split=False, shipping_cost_usd=9.5, pick_pack_usd=2.2, eta_days=6),
    ]
    print("Split Shipment Fulfillment Node Router — 履约路由优化")
    res = choose_fulfillment_route(opts, sla_max_days=4)
    print(f"  -> {res}")
    assert res["chosen"] == "Consolidated_Central_DC" and res["is_split"] is False
    print("[✓] Split Shipment Fulfillment Node Router 测试通过")


if __name__ == "__main__":
    run_demo()
```

---

## ④ 技能关联

- **上游库存**：[[Skill-Multi-Channel-Inventory-Sync]]（实时同步各海外仓可售库存）
- **协同岗位**：`AGT-020`（履约发运）↔ `AGT-023`（自航，结账页承诺时效）
- **延伸参考**：[[Skill-Zone-GNN-Last-Mile-Routing]]（末端派送分区运费建模）

---

## ⑤ 商业价值评估

- **适用优先级**：补厚 `OL-02`（拣配发运与直发履约）并覆盖 `AGT-020`。
- **预期价值**：在不违背履约时效 SLA 的前提下降低无效拆单带来的双倍首重运费。
- **实施难度**：⭐⭐☆☆☆（基于仓库库存表与承运商分区价卡即可运行）。
