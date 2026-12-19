---
title: Supplier OTIF & Leadtime Drift Predictor — 供应商准时交付 OTIF 与交期漂移预警
doc_type: knowledge
module: 04-供应链
topic: supplier-otif-leadtime-drift-predictor
status: stable
created: 2026-12-01
updated: 2026-12-01
owner: self
source: arxiv-search:LeadTime-ICL
roadmap_phase: phase4
expert_seats:
  - AGT-015
expert_seats_source: "biz_map.role_fallback_agt（Round 39 派生：role_basis=confirmed 且 role_node 非 UNMAPPED；显式 expert_seats 优先，本批不覆盖）"
---

# Skill Card: Supplier OTIF & Leadtime Drift Predictor — 供应商 OTIF 与交期漂移预警

> **论文**：LeadTime-ICL: Censoring-Aware In-Context Learning for Industrial Lead Time Forecasting (arXiv)
> **来源**：`arxiv-search:LeadTime-ICL` | **桥梁**: 04-供应链 ↔ 03-时间序列 ↔ 18-物流履约 | **类型**: 删失感知交期预测
> **核心价值**：解决采购在途订单（Right-Censored Data）无法直接算平均交期的难题，结合 CUSUM 变点检测识别供应商交期悄然拉长或 OTIF（准时足量率）恶化趋势，提前触发备选厂切单或安全库存缓冲调整，补厚 `SA-05` 并支撑 `AGT-015`。

---

## ① 算法原理

### 核心思想

等到一批货彻底逾期入库才算 OTIF 已经太晚——需要结合**已完成订单的交期漂移斜率 + 仍在途订单的已等待时长（删失生存下界）**：

```
单向 CUSUM 交期漂移监控:
  S_t = max(0, S_{t-1} + (Actual_LT_t - Contract_LT - slack))
  若 S_t > Threshold 或 仍在途订单已超合同交期 → 触发 LEADTIME_DRIFT_ALERT
  同步计算备选供应商安全切单比例 (Split_Order_Ratio)
```

---

## ② 母婴出海应用场景

### 场景：旺季前纸尿裤/奶瓶核心代工厂交期悄然拉长预警（`SA-05`）

**业务痛点**：合同约定交期 25 天，近 3 批实际分别变成 27、30、33 天且第 4 批在途已第 26 天未发运。若等到断货才找二供，海运头程已来不及赶上大促。

### 3+50 岗位职责边界与不越权红线

- **主责岗位**：`AGT-015`（采购订单与交付承诺协同）。
- **不越权红线（L4 人工门控）**：**本 Skill 仅输出交期漂移预警与备选切单比例建议；正式向供应商发起违约索赔、取消已下达 PO 或切换主供货商，必须由 L4 采购负责人决定**。

---

## ③ 代码模板

```python
"""
Supplier OTIF & Leadtime Drift Predictor
基于单向 CUSUM 与在途删失预警的供应商交期漂移检测
"""
from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class PoDelivery:
    po_id: str
    contract_lt_days: int
    elapsed_days: int
    is_delivered: bool
    in_full: bool


def monitor_supplier_drift(pos: List[PoDelivery], slack: float = 2.0, cusum_limit: float = 8.0) -> Dict[str, object]:
    cusum = 0.0
    otif_hits = 0
    delivered_cnt = 0
    overdue_in_transit = []

    for p in pos:
        if p.is_delivered:
            delivered_cnt += 1
            if p.elapsed_days <= p.contract_lt_days and p.in_full:
                otif_hits += 1
            cusum = max(0.0, cusum + (p.elapsed_days - p.contract_lt_days - slack))
        else:
            if p.elapsed_days > p.contract_lt_days:
                overdue_in_transit.append(p.po_id)

    otif_rate = otif_hits / delivered_cnt if delivered_cnt > 0 else 1.0
    alert = cusum >= cusum_limit or len(overdue_in_transit) > 0
    return {
        "otif_rate": round(otif_rate, 3),
        "cusum_drift_days": round(cusum, 1),
        "overdue_in_transit": overdue_in_transit,
        "status": "LEADTIME_DRIFT_ALERT" if alert else "SUPPLIER_STABLE",
    }


def run_demo():
    pos = [
        PoDelivery("PO-1", 25, 25, True, True),
        PoDelivery("PO-2", 25, 29, True, True),
        PoDelivery("PO-3", 25, 34, True, False),
        PoDelivery("PO-4", 25, 28, False, True),  # 在途已超时
    ]
    print("Supplier OTIF & Leadtime Drift Predictor — 供应商交期漂移检测")
    res = monitor_supplier_drift(pos)
    print(f"  -> {res}")
    assert res["status"] == "LEADTIME_DRIFT_ALERT" and res["overdue_in_transit"] == ["PO-4"]
    print("[✓] Supplier OTIF & Leadtime Drift Predictor 测试通过")


if __name__ == "__main__":
    run_demo()
```

---

## ④ 技能关联

- **上游协同**：[[Skill-Dynamic-Lot-Sizing-MOQ]]（采购批量与 MOQ 规划）
- **协同岗位**：`AGT-015`（采购协同）↔ `AGT-018`（质守，来料检验）↔ `AGT-040`（清账，应付三单匹配）
- **下游联动**：[[Skill-BOM-Component-Allocation-Bottleneck-Solver]]（交期拉长后重算瓶颈物料分配）

---

## ⑤ 商业价值评估

- **适用优先级**：补厚 `SA-05` 并覆盖 `AGT-015` 采购协同场景。
- **预期价值**：把“入库后才算 OTIF”变为在途删失阶段提前预警，争取二供补救窗口。
- **实施难度**：⭐⭐☆☆☆（直接读取 ERP 采购单下单日与预计/实到日即可运行）。
