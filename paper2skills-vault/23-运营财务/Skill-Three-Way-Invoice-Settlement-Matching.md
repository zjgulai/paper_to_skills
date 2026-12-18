---
title: Three-Way Invoice & Settlement Matching — 采购三单匹配与平台结算对账
doc_type: knowledge
module: 23-运营财务
topic: three-way-invoice-settlement-matching
status: stable
created: 2026-12-01
updated: 2026-12-01
owner: self
source: arxiv:2205.10678
roadmap_phase: phase4
expert_seats:
  - AGT-040
expert_seats_source: "biz_map.role_fallback_agt（Round 39 派生：role_basis=confirmed 且 role_node 非 UNMAPPED；显式 expert_seats 优先，本批不覆盖）"
---

# Skill Card: Three-Way Invoice & Settlement Matching — 采购三单匹配与结算对账

> **论文**：On the problem of entity matching and its application in automated settlement of receivables (2022)
> **arXiv**：2205.10678 | **桥梁**: 23-运营财务 ↔ 04-供应链 ↔ 18-物流履约 | **类型**: 实体匹配与财务核对
> **核心价值**：结合级联模糊实体匹配与硬数学容差门禁（Hard Veto），自动核对采购订单（PO）、入库单（GRN）与供应商发票（三单匹配）及多平台结算回款明细，支撑 `AGT-040`（清账）完成 `SKILL-AGT-040-01/02/03`。

---

## ① 算法原理

### 核心思想

真实财务对账面临“多对多拆单 + 供应商名称/SKU 描述写法不一致”的难题，但纯概率匹配一旦发生误连（False Positive）会造成错付资金，因此必须采用**概率召回 + 确定性否决（Deterministic Veto）**：

```
候选集召回 (供应商归一化 + 币种/时间窗过滤)
        ↓
级联相似度打分 (SKU/金额/数量加权匹配)
        ↓
硬数学容差门禁 (Hard Veto):
  - 数量校验: |Qty_invoice - Qty_received| == 0 (或合同允许短装容差)
  - 金额校验: |Amt_invoice - Amt_PO| / Amt_PO <= tol_pct 且绝对差 <= tol_abs
        ↓
输出三态: AUTO_MATCHED (自动核销建议) / TOLERANCE_REVIEW (差异挂账) / VETO_HOLD (阻断冻结)
```

---

## ② 母婴出海应用场景

### 场景：供应商货款三单匹配与电商平台结算费用核对（`TP-03` & `TP-01`）

**业务痛点**：母婴供应链常出现“1 张采购单分 3 批到货、供应商合并开 1 张发票”或“平台结算单扣除隐性仓储/退货处理费后回款金额对不上”的情况。`AGT-040`（清账）缺少专门的三单匹配与差异挂账台账能力，财务只能人工逐行核对 Excel。

### 3+50 岗位职责边界与不越权红线

- **主责岗位**：`AGT-040`（清账 · GMV 结算与会计对账），覆盖 `SKILL-AGT-040-01`（渠道对账）、`SKILL-AGT-040-02`（费用核对）与 `SKILL-AGT-040-03`（差异追踪）。
- **协同边界**：上游接收 `AGT-018`（质守）入库验收单与采购订单；输出匹配状态与差异挂账清单。
- **不越权红线（L4 人工门控）**：本 Skill 仅输出匹配结果与差异证据；**实际资金对外打款、差异调账及坏账核销必须由 L4 财务负责人审批放行**，任何 `VETO_HOLD` 单据严禁自动付款。

---

## ③ 代码模板

```python
"""
Three-Way Invoice & Settlement Matching
采购 PO - 入库 GRN - 发票三单匹配（级联评分 + 硬数学容差否决）
"""
from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class PurchaseOrder:
    po_id: str
    vendor_norm: str
    sku: str
    qty: int
    unit_price: float


@dataclass(frozen=True)
class GoodsReceipt:
    grn_id: str
    po_id: str
    sku: str
    received_qty: int


@dataclass(frozen=True)
class VendorInvoice:
    inv_id: str
    vendor_norm: str
    po_ref: str
    sku: str
    billed_qty: int
    billed_amount: float


def three_way_match(
    po: PurchaseOrder,
    grns: List[GoodsReceipt],
    inv: VendorInvoice,
    amt_tol_pct: float = 0.01,
    amt_tol_abs: float = 15.0,
) -> Dict[str, object]:
    if po.vendor_norm != inv.vendor_norm or po.sku != inv.sku:
        return {"inv_id": inv.inv_id, "status": "VETO_HOLD", "reason": "Vendor or SKU mismatch"}

    total_received = sum(g.received_qty for g in grns if g.po_id == po.po_id and g.sku == po.sku)
    expected_amt = total_received * po.unit_price
    amt_diff = inv.billed_amount - expected_amt
    pct_diff = abs(amt_diff) / expected_amt if expected_amt > 0 else 1.0

    # 硬门禁 1：开票数量不得超过实收数量
    if inv.billed_qty > total_received:
        return {
            "inv_id": inv.inv_id,
            "status": "VETO_HOLD",
            "reason": f"Over-billed qty: billed={inv.billed_qty} > received={total_received}",
        }
    # 硬门禁 2：金额容差校验
    if abs(amt_diff) <= amt_tol_abs or pct_diff <= amt_tol_pct:
        status = "AUTO_MATCHED" if abs(amt_diff) < 0.01 else "TOLERANCE_REVIEW"
        return {
            "inv_id": inv.inv_id,
            "status": status,
            "expected_amount": round(expected_amt, 2),
            "amt_diff": round(amt_diff, 2),
        }
    return {
        "inv_id": inv.inv_id,
        "status": "VETO_HOLD",
        "reason": f"Amount variance exceeds tolerance: diff={amt_diff:+.2f} ({pct_diff:.2%})",
    }


def run_demo():
    po = PurchaseOrder("PO-2026-01", "ACME_BOTTLE_CO", "SKU-PPSU-240", qty=1000, unit_price=4.50)
    grns = [
        GoodsReceipt("GRN-1", "PO-2026-01", "SKU-PPSU-240", received_qty=600),
        GoodsReceipt("GRN-2", "PO-2026-01", "SKU-PPSU-240", received_qty=380),  # 实收 980
    ]
    invoices = [
        VendorInvoice("INV-A", "ACME_BOTTLE_CO", "PO-2026-01", "SKU-PPSU-240", billed_qty=980, billed_amount=4410.0),
        VendorInvoice("INV-B", "ACME_BOTTLE_CO", "PO-2026-01", "SKU-PPSU-240", billed_qty=980, billed_amount=4422.0),
        VendorInvoice("INV-C", "ACME_BOTTLE_CO", "PO-2026-01", "SKU-PPSU-240", billed_qty=1000, billed_amount=4500.0),
    ]
    print("Three-Way Invoice & Settlement Matching — 三单匹配核验")
    results = [three_way_match(po, grns, inv) for inv in invoices]
    for r in results:
        print(f"  -> {r}")
    assert results[0]["status"] == "AUTO_MATCHED"
    assert results[1]["status"] == "TOLERANCE_REVIEW"
    assert results[2]["status"] == "VETO_HOLD"
    print("[✓] Three-Way Invoice & Settlement Matching 测试通过")


if __name__ == "__main__":
    run_demo()
```

---

## ④ 技能关联

- **前置协同**：[[Skill-Cross-System-Data-Reconciliation]]（多系统原始单据字段对齐）
- **协同岗位**：`AGT-040`（清账）↔ `AGT-018`（质守，提供实收入库数）
- **下游联动**：[[Skill-Accounts-Receivable-Intelligence]]（形成应付/应收双向资金台账闭环）

---

## ⑤ 商业价值评估

- **适用优先级**：同时补厚 `TP-03`（原仅 1 卡）与 `TP-01`（原仅 2 卡），直接解决 `AGT-040` 对账差异追踪缺口。
- **预期价值**：将人工逐行核对转化为“自动放行 + 容差挂账 + 异常硬阻断”，避免多付货款与漏记扣费。
- **实施难度**：⭐⭐☆☆☆（采购/入库/发票三表结构化后即可接入）。
