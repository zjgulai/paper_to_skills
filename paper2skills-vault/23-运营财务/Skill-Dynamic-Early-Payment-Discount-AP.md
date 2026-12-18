---
title: Dynamic Early-Payment Discount AP — 采购应付动态早付折扣与资金机会成本优化
doc_type: knowledge
module: 23-运营财务
topic: dynamic-early-payment-discount-ap
status: stable
created: 2026-12-01
updated: 2026-12-01
owner: self
source: arxiv:2604.06447
roadmap_phase: phase4
expert_seats:
  - AGT-040
expert_seats_source: "biz_map.role_fallback_agt（Round 39 派生：role_basis=confirmed 且 role_node 非 UNMAPPED；显式 expert_seats 优先，本批不覆盖）"
---

# Skill Card: Dynamic Early-Payment Discount AP — 采购应付动态早付优化

> **论文**：The Screening Cost of Liquidity (2026)
> **arXiv**：2604.06447 | **桥梁**: 23-运营财务 ↔ 04-供应链 | **类型**: 营运资金优化
> **核心价值**：在供应商提供“2/10 Net 60”或动态早付折扣时，将等效年化收益率（APR）与企业自身资金成本（WACC / 旺季备货机会成本）及三单匹配状态联合比较，决定是否提前付款换取折扣，补厚 `TP-03`。

---

## ① 算法原理

### 核心思想

供应商提前收款折扣往往隐含极高的年化回报（例如提前 50 天付款给 2% 折扣，等效年化 $\approx 14.9\%$），但前提是**该笔应付单已完成三单匹配且不挤占安全现金垫**：

```
等效年化收益率 APR = (discount_rate / (1 - discount_rate)) * (365 / days_accelerated)
准入条件:
  1. three_way_matched == True (已通过三单匹配，无数量/价格争议)
  2. APR > Hurdle_Rate (企业资金机会成本 / 短期融资利率)
  3. Cash_After_Pay >= Min_Safety_Buffer
```

---

## ② 母婴出海应用场景

### 场景：核心包材/奶瓶代工厂旺季前早付折扣筛选（`TP-03`）

**业务痛点**：账面上有 \$12 万可用闲置现金，多家供应商主动提出“提前 45 天付款让利 1.5%–2.5%”。财务缺少统一标尺，要么全部拒绝白丢毛利，要么先付了低折扣账单导致现金垫不足。

### 3+50 岗位职责边界与不越权红线

- **主责岗位**：`AGT-040`（清账 · 采购应付匹配与付款），协同 `AGT-018`（供应链）。
- **不越权红线（L4 人工门控）**：**任何提前付款指令必须绑定已通过 `AUTO_MATCHED` 三单匹配的应付单，并由 L4 资金岗审批放行**，禁止对存在质量/数量挂账的单据提前付款。

---

## ③ 代码模板

```python
"""
Dynamic Early-Payment Discount AP
按等效年化收益率 (APR) 与安全现金垫约束筛选采购早付折扣
"""
from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class ApInvoiceOffer:
    inv_id: str
    amount_usd: float
    discount_pct: float
    days_accelerated: int
    three_way_matched: bool


def select_early_payments(
    offers: List[ApInvoiceOffer],
    excess_cash_usd: float,
    hurdle_apr: float = 0.10,
) -> Dict[str, object]:
    scored = []
    for o in offers:
        if not o.three_way_matched or o.days_accelerated <= 0:
            continue
        apr = (o.discount_pct / (1.0 - o.discount_pct)) * (365.0 / o.days_accelerated)
        if apr >= hurdle_apr:
            scored.append((apr, o))
    scored.sort(key=lambda x: x[0], reverse=True)

    chosen = []
    cash_left = excess_cash_usd
    total_saved = 0.0
    for apr, o in scored:
        pay_amt = o.amount_usd * (1.0 - o.discount_pct)
        if pay_amt <= cash_left:
            cash_left -= pay_amt
            saved = o.amount_usd * o.discount_pct
            total_saved += saved
            chosen.append({"inv_id": o.inv_id, "apr": round(apr, 4), "saved_usd": round(saved, 2)})
    return {"chosen": chosen, "total_discount_saved_usd": round(total_saved, 2), "cash_remaining": round(cash_left, 2)}


def run_demo():
    offers = [
        ApInvoiceOffer("AP-01", amount_usd=40000.0, discount_pct=0.02, days_accelerated=45, three_way_matched=True),
        ApInvoiceOffer("AP-02", amount_usd=30000.0, discount_pct=0.008, days_accelerated=45, three_way_matched=True),
        ApInvoiceOffer("AP-03", amount_usd=25000.0, discount_pct=0.03, days_accelerated=45, three_way_matched=False),
    ]
    print("Dynamic Early-Payment Discount AP — 早付折扣筛选")
    res = select_early_payments(offers, excess_cash_usd=50000.0, hurdle_apr=0.10)
    print(f"  -> {res}")
    assert len(res["chosen"]) == 1 and res["chosen"][0]["inv_id"] == "AP-01"
    print("[✓] Dynamic Early-Payment Discount AP 测试通过")


if __name__ == "__main__":
    run_demo()
```

---

## ④ 技能关联

- **前置门禁**：[[Skill-Three-Way-Invoice-Settlement-Matching]]（必须先完成三单匹配）
- **协同岗位**：`AGT-040`（清账，应付现金流）↔ `AGT-018`（供应链，供应商关系）
- **下游联动**：[[Skill-Cross-Currency-Liquidity-Sweep-Optimizer]]（调拨富余现金头寸）

---

## ⑤ 商业价值评估

- **适用优先级**：补厚 `TP-03`（采购应付匹配与付款），把闲置现金垫转化为确定性采购降本。
- **预期价值**：在不突破安全现金垫与三单匹配红线的前提下，优先吃下高年化回报的供应商早付折扣。
- **实施难度**：⭐⭐☆☆☆（基于应付账龄表与现金余额即可计算）。
