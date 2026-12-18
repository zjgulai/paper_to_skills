---
doc_type: skill-card
module: 25-搜索流量工程
topic: Amazon渠道单位经济与流量漏斗诊断
title: Skill-Amazon-Channel-Unit-Economics-Diagnostic
domain: 25-搜索流量工程
expert_seats: ["AGT-021"]
tags: [amazon, unit-economics, contribution-margin, funnel-decomposition, c-040, agt-021]
source: literature-review
created: 2026-12-02
roadmap_phase: phase4
---

# Amazon 渠道单位经济与流量漏斗归因诊断（Amazon Channel Unit-Economics Diagnostic）

> **归属数字专家**：`AGT-021`（北辰 · Amazon 业务经营） | **画布定位**：持续经营主链 · `C-040` 经营口径与数据共用关联 · 渠道经营分析

## ① 算法原理

Amazon 经营中最常见的误判是“只看 GMV 和广告 ROAS 报喜，扣除 FBA 配送费、仓储超龄费、退货不可售损耗与促销折让后实则每单亏损”。遵循三宝画布 `C-040`（商品资料、经济评估与效果评估引用统一口径），本 Skill 将 **流量漏斗分解（Sessions × CVR × AOV）** 与 **真实单件边际贡献（Unit Contribution Margin, CM）** 对齐在同一诊断树下：

1. **全成本穿透单件贡献毛利（True Unit CM）**：
   $$\text{CM}_u = P_{\text{net}} - C_{\text{COGS}} - F_{\text{referral}} - F_{\text{FBA}} - r_{\text{ret}} \cdot C_{\text{ret\_loss}} - \text{TACoS} \cdot P_{\text{net}}$$
2. **双轴四象限根因定位**：
   - 漏斗流量缺口（曝光或 Sessions 下滑）vs 转化缺口（CVR 低于类目基线）；
   - 结构性亏损（广告前毛利已不足覆盖退货与 FBA 费）vs 获客超支亏损（自然单占比过低、TACoS 过高）。

## ② 母婴出海应用场景

1. **大件推车与餐椅 FBA 尺寸分段（Size Tier）压线诊断**：识别因外箱超长 1 厘米跳入高档 FBA 配送费加上 8% 退货不可售折损导致的隐性负毛利。
2. **自然流量 vs 付费流量健康度拆解**：监控新品爬坡满 90 天后自然出单占比是否跨过 55% 盈亏平衡线，避免长期靠高竞价广告维持虚假排名。
3. **跨站点统一口径横向对标**：按同一 `C-040` 净贡献毛利公式横向对比美、德、英三站点的真实盈利质量。

## ③ 代码模板

```python
from typing import Dict


def diagnose_amazon_unit_economics(
    asin: str,
    net_price: float,
    cogs: float,
    referral_fee_pct: float,
    fba_fee: float,
    return_rate: float,
    unrecoverable_return_cost: float,
    tacos_pct: float,
    cvr: float,
    benchmark_cvr: float = 0.10,
) -> Dict[str, object]:
    """按 C-040 统一口径计算 Amazon 单件净贡献毛利并诊断亏损或增长瓶颈."""
    referral_fee = net_price * referral_fee_pct
    expected_return_loss = return_rate * unrecoverable_return_cost
    pre_ad_cm = round(net_price - cogs - referral_fee - fba_fee - expected_return_loss, 2)
    ad_spend_per_unit = round(net_price * tacos_pct, 2)
    net_cm = round(pre_ad_cm - ad_spend_per_unit, 2)
    net_cm_pct = round(net_cm / max(net_price, 1e-6), 4)

    if pre_ad_cm <= 0:
        diagnosis = "STRUCTURAL_UNIT_LOSS_FIX_PACK_OR_PRICE"
    elif net_cm <= 0:
        diagnosis = "AD_OVERDEPENDENCE_REDUCE_TACOS"
    elif cvr < benchmark_cvr:
        diagnosis = "PROFITABLE_BUT_CVR_BOTTLENECK"
    else:
        diagnosis = "HEALTHY_SCALE_CANDIDATE"

    return {
        "asin": asin,
        "pre_ad_cm": pre_ad_cm,
        "net_cm": net_cm,
        "net_cm_pct": net_cm_pct,
        "diagnosis": diagnosis,
    }


if __name__ == "__main__":
    healthy = diagnose_amazon_unit_economics(
        "B01-WARMER", net_price=49.99, cogs=12.50, referral_fee_pct=0.15,
        fba_fee=6.20, return_rate=0.04, unrecoverable_return_cost=18.0,
        tacos_pct=0.12, cvr=0.14,
    )
    assert healthy["diagnosis"] == "HEALTHY_SCALE_CANDIDATE" and healthy["net_cm"] > 15.0

    struct_loss = diagnose_amazon_unit_economics(
        "B02-OVERSIZE-CHAIR", net_price=89.0, cogs=42.0, referral_fee_pct=0.15,
        fba_fee=29.50, return_rate=0.12, unrecoverable_return_cost=45.0,
        tacos_pct=0.15, cvr=0.09,
    )
    assert struct_loss["diagnosis"] == "STRUCTURAL_UNIT_LOSS_FIX_PACK_OR_PRICE"
    print(f"[✓] Amazon 渠道单位经济与漏斗诊断测试通过: ok_cm={healthy['net_cm']} loss={struct_loss['diagnosis']}")
```

## ④ 技能关联

- **渠道行动组合**：[Skill-Amazon-Channel-Action-Portfolio-Review](Skill-Amazon-Channel-Action-Portfolio-Review.md)
- **结算差异核对**：[Skill-Settlement-Reconciliation-Rule-Sink-Audit](../23-运营财务/Skill-Settlement-Reconciliation-Rule-Sink-Audit.md)

## ⑤ 商业价值评估

- **穿透 GMV 幻觉看到每一单真实现金贡献**：杜绝“越冲销量越亏现金”的粗放式铺量。
- **精准区分供应链/包装成本病灶与广告效率病灶**：让整改动作直击利润漏斗核心。
