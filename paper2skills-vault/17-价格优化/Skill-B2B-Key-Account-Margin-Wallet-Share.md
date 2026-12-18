---
title: B2B Key Account Margin & Wallet Share — 重点 B2B 客户钱包份额与交叉补货报价
doc_type: knowledge
module: 17-价格优化
topic: b2b-key-account-margin-wallet-share
status: stable
created: 2026-12-01
updated: 2026-12-01
owner: self
source: arxiv-search:B2B-mixed-logit-wallet-share
roadmap_phase: phase4
expert_seats:
  - AGT-025
expert_seats_source: "biz_map.role_fallback_agt（Round 39 派生：role_basis=confirmed 且 role_node 非 UNMAPPED；显式 expert_seats 优先，本批不覆盖）"
---

# Skill Card: B2B Key Account Margin & Wallet Share — 重点 B2B 客户钱包份额分析

> **论文**：Value-Based B2B Next-Offer Optimization via Mixed Logit & Wallet Share Modeling (arXiv)
> **来源**：`arxiv-search:B2B-mixed-logit-wallet-share` | **桥梁**: 17-价格优化 ↔ 05-推荐系统 ↔ 23-运营财务 | **类型**: 客户钱包份额优化
> **核心价值**：识别仅从我方采购单一品类（如只进奶瓶、不进湿巾/辅食工具）的重点 B2B 零售商，量化其未开发品类预算空间（Wallet Share Gap），生成守住客户级综合毛利底线的交叉补货捆绑报价方案，补强 `CO-08` 至 3 卡并支撑 `AGT-025`（联商）。

---

## ① 算法原理

### 核心思想

开拓新 B2B 客户的获客成本极高，而现有老客户往往同时向其他竞品采购互补母婴线：

```
客户 c 在品类 k 上的钱包份额缺口:
  Gap(c, k) = Est_Total_Spend(c, k) - Current_Order(c, k)
交叉补货报价约束:
  对高潜力缺口品类 k* 生成“主力续订 + 缺口新品试用装”捆绑报价，
  要求 客户级综合口袋毛利率 Blended_Margin(c) >= Account_Margin_Floor
```

---

## ② 母婴出海应用场景

### 场景：北美母婴连锁老客户季度续约交叉补货扩单（`CO-08`）

**业务痛点**：某连锁渠道每年稳定采购 \$18 万 PPSU 奶瓶，但辅食碗与便携湿巾全在向竞品采购。商务团队缺乏数据化的交叉补货组合测算，不敢用主力品利润空间去撬动新品试单。

### 3+50 岗位职责边界与不越权红线

- **主责岗位**：`AGT-025`（联商 · 零售渠道与 B2B 拓展），协同 `AGT-040`（清账，客户毛利底线）。
- **不越权红线（毛利与授信门控）**：**交叉补货捆绑让利严禁击穿单客户综合口袋毛利底线与核定授信总额度**，特批破底价条款须经 L4 审批。

---

## ③ 代码模板

```python
"""
B2B Key Account Margin & Wallet Share
重点 B2B 客户品类钱包份额缺口识别与毛利护栏交叉报价
"""
from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class AccountCategoryGap:
    category: str
    est_annual_budget: float
    our_current_sales: float
    unit_margin_rate: float


def recommend_cross_sell(
    gaps: List[AccountCategoryGap],
    bundle_discount: float = 0.05,
    min_margin_floor: float = 0.22,
) -> List[Dict[str, object]]:
    recs = []
    for g in gaps:
        unaddressed = max(0.0, g.est_annual_budget - g.our_current_sales)
        post_disc_margin = g.unit_margin_rate - bundle_discount
        if unaddressed > 5000.0 and post_disc_margin >= min_margin_floor:
            recs.append({
                "category": g.category,
                "wallet_gap_usd": round(unaddressed, 2),
                "post_discount_margin": round(post_disc_margin, 3),
                "action": "PITCH_CROSS_SELL_BUNDLE",
            })
    recs.sort(key=lambda x: x["wallet_gap_usd"], reverse=True)
    return recs


def run_demo():
    gaps = [
        AccountCategoryGap("PPSU奶瓶(现有主力)", est_annual_budget=200000.0, our_current_sales=180000.0, unit_margin_rate=0.32),
        AccountCategoryGap("硅胶辅食餐具(空白)", est_annual_budget=90000.0, our_current_sales=0.0, unit_margin_rate=0.35),
        AccountCategoryGap("低毛利纸尿裤(红海)", est_annual_budget=150000.0, our_current_sales=10000.0, unit_margin_rate=0.18),
    ]
    print("B2B Key Account Margin & Wallet Share — 钱包份额交叉补货")
    res = recommend_cross_sell(gaps)
    for r in res:
        print(f"  -> {r}")
    assert len(res) == 2 and res[0]["category"] == "硅胶辅食餐具(空白)"
    print("[✓] B2B Key Account Margin & Wallet Share 测试通过")


if __name__ == "__main__":
    run_demo()
```

---

## ④ 技能关联

- **上游报价**：[[Skill-B2B-Tiered-Contract-Quote-Optimization]]（单笔报价信用约束）
- **协同岗位**：`AGT-025`（联商）↔ `AGT-040`（清账，客户毛利与授信）
- **延伸参考**：[[Skill-Distributor-Rebate-Volume-Tier-Design]]（多品类合并返利阶梯）

---

## ⑤ 商业价值评估

- **适用优先级**：将 `CO-08` 推至 3 卡，脱离 `P1 薄` 队列。
- **预期价值**：从存量信任度高的 B2B 客户中低成本挖掘多品类增量，同时守住综合毛利线。
- **实施难度**：⭐⭐☆☆☆（基于客户历史采购品类分布即可测算）。
