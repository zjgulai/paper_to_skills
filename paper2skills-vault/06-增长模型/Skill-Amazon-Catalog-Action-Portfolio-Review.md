---
title: Amazon Catalog Action Portfolio Review — Amazon 渠道经营诊断、行动组合与复盘
doc_type: knowledge
module: 06-增长模型
topic: amazon-catalog-action-portfolio-review
status: stable
created: 2026-12-01
updated: 2026-12-01
owner: self
expert_seats: ["AGT-021"]
source: arxiv:2609.00274
roadmap_phase: phase4
---

# Skill Card: Amazon Catalog Action Portfolio Review — Amazon 渠道行动组合与复盘

> **论文**：Autoresearch for Marketplace Catalogs & Amazon-Bench Action Optimization (2026)
> **arXiv**：2609.00274 | **桥梁**: 06-增长模型 ↔ 25-搜索流量工程 ↔ 23-运营财务 | **类型**: 渠道组合经营
> **核心价值**：将 Amazon 在售 ASIN 按“流量健康度 × 转化率 × 库存可售天数（DOS）× 边际净毛利”四象限诊断，为每个 ASIN 匹配互斥的行动包（保库存控广告 / 促转化提优惠券 / 清滞销止损 / 加投推排名）并追踪周度复盘兑现率，补齐 **`AGT-021`（北辰 · Amazon 业务经营）** 专属归属空白（`SKILL-AGT-021-01..03`）。

---

## ① 算法原理

### 核心思想

Amazon 运营常犯的错是“库存只剩 12 天还在拼命烧广告冲排名”或“转化率低于类目均值却一味加价买词”：

```
ASIN 状态诊断四象限:
  - DOS < 20 天且转化正常 → THROTTLE_ADS_PROTECT_IN_STOCK (限流保不断货权重)
  - DOS >= 30 天且 CVR >= 基准且 Margin >= 底线 → SCALE_RANKING_INVESTMENT (放量冲自然排)
  - DOS >= 60 天且 动销滞缓 → CLEARANCE_COUPON_BUNDLE (去库存回笼现金)
  - 其余 → OPTIMIZE_LISTING_AND_BID_EFFICIENCY (先修主图评论再调出价)
```

---

## ② 母婴出海应用场景

### 场景：`AGT-021`（北辰）周度 Amazon 店铺 40 个 ASIN 行动组合与复盘（`CO-03`）

**业务痛点**：断货会重创 Amazon A10 自然排名权重，而盲目清仓又拉低店铺整体毛利。`AGT-021` 需要一套与库存和毛利硬耦合的周度行动分派器。

### 3+50 岗位职责边界与不越权红线

- **主责数字专家**：`AGT-021`（北辰 · Amazon 业务经营），落地 `SKILL-AGT-021-01..03`。
- **不越权红线（价格与预算门控）**：**涉及大幅降价清仓（>20%）或突破月度广告预算上限的行动包，必须经 `AGT-001`（衡远）与业务 Owner 确认后生效**。

---

## ③ 代码模板

```python
"""
Amazon Catalog Action Portfolio Review
AGT-021 四象限 ASIN 诊断与互斥行动包分派
"""
from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class AsinState:
    asin: str
    dos_days: float
    cvr: float
    bench_cvr: float
    net_margin: float


def assign_asin_actions(asins: List[AsinState]) -> List[Dict[str, object]]:
    plan = []
    for a in asins:
        if a.dos_days < 20.0:
            action = "THROTTLE_ADS_PROTECT_IN_STOCK"
        elif a.dos_days >= 90.0 and a.cvr < a.bench_cvr * 0.8:
            action = "CLEARANCE_COUPON_RECOVER_CASH"
        elif a.cvr >= a.bench_cvr and a.net_margin >= 0.20:
            action = "SCALE_RANKING_INVESTMENT"
        else:
            action = "OPTIMIZE_LISTING_CVR_FIRST"
        plan.append({"asin": a.asin, "dos": a.dos_days, "action": action})
    return plan


def run_demo():
    asins = [
        AsinState("B0-BOTTLE-HOT", dos_days=14.0, cvr=0.14, bench_cvr=0.11, net_margin=0.28),
        AsinState("B0-WIPES-CORE", dos_days=45.0, cvr=0.13, bench_cvr=0.11, net_margin=0.25),
        AsinState("B0-OLD-BIB", dos_days=110.0, cvr=0.06, bench_cvr=0.11, net_margin=0.15),
    ]
    print("Amazon Catalog Action Portfolio Review — AGT-021 周度行动包")
    res = assign_asin_actions(asins)
    for r in res:
        print(f"  -> {r}")
    assert res[0]["action"] == "THROTTLE_ADS_PROTECT_IN_STOCK"
    assert res[1]["action"] == "SCALE_RANKING_INVESTMENT"
    assert res[2]["action"] == "CLEARANCE_COUPON_RECOVER_CASH"
    print("[✓] Amazon Catalog Action Portfolio Review 测试通过")


if __name__ == "__main__":
    run_demo()
```

---

## ④ 技能关联

- **上游协同**：[[Skill-Ad-Spend-Inventory-Sync]]（广告与库存水位联动）
- **协同专家**：`AGT-021`（北辰）↔ `AGT-018`（补货预测）↔ `AGT-001`（衡远，利润复盘）
- **延伸参考**：[[Skill-Amazon-A10-Algorithm-Ranking]]（Amazon 搜索排名因子）

---

## ⑤ 商业价值评估

- **适用优先级**：消除 `AGT-021` 零专属归属空白，把 Amazon 运营从单点调价升维到组合经营。
- **预期价值**：防止断货期间无效烧广告，同时加速长库龄 ASIN 现金回笼。
- **实施难度**：⭐⭐☆☆☆（对接 SP-API 库存与业务报告即可运行）。
