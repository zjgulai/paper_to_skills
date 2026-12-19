---
title: DTC Post-Purchase Upsell Timing — 独立站购后黄金时间窗追单推荐
doc_type: knowledge
module: 05-推荐系统
topic: dtc-post-purchase-upsell-timing
status: stable
created: 2026-12-01
updated: 2026-12-01
owner: self
source: arxiv-search:SAM-PASRec-post-purchase
roadmap_phase: phase4
expert_seats:
  - AGT-023
expert_seats_source: "biz_map.role_fallback_agt（Round 39 派生：role_basis=confirmed 且 role_node 非 UNMAPPED；显式 expert_seats 优先，本批不覆盖）"
---

# Skill Card: DTC Post-Purchase Upsell Timing — 独立站购后时间窗追单

> **论文**：Learning to Forget (Satiation-Aware) & PASRec Joint Timing-Content Recommendation (arXiv)
> **来源**：`arxiv-search:SAM-PASRec-post-purchase` | **桥梁**: 05-推荐系统 ↔ 06-增长模型 ↔ 14-用户分析 | **类型**: 时序与饱和感知推荐
> **核心价值**：修正传统序列推荐在用户刚下单耐用母婴品（如刚买完婴儿推车）后仍重复推荐同类推车的“购后冗余”错误，基于**意图饱和抑制（Satiation）+ 关联耗材时间窗（ToI）**，在订单确认页与妥投后黄金窗口精准推荐互补配件或耗材，补厚 `CO-10` 并支撑 `AGT-023`（自航）。

---

## ① 算法原理

### 核心思想

下单行为在耐用消费品中代表**“主意图已满足（Interest Exit）”**，此时应抑制同类主品推荐，转而按消费周期唤醒互补配件或月龄耗材：

```
购后状态转移:
  刚下单 SKU_main (如 推车 / 吸奶器主机)
    ├── 立即窗口 (T+0 确认页 / 发货前合单): 推荐低决策门槛互补配件 (雨罩 / 防溢乳垫)，免二次运费
    ├── 抑制窗口 (T+1..T+90天): 对同品类耐用主品施加饱和衰减掩码 Mask = 0
    └── 耗材唤醒窗口 (T+25..T+35天): 基于生存/消耗周期推荐易耗替换件 (储奶袋 / 硅胶鸭嘴阀)
```

---

## ② 母婴出海应用场景

### 场景：独立站吸奶器/推车下单后的合单追单与耗材唤醒（`CO-10`）

**业务痛点**：独立站获客 CAC 高企，用户买完 \$199 电动吸奶器后，若在 DankPage 推荐另一款吸奶器不仅零转化还惹人反感；若在发货前 2 小时内推荐“免运费合单加购储奶袋礼盒”，追单转化率显著提升。

### 3+50 岗位职责边界与不越权红线

- **主责岗位**：`AGT-023`（自航 · 独立站经营与转化），协同 `AGT-034`（私域触达）。
- **不越权红线（支付与同意门控）**：**严禁使用隐藏默认勾选或诱导性一键扣款（Dark Patterns）；所有购后追单必须由用户主动点击明示确认**。

---

## ③ 代码模板

```python
"""
DTC Post-Purchase Upsell Timing
意图饱和抑制同类耐用主品 + 按购后时间窗路由合单配件或周期耗材
"""
from dataclasses import dataclass
from typing import Dict


@dataclass(frozen=True)
class PostPurchaseContext:
    purchased_category: str
    hours_since_order: float
    order_shipped: bool


def select_upsell_offer(ctx: PostPurchaseContext) -> Dict[str, object]:
    if not ctx.order_shipped and ctx.hours_since_order <= 4.0:
        return {
            "surface": "THANK_YOU_CONSOLIDATION",
            "suppress_same_durable": True,
            "offer_type": "ACCESSORY_FREE_COMBINED_SHIPPING",
        }
    if 20 * 24 <= ctx.hours_since_order <= 35 * 24:
        return {
            "surface": "EMAIL_REPLENISHMENT_TRIGGER",
            "suppress_same_durable": True,
            "offer_type": "CONSUMABLE_REFILL_PACK",
        }
    return {
        "surface": "WAIT_SATIATION_COOLDOWN",
        "suppress_same_durable": True,
        "offer_type": "NONE",
    }


def run_demo():
    print("DTC Post-Purchase Upsell Timing — 购后时间窗路由")
    r1 = select_upsell_offer(PostPurchaseContext("BREAST_PUMP", hours_since_order=0.5, order_shipped=False))
    r2 = select_upsell_offer(PostPurchaseContext("BREAST_PUMP", hours_since_order=24 * 2, order_shipped=True))
    r3 = select_upsell_offer(PostPurchaseContext("BREAST_PUMP", hours_since_order=24 * 28, order_shipped=True))
    for r in (r1, r2, r3):
        print(f"  -> {r}")
    assert r1["offer_type"] == "ACCESSORY_FREE_COMBINED_SHIPPING"
    assert r2["offer_type"] == "NONE"
    assert r3["offer_type"] == "CONSUMABLE_REFILL_PACK"
    print("[✓] DTC Post-Purchase Upsell Timing 测试通过")


if __name__ == "__main__":
    run_demo()
```

---

## ④ 技能关联

- **上游漏斗**：[[Skill-DTC-Checkout-Funnel-Friction-Optimization]]（主单转化完成后衔接）
- **协同岗位**：`AGT-023`（自航）↔ `AGT-020`（发货前合单拦截窗口）↔ `AGT-034`（私域触达）
- **延伸参考**：[[Skill-Baby-Age-Aware-Recommendation]]（结合宝宝月龄推荐下一阶段耗材）

---

## ⑤ 商业价值评估

- **适用优先级**：将 `CO-10` 提升至 4 卡，在不增加额外获客成本的前提下抬升独立站首单 AOV 与二次复购。
- **预期价值**：消除刚买即推同款的“智障推荐”体验，精准抓住发货前合单与 30 天耗材补货双窗口。
- **实施难度**：⭐⭐☆☆☆（对接订单状态 Webhook 与商品配件关系表即可运行）。
