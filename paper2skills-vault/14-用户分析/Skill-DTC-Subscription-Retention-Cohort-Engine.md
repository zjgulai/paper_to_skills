---
title: DTC Subscription Retention Cohort Engine — 独立站母婴耗材订阅复购与流失干预
doc_type: knowledge
module: 14-用户分析
topic: dtc-subscription-retention-cohort-engine
status: stable
created: 2026-12-01
updated: 2026-12-01
owner: self
source: arxiv:2512.20932
roadmap_phase: phase4
expert_seats:
  - AGT-023
expert_seats_source: "biz_map.role_fallback_agt（Round 39 派生：role_basis=confirmed 且 role_node 非 UNMAPPED；显式 expert_seats 优先，本批不覆盖）"
---

# Skill Card: DTC Subscription Retention Cohort Engine — 母婴耗材订阅复购与流失干预

> **论文**：Guardrailed Elasticity Pricing: A Churn-Aware Forecasting Playbook for Subscription Strategy (2025)
> **arXiv**：2512.20932 | **桥梁**: 14-用户分析 ↔ 06-增长模型 ↔ 17-价格优化 | **类型**: 留存队列与护栏定价
> **核心价值**：针对独立站纸尿裤、湿巾、辅食等周期性母婴耗材订阅用户，按订阅周期队列（Cohort）预测流失风险并施加毛利护栏下的弹性留存激励（跳期/换规格/小额礼券），支撑 `AGT-023`（自航）。

---

## ① 算法原理

### 核心思想

母婴订阅用户流失往往发生在第 2–3 个续费周期（如宝宝体重增长需要更换纸尿裤尺码，或家里囤货过多导致被动取消）：

```
Cohort 风险状态识别:
  S_t = (周期序号 c, 距上次续费天数, 跳过次数 skip_cnt, 宝宝月龄增量)
        ↓
流失概率与留存弹性评估:
  p_churn(S_t) → 若高风险且净现值 LTV_net > 干预成本:
    优先推荐“无成本柔性动作”（如一键切换大一码 / 延后 14 天发货），
    仅对价格敏感高价值队列发放护栏内折扣券（保证单客毛利 >= Margin_Floor）
```

---

## ② 母婴出海应用场景

### 场景：独立站纸尿裤/辅食周期购第 2–3 期防流失干预（`CO-10`）

**业务痛点**：独立站订阅首单给了 20% 折扣获客，但第 2 期取消率高达 38%，主因是“囤货太多来不及用”或“尺码变小”，若继续一刀切发大额优惠券会彻底击穿首年回本周期。

### 3+50 岗位职责边界与不越权红线

- **主责岗位**：`AGT-023`（自航 · 独立站经营与转化），协同 `AGT-034`（私域沟通）。
- **不越权红线（订阅合规与预算门控）**：**订阅自动续费扣款与留存优惠券发放必须严格遵循平台明示同意（FTC Click-to-Cancel 规范）与月度营销预算上限**，不得通过隐蔽扣款或默认勾选强留用户。

---

## ③ 代码模板

```python
"""
DTC Subscription Retention Cohort Engine
带毛利护栏的母婴订阅队列流失风险分级与柔性干预选择
"""
from dataclasses import dataclass
from typing import Dict


@dataclass(frozen=True)
class SubscriberCohort:
    sub_id: str
    cycle_num: int
    skips_last_90d: int
    order_margin_usd: float
    reason_hint: str  # "overstock" | "size_outgrown" | "price"


def select_retention_action(sub: SubscriberCohort, min_margin_floor: float = 8.0) -> Dict[str, object]:
    risk = 0.15 + (0.25 if sub.cycle_num in (2, 3) else 0.05) + 0.20 * sub.skips_last_90d
    risk = min(0.95, risk)

    if sub.reason_hint == "size_outgrown":
        action, cost = "ONE_CLICK_SIZE_UPGRADE", 0.0
    elif sub.reason_hint == "overstock":
        action, cost = "PAUSE_OR_DELAY_14D", 0.0
    elif risk >= 0.45 and (sub.order_margin_usd - 4.0) >= min_margin_floor:
        action, cost = "GUARDRAILED_COUPON_4USD", 4.0
    else:
        action, cost = "STANDARD_REMINDER", 0.0

    return {
        "sub_id": sub.sub_id,
        "churn_risk": round(risk, 2),
        "action": action,
        "net_margin_after_action": round(sub.order_margin_usd - cost, 2),
    }


def run_demo():
    cohorts = [
        SubscriberCohort("SUB-01", cycle_num=2, skips_last_90d=1, order_margin_usd=16.0, reason_hint="size_outgrown"),
        SubscriberCohort("SUB-02", cycle_num=2, skips_last_90d=2, order_margin_usd=15.0, reason_hint="price"),
        SubscriberCohort("SUB-03", cycle_num=3, skips_last_90d=1, order_margin_usd=10.0, reason_hint="price"),
    ]
    print("DTC Subscription Retention Cohort Engine — 订阅防流失护栏决策")
    res = [select_retention_action(c) for c in cohorts]
    for r in res:
        print(f"  -> {r}")
    assert res[0]["action"] == "ONE_CLICK_SIZE_UPGRADE"
    assert res[1]["action"] == "GUARDRAILED_COUPON_4USD"
    assert res[2]["action"] == "STANDARD_REMINDER"  # 受毛利底线保护不发券
    print("[✓] DTC Subscription Retention Cohort Engine 测试通过")


if __name__ == "__main__":
    run_demo()
```

---

## ④ 技能关联

- **上游协同**：[[Skill-Baby-Age-Clock-RFM-Enhancement]]（提供宝宝月龄与尺码切换窗口预测）
- **协同岗位**：`AGT-023`（自航）↔ `AGT-034`（私域触达）↔ `AGT-040`（清账，订阅递延收入核算）
- **延伸参考**：[[Skill-DTC-Checkout-Funnel-Friction-Optimization]]（前端订阅转化漏斗优化）

---

## ⑤ 商业价值评估

- **适用优先级**：补齐 `CO-10` 独立站高复购核心场景（订阅制留存）。
- **预期价值**：优先用零成本的“换码/延后发货”替代无差别发券，守住订阅毛利底线。
- **实施难度**：⭐⭐☆☆☆（对接 Recharge/Shopify Subscription 事件即可运行）。
