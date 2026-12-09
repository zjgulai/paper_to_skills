---
doc_type: skill-card
module: 06-增长模型
topic: 月龄分层会员活动与私域激活
title: Skill-Tiered-Member-Campaign-Lifecycle-Activation
domain: 06-增长模型
expert_seats: ["AGT-039"]
tags: [member-campaign, uplift-targeting, fatigue-guardrail, baby-age-stage, crm, agt-039]
source: arxiv:2604.24533
created: 2026-12-02
roadmap_phase: phase4
---

# 月龄分层会员活动与防打扰私域激活（Tiered Member Campaign & Fatigue-Guarded Activation）

> **归属数字专家**：`AGT-039`（同行 · 用户教育与会员社区） | **画布定位**：持续经营主链 · 会员活动、月龄阶段权益触达与过度打扰防护

## ① 算法原理

母婴会员生命周期呈现强时间窗口特性（孕晚期待产 → 0~6 月纯哺喂 → 6~12 月辅食添加 → 12~36 月幼儿自主进食与出行）。传统群发式会员活动既容易把新生儿奶瓶推给两岁幼儿家长造成退订，又容易浪费折扣在自然复购人群（Sure Things）或激怒反感营销人群（Sleeping Dogs）。

参考重叠旅程分层因果增益模型 **Hierarchical Causal Uplift Modeling**（`arXiv:2604.24533`）与护栏增益定向策略，本 Skill 构建 **月龄窗口匹配 + 净增量增益筛选 + 触达疲劳度硬上限** 活动引擎：
1. **月龄发育里程碑对齐**：仅当活动主题覆盖家庭当前婴儿月龄窗口 $[m_{\text{curr}}, m_{\text{curr}} + 1]$ 时才纳入候选池。
2. **疲劳护栏下的净增益激活**：
   $$\text{NetValue}_u = \widehat{\text{CATE}}_u \cdot \text{Margin} - \text{IncentiveCost}_u$$
   同时强制校核近 14 天累计触达次数 $N_{14\text{d}}(u) < N_{\max}$ 且退订风险概率低于红线；对高忠诚自然复购会员改发无折扣“育儿里程碑纪念互动/试用官邀约”，实现品牌温度与毛利双赢。

## ② 母婴出海应用场景

1. **6 月龄辅食转奶里程碑专属会员周**：精准圈选即将满 5.5~6.5 个月的独立站会员家庭，推送辅食机食谱直播与学饮杯换购活动。
2. **黑五多波次邮件/WhatsApp 叠加防退订**：在促销邮件与社区打卡活动并行周，拦截对同一宝妈 7 天内超 3 次推送，守住域名信誉与订阅留存。
3. **高净值会员非折扣情感激活**：对高复购但价格不敏感会员发放育儿专家 AMA 入场券与新品刻字特权，节省无效礼券补贴。

## ③ 代码模板

```python
from typing import Dict, List


def select_member_campaign_actions(
    members: List[Dict[str, object]],
    campaign_age_range: tuple,
    max_touches_14d: int = 3,
    max_unsub_risk: float = 0.04,
) -> Dict[str, List[str]]:
    """按宝宝月龄窗口、因果增益净值与触达疲劳上限分层指派会员活动动作."""
    min_m, max_m = campaign_age_range
    promo_invite: List[str] = []
    vip_content_only: List[str] = []
    suppressed: List[str] = []

    for m in members:
        uid = str(m["member_id"])
        age = float(m["baby_months"])
        if not (min_m <= age <= max_m) or int(m["touches_14d"]) >= max_touches_14d or float(m["unsub_risk"]) > max_unsub_risk:
            suppressed.append(uid)
            continue

        net_uplift_val = float(m["cate_lift"]) * float(m["expected_margin"]) - float(m["voucher_cost"])
        if net_uplift_val > 2.0:
            promo_invite.append(uid)
        elif float(m["baseline_repurchase_prob"]) >= 0.65:
            vip_content_only.append(uid)
        else:
            suppressed.append(uid)

    return {
        "promo_invite": sorted(promo_invite),
        "vip_content_only": sorted(vip_content_only),
        "suppressed": sorted(suppressed),
    }


if __name__ == "__main__":
    cohort = [
        {"member_id": "MEM-01", "baby_months": 6.0, "touches_14d": 1, "unsub_risk": 0.01, "cate_lift": 0.25, "expected_margin": 32.0, "voucher_cost": 4.0, "baseline_repurchase_prob": 0.30},
        {"member_id": "MEM-02", "baby_months": 6.2, "touches_14d": 1, "unsub_risk": 0.01, "cate_lift": 0.02, "expected_margin": 32.0, "voucher_cost": 4.0, "baseline_repurchase_prob": 0.80},
        {"member_id": "MEM-03", "baby_months": 18.0, "touches_14d": 4, "unsub_risk": 0.06, "cate_lift": 0.30, "expected_margin": 32.0, "voucher_cost": 4.0, "baseline_repurchase_prob": 0.20},
    ]
    res = select_member_campaign_actions(cohort, (5.5, 7.0))
    assert res["promo_invite"] == ["MEM-01"]
    assert res["vip_content_only"] == ["MEM-02"]
    assert res["suppressed"] == ["MEM-03"]
    print(f"[✓] 月龄分层会员活动与防打扰激活测试通过: promo={res['promo_invite']} vip={res['vip_content_only']}")
```

## ④ 技能关联

- **共创反馈回流**：[Skill-Member-Community-Feedback-CoCreation-Loop](Skill-Member-Community-Feedback-CoCreation-Loop.md)
- **反事实增量校准**：[Skill-Counterfactual-Incrementality-Holdout-Builder](Skill-Counterfactual-Incrementality-Holdout-Builder.md)

## ⑤ 商业价值评估

- **把每一分会员补贴花在真正产生增量转化的月龄节点上**：避免自然复购客群白拿折扣。
- **显著压降邮件与私域退订率**：用硬性疲劳度护栏保护长期会员资产池。
