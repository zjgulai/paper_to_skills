---
doc_type: skill-card
module: 15-营销投放分析
topic: 异常队列类型分派与促销内容组合优化
title: Skill-Anomaly-Queue-Dispatch-Promo-Content-Mix
domain: 15-营销投放分析
expert_seats: ["MGT-002"]
tags: [anomaly-dispatch, promo-mix, content-allocation, growth-governance, mgt-002]
source: literature-review
created: 2026-12-02
roadmap_phase: phase4
---

# 增长异常队列类型分派与促销内容组合优化（Anomaly Queue Dispatch & Promo-Content Mix）

> **归属数字专家**：`MGT-002`（地利 · 首席增长官） | **画布定位**：`C-010` / 持续与新市场增长统筹 · 异常队列类型分派与促销内容组合优化

## ① 算法原理

增长侧日常涌入大量波动告警（CTR 骤降、CVR 腰斩、ROAS 异动、退款激增），若不先做 **异常队列类型分派（Anomaly Queue Triage）** 就盲目加促销或换素材，往往把“履约断码/差评置顶/规则限制”当成流量问题乱投医。

本 Skill 建立 **“先分派异常根因队列，再求解净毛利约束下的促销×内容组合”** 两阶段模型：
1. **四类异常队列确定性分派**：
   - 供给与履约异常（断码、预售排期延长）→ 分派 `AGT-016 / AGT-020` 并冻结放量；
   - 信任与评分异常（首页新增 1 星安全差评）→ 分派 `AGT-037 / AGT-038`；
   - 素材疲劳异常（频次高、CTR 下滑而 CVR 正常）→ 分派 `AGT-030 / AGT-031` 轮换内容；
   - 价格与竞品冲击（CTR 正常、加购后转化跌）→ 进入促销×内容组合优化器。
2. **促销与内容组合净增量选择**：在保底净利率 $m_{\min}$ 之上，联合比较“纯种草内容拉新”“限时折扣券”“达人测评+捆绑包”三种组合的净毛利增量。

## ② 母婴出海应用场景

1. **大促日盘中 CVR 异动秒级分派**：识别某吸奶器转化率下跌源于主变体断货而非广告衰退，立即分派补货锁单队列并叫停盲目发大额券。
2. **高毛利耐用品 vs 消耗品组合差异化**：对推车优先匹配“达人场景实测内容+赠配件”，避免直接深折伤及品牌价盘；对储奶袋匹配复购订阅券。
3. **跨渠道促销踩踏拦截**：计算叠加站内 Coupon、红人码与广告费后的真实到手净利率，低于红线一律拦截。

## ③ 代码模板

```python
from typing import Dict, List


def dispatch_anomaly_and_optimize_mix(
    signal: Dict[str, object],
    mix_candidates: List[Dict[str, object]],
    min_net_margin: float = 0.18,
) -> Dict[str, object]:
    """先执行增长异常队列类型分派；若属需求转化型波动则优选促销×内容组合."""
    if not bool(signal.get("in_stock_healthy", True)):
        return {"queue": "SUPPLY_FULFILLMENT_QUEUE", "owner": "AGT-016", "selected_mix": None}
    if bool(signal.get("top_negative_review_spike", False)):
        return {"queue": "TRUST_REVIEW_REMEDIATION_QUEUE", "owner": "AGT-038", "selected_mix": None}
    if bool(signal.get("ctr_drop_only", False)):
        return {"queue": "CREATIVE_FATIGUE_QUEUE", "owner": "AGT-030", "selected_mix": "CONTENT_REFRESH_ONLY"}

    viable = [
        c for c in mix_candidates
        if float(c["post_promo_margin"]) >= min_net_margin
    ]
    viable.sort(key=lambda x: (-float(x["incremental_profit"]), str(x["mix_id"])))
    best = viable[0]["mix_id"] if viable else "HOLD_BASE_PRICE_FIX_LANDING"
    return {"queue": "PROMO_CONTENT_MIX_QUEUE", "owner": "MGT-002", "selected_mix": best}


if __name__ == "__main__":
    combos = [
        {"mix_id": "DEEP_COUPON_30", "post_promo_margin": 0.11, "incremental_profit": 5000.0},
        {"mix_id": "UGC_DEMO_PLUS_BUNDLE_10", "post_promo_margin": 0.24, "incremental_profit": 4200.0},
    ]
    r_stock = dispatch_anomaly_and_optimize_mix({"in_stock_healthy": False}, combos)
    assert r_stock["queue"] == "SUPPLY_FULFILLMENT_QUEUE" and r_stock["selected_mix"] is None

    r_mix = dispatch_anomaly_and_optimize_mix({"in_stock_healthy": True, "top_negative_review_spike": False, "ctr_drop_only": False}, combos)
    assert r_mix["selected_mix"] == "UGC_DEMO_PLUS_BUNDLE_10"
    print(f"[✓] 增长异常队列分派与促销内容组合测试通过: stock_q={r_stock['queue']} best_mix={r_mix['selected_mix']}")
```

## ④ 技能关联

- **渠道组合执行**：[Skill-Amazon-Channel-Action-Portfolio-Review](../25-搜索流量工程/Skill-Amazon-Channel-Action-Portfolio-Review.md)
- **经验沉淀闭环**：[Skill-Experience-Candidate-Evidence-Promotion](../08-知识图谱/Skill-Experience-Candidate-Evidence-Promotion.md)

## ⑤ 商业价值评估

- **防止“错把断码和差评当转化低去发券”的双重亏损**：先分清异常队列类型再动预算。
- **守住促销折后净毛利红线**：杜绝多层折扣叠加击穿成本底线。
