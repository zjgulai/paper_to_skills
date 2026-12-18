---
doc_type: skill-card
module: 23-运营财务
topic: 促销结算对账差异分析与规则下沉审定
title: Skill-Settlement-Reconciliation-Rule-Sink-Audit
domain: 23-运营财务
expert_seats: ["MGT-002", "MGT-003"]
tags: [settlement-reconciliation, variance-attribution, rule-sink, c-007, c-008, mgt-002, mgt-003]
source: arxiv:2610.14470
created: 2026-12-02
roadmap_phase: phase4
---

# 促销结算对账差异归因与规则下沉审定（Settlement Reconciliation & Rule-Sink Audit）

> **归属数字专家**：`MGT-002`（地利 · 首席增长官） / `MGT-003`（人和 · 首席治理官） | **画布定位**：`C-007 / C-008` 原始单据依据 · 结算与对账差异分析、规则下沉判定

## ① 算法原理

增长侧跑通一套高转化打法后，往往急于将其固化为自动化“下沉规则（Rule Sink）”交由一线席位批量执行；但若未经 **结算回款对账闭环核验**，常出现“前端订单报表看着赚钱，30 天结算单下来发现折扣叠加漏扣、平台佣金档位跳升或拒付退单导致实际实收大幅缩水”。

参考流式财务对账时序正确性契约（`arXiv:2610.14470`）与多单据对账基准 **FinBalance**（`arXiv:2606.15949`），本 Skill 打通 `MGT-003`（结算对账差异分析）与 `MGT-002`（规则下沉判定）：
1. **时序窗口分离真假差异（True Break vs In-Flight Lag）**：严格区分“跨账期在途未结算单（Timing Lag）”与“真实费率/叠加券穿透差异（Real Fee/Stacking Leakage）”，全部锚定 `C-007/C-008` 原始结算回单。
2. **规则下沉双硬门禁（Rule-Sink Gate）**：一条增长试验策略只有在（a）已完成至少一个完整结算回款周期对账、且真实净结算差异率 $|\delta_{\text{real}}| \le 1\%$，（b）异常触发边界清晰无需每次高管特批时，才获准 `APPROVE_RULE_SINK_TO_SOP` 下沉为日常标准规则。

## ② 母婴出海应用场景

1. **大促 Coupon 与会员码折上折穿仓排查**：核对 Shopify/Amazon 结算明细单与活动预算表，精准定位因未设互斥标识导致的超额折扣漏损，阻断带病促销模板下沉。
2. **达人联盟阶梯佣金跨月退货扣回对账**：区分正常账期延迟与已退货订单未冲抵佣金的真实资金流失。
3. **成熟调价与补货规则向一线数字专家下沉审定**：经财务实收对账闭环确认无隐性费用偏差后，正式将策略下沉为 `AGT-026 / AGT-016` 可自主运行的常态规则。

## ③ 代码模板

```python
from typing import Dict, List


def reconcile_and_judge_rule_sink(
    rule_candidate_id: str,
    orders: List[Dict[str, object]],
    max_real_variance_pct: float = 0.01,
    min_settled_orders: int = 3,
) -> Dict[str, object]:
    """区分在途结算时延与真实资金差异，并判定增长策略是否允许下沉为常态规则."""
    settled = [o for o in orders if bool(o.get("bank_settled"))]
    in_flight = [o["order_id"] for o in orders if not bool(o.get("bank_settled"))]

    if len(settled) < min_settled_orders:
        return {
            "rule_candidate_id": rule_candidate_id,
            "real_variance_pct": None,
            "in_flight_count": len(in_flight),
            "decision": "HOLD_WAIT_SETTLEMENT_MATURITY",
        }

    expected_sum = sum(float(o["expected_net"]) for o in settled)
    actual_sum = sum(float(o["actual_payout"]) for o in settled)
    real_var_pct = round(abs(expected_sum - actual_sum) / max(expected_sum, 1e-6), 4)
    stacking_bugs = sorted(o["order_id"] for o in settled if bool(o.get("unintended_promo_stack")))

    can_sink = (real_var_pct <= max_real_variance_pct) and (not stacking_bugs)
    return {
        "rule_candidate_id": rule_candidate_id,
        "real_variance_pct": real_var_pct,
        "in_flight_count": len(in_flight),
        "stacking_bugs": stacking_bugs,
        "decision": "APPROVE_RULE_SINK_TO_SOP" if can_sink else "BLOCK_SINK_FIX_FEE_LEAKAGE",
    }


if __name__ == "__main__":
    clean_orders = [
        {"order_id": "O-1", "expected_net": 40.0, "actual_payout": 39.9, "bank_settled": True, "unintended_promo_stack": False},
        {"order_id": "O-2", "expected_net": 40.0, "actual_payout": 40.0, "bank_settled": True, "unintended_promo_stack": False},
        {"order_id": "O-3", "expected_net": 40.0, "actual_payout": 39.8, "bank_settled": True, "unintended_promo_stack": False},
        {"order_id": "O-4", "expected_net": 40.0, "actual_payout": 0.0, "bank_settled": False, "unintended_promo_stack": False},
    ]
    ok = reconcile_and_judge_rule_sink("RULE-BUNDLE-10", clean_orders)
    assert ok["decision"] == "APPROVE_RULE_SINK_TO_SOP" and ok["in_flight_count"] == 1

    leak_orders = clean_orders[:2] + [
        {"order_id": "O-5", "expected_net": 40.0, "actual_payout": 28.0, "bank_settled": True, "unintended_promo_stack": True}
    ]
    bad = reconcile_and_judge_rule_sink("RULE-LEAKY-COUPON", leak_orders)
    assert bad["decision"] == "BLOCK_SINK_FIX_FEE_LEAKAGE"
    assert bad["stacking_bugs"] == ["O-5"]
    print(f"[✓] 促销结算对账差异与规则下沉审定测试通过: ok={ok['real_variance_pct']} bad={bad['stacking_bugs']}")
```

## ④ 技能关联

- **经验候选前置池**：[Skill-Experience-Candidate-Evidence-Promotion](../08-知识图谱/Skill-Experience-Candidate-Evidence-Promotion.md)
- **单位经济统一口径**：[Skill-Amazon-Channel-Unit-Economics-Diagnostic](../25-搜索流量工程/Skill-Amazon-Channel-Unit-Economics-Diagnostic.md)

## ⑤ 商业价值评估

- **防止“带漏损规则自动化放大”**：未经银行实收对账闭环核验的打法一律不得下沉为自动规则。
- **减少在途账期导致的误报警**：清晰剥离跨期结算时延与真金白银差错。
