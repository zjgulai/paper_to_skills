---
title: B2B Tiered Contract Quote Optimization — 企业批发阶梯报价与信用约束优化
doc_type: knowledge
module: 17-价格优化
topic: b2b-tiered-contract-quote-optimization
status: stable
created: 2026-12-01
updated: 2026-12-01
owner: self
source: arxiv:2410.14839
roadmap_phase: phase4
expert_seats:
  - AGT-025
expert_seats_source: "biz_map.role_fallback_agt（Round 39 派生：role_basis=confirmed 且 role_node 非 UNMAPPED；显式 expert_seats 优先，本批不覆盖）"
---

# Skill Card: B2B Tiered Contract Quote Optimization — B2B 阶梯合同报价优化

> **论文**：Multi-Task Dynamic Pricing in Credit Market with Contextual Information (2024)
> **arXiv**：2410.14839 | **桥梁**: 17-价格优化 ↔ 23-运营财务 ↔ 19-风控反欺诈 | **类型**: 联合定价与信用约束
> **核心价值**：将 B2B 批发分销报价、阶梯起订量（MOQ）折扣与买方账期信用风险联合建模，最大化风险调整后的预期口袋毛利（Pocket Margin），支撑 `AGT-025`（联商）完成 Quote-to-Order 报价决策。

---

## ① 算法原理

### 核心思想

B2B 批发（如线下母婴连锁店、区域代理商）不是单一标品一口价，而是**报价折扣 × 账期天数 × 成单概率 × 违约风险**的多任务耦合问题：

```
联合优化目标（风险调整口袋毛利）:
  max_{d, terms}  P_win(d, terms | x) * [ Q * (P_list*(1-d) - C_unit) - EL(Q, P_list*(1-d), terms, risk_score) - Cost_capital(terms) ]

约束条件:
  1. 阶梯单调性 (Spread Monotonicity): 更高 MOQ 档位单价 <= 低档位单价
  2. 口袋毛利底线: 风险调整净利率 >= Floor_Margin
  3. 信用额度上限: Q * P_quoted <= Credit_Limit(buyer)
```

---

## ② 母婴出海应用场景

### 场景：海外区域母婴经销商 RFQ 阶梯报价与账期权衡（`CO-08`）

**业务痛点**：`AGT-025`（联商）对接海外商超与区域批发商时，销售常为冲单盲目给出 15% 折扣 + Net-60 账期，导致资金占用成本与坏账预期吞噬全部毛利；若统一不给账期又会丢掉优质大客户。

### 3+50 岗位职责边界与不越权红线

- **主责岗位**：`AGT-025`（联商 · 零售渠道与 B2B 拓展），直接支撑 `SKILL-AGT-025-02`（渠道方案）与 `SKILL-AGT-025-03`（商务交付协调）。
- **协同边界**：买方历史回款与信用评分由 `AGT-040`（清账）提供；报价区间返回给商务谈判执行。
- **不越权红线（L4 人工门控）**：**超出标准折扣底线、或突破客户既定授信额度的长账期特批报价，必须触发 L4 财务/风控负责人人工审批**，模型不得自动签发越权合同条款。

---

## ③ 代码模板

```python
"""
B2B Tiered Contract Quote Optimization
联合赢单率、资金成本与信用预期损失的 B2B 阶梯报价优化
"""
import math
from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class BuyerRFQ:
    buyer_id: str
    qty: int
    list_price: float
    unit_cost: float
    pd_30d: float        # 30天基础违约概率
    credit_limit: float  # 核定授信上限 ($)
    annual_wacc: float = 0.08


def win_probability(discount: float, terms_days: int) -> float:
    # 折扣越大、账期越长，赢单概率越高
    logit = -0.8 + 12.0 * discount + 0.015 * terms_days
    return 1.0 / (1.0 + math.exp(-logit))


def optimize_b2b_quote(rfq: BuyerRFQ, min_pocket_margin: float = 0.14) -> Dict[str, object]:
    best = None
    for d in [0.04, 0.08, 0.12, 0.16]:
        for terms in [0, 30, 60]:
            quoted_price = rfq.list_price * (1.0 - d)
            order_value = rfq.qty * quoted_price
            if terms > 0 and order_value > rfq.credit_limit:
                continue  # 超过授信上限的账期方案直接过滤
            gross_margin = rfq.qty * (quoted_price - rfq.unit_cost)
            capital_cost = order_value * rfq.annual_wacc * (terms / 365.0)
            # 账期越长，违约暴露随时间放大
            eff_pd = min(0.5, rfq.pd_30d * (terms / 30.0)) if terms > 0 else 0.0
            expected_credit_loss = order_value * eff_pd * 0.6  # LGD=60%
            pocket_profit = gross_margin - capital_cost - expected_credit_loss
            pocket_rate = pocket_profit / order_value if order_value > 0 else 0.0
            if pocket_rate < min_pocket_margin:
                continue
            p_win = win_probability(d, terms)
            ev = p_win * pocket_profit
            if best is None or ev > best["expected_value"]:
                best = {
                    "discount": d,
                    "terms_days": terms,
                    "quoted_price": round(quoted_price, 2),
                    "win_prob": round(p_win, 3),
                    "pocket_margin_rate": round(pocket_rate, 4),
                    "expected_value": round(ev, 2),
                }
    return best or {"status": "ESCALATE_L4_APPROVAL", "reason": "No feasible quote meets margin/credit floor"}


def run_demo():
    buyers = [
        BuyerRFQ("B2B-TierA-连锁", qty=1200, list_price=28.0, unit_cost=17.5, pd_30d=0.015, credit_limit=45000.0),
        BuyerRFQ("B2B-Risk-新分销商", qty=800, list_price=28.0, unit_cost=17.5, pd_30d=0.090, credit_limit=12000.0),
    ]
    print("B2B Tiered Contract Quote Optimization — 报价与账期联合优化")
    for b in buyers:
        res = optimize_b2b_quote(b)
        print(f"  [{b.buyer_id}] -> {res}")
        assert "expected_value" in res
    print("[✓] B2B Tiered Contract Quote Optimization 测试通过")


if __name__ == "__main__":
    run_demo()
```

---

## ④ 技能关联

- **协同风控**：[[Skill-Accounts-Receivable-Intelligence]]（提供买方历史回款逾期概率与授信建议）
- **协同岗位**：`AGT-025`（联商，生成 RFQ 方案）↔ `AGT-040`（清账，提供授信上限与资金成本口径）
- **延伸参考**：[[Skill-Pricing-Causal-Identification]]（历史价格弹性校准）

---

## ⑤ 商业价值评估

- **适用优先级**：`CO-08` 零主卡硬缺口首卡，补全 `AGT-025` B2B 报价核心能力。
- **预期价值**：将销售盲目让利转化为“赢单率 × 风险调整口袋毛利”量化权衡，防止高风险长账期吞噬批发利润。
- **实施难度**：⭐⭐⭐☆☆（需与财务应收台账打通客户违约率与授信额度字段）。
