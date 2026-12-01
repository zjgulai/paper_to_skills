---
title: Chargeback Dispute Evidence Scoring — 支付拒付胜率预测与申诉 ROI 门控
doc_type: knowledge
module: 19-风控反欺诈
topic: chargeback-dispute-evidence-scoring
status: stable
created: 2026-12-01
updated: 2026-12-01
owner: self
source: arxiv:2005.02488
roadmap_phase: phase4
---

# Skill Card: Chargeback Dispute Evidence Scoring — 支付拒付证据评分与申诉决策

> **论文**：Instance-Dependent Cost-Sensitive Learning for Detecting Transfer Fraud (2020)
> **arXiv**：2005.02488 | **桥梁**: 19-风控反欺诈 ↔ 23-运营财务 ↔ 18-物流履约 | **类型**: 成本敏感风控决策
> **核心价值**：针对跨境独立站/平台支付拒付（Chargeback），结合实例级代价敏感分类与证据完整度评分，计算单笔拒付申诉期望净收益（Expected Recovery Net of Fee），自动路由“高胜率组装证据申诉 / 低 ROI 止损放弃 / 高金额人工升级”，补厚 `OL-09`。

---

## ① 算法原理

### 核心思想

传统拒付处理要么“全量申诉”（小额低胜率单被收额外通道申诉费 \$15–\$25，反而亏更多），要么“全部认亏”。**实例级代价敏感学习（Instance-Dependent Cost-Sensitive Learning）**将每笔订单的争议金额 $A_i$、渠道申诉固定手续费 $C_{\text{fee}}$、人工证据整理成本 $C_{\text{ops}}$ 与证据完整度驱动的胜诉概率 $\hat{p}_i$ 联合计算期望净回收：

```
证据完整度特征:
  - 3DS/AVS/CVV 校验通过情况
  - 物流妥投签收轨迹 (POD) 与收货地址一致性
  - 售前/售后沟通确认记录

期望申诉净收益:
  EV_represent(i) = p_win(i) * A_i - C_fee - C_ops
  决策门控:
    EV_represent(i) > 0 且证据齐备 → ASSEMBLE_REPRESENTMENT (组装证据包申诉)
    A_i >= High_Value_Threshold 且证据残缺 → ESCALATE_L4_REVIEW (转人工/法务复核)
    否则 → ACCEPT_WRITE_OFF_PROPOSAL (建议止损并记录核销原因)
```

---

## ② 母婴出海应用场景

### 场景：独立站 Stripe/PayPal 支付拒付与资金恢复（`OL-09`）

**业务痛点**：独立站母婴大单（如婴儿推车、安全座椅 \$300–\$800）偶发“未授权交易”或“货不对板”拒付。若无胜率与 ROI 门控，客服与财务在缺乏妥投签收的订单上盲目申诉，既白付 \$15–\$25 拒付申诉费，又拉高商户拒付率指标。

### 3+50 岗位职责边界与不越权红线

- **主责岗位**：`AGT-040`（清账 · 结算对账与资金恢复），协同 `AGT-037`（客服证据调取）与 `AGT-045`（风控合规）。
- **不越权红线（L4 人工门控）**：**高金额拒付自动放弃申诉、或升级法务/发卡行仲裁，必须由 L4 风控/财务负责人审批确认**；本 Skill 仅按 `Dispute ID` 汇总证据与期望收益建议，不自动向支付网关提交放弃或大额核销指令。

---

## ③ 代码模板

```python
"""
Chargeback Dispute Evidence Scoring
基于实例级代价敏感期望收益的拒付申诉路由与证据包组装
"""
from dataclasses import dataclass
from typing import Dict


@dataclass(frozen=True)
class DisputeCase:
    dispute_id: str
    amount_usd: float
    reason_code: str      # "fraud" | "not_received" | "product_issue"
    has_3ds: bool
    has_pod_signature: bool
    has_customer_chat: bool
    dispute_fee_usd: float = 15.0
    ops_cost_usd: float = 8.0


def estimate_win_prob(c: DisputeCase) -> float:
    base = 0.20
    if c.reason_code == "fraud" and c.has_3ds:
        base += 0.45
    if c.reason_code == "not_received" and c.has_pod_signature:
        base += 0.52
    if c.has_pod_signature:
        base += 0.12
    if c.has_customer_chat:
        base += 0.10
    return min(0.95, base)


def score_dispute(c: DisputeCase, high_value_threshold: float = 250.0) -> Dict[str, object]:
    p_win = estimate_win_prob(c)
    ev_net = p_win * c.amount_usd - c.dispute_fee_usd - c.ops_cost_usd
    if ev_net > 10.0 and (c.has_pod_signature or c.has_3ds):
        action = "ASSEMBLE_REPRESENTMENT"
    elif c.amount_usd >= high_value_threshold:
        action = "ESCALATE_L4_REVIEW"
    else:
        action = "PROPOSE_ACCEPT_LOSS"
    return {
        "dispute_id": c.dispute_id,
        "win_prob": round(p_win, 3),
        "expected_net_recovery": round(ev_net, 2),
        "action": action,
    }


def run_demo():
    cases = [
        DisputeCase("DSP-01", amount_usd=420.0, reason_code="not_received", has_3ds=True, has_pod_signature=True, has_customer_chat=True),
        DisputeCase("DSP-02", amount_usd=35.0, reason_code="fraud", has_3ds=False, has_pod_signature=False, has_customer_chat=False),
        DisputeCase("DSP-03", amount_usd=580.0, reason_code="product_issue", has_3ds=False, has_pod_signature=False, has_customer_chat=True),
    ]
    print("Chargeback Dispute Evidence Scoring — 拒付申诉决策")
    res = [score_dispute(c) for c in cases]
    for r in res:
        print(f"  -> {r}")
    assert res[0]["action"] == "ASSEMBLE_REPRESENTMENT"
    assert res[1]["action"] == "PROPOSE_ACCEPT_LOSS"
    assert res[2]["action"] == "ESCALATE_L4_REVIEW"
    print("[✓] Chargeback Dispute Evidence Scoring 测试通过")


if __name__ == "__main__":
    run_demo()
```

---

## ④ 技能关联

- **上游风控**：[[Skill-Cross-Border-Payment-Fraud-Detection]]（事前拦截高风险欺诈订单）
- **协同岗位**：`AGT-040`（清账，资金恢复台账）↔ `AGT-037`（客服沟通证据）↔ `AGT-045`（高额争议合规复核）
- **下游财务**：[[Skill-Three-Way-Invoice-Settlement-Matching]]（回收资金与通道手续费净额入账核对）

---

## ⑤ 商业价值评估

- **适用优先级**：补厚 `OL-09`（原仅 1 卡），直接服务独立站高客单母婴拒付止损与资金回收。
- **预期价值**：避免低胜率小额单盲目申诉产生的通道手续费浪费，集中运营资源攻克高胜率/高金额证据包。
- **实施难度**：⭐⭐☆☆☆（对接支付网关 Dispute Webhook 与物流妥投状态即可运行）。
