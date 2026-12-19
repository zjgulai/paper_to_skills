---
title: B2B Dunning Sequence Escalation Cadence — B2B 逾期应收分层催收节奏与升级
doc_type: knowledge
module: 23-运营财务
topic: b2b-dunning-sequence-escalation-cadence
status: stable
created: 2026-12-01
updated: 2026-12-01
owner: self
source: arxiv:2610.38084
roadmap_phase: phase4
expert_seats:
  - AGT-040
expert_seats_source: "biz_map.role_fallback_agt（Round 39 派生：role_basis=confirmed 且 role_node 非 UNMAPPED；显式 expert_seats 优先，本批不覆盖）"
---

# Skill Card: B2B Dunning Sequence Escalation Cadence — B2B 分层催收节奏状态机

> **论文**：CADENCE: Calendar-Aware Distributional Event Network for Cash-Flow Estimation (2026) & MADeN (arXiv:2502.18228)
> **arXiv**：2610.38084 | **桥梁**: 23-运营财务 ↔ 19-风控反欺诈 ↔ 17-价格优化 | **类型**: 催收状态机与现金流
> **核心价值**：建立分客户信用等级与逾期天数的状态机催收节奏（到期前提醒 → T+1 温和触达 → T+8 客户经理电话核实 → T+22 冻结新单并转法务函），并先排除“已付款但未核销”的误催单，补厚 `TP-02` 并支撑 `AGT-040`（清账）。

---

## ① 算法原理

### 核心思想

盲目对所有逾期客户发强硬催款函会伤及优质大客户关系，而人工想起来才催又会让坏账拖过黄金追讨期：

```
前置防误催门禁:
  若 存在未核销的同金额近期银行流水 (Unmatched_Remittance_Flag) → 挂起催收，先做人工认领

四阶催收状态机 (按 Days_Past_Due 与 Risk_Tier 路由):
  - T-5..T0:    PRE_DUE_STATEMENT (附账单自动提醒)
  - T+1..T+7:   SOFT_EMAIL_TOUCH  (温和提醒，排除行政漏付)
  - T+8..T+21:  AM_CALL_ESCALATION (客户经理/AR 专员电话确认付款日)
  - T+22+:      HOLD_SHIPMENT_LEGAL_L4 (建议暂停发货并转 L4 财务法务升级)
```

---

## ② 母婴出海应用场景

### 场景：海外商超与区域代理商月度应收账款自动分级催收（`TP-02`）

**业务痛点**：B2B 客户分布在美欧不同时区，财务常在客户其实已经汇款（只是水单没写发票号）时误发强硬催款信，或者对高风险客户拖到逾期 45 天才停发新货。

### 3+50 岗位职责边界与不越权红线

- **主责岗位**：`AGT-040`（清账 · 企业应收信用催收与坏账管理），协同 `AGT-025`（联商，客户关系）。
- **不越权红线（L4 人工门控）**：**正式暂停供货、发送律师函、委托第三方催收机构或坏账核销，必须由 L4 财务与法务负责人审批批准**。

---

## ③ 代码模板

```python
"""
B2B Dunning Sequence Escalation Cadence
带未核销回款防误催门禁的 B2B 四阶应收催收状态机
"""
from dataclasses import dataclass
from typing import Dict


@dataclass(frozen=True)
class ArDunningCase:
    invoice_id: str
    days_past_due: int
    amount_usd: float
    has_unmatched_remittance: bool
    risk_tier: str  # "LOW" | "HIGH"


def route_dunning_stage(c: ArDunningCase) -> Dict[str, object]:
    if c.has_unmatched_remittance:
        return {"invoice_id": c.invoice_id, "stage": "PAUSED_RECONCILE_REMITTANCE_FIRST"}
    # 高风险客户加速进入升级节奏
    eff_dpd = c.days_past_due + (5 if c.risk_tier == "HIGH" else 0)
    if eff_dpd <= 0:
        stage = "PRE_DUE_STATEMENT"
    elif eff_dpd <= 7:
        stage = "SOFT_EMAIL_TOUCH"
    elif eff_dpd <= 21:
        stage = "AM_CALL_ESCALATION"
    else:
        stage = "ESCALATE_L4_HOLD_SHIPMENT_OR_LEGAL"
    return {"invoice_id": c.invoice_id, "effective_dpd": eff_dpd, "stage": stage}


def run_demo():
    cases = [
        ArDunningCase("INV-1", days_past_due=10, amount_usd=15000, has_unmatched_remittance=True, risk_tier="LOW"),
        ArDunningCase("INV-2", days_past_due=4, amount_usd=8000, has_unmatched_remittance=False, risk_tier="LOW"),
        ArDunningCase("INV-3", days_past_due=18, amount_usd=32000, has_unmatched_remittance=False, risk_tier="HIGH"),
    ]
    print("B2B Dunning Sequence Escalation Cadence — 催收状态机")
    res = [route_dunning_stage(x) for x in cases]
    for r in res:
        print(f"  -> {r}")
    assert res[0]["stage"] == "PAUSED_RECONCILE_REMITTANCE_FIRST"
    assert res[1]["stage"] == "SOFT_EMAIL_TOUCH"
    assert res[2]["stage"] == "ESCALATE_L4_HOLD_SHIPMENT_OR_LEGAL"
    print("[✓] B2B Dunning Sequence Escalation Cadence 测试通过")


if __name__ == "__main__":
    run_demo()
```

---

## ④ 技能关联

- **上游授信**：[[Skill-B2B-Credit-Limit-Dynamic-Adjustment]]（提供动态信用风险分层）
- **协同岗位**：`AGT-040`（清账）↔ `AGT-025`（联商，商务沟通衔接）
- **延伸参考**：[[Skill-Accounts-Receivable-Intelligence]]（单笔发票逾期天数预测）

---

## ⑤ 商业价值评估

- **适用优先级**：将 `TP-02` 提升至 4 卡，形成“授信评估 → 逾期预测 → 标准化分层催收”闭环。
- **预期价值**：先拦截未核销回款误催，再对高风险逾期单提速升级，缩短 DSO（应收账款周转天数）。
- **实施难度**：⭐⭐☆☆☆（对接 ERP 应收账龄与银行认领状态即可运行）。
