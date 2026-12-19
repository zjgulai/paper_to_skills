---
title: B2B Credit Limit Dynamic Adjustment — 企业客户动态授信调整与预期坏账拨备
doc_type: knowledge
module: 19-风控反欺诈
topic: b2b-credit-limit-dynamic-adjustment
status: stable
created: 2026-12-01
updated: 2026-12-01
owner: self
source: arxiv:2010.08930
roadmap_phase: phase4
expert_seats:
  - AGT-040
expert_seats_source: "biz_map.role_fallback_agt（Round 39 派生：role_basis=confirmed 且 role_node 非 UNMAPPED；显式 expert_seats 优先，本批不覆盖）"
---

# Skill Card: B2B Credit Limit Dynamic Adjustment — B2B 动态授信与坏账拨备

> **论文**：Dynamic Ensemble Learning for Credit Scoring: A Comparative Study (2020)
> **arXiv**：2010.08930 | **桥梁**: 19-风控反欺诈 ↔ 23-运营财务 ↔ 17-价格优化 | **类型**: 动态信用评分与拨备
> **核心价值**：基于动态集成信用评分与账龄迁徙矩阵，定期重估 B2B 批发客户的动态授信上限并计提预期信用损失（ECL）坏账拨备，补厚 `TP-02`。

---

## ① 算法原理

### 核心思想

静态授信“年初批一次管全年”极易在客户经营恶化时爆雷。**动态授信调整**按月/按订单周期滚动更新：

```
动态特征: 近 90 天回款准时率、授信使用率、账龄逾期天数恶化斜率
        ↓
动态违约概率 PD_t → 预期信用损失 ECL = EAD * PD_t * LGD
        ↓
规则护栏:
  - PD_t 恶化跨过红线 → 自动输出“冻结新增赊销 / 建议下调额度”
  - PD_t 持续优良且使用率 > 80% → 输出“建议提额候选”（须 L4 审批）
```

---

## ② 母婴出海应用场景

### 场景：海外 B2B 分销商季度授信重审与坏账拨备计提（`TP-02`）

**业务痛点**：某欧洲母婴分销商上半年回款良好、授信 \$50,000，但 Q3 起连续两笔延迟 20 天以上。若不及时收紧授信并计提坏账拨备，Q4 旺季继续赊销将放大坏账敞口。

### 3+50 岗位职责边界与不越权红线

- **主责岗位**：`AGT-040`（清账 · 应收信用与坏账管理），协同 `AGT-025`（联商 · B2B 销售）。
- **不越权红线（L4 人工门控）**：**任何授信额度上调或应收坏账核销必须由 L4 财务/风控负责人审批批准**；模型仅可自动发出风险冻结预警与额度调整建议。

---

## ③ 代码模板

```python
"""
B2B Credit Limit Dynamic Adjustment
动态信用评分驱动的授信调整建议与预期信用损失 (ECL) 拨备计算
"""
from dataclasses import dataclass
from typing import Dict


@dataclass(frozen=True)
class B2BCreditAccount:
    buyer_id: str
    current_limit: float
    outstanding_ar: float
    on_time_rate_90d: float
    max_past_due_days: int
    lgd: float = 0.60


def review_credit_limit(acc: B2BCreditAccount) -> Dict[str, object]:
    # 简化的动态违约概率估计
    pd = 0.02 + max(0.0, 0.90 - acc.on_time_rate_90d) * 0.4 + min(0.30, acc.max_past_due_days * 0.008)
    pd = min(0.90, pd)
    ecl = acc.outstanding_ar * pd * acc.lgd
    util = acc.outstanding_ar / acc.current_limit if acc.current_limit > 0 else 0.0

    if acc.max_past_due_days >= 15 or pd >= 0.20:
        decision = "FREEZE_CREDIT_PROPOSE_CUT"
        suggested_limit = round(acc.current_limit * 0.5, 2)
    elif acc.on_time_rate_90d >= 0.95 and util >= 0.75:
        decision = "PROPOSE_LIMIT_INCREASE_L4"
        suggested_limit = round(acc.current_limit * 1.25, 2)
    else:
        decision = "KEEP_CURRENT_LIMIT"
        suggested_limit = acc.current_limit

    return {
        "buyer_id": acc.buyer_id,
        "pd": round(pd, 3),
        "ecl_provision_usd": round(ecl, 2),
        "decision": decision,
        "suggested_limit": suggested_limit,
    }


def run_demo():
    accounts = [
        B2BCreditAccount("B2B-EU-01", current_limit=50000, outstanding_ar=42000, on_time_rate_90d=0.65, max_past_due_days=22),
        B2BCreditAccount("B2B-US-02", current_limit=30000, outstanding_ar=25000, on_time_rate_90d=0.98, max_past_due_days=0),
    ]
    print("B2B Credit Limit Dynamic Adjustment — 动态授信与拨备")
    r1 = review_credit_limit(accounts[0])
    r2 = review_credit_limit(accounts[1])
    print(f"  -> {r1}")
    print(f"  -> {r2}")
    assert r1["decision"] == "FREEZE_CREDIT_PROPOSE_CUT"
    assert r2["decision"] == "PROPOSE_LIMIT_INCREASE_L4"
    print("[✓] B2B Credit Limit Dynamic Adjustment 测试通过")


if __name__ == "__main__":
    run_demo()
```

---

## ④ 技能关联

- **协同风控**：[[Skill-Accounts-Receivable-Intelligence]]（单笔发票逾期预测）
- **协同岗位**：`AGT-040`（清账，授信与拨备）↔ `AGT-025`（联商，B2B 报价授信约束）
- **下游联动**：[[Skill-B2B-Tiered-Contract-Quote-Optimization]]（实时读取最新可用授信额度）

---

## ⑤ 商业价值评估

- **适用优先级**：补厚 `TP-02`（企业应收信用与坏账管理），与 `CO-08` B2B 报价形成闭环。
- **预期价值**：提前在客户回款恶化初期收缩风险敞口，并按月提供可审计的坏账拨备依据。
- **实施难度**：⭐⭐☆☆☆（基于应收账龄表与历史回款记录即可运行）。
