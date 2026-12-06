---
title: Two-Ledger Agentic Cost Reconciliation — 双账本交易粒度 AI 成本核算
doc_type: knowledge
module: 21-合规决策
topic: two-ledger-cost-reconciliation
status: stable
created: 2026-12-05
updated: 2026-12-05
owner: self
source: arxiv:2611.06989
roadmap_phase: phase4
expert_seats:
  - AGT-040
  - AGT-041
---

# Skill Card: Two-Ledger Cost Reconciliation — 双账本 AI 成本归因与对账

> **论文**：The Two-Ledger Model: Transaction-Grain Cost Accounting for Multi-Agent AI Systems (2026)
> **arXiv**：2611.06989 | **画布机制**: `C-026 产品验证` | **席位**: `AGT-040`, `AGT-041`
> **反直觉来源**：期末对账的未解释残差不是噪声而是情报——它就是影子 AI 的显影液，还能标记厂商账单错误；即使 trace 传播降到零，分层关联脊柱仍保持 99% 以上成本覆盖率。
> **业务桥**：母婴出海 AI 账单数万刀/月但答不出单笔交易 AI 成本；无业务键调用计入影子并月度公示。

---

## ① 算法原理

### 核心思想

企业通过多 agent AI 系统跑业务交易，但财务只拿到**结算粒度**的 AI 成本（按 SKU 和账期聚合的账单）——「这个订单/理赔/案件的 AI 成本是多少」从账单数据根本答不出，因为云厂商从未见过企业的交易边界。这就是**粒度错配**问题。Two-Ledger Model 提出双账本架构：结算账本（FOCUS 规范的账单数据）+归因账本（基于 OpenTelemetry GenAI telemetry 的调用粒度使用记录），通过分层关联脊柱（trace context/A2A/MCP 元数据/业务键关联/概率匹配）把每条记录分配到业务交易，版本化费率卡近实时定价，期末对账把两账本与发票对齐——**未解释残差即影子 AI**。

### 关键机制

- **关联脊柱降层容错**：trace 传播逐级降级为概率匹配，真值仿真显示即使 trace propagation 降到零，成本覆盖率仍保持 **99% 以上**。
- **对账残差即情报**：期末两账本差异不是噪声——能恢复植入的未计量花费（误差 **0.24 个百分点**内）并标记厂商账单错误。
- **mid-flight gating**：交易途中成本闸门把 p99 交易成本砍掉最高 **61%**，误暂停率仅 2-4%。

---

## ② 母婴出海应用案例

**GMV 结算与平台财务席（AGT-040）+ 经营财务席（AGT-041）的 AI 成本入账困境**：母婴出海客服 agent、listinging 生成 agent、广告投放 agent 每月 API 账单数万美元，但财务只能回答「AI 总花费多少」，回答不了「黑五那批客服工单的 AI 成本多少」「这个新品 listing 的生成成本占毛利多少」。双账本落地：所有 agent 调用埋 OpenTelemetry 业务键（订单号/SKU/工单号），归因账本实时定价，月末与厂商账单对账。席位红线：**无业务键的调用一律计入影子 AI 残差并月度公示**——不允许「忘了埋点」成为成本黑洞的合法借口；mid-flight 成本闸门的阈值由财务席设定而非技术席，单笔交易 AI 成本超阈值即暂停转人工。

---

## ③ 代码模板

```python
"""Two-Ledger 双账本对账：归因覆盖率、残差即影子 AI、mid-flight 闸门"""

def attribute_cost(invocations: list, rate_card: dict) -> list:
    """归因账本：每条调用按业务键+费率卡定价；无业务键标影子"""
    ledger = []
    for inv in invocations:
        cost = inv["tokens"] * rate_card[inv["model"]]
        ledger.append({**inv, "cost": round(cost, 4),
                       "shadow": inv.get("biz_key") is None})
    return ledger

def reconcile(attributed: list, settlement_bill: float) -> dict:
    """期末对账：残差=账单-归因总额，残差即影子 AI/账单错误"""
    total = sum(a["cost"] for a in attributed)
    residual = round(settlement_bill - total, 2)
    shadow = round(sum(a["cost"] for a in attributed if a["shadow"]), 2)
    return {"attributed_total": round(total, 2), "residual": residual,
            "shadow_cost": shadow,
            "verdict": "ok" if abs(residual) < settlement_bill * 0.01 else "investigate"}

def mid_flight_gate(txn_cost_so_far: float, threshold: float) -> dict:
    if txn_cost_so_far > threshold:
        return {"action": "pause-to-human", "reason": "单笔交易 AI 成本超财务阈值"}
    return {"action": "continue"}

rate = {"claude-opus": 0.00003, "gpt-mini": 0.000001}
invs = [
    {"model": "claude-opus", "tokens": 5000, "biz_key": "order-1042"},
    {"model": "gpt-mini", "tokens": 80000, "biz_key": "ticket-2077"},
    {"model": "claude-opus", "tokens": 3000, "biz_key": None},   # 影子 AI
]
led = attribute_cost(invs, rate)
rec = reconcile(led, 0.32)
assert rec["shadow_cost"] > 0, "无业务键调用必须计入影子"
assert rec["verdict"] in ("ok", "investigate")

# 覆盖性：业务键缺失率与残差透明度的关系——残差使影子可见而非消失
assert abs(rec["residual"] - (0.32 - rec["attributed_total"])) < 0.001

g1 = mid_flight_gate(0.45, 0.50)
g2 = mid_flight_gate(0.62, 0.50)
assert g1["action"] == "continue" and g2["action"] == "pause-to-human"
print(f"[✓] 双账本对账：归因 {rec['attributed_total']} vs 账单 0.32，"
      f"残差 {rec['residual']}（影子 {rec['shadow_cost']} 已透明化），闸门生效")
```

---

## ④ 技能关联

- 治理互补：[Skill-Agent-Cost-Optimization-Budget-Control](../16-智能体工程/Skill-Agent-Cost-Optimization-Budget-Control.md)——成本优化是节流，本卡是入账与归因
- 数据上游：[Skill-Agent-Observability-Tracing](../16-智能体工程/Skill-Agent-Observability-Tracing.md)——OpenTelemetry 埋点是归因账本数据源
- 下游：[Skill-Enterprise-Analytics-Asset-Flywheel](../09-DataAgent-LLM/Skill-Enterprise-Analytics-Asset-Flywheel.md)——单位经济模型入经营分析资产

---

## ⑤ 商业价值评估

| 维度 | 评估 |
|---|---|
| 落地难度 | 中——埋点改造是主要成本，账本逻辑工程简单 |
| 效果杠杆 | 高——p99 交易成本 -61% 直接可兑现；影子 AI 透明化防止成本失控 |
| 风险点 | trace  propagation 断裂时的概率匹配误判；费率卡版本漂移 |
| 母婴适配 | 多 agent 渗透客服/内容/投放三线后，AI 成本归因是月度经营会的必答题 |

