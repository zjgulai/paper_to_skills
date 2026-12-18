---
doc_type: skill-card
module: 06-增长模型
topic: 战略停止评估与沉没成本止损
title: Skill-Strategic-Stop-Kill-Decision-Criteria
domain: 06-增长模型
expert_seats: ["MGT-001"]
tags: [stop-loss, project-termination, escalation-of-commitment, portfolio, mgt-001]
source: literature-review
created: 2026-12-02
roadmap_phase: phase4
---

# 战略停止评估与沉没成本止损门禁（Strategic Stop & Kill-Criteria Gate）

> **归属数字专家**：`MGT-001`（天時 · 首席执行官） | **画布定位**：`C-010` 经营治理 · 战略停止评估、沉没成本隔离与自涉争议回避

## ① 算法原理

在新品孵化与新市场扩张中，决策者极易陷入 **承诺升级偏差（Escalation of Commitment）**：因为已经投入模具费、认证费或首批备货，而在负向证据持续累积时仍不断追加预算。

本 Skill 将投资组合止损边界与前瞻性净现值（Forward-Looking NPV）结合，强制把 **已发生沉没成本（Sunk Cost）** 从继续投资决策中剔除：
1. **前瞻增量净现值**：仅评估从当前时点 $t$ 起仍需追加的成本 $C_{\text{rem}}$ 与预期未来自由现金流 $\text{PV}_{\text{rem}}$：
   $$\text{NPV}_{\text{fwd}} = P_{\text{success}} \cdot \text{PV}_{\text{rem}} - C_{\text{rem}}$$
2. **双触发止损线（Hard Kill Triggers）**：若连续 $K$ 个评审周期关键领先指标恶化，或现金消耗占可用战略预算比超过上限 $\tau_{\text{burn}}$，即便主观仍有期望，也强制触发 `KILL_PROJECT` 或 `FREEZE_REALLOCATE`。
3. **自涉回避校验**：若提案方与最终止损签批方为同一利益主体，自动标记 `REQUIRES_INDEPENDENT_BOARD_SIGN_OFF`。

## ② 母婴出海应用场景

1. **低动销新品线果断止损**：当某款高客单智能婴儿床在 2 个季度试销后复购与退货指标持续劣于止损线，强制剔除已付开模沉没成本，把现金重新分配给高动销喂养电器。
2. **新站点试水窗口期退出机制**：欧洲小语种站若连续 3 个月获客成本高于首单毛利且无改善斜率，按预设 Kill Criteria 冻结增量广告投放。
3. **防止研发负责人自证继续立项**：在阶段停止评审中强制剥离原立项发起人的最终拍板权，避免情绪化追加预算。

## ③ 代码模板

```python
from typing import Dict, List


def evaluate_strategic_stop(
    initiative_id: str,
    proposer_id: str,
    approver_id: str,
    sunk_cost: float,
    remaining_cost: float,
    expected_future_pv: float,
    p_success: float,
    consecutive_miss_cycles: int,
    max_miss_cycles: int = 2,
) -> Dict[str, object]:
    """剔除沉没成本，执行战略停止评估与自涉回避检查."""
    del sunk_cost  # 沉没成本不参与前瞻止损决策
    forward_npv = round(p_success * expected_future_pv - remaining_cost, 2)
    self_dealing_conflict = proposer_id == approver_id

    reasons: List[str] = []
    if forward_npv <= 0:
        reasons.append("NEGATIVE_FORWARD_NPV")
    if consecutive_miss_cycles >= max_miss_cycles:
        reasons.append("MISS_STREAK_TRIGGERED")

    if self_dealing_conflict:
        decision = "RECUSE_AND_ESCALATE"
    elif reasons:
        decision = "KILL_AND_REALLOCATE"
    else:
        decision = "CONTINUE_WITH_CAP"

    return {
        "initiative_id": initiative_id,
        "forward_npv": forward_npv,
        "self_dealing_conflict": self_dealing_conflict,
        "reasons": sorted(reasons),
        "decision": decision,
    }


if __name__ == "__main__":
    kill = evaluate_strategic_stop(
        "INIT-CRIB-EU", proposer_id="MGT-002", approver_id="MGT-001",
        sunk_cost=120000.0, remaining_cost=80000.0, expected_future_pv=110000.0,
        p_success=0.55, consecutive_miss_cycles=2,
    )
    assert kill["decision"] == "KILL_AND_REALLOCATE"
    assert kill["forward_npv"] == -19500.0

    recuse = evaluate_strategic_stop(
        "INIT-AI-BOT", proposer_id="MGT-001", approver_id="MGT-001",
        sunk_cost=30000.0, remaining_cost=20000.0, expected_future_pv=90000.0,
        p_success=0.80, consecutive_miss_cycles=0,
    )
    assert recuse["decision"] == "RECUSE_AND_ESCALATE"
    print(f"[✓] 战略停止评估与止损门禁测试通过: kill_npv={kill['forward_npv']} recuse={recuse['decision']}")
```

## ④ 技能关联

- **前置立项**：[Skill-Product-Definition-Business-Case-Gate](Skill-Product-Definition-Business-Case-Gate.md)
- **治理节拍**：[Skill-Governance-Cadence-Constraint-Boundary-Engine](../21-合规决策/Skill-Governance-Cadence-Constraint-Boundary-Engine.md)

## ⑤ 商业价值评估

- **释放被低效项目锁死的现金流**：把沉没成本从决策公式中结构性剔除，避免“越亏越投”。
- **强化顶层治理独立性**：把“自涉争议识别与回避”落成硬规则，保障资源再分配公正性。
