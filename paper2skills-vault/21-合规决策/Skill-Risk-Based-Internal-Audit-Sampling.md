---
title: Risk-Based Internal Audit Sampling — 风险分层内控抽样审计与利益冲突检查
doc_type: knowledge
module: 21-合规决策
topic: risk-based-internal-audit-sampling
status: stable
created: 2026-12-01
updated: 2026-12-01
owner: self
source: arxiv:2607.13469
roadmap_phase: phase4
---

# Skill Card: Risk-Based Internal Audit Sampling — 风险分层内控抽样与利益冲突检查

> **论文**：Explainable Artificial Intelligence for Anomaly Detection in Banking Transactions: An Internal Audit Perspective (2026)
> **arXiv**：2607.13469 | **桥梁**: 21-合规决策 ↔ 23-运营财务 ↔ 19-风控反欺诈 | **类型**: 可解释审计与治理
> **核心价值**：将可解释异常评分与风险分层抽样（PPS / 概率按规模比例抽样）结合，并显式执行“审批人与执行人/受益方”利益冲突（Conflict of Interest）图校验，直接补齐 `AGT-005`（守衡）`SKILL-AGT-005-01/02/03`（含原 `gap` 项利益冲突检查）。

---

## ① 算法原理

### 核心思想

人工全量复核 AI 与业务流水不现实，而纯随机抽样会漏掉低频高损违规。**风险分层审计抽样**结合三层机制：

```
1. 可解释风险评分: 基于金额偏离、人工覆盖频次、临近阈值拆分（Splitting）计算 RiskScore
2. 分层抽样配额: 高风险层 100% 全检 + 中风险层按金额比例抽样 (PPS) + 低风险层随机基线抽样
3. 利益冲突隔离校验 (COI):
   若 (提交人 == 审批人) 或 (审批人 与 供应商/受益方 存在关联实体边) → 直接标红 CONFLICT_ALERT
```

---

## ② 母婴出海应用场景

### 场景：采购审批、B2B 折扣特批与 AI 调价流水独立内审（`CVS-05` / `AGT-005`）

**业务痛点**：`AGT-005`（守衡）在 3+50 盘点中 `SKILL-AGT-005-03`（利益冲突检查）长期处于 `gap` 状态。当采购、定价或财务出现拆分避审（如把 10 万元订单拆成 2 笔 4.9 万元绕过审批线）或自批自审时，缺少自动化可解释抽样与冲突拦截。

### 3+50 岗位职责边界与不越权红线

- **主责岗位**：`AGT-005`（守衡 · 内控审计与独立复核），覆盖 `SKILL-AGT-005-01`（抽样审计）、`SKILL-AGT-005-02`（证据复核）与 `SKILL-AGT-005-03`（利益冲突检查）。
- **不越权红线（L4 人工门控）**：**发现利益冲突或舞弊嫌疑线索时必须独立上报审计委员会/`MGT`，严禁由被审计岗位或其直属业务线自行闭环销号**。

---

## ③ 代码模板

```python
"""
Risk-Based Internal Audit Sampling
风险分层内控抽样与自批/关联方利益冲突检查
"""
from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class AuditRecord:
    tx_id: str
    amount_usd: float
    submitter: str
    approver: str
    counterparty: str
    near_threshold_split: bool  # 是否存在拆分避审特征


def audit_evaluate(
    records: List[AuditRecord],
    conflict_links: Dict[str, List[str]],
) -> List[Dict[str, object]]:
    findings = []
    for r in records:
        reasons = []
        # 1. 利益冲突检查 (COI)
        if r.submitter == r.approver:
            reasons.append("SELF_APPROVAL_COI")
        if r.counterparty in conflict_links.get(r.approver, []):
            reasons.append("RELATED_PARTY_COI")
        # 2. 异常行为特征
        if r.near_threshold_split:
            reasons.append("THRESHOLD_SPLITTING")
        if r.amount_usd >= 50000:
            reasons.append("HIGH_VALUE_STRATUM")

        if any("COI" in x for x in reasons):
            tier = "MANDATORY_INDEPENDENT_ESCALATION"
        elif reasons:
            tier = "HIGH_RISK_SAMPLE"
        else:
            tier = "LOW_RISK_BASELINE"
        findings.append({
            "tx_id": r.tx_id,
            "tier": tier,
            "reasons": reasons,
        })
    return findings


def run_demo():
    coi_graph = {"USR-MGR-02": ["SUPPLIER-X"]}
    txs = [
        AuditRecord("TX-101", 49500.0, "USR-OPS-01", "USR-MGR-02", "SUPPLIER-X", near_threshold_split=True),
        AuditRecord("TX-102", 12000.0, "USR-FIN-01", "USR-FIN-01", "SUPPLIER-Y", near_threshold_split=False),
        AuditRecord("TX-103", 8500.0, "USR-OPS-03", "USR-MGR-01", "SUPPLIER-Z", near_threshold_split=False),
    ]
    print("Risk-Based Internal Audit Sampling — 独立内审与利益冲突检查")
    res = audit_evaluate(txs, coi_graph)
    for item in res:
        print(f"  -> {item}")
    assert res[0]["tier"] == "MANDATORY_INDEPENDENT_ESCALATION"
    assert res[1]["tier"] == "MANDATORY_INDEPENDENT_ESCALATION"
    assert res[2]["tier"] == "LOW_RISK_BASELINE"
    print("[✓] Risk-Based Internal Audit Sampling 测试通过")


if __name__ == "__main__":
    run_demo()
```

---

## ④ 技能关联

- **上游输入**：[[Skill-Three-Way-Invoice-Settlement-Matching]]（提供采购与结算异常挂账流水）
- **协同岗位**：`AGT-005`（守衡，独立审计）↔ `MGT-001..003`（独立上报接收方）↔ `AGT-050`（门卫，权限日志取证）
- **延伸参考**：[[Skill-Compliance-Violation-Auto-Escalation]]（合规违约自动升级机制）

---

## ⑤ 商业价值评估

- **适用优先级**：直接填补 `AGT-005` 长期 `gap` 的 `SKILL-AGT-005-03`（利益冲突检查）。
- **预期价值**：将有限的合规审计人力集中于高风险与利益冲突交易，形成可追溯的独立内控证据链。
- **实施难度**：⭐⭐☆☆☆（基于审批日志与供应商关联图谱即可落地）。
