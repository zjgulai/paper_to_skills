---
doc_type: skill-card
module: 14-用户分析
topic: 体验根因分析与质量账号事件状态机
title: Skill-Experience-Root-Cause-Quality-Incident-State
domain: 14-用户分析
expert_seats: ["AGT-038", "MGT-003"]
tags: [experience-rca, incident-state-machine, account-health, quality-event, agt-038, mgt-003]
source: literature-review
created: 2026-12-02
roadmap_phase: phase4
---

# 体验根因分析与质量/账号事件状态机（Experience RCA & Quality-Account Incident State Machine）

> **归属数字专家**：`AGT-038`（回声 · 体验洞察与质量反馈） / `MGT-003`（人和 · 首席治理官） | **画布定位**：持续经营主链 · `C-010` 质量与账号事件状态管理 · 体验分析

## ① 算法原理

当某款母婴 SKU 出现 Amazon “Voice of the Customer (NCX)” 变红、独立站净推荐值（NPS）骤降或平台绩效通知预警时，若缺少连接 **前端体验分析（`AGT-038`）** 与 **顶层治理状态机（`MGT-003`）** 的闭环机制，常发生“运营先自行申诉恢复上架，但仓库不良批次仍在继续发货导致二次封店”的灾难。

参考确定性事件生命周期状态机（Incident Lifecycle State Machine）与证据驱动根因分析（Evidence-Driven RCA），本 Skill 强制执行受证据门控的五态转换（`DETECTED` → `CONTAINED` → `RCA_VERIFIED` → `CAPA_IMPLEMENTED` → `CLOSED`）：
1. **多模态体验信号联合归因**：交叉比对“生产批次号集中度”“物流承运商破损率”与“软硬件固件版本号”，定位真实物理根因。
2. **禁止跳态关单硬门禁（No Premature Closure）**：未完成涉事批次库存锁仓隔离（`stock_quarantined`）与纠正预防措施（CAPA）实测验证前，治理层状态机拒绝签发 `RESUME_LISTING_AND_CLOSE`。

## ② 母婴出海应用场景

1. **Amazon NCX 差评率超标停售与批次排雷**：交叉关联退货序列号发现差评 85% 集中于同一周夜班注塑批次，立即触发 FBA 移仓锁库，待健康批次补入并经治理复核后再提交 POA 恢复链接。
2. **智能看护器固件升级后体验断崖诊断**：区分 App 评分暴跌是由新固件配网超时引起还是路由器兼容问题，精准触发固件回滚状态。
3. **治理层跨店铺质量与账号风险台账管理**：实时汇总处于隔离态与整改态的重大事件，杜绝重复违规触发店铺连坐。

## ③ 代码模板

```python
from typing import Dict, List


def advance_quality_account_incident(
    incident_id: str,
    current_state: str,
    batch_concentration_ratio: float,
    evidence: Dict[str, bool],
) -> Dict[str, object]:
    """结合体验批次归因与证据完备性推进质量/账号风险事件状态机."""
    rca_category = (
        "MANUFACTURING_BATCH_DEFECT"
        if batch_concentration_ratio >= 0.60
        else "DESIGN_OR_FULFILLMENT_SYSTEMIC"
    )

    missing_gates: List[str] = []
    if current_state == "DETECTED":
        if not evidence.get("tainted_inventory_quarantined", False):
            missing_gates.append("QUARANTINE_INVENTORY_FIRST")
        next_state = "CONTAINED" if not missing_gates else "DETECTED"
    elif current_state == "CONTAINED":
        if not evidence.get("root_cause_reproduced", False):
            missing_gates.append("REPRODUCE_ROOT_CAUSE")
        next_state = "RCA_VERIFIED" if not missing_gates else "CONTAINED"
    elif current_state == "RCA_VERIFIED":
        if not (evidence.get("capa_verified", False) and evidence.get("governance_signoff", False)):
            missing_gates.append("CAPA_AND_GOVERNANCE_SIGNOFF_REQUIRED")
        next_state = "CLOSED_SAFE_TO_RESUME" if not missing_gates else "RCA_VERIFIED"
    else:
        next_state = current_state

    return {
        "incident_id": incident_id,
        "rca_category": rca_category,
        "next_state": next_state,
        "missing_gates": missing_gates,
    }


if __name__ == "__main__":
    step_hold = advance_quality_account_incident(
        "INC-NCX-09", "DETECTED", batch_concentration_ratio=0.82,
        evidence={"tainted_inventory_quarantined": False},
    )
    assert step_hold["next_state"] == "DETECTED" and step_hold["rca_category"] == "MANUFACTURING_BATCH_DEFECT"

    step_close = advance_quality_account_incident(
        "INC-NCX-09", "RCA_VERIFIED", batch_concentration_ratio=0.82,
        evidence={"capa_verified": True, "governance_signoff": True},
    )
    assert step_close["next_state"] == "CLOSED_SAFE_TO_RESUME"
    print(f"[✓] 体验根因分析与质量账号事件状态机测试通过: rca={step_hold['rca_category']} close={step_close['next_state']}")
```

## ④ 技能关联

- **前端客诉聚类**：[Skill-Complaint-Clustering-Quality-Feedback-Loop](Skill-Complaint-Clustering-Quality-Feedback-Loop.md)
- **治理节拍联动**：[Skill-Governance-Cadence-Constraint-Boundary-Engine](../21-合规决策/Skill-Governance-Cadence-Constraint-Boundary-Engine.md)

## ⑤ 商业价值评估

- **防止“未锁不良库存就盲目申诉重开链接”引发账号永久封禁**：将体验根因与治理状态机强绑定。
- **精准缩窄隔离批次**：确认单批次制造问题后仅冻结涉事批次，保护其余健康批次正常销售。
