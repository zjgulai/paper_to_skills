---
doc_type: skill-card
module: 10-MAS
topic: 场景自主编排需求分诊与异常冻结恢复
title: Skill-Dynamic-Workflow-Triage-Freeze-Recovery
domain: 10-MAS
expert_seats: ["AGT-002"]
tags: [orchestration, checkpoint, recovery, triage, multi-agent, agt-002]
source: arxiv:2601.13671
created: 2026-12-01
roadmap_phase: phase4
---

# 场景自主编排需求分诊与异常冻结恢复（Dynamic Workflow Triage & Freeze-Recovery）

> **归属数字专家**：`AGT-002`（枢衡 · 场景自主编排与异常协调） | **画布定位**：`C-010` 共同治理与能力 · 需求分诊、依赖协调、异常冻结与恢复

## ① 算法原理

在跨 50 个数字专家席位的多智能体协同网络中，长链路任务常因局部数据缺失、外部接口超时或专家席位能力冲突而发生“级联漂移”。参考多智能体编排与可恢复执行（AgentRewind / HALO）架构，本 Skill 建立 **分诊路由 + 同步检查点冻结 + 最小代价回滚恢复** 机制：

1. **需求分诊（Triage）**：根据任务风险等级、跨席位依赖图（DAG）和实时能力可用性，决定直通执行、并行编排或人工门禁挂起。
2. **同步检查点与异常冻结（Checkpoint & Freeze）**：每个关键里程碑写入不可变状态快照；一旦检测到循环依赖、上游数据契约违约或置信度跌破阈值，立即触发 `FREEZE_AT_CHECKPOINT`，阻断下游误动作（如误发采购单或误调广告预算）。
3. **MTTR-A 恢复评估**：计算回滚至最近有效检查点的代价与重放路径，优先局部重放而非整链重启。

## ② 母婴出海应用场景

1. **大促跨席位协同防误操作**：Prime Day 备货与广告联动期间，若库存数据延迟或异常波动，编排层自动在检查点冻结出价与补货动作，防止错单放大损失。
2. **多专家依赖冲突仲裁**：当选品、合规与供应链席位对同一 SKU 给出冲突结论时，自动识别阻断依赖并路由至治理复核队列。
3. **长链路断点续跑**：针对跨周的新品研发与合规准备任务，支持从最近已验收检查点恢复执行，避免重复消耗上下文与人工审批。

## ③ 代码模板

```python
from typing import Dict, List


def orchestrate_triage_and_recovery(
    workflow_id: str,
    steps: List[Dict[str, object]],
    last_valid_checkpoint: str,
    dependency_health: Dict[str, bool],
) -> Dict[str, object]:
    """执行场景分诊、检查点状态校验与异常冻结/恢复决策."""
    failed_deps = sorted(dep for dep, healthy in dependency_health.items() if not healthy)
    completed = [s["step_id"] for s in steps if s.get("status") == "DONE"]
    errored = [s["step_id"] for s in steps if s.get("status") == "ERROR"]

    if failed_deps or errored:
        action = "FREEZE_AND_ROLLBACK"
        resume_from = last_valid_checkpoint
        reason = f"deps={failed_deps}, errors={sorted(errored)}"
    elif len(completed) == len(steps):
        action = "WORKFLOW_COMPLETE"
        resume_from = completed[-1] if completed else last_valid_checkpoint
        reason = "all_steps_done"
    else:
        pending = [s["step_id"] for s in steps if s.get("status") == "PENDING"]
        action = "DISPATCH_NEXT"
        resume_from = pending[0]
        reason = "healthy_progression"

    return {
        "workflow_id": workflow_id,
        "action": action,
        "resume_from": resume_from,
        "completed_count": len(completed),
        "reason": reason,
    }


if __name__ == "__main__":
    steps_ok = [
        {"step_id": "CP-1", "status": "DONE"},
        {"step_id": "CP-2", "status": "PENDING"},
    ]
    res1 = orchestrate_triage_and_recovery("WF-PRIME", steps_ok, "CP-1", {"inventory_feed": True})
    assert res1["action"] == "DISPATCH_NEXT" and res1["resume_from"] == "CP-2"

    steps_err = [
        {"step_id": "CP-1", "status": "DONE"},
        {"step_id": "CP-2", "status": "ERROR"},
    ]
    res2 = orchestrate_triage_and_recovery("WF-PRIME", steps_err, "CP-1", {"inventory_feed": False})
    assert res2["action"] == "FREEZE_AND_ROLLBACK" and res2["resume_from"] == "CP-1"
    print(f"[✓] 场景自主编排与异常冻结恢复测试通过: ok={res1['action']} err={res2['action']}")
```

## ④ 技能关联

- **权限门禁**：[Skill-Least-Privilege-Action-Authorization-Gate](../19-风控反欺诈/Skill-Least-Privilege-Action-Authorization-Gate.md)
- **经验沉淀**：[Skill-Experience-Candidate-Evidence-Promotion](../08-知识图谱/Skill-Experience-Candidate-Evidence-Promotion.md)

## ⑤ 商业价值评估

- **阻断异常级联损失**：在大促、补货或自动调价链路出现上游脏数据时即时冻结，避免单点故障演变为真金白银亏损。
- **降低人工排障耗时**：以检查点为中心实现局部回滚与恢复，显著缩短多智能体协作故障的平均恢复时间。
