---
title: Multi-Agent Dependency Freeze & Recovery — 多智能体编排依赖协调与异常冻结恢复
doc_type: knowledge
module: 10-MAS
topic: multi-agent-dependency-freeze-recovery
status: stable
created: 2026-12-01
updated: 2026-12-01
owner: self
source: arxiv:2401.06451
roadmap_phase: phase4
---

# Skill Card: Multi-Agent Dependency Freeze & Recovery — 场景编排依赖与异常冻结恢复

> **论文**：A Logic for Repair and State Recovery in Byzantine Fault-tolerant Multi-agent Systems (2024)
> **arXiv**：2401.06451 | **桥梁**: 10-MAS ↔ 16-智能体工程 ↔ 21-合规决策 | **类型**: 多智能体容错编排
> **核心价值**：为跨岗位场景编排建立有向无环图（DAG）前置依赖校验、异常传播冻结（Freeze Propagation）与可逆状态修复（Saga Compensating Repair），直接支撑 `AGT-002`（枢衡）的 `SKILL-AGT-002-01..04`。

---

## ① 算法原理

### 核心思想

在多 Agent 协同处理跨部门场景工单时，若上游节点（如库存校验或合规检查）发生状态异常或输出不可信，若不及时冻结下游节点（如调价、下单、打款），错误会沿依赖图级联放大：

```
场景工单 DAG:
  [T1: 需求分诊] → [T2: 供给/库存核验] → [T3: 定价/报价生成] → [T4: 对外发布/执行]

异常冻结与状态修复机制:
1. 前置门控: 任一节点状态 ∈ {FAILED, BYZANTINE_CONFLICT} → 立即标记下游所有可达节点为 FROZEN
2. 隔离边界: 已产生外部副作用的节点必须登记幂等补偿动作 (Compensating Action)
3. 恢复条件: 仅当上游节点通过 Repair 校验且人工/Owner 解冻后，恢复 DAG 拓扑推进
```

---

## ② 母婴出海应用场景

### 场景：大促联动场景工单跨岗位编排与异常冻结（`CVS-03` / `AGT-002`）

**业务痛点**：一次新品或大促联动工单需串联需求分诊、库存锁定、价格测算与投放放量。若中途发现批次质检异常或价格数据源陈旧，`AGT-002`（枢衡）必须立即冻结下游广告放量与渠道上架动作，避免带病执行。

### 3+50 岗位职责边界与不越权红线

- **主责岗位**：`AGT-002`（枢衡 · 场景自主编排与异常协调），覆盖 `SKILL-AGT-002-01`（需求分诊）至 `SKILL-AGT-002-04`（异常冻结与恢复）。
- **不越权红线（L4 人工门控）**：**异常冻结仅阻断下游自动流转，禁止编排器擅自强制解冻或跳过失败的合规/财务门禁**；解除冻结与业务补偿执行必须由对应业务 Owner 确认后触发。

---

## ③ 代码模板

```python
"""
Multi-Agent Dependency Freeze & Recovery
基于 DAG 依赖传播的异常冻结与逆序补偿恢复引擎
"""
from dataclasses import dataclass, field
from typing import Dict, List, Set


@dataclass
class TaskNode:
    task_id: str
    deps: List[str]
    status: str = "PENDING"  # PENDING | DONE | FAILED | FROZEN | COMPENSATED
    has_side_effect: bool = False


def propagate_freeze(graph: Dict[str, TaskNode], failed_id: str) -> List[str]:
    if failed_id not in graph:
        raise KeyError(failed_id)
    graph[failed_id].status = "FAILED"
    frozen: List[str] = []
    changed = True
    while changed:
        changed = False
        for tid, node in graph.items():
            if node.status in ("PENDING", "DONE"):
                if any(graph[d].status in ("FAILED", "FROZEN") for d in node.deps):
                    if node.status == "PENDING":
                        node.status = "FROZEN"
                        frozen.append(tid)
                        changed = True
    return frozen


def plan_compensation(graph: Dict[str, TaskNode], order: List[str]) -> List[str]:
    """对已完成且有副作用的节点按逆拓扑序生成补偿清单"""
    actions = []
    for tid in reversed(order):
        node = graph[tid]
        if node.status == "DONE" and node.has_side_effect:
            node.status = "COMPENSATED"
            actions.append(f"COMPENSATE:{tid}")
    return actions


def run_demo():
    topo_order = ["T1_Triage", "T2_InventoryLock", "T3_PriceQuote", "T4_ChannelPublish"]
    dag = {
        "T1_Triage": TaskNode("T1_Triage", deps=[], status="DONE", has_side_effect=False),
        "T2_InventoryLock": TaskNode("T2_InventoryLock", deps=["T1_Triage"], status="DONE", has_side_effect=True),
        "T3_PriceQuote": TaskNode("T3_PriceQuote", deps=["T2_InventoryLock"], status="PENDING", has_side_effect=False),
        "T4_ChannelPublish": TaskNode("T4_ChannelPublish", deps=["T3_PriceQuote"], status="PENDING", has_side_effect=True),
    }
    print("Multi-Agent Dependency Freeze & Recovery — 异常冻结与补偿演练")
    frozen = propagate_freeze(dag, "T3_PriceQuote")
    comp = plan_compensation(dag, topo_order)
    print(f"  -> 失败节点: T3_PriceQuote | 级联冻结下游: {frozen}")
    print(f"  -> 逆序补偿动作: {comp}")
    assert frozen == ["T4_ChannelPublish"]
    assert comp == ["COMPENSATE:T2_InventoryLock"]
    print("[✓] Multi-Agent Dependency Freeze & Recovery 测试通过")


if __name__ == "__main__":
    run_demo()
```

---

## ④ 技能关联

- **上游协同**：[[Skill-Data-Agent-Error-Recovery]]（单节点失败四分类与幂等键保护）
- **协同岗位**：`AGT-002`（枢衡，编排调度）↔ `AGT-049`（稳行，运行态健康监测）↔ `AGT-005`（守衡，冻结后审计取证）
- **下游延伸**：[[Skill-Agent-Runtime-Guardrail-Least-Privilege]]（运行期工具权限强制隔离）

---

## ⑤ 商业价值评估

- **适用优先级**：补齐 `AGT-002`（此前在 59 业务节点完全未映射）的核心编排容错能力。
- **预期价值**：防止局部数据/合规异常沿多 Agent 链路扩散成线上错价或错发事故。
- **实施难度**：⭐⭐⭐☆☆（需为各协同 Skill 明确定义前置依赖与幂等补偿接口）。
