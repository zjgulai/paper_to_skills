---
title: Eluna Warehouse SOP DAG — 仓储作业程序化合规执行架构
doc_type: knowledge
module: 18-物流履约
topic: eluna-warehouse-sop-dag-distillation
status: stable
created: 2026-12-07
updated: 2026-12-07
owner: self
source: arxiv:2607.08960
roadmap_phase: phase4
expert_seats:
  - AGT-020
---

# Skill Card: Eluna — 仓储 SOP 图引导执行与不对称蒸馏

> **论文**：Eluna: An Agentic LLM System for Automating Warehouse Operations with Reasoning and Task Execution (2026)
> **arXiv**：2607.08960 | **画布机制**: `C-029 订单编排` | **席位**: `AGT-020`
> **反直觉来源**：把完整 SOP 塞进上下文反而让 agent 退化——程序化合规的答案是结构化而非更多 token：SOP 编码为 DAG+按需渐进披露只给可达子图；强教师靠错误记忆改进、小学生蒸馏时剥掉记忆，推理期零开销内化纠正。
> **业务桥**：仓储履约席（AGT-020）的 SOP 自动化生产级参照；母婴仓的效期/批号/召回隔离流程是 DAG 化的天然场景。

---

## ① 算法原理

### 核心思想

仓储作业由 SOP 治理——多系统决策逻辑须在严格时间约束下可靠执行，但 LLM agent 缺少程序化合规强制机制，且完整 SOP 规格的上下文超载会让其退化。Eluna 的架构三件套：**SOP 编码为有向无环图**、**渐进披露**（按需只呈现可达子图与节点级规格）、**主 agent 编排+独立任务委托给并行子 agent**（各有持久代码执行与实时数据访问）。训练侧创新是**不对称 episodic 蒸馏**：强教师通过 episodic 错误记忆改进，然后小学生在**剥离记忆**的纠正轨迹上微调——纠正被内化而无推理期开销。

### 关键机制

- **DAG 化 SOP**：46 节点库存合并 SOP 这类复杂流程，图结构让依赖与分支显式化。
- **渐进披露**：上下文只给当前可达子图——解决上下文超载退化的根因。
- **记忆剥离蒸馏**：教师用错误记忆自我修正，学生学修正后的干净轨迹——推理时不需要记忆模块。

### 关键数字

13 任务类型作业推理 benchmark（1,400 评估样本）+ 机器人搬运 1,500 真实场景 + 工单处理 410 真实工单：微调模型匹配或超越教师、击败所有更大现货基线，工单应用达 **94% 专家一致性**。

---

## ② 母婴出海应用案例

**仓储履约与退货处置席（AGT-020 行舟）的 SOP 自动化蓝图**：母婴仓的 SOP 密度远超普通品类——效期先进先出、批号追溯、召回批次隔离、跨境保税仓监管流程。Eluna 范式落地三件套：第一，把「召回批次隔离」「效期预警处置」「退货质检分级」编码为 DAG 而非文档；第二，执行 agent 按需取子图——召回场景只给召回相关节点，防止上下文噪声；第三，用不对称蒸馏把资深仓管的纠正经验内化进小模型，生产延迟达标。席位红线：**涉及安全的节点（召回隔离/效期销毁）必须 human-in-the-loop 确认**，agent 只能执行到「隔离待确认」状态；DAG 版本变更需变更管理——SOP 图即代码，改图即改流程； episodic 错误记忆是训练资产不是推理工具——线上 agent 不应依赖记忆补丁，发现新错误模式回流训练而非线上打补丁。

---

## ③ 代码模板

```python
"""Eluna 仓储 SOP 门禁：DAG 化、安全节点人类确认、记忆剥离红线"""

def progressive_disclosure(dag: dict, current_node: str) -> dict:
    """只给可达子图"""
    reachable = dag.get(current_node, {}).get("next", [])
    return {"visible_nodes": [current_node] + reachable, "full_sop_exposed": False}

def safety_node_gate(node: dict) -> dict:
    safety_types = {"recall-quarantine", "expiry-destruction", "regulatory-hold"}
    if node["type"] in safety_types:
        return {"agent_max_state": "quarantined-pending",
                "human_confirm": True,
                "reason": "安全节点 agent 只能到隔离待确认"}
    return {"human_confirm": False}

def memory_strip_check(student_trace: dict) -> dict:
    """学生轨迹必须剥离记忆模块"""
    if student_trace.get("uses_episodic_memory"):
        return {"valid": False, "reason": "学生推理期依赖记忆补丁——纠正未内化，回流训练"}
    return {"valid": True}

def dag_change_control(change: dict) -> dict:
    if not change.get("change_ticket"):
        return {"allowed": False, "reason": "SOP 图变更无工单——图即代码，改图即改流程"}
    return {"allowed": True}

dag = {"receive": {"next": ["qc-check"]}, "qc-check": {"next": ["shelf", "recall-quarantine"]},
       "recall-quarantine": {"type": "recall-quarantine", "next": []}}
d = progressive_disclosure(dag, "qc-check")
assert "recall-quarantine" in d["visible_nodes"] and not d["full_sop_exposed"]

g = safety_node_gate({"type": "recall-quarantine"})
assert g["human_confirm"] and g["agent_max_state"] == "quarantined-pending"
g2 = safety_node_gate({"type": "shelf"})
assert not g2["human_confirm"]

assert not memory_strip_check({"uses_episodic_memory": True})["valid"]
assert memory_strip_check({"uses_episodic_memory": False})["valid"]

assert not dag_change_control({"edit": "add-node"})["allowed"]
assert dag_change_control({"edit": "add-node", "change_ticket": "WO-112"})["allowed"]
print(f"[✓] Eluna 门禁：渐进披露子图 {len(d['visible_nodes'])} 节点、召回隔离强制人类、"
      f"记忆剥离校验、图变更工单制")
```

---

## ④ 技能关联

- 同域 SOP 配对：[Skill-SupChain-SOP-Orchestration-Fidelity-Gate](Skill-SupChain-SOP-Orchestration-Fidelity-Gate.md)——SupChain 的 SOP 保真门禁与本卡 DAG 执行互补
- 库存决策上游：[Skill-SabreAgent-DesignTime-Inventory-Control](../04-供应链/Skill-SabreAgent-DesignTime-Inventory-Control.md)——设计期蒸馏与不对称蒸馏的「推理期零开销」哲学同源
- 合规追溯呼应：[Skill-CTrace-Runtime-GDPR-Conformance](../21-合规决策/Skill-CTrace-Runtime-GDPR-Conformance.md)——执行 trace 审计与 DAG 轨迹天然兼容

---

## ⑤ 商业价值评估

| 维度 | 评估 |
|---|---|
| 落地难度 | 中——DAG 化需流程梳理投入，蒸馏管线工程成熟 |
| 效果杠杆 | 高——94% 专家一致性是生产级证据，小模型推理成本骤降 |
| 风险点 | 安全节点自动化越界（已编码强制人类）；SOP 变更治理 |
| 母婴适配 | 效期/批号/召回三高密度 SOP 场景，价值密度最高行业之一 |
