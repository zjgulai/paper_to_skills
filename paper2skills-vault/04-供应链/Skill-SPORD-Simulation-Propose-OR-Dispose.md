---
title: SPORD Simulation Propose OR Dispose — 仿真提候选、OR 做裁决的供应链计划分工
doc_type: knowledge
module: 04-供应链
topic: spord-simulation-propose-or-dispose
status: stable
created: 2026-12-08
updated: 2026-12-08
owner: self
source: arXiv:2607.21354
roadmap_phase: phase4
expert_seats:
  - AGT-016
---

# Skill Card: SPORD — 2 万供应商验证的分工哲学：仿真负责想象力，运筹负责正确性

> **论文**：SPORD: A Simulation-Propose-then-OR-Dispose Approach for Supply Chain Planning (2026)
> **arXiv**：2607.21354 | **画布机制**: `C-044 需求分析与预测` | **席位**: `AGT-016`
> **反直觉来源**：供应链计划的两难——纯 OR 求解器 optimal 但建模僵硬、纯仿真灵活但无最优保证。SPORD 的分工是**仿真提出候选方案、OR 求解器筛选处置**（propose-then-dispose）：创造性交给仿真，裁决权交给运筹。实证规模：NetSim 自 2025 年以来为 20,000+ 供应商优化端到端服务，跨区履约率从 6.1% 降至 4.9%，矩阵向量化 CPU/GPU 加速比串行快 10-100 倍。
> **业务桥**：需求预测与补货计划席（AGT-016 知量）的计划体系架构——大促备货这类创造性方案生成与可执行性裁决必须分离，一个角色提案、另一个角色否决。

---

## ① 算法原理

### 核心思想

供应链计划 = 方案空间探索 × 约束满足。仿真引擎擅长快速评估「如果这样会怎样」的假设场景（what-if 想象力），OR 求解器擅长在约束内找最优（纪律性）。SPORD 让仿真广撒网生成候选计划，OR 层做可行性验证与排序处置——生成与验证分离的组织级镜像。

### 关键机制

- **propose-then-dispose**：仿真出候选、OR 做裁决——想象力和正确性各归其位。
- **矩阵向量加速**：CPU/GPU 向量化仿真 10-100x 提速，万级供应商规模可行。
- **端到端服务率**：跨区履约率（成本高的跨区调拨）是可优化 KPI。

### 关键数字

NetSim 服务 20,000+ 供应商；跨区履约率 6.1%→4.9%；仿真加速 10-100x。

---

## ② 母婴出海应用案例

**AGT-016 知量的计划分工三原则**：母婴大促备货是典型的 propose-dispose 场景——运营提案天马行空（爆款押注/新品首单），供应链裁决必须铁面（仓容/资金/周转约束）。第一原则，**提案与裁决角色分离**——备货计划中「提案方」（运营/买手）与「裁决方」（供应链计划）必须不同人，兼任等于既当运动员又当裁判；提案可以激进，裁决只看约束与风险。第二原则，**what-if 沙盘先行**——大促备货量定案前至少跑三档情景（保守/基准/激进）的库存-资金-缺货模拟，各情景的现金占用与缺货率摆桌上再决策，单一数字提案不接受；第三原则，**处置逻辑显性化**——裁决方否决提案必须给出约束出处（仓容/资金/交期哪一条），「感觉太多」不是否决理由；约束出处沉淀为计划规则库，下一轮提案自动避开已知约束——组织记忆因此积累。

---

## ③ 代码模板

```python
"""计划分工：提案-裁决角色分离、三档情景强制、否决约束出处"""

def role_separation_gate(proposer: str, adjudicator: str) -> dict:
    """提案与裁决不得同人"""
    return {"valid": proposer != adjudicator,
            "rule": "兼任=既当运动员又当裁判"}

def scenario_fanout(base_plan: dict) -> dict:
    """三档情景沙盘：保守/基准/激进，单一数字提案不接受"""
    scenarios = {}
    for name, factor in [("conservative", 0.8), ("baseline", 1.0), ("aggressive", 1.3)]:
        scenarios[name] = {"qty": base_plan["qty"] * factor,
                           "cash_need": base_plan["qty"] * factor * base_plan["unit_cost"]}
    return {"scenarios": scenarios, "n": len(scenarios),
            "rule": "各情景现金占用与缺货率摆桌再决策"}

def disposal_rationale(rejection: dict) -> dict:
    """否决必须有约束出处"""
    valid_constraints = {"capacity", "cash", "leadtime"}
    if rejection.get("constraint") not in valid_constraints:
        return {"valid": False, "rule": "「感觉太多」不是否决理由"}
    return {"valid": True, "constraint": rejection["constraint"],
            "rule": "出处沉淀规则库——组织记忆积累"}

# 场景 1：角色分离
assert not role_separation_gate("张三", "张三")["valid"]
assert role_separation_gate("张三", "李四")["valid"]

# 场景 2：三档情景
s = scenario_fanout({"qty": 10000, "unit_cost": 30})
assert s["n"] == 3 and s["scenarios"]["aggressive"]["cash_need"] == 390000.0

# 场景 3：否决出处
d = disposal_rationale({"constraint": "capacity"})
assert d["valid"]
assert not disposal_rationale({"constraint": "feeling"})["valid"]
print(f"[✓] SPORD 分工：角色分离、三档沙盘（激进档占用 {s['scenarios']['aggressive']['cash_need']:.0f}）、否决出处")
```


---

## ④ 技能关联

- 同席预测配对：[Skill-JointSalesInventory-Forecasting-MultiTask](Skill-JointSalesInventory-Forecasting-MultiTask.md)——联合预测是 propose 的输入层
- 退货耦合：[Skill-Robust-Inventory-Advertising-Under-Returns](Skill-Robust-Inventory-Advertising-Under-Returns.md)——净需求修正是情景沙盘的需求侧参数
- 生成验证同族：[Skill-ORLA-MultiWarehouse-Allocation-SolverVerified](Skill-ORLA-MultiWarehouse-Allocation-SolverVerified.md)——生成-验证分工在多仓配置的镜像

---

## ⑤ 商业价值评估

| 维度 | 评估 |
|---|---|
| 落地难度 | 低——角色分离与情景沙盘是机制变更 |
| 效果杠杆 | 高——2 万供应商实证的跨区履约 6.1%→4.9% 背书 |
| 风险点 | 沙盘模型校准（历史大促数据回测验证） |
| 母婴适配 | 大促脉冲备货场景，提案-裁决张力最强 |
