---
title: TaskWeave — 长程组织动态仿真：agent 组织记忆有界时目标跨层级传播会衰减
doc_type: knowledge
module: 16-智能体工程
topic: taskweave-longhorizon-org-dynamics
status: stable
created: 2026-12-08
updated: 2026-12-08
owner: self
source: arXiv:2606.01199
roadmap_phase: phase4
expert_seats:
  - AGT-001
---

# Skill Card: TaskWeave——LLM agent 能撑住长程组织动态吗：记忆有界时层级目标传播即衰减

> **论文**：Can LLM Agents Sustain Long-Horizon Organizational Dynamics? (TaskWeave, 2026)
> **arXiv**：2606.01199 | **画布机制**: `C-045 组织级编排` | **席位**: `AGT-001`
> **反直觉来源**：LLM agent 社会仿真大热，但论文指出开放社交互动与**组织内结构化协作**是根本不同的问题：组织内目标必须跨层级传播、任务依赖先前执行、工件随时间累积——这些都依赖**有界记忆**下的长程一致性。协作动态要求 agent 通过显式角色、委派路径、agent 间依赖来协调，而非无约束对话。结论方向：当前 agent 在层级目标传播上系统性衰减——**组织级 agent 编排的瓶颈不是单点能力而是跨层级目标保真度**。
> **业务桥**：首席席（AGT-001 衡远）组织级多 agent 编排设计与 ORGWorld（R24）基准配对：仿真侧 vs 评测侧。

---

## ① 算法原理

### 核心思想

组织不是个体集合也不是静态工作流：目标沿层级传播时每一跳都有保真损失；工件累积使状态空间爆炸，有界记忆被迫遗忘——遗忘的不是噪音而可能是关键依赖。

### 关键机制

- **目标跨层级传播衰减**：CEO→总监→专员每跳语义漂移累积。
- **任务依赖先前执行**：长链任务中早期错误被后期继承放大。
- **工件累积与有界记忆矛盾**：记忆截断丢失关键依赖工件。

### 与 ORGWorld 配对

ORGWorld 给出静态切面（单工作日任务完成率最佳 69.6%），TaskWeave 给出动态机理（为什么会衰减）——评测与仿真互为表里。

---

## ② 母婴出海应用案例

**AGT-001 衡远的组织编排保真三闸**：母婴电商组织级 agent 编排（选品委员会→类目运营→单品执行）。第一闸，**目标传播显式化**——跨层级下达目标必须显式结构化（目标+约束+验收标准三件套），禁止自然语言模糊传递：「提升奶粉类目利润」传到执行层可能漂移成「涨价」（伤害复购）——每跳复述校验，漂移即打回；第二闸，**依赖工件登记制**——长链任务（新品上市：选品→备案→采购→上架→投放）的关键依赖工件（备案凭证/检测报告）必须显式登记入共享工件库而非依赖 agent 记忆——记忆有界但工件库无界，依赖工件的记忆化是长程失败首因；第三闸，**衰减预算分配**——组织深度决定可委托任务复杂度：三层以上组织的目标传播衰减意味着顶层战略不能直接驱动底层执行——中间层必须承担目标翻译与保真校验，扁平化不是减少管理而是减少漂移跳数。

---

## ③ 代码模板

```python
"""组织保真：目标三件套、工件登记、衰减预算"""

def structured_goal(goal: str, constraints: list, acceptance: list) -> dict:
    """目标必须三件套结构化"""
    if not (goal and constraints and acceptance):
        return {"valid": False, "rule": "自然语言模糊传递每跳漂移累积"}
    return {"valid": True, "goal": goal, "constraints": constraints, "acceptance": acceptance,
            "check": "每跳复述校验，漂移即打回"}

ARTIFACT_REGISTRY = {}

def register_artifact(key: str, artifact: dict, dependents: list) -> dict:
    """关键依赖工件显式登记，不依赖 agent 记忆"""
    ARTIFACT_REGISTRY[key] = {"artifact": artifact, "dependents": dependents}
    return {"registered": key, "rule": "记忆有界但工件库无界，依赖工件的记忆化是长程失败首因"}

def depth_budget(org_depth: int, task_complexity: str) -> dict:
    """组织深度决定可委托复杂度"""
    if org_depth >= 3 and task_complexity == "strategic_direct":
        return {"approved": False,
                "rule": "三层以上顶层战略不能直接驱动底层执行，中间层必须翻译校验"}
    return {"approved": True, "rule": "扁平化不是减少管理而是减少漂移跳数"}

# 场景 1：目标三件套
g = structured_goal("提升奶粉类目利润", ["不得降低复购率", "价格涨幅<10%"], ["毛利率+2pp 且复购不降"])
assert g["valid"]
assert not structured_goal("提升奶粉利润", [], [])["valid"]

# 场景 2：工件登记
r = register_artifact("备案凭证-001", {"type": "regulatory", "sku": "奶粉A"}, ["采购", "上架"])
assert "备案" in r["registered"]

# 场景 3：深度预算
assert not depth_budget(3, "strategic_direct")["approved"]
assert depth_budget(2, "operational")["approved"]
print(f"[✓] 组织保真三闸：三件套校验、工件登记 {len(ARTIFACT_REGISTRY)}、三层战略直连拦截")
```


---

## ④ 技能关联

- 组织评测配对：[Skill-ORGWorld-Coworker-Org-Eval](Skill-ORGWorld-Coworker-Org-Eval.md)——ORGWorld 评测静态完成率、TaskWeave 解释动态衰减机理
- 持续训练联动：[Skill-GCAST-Governed-Continual-SelfTraining](Skill-GCAST-Governed-Continual-SelfTraining.md)——组织记忆漂移与 reward 漂移同为长程一致性挑战
- 长程工具联动：[Skill-SLATE-LongHorizon-ToolSelection-Benchmark](Skill-SLATE-LongHorizon-ToolSelection-Benchmark.md)——长程工具链与长程组织链同构

---

## ⑤ 商业价值评估

| 维度 | 评估 |
|---|---|
| 落地难度 | 中——工件库与三件套规范是流程改造非技术难点 |
| 效果杠杆 | 高——组织级 agent 编排是放大器也是衰减器，保真设计决定净效果 |
| 风险点 | 过度结构化降低灵活性，需要分层裁剪 |
| 母婴适配 | 合规工件密集（备案/检测/认证），工件登记制价值放大 |
