---
title: Agent Autonomy Completion Eligibility Bench — Agent 端到端自治完成资格基准
doc_type: knowledge
module: 10-MAS
topic: agent-autonomy-completion-eligibility-bench
status: stable
created: 2026-12-05
updated: 2026-12-05
owner: self
source: arxiv:2612.01122
roadmap_phase: phase4
expert_seats:
  - AGT-048
  - AGT-049
---

# Skill Card: Agent Autonomy Completion Eligibility Bench — Agent 端到端自治完成资格基准

> **论文**：HandsOffBench: Can Agents Autonomously Complete Everyday Projects from Start to Finish? (2026)
> **arXiv**：2612.01122 | **桥梁**: 10-MAS ↔ 16-智能体工程 | **画布机制**: `C-017 承接资格 / C-054 阶段验证` | **席位**: `AGT-048`, `AGT-049`
> **反直觉来源**：论文证明子任务能力与项目交付之间存在系统性断裂：最强模型在 harness 支持下完成 38.5% 的子任务，但没有任何配置能完整交付一个项目；同一子任务放在完整项目中的完成率显著低于单独执行。
> **业务桥**：母婴出海的真实工作是项目级的：新品上架要串起选品、合规、文案、定价、广告、库存十余个环节。把「每个环节都能做」误当「可以放手让它端到端跑」，正是 C-017 承接资格要防的越权。

---

## ① 算法原理

### 核心思想

把自治资格当作需要证据的检验对象：收集真实世界项目，把子任务依赖显式建模（后续阶段依赖前期的决定、计算值与产物），用状态检查器核对环境终态、rubric 验证器评估产物质量，平均每个项目上百条评分标准；并用同标准对比隔离执行与项目内执行，分离执行时长的影响。论文实测最强模型在 harness 支持下完整子任务完成率也只有 38.5%（最小脚手架 31.5%），且没有任何配置交付完整项目。

### 数学直觉

项目完成不是子任务完成率的平均，而是依赖链上的联合事件：`P(project) = Π P(subtask_i | artifacts_{<i} 正确)`。只要依赖链中存在条件概率衰减，`P(project)` 会远低于任何单步准确率；因此自治资格必须按项目级证据授予，不能由子任务准确率外推。

### 关键假设与迁移

- 评分细则必须同时覆盖环境终态与产物质量，只看其一会漏判。
- 依赖链必须真实反映业务先后约束，否则项目难度被人为稀释。
- 「无配置完成整个项目」是评估当下的证据边界，不是永久结论。

## ② 母婴出海应用案例

### 场景1：新品上架项目自治分级

- **业务问题**：运营想让 Agent 独立跑完选品到上架全流程，但合规类目选择错误会污染后续所有环节。
- **预期产出**：按项目级证据授予自治级别：先跑依赖链仿真，输出各阶段条件完成率与项目级联合完成率，未达阈值的项目只允许分段承接。
- **三轨验证**：成本是项目建模与评分标准编写；合规上避免错误类目连锁污染；风险是评分细则覆盖不全导致资格高估。
### 场景2：大促备战项目验收

- **业务问题**：大促项目横跨价格、库存、广告、客服预案，任何单步失误都会被后续环节放大。
- **预期产出**：输出端到端完成证据与断裂点清单，断裂点之前的环节才允许自动化承接。
- **三轨验证**：成本是联合评估算力；合规上保留人工接管点；风险是把隔离子任务成绩误当项目资格。

## ③ 代码模板

```python
from dataclasses import dataclass

@dataclass(frozen=True)
class Stage:
    name: str
    p_isolated: float
    p_conditional: float

def project_completion(stages: list[Stage], use_conditional: bool) -> float:
    p = 1.0
    for s in stages:
        p *= s.p_conditional if use_conditional else s.p_isolated
    return round(p, 4)

chain = [
    Stage("compliance-category", 0.95, 0.90),
    Stage("listing-copy", 0.90, 0.80),
    Stage("pricing", 0.88, 0.72),
    Stage("ads-setup", 0.85, 0.60),
    Stage("inventory-reserve", 0.92, 0.55),
]
iso = project_completion(chain, use_conditional=False)
cond = project_completion(chain, use_conditional=True)
print(f"project_p_isolated={iso} project_p_conditional={cond}")
assert iso > cond
assert cond < min(s.p_conditional for s in chain)
mean_iso = round(sum(s.p_isolated for s in chain) / len(chain), 3)
print(f"mean_subtask_isolated={mean_iso}")
assert mean_iso > cond
print("eligibility: 子任务均值高于项目联合概率，自治资格按项目级证据判定")

def autonomy_gate(project_p: float, irreversible: bool) -> str:
    threshold = 0.95 if irreversible else 0.80
    return "GRANT" if project_p >= threshold else "HUMAN_SEGMENT_REQUIRED"

print(f"gate(irreversible): {autonomy_gate(cond, True)}")
assert autonomy_gate(cond, True) == "HUMAN_SEGMENT_REQUIRED"
print("[✓] Agent 端到端自治完成资格基准测试通过")
```

## ④ 技能关联

- **前置/可组合**：[Skill-Agent-Capability-Evaluation](../09-DataAgent-LLM/Skill-Agent-Capability-Evaluation.md)：提供单点能力评估基线。
- **前置/可组合**：[Skill-Agent-Human-Handoff-Competency-Eligibility-Gate](Skill-Agent-Human-Handoff-Competency-Eligibility-Gate.md)：承接人机交接资格门控。
- **前置/可组合**：[Skill-Stage-Gate-Requirement-Traceability-Completeness](../04-供应链/Skill-Stage-Gate-Requirement-Traceability-Completeness.md)：提供阶段门证据完整性校验。
- **延伸技能**：可作为 Round 13 评估验收与人机监督闭环的一环，与本轮其他评估、验证、监督卡组合使用。

## ⑤ 商业价值评估

- **ROI 预估（业务假设，非生产事实）**：若错误授予端到端自治导致一次大促事故，损失以万计；分级承接的「成本」是保留少量人工环节，换来的是断裂点可见。
- **实施难度**：⭐⭐⭐⭐☆；主要成本在仿真环境、标注、审计接口或流程接入，不在算法本身。
- **优先级**：⭐⭐⭐⭐⭐；涉及资损、权限、合规或不可逆动作的场景优先。
