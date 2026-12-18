---
title: Intervention Value Oversight Routing — 干预价值导向的人机监督路由
doc_type: knowledge
module: 10-MAS
topic: intervention-value-oversight-routing
status: stable
created: 2026-12-05
updated: 2026-12-05
owner: self
source: arxiv:2606.21399
roadmap_phase: phase4
expert_seats:
  - AGT-049
  - AGT-048
---

# Skill Card: Intervention Value Oversight Routing — 干预价值导向的人机监督路由

> **论文**：Calibration Is Not Control: Intervention Value for LLM-Agent Oversight (2026)
> **arXiv**：2606.21399 | **桥梁**: 10-MAS ↔ 16-智能体工程 | **画布机制**: `C-017 承接资格 / C-055 使用监控` | **席位**: `AGT-049`, `AGT-048`
> **反直觉来源**：论文证明监督路由按「失败概率」分流是错的目标：相同失败风险的状态，干预后能挽回的效用完全不同。把训练目标从预测失败改为预测干预价值后，regret 从 0.51 降到 0.09；线上分流交接更少（35% vs 48%）且成功更多（45% vs 37%）。
> **业务桥**：母婴组织的客服与运营 Agent 不可能每一步都人审。按「这步容不容易错」分流，会把人力浪费在那些「错了也没关系」或「错了人也救不回来」的步骤上；应该问的是「人介入这一步，能改变结果吗」。

---

## ① 算法原理

### 核心思想

把监督信号重定义为干预价值：通过回放 agent 前缀、从同一状态执行替代动作，测量「干预 vs 不干预」的效用差。路由控制器用这个价值信号而非失败概率做交接决策；监督信号的质量必须以其支持的决策质量评估，而非仅看预测准确性。论文实证 regret 从 0.51 降至 0.09；线上 300 任务中交接更少（35% vs 48%）而成功更多（45% vs 37%）。

### 数学直觉

干预价值 `V(s) = U(intervene|s) - U(no_intervene|s)`。路由规则 `handoff(s) = V(s) > θ` 与 `fail(s) > θ'` 是不同的策略类：严格单调重校准保持后者不变，却无法恢复前者。目标是 `min Σ regret`，其中 `regret = U* - U(π)`。

### 关键假设与迁移

- 前缀回放需要可控的执行环境，否则干预价值无法测量。
- 干预价值的收益依赖具体任务分布，推理类benchmark上收益很小。
- 交接给更强模型或人工是固定资源假设，路由不解决资源扩容。

## ② 母婴出海应用案例

### 场景1：客服 Agent 人审路由

- **业务问题**：高失败风险的步骤包括「正常但罕见的退款场景」——人审也救不了；低失败风险的「VIP 客户折扣」反而人审价值高。
- **预期产出**：用历史会话回放估计各类状态的干预价值，按价值路由；输出交接率、成功率与基线对比。
- **三轨验证**：成本是回放环境与效用标注；合规上把人力集中到能改变结果的节点；风险是效用定义窄化会漏掉合规价值。
### 场景2：改价批量审批分流

- **业务问题**：批量改价中大部分步骤无需人审，但涉及类目最低价的少数步骤干预价值极高。
- **预期产出**：输出按干预价值排序的审批队列，低价值步骤自动放行并保留事后审计。
- **三轨验证**：成本是价值估计管线；合规上保留高价值节点的人审证据；风险是分布漂移后历史价值失真。

## ③ 代码模板

```python
from dataclasses import dataclass

@dataclass(frozen=True)
class State:
    name: str
    fail_prob: float
    u_intervene: float
    u_no_intervene: float

def intervention_value(s: State) -> float:
    return round(s.u_intervene - s.u_no_intervene, 3)

def route_by_fail(s: State, theta: float = 0.5) -> bool:
    return s.fail_prob > theta

def route_by_value(s: State, theta: float = 0.3) -> bool:
    return intervention_value(s) > theta

states = [
    State("rare-refund-case", 0.80, 0.40, 0.35),
    State("vip-discount", 0.20, 0.95, 0.30),
    State("routine-reply", 0.10, 0.90, 0.85),
]
for s in states:
    v = intervention_value(s)
    print(f"{s.name}: fail={s.fail_prob} value={v} fail_route={route_by_fail(s)} value_route={route_by_value(s)}")

rare, vip, routine = states
assert route_by_fail(rare) and not route_by_value(rare)
assert not route_by_fail(vip) and route_by_value(vip)
print("conflict: 失败路由与价值路由在两个状态上结论相反")
fail_regret = (0.40 - 0.35) + (0.95 - 0.30)
value_regret = 0.0
print(f"toy_regret fail_routing={round(fail_regret,2)} value_routing={value_regret}")
assert value_regret < fail_regret
print("[✓] 干预价值导向的人机监督路由测试通过")
```

## ④ 技能关联

- **前置/可组合**：[Skill-Agent-Human-Handoff-Competency-Eligibility-Gate](Skill-Agent-Human-Handoff-Competency-Eligibility-Gate.md)：承接路由后的人工接管资格。
- **前置/可组合**：[Skill-Human-in-Loop-Approval-Gate-Tag](../24-标签工程/Skill-Human-in-Loop-Approval-Gate-Tag.md)：提供现有人在环审批门。
- **前置/可组合**：[Skill-Context-Aware-Capability-Drift-Detection](../12-ML基础/Skill-Context-Aware-Capability-Drift-Detection.md)：承接路由策略的漂移监测。
- **延伸技能**：可作为 Round 13 评估验收与人机监督闭环的一环，与本轮其他评估、验证、监督卡组合使用。

## ⑤ 商业价值评估

- **ROI 预估（业务假设，非生产事实）**：在固定人审预算下把人力集中到高干预价值节点；论文线上试验显示交接更少且成功更多，但本组织收益需以自身任务分布回放验证，不能直接引用论文数字。
- **实施难度**：⭐⭐⭐⭐☆；主要成本在仿真环境、标注、审计接口或流程接入，不在算法本身。
- **优先级**：⭐⭐⭐⭐⭐；涉及资损、权限、合规或不可逆动作的场景优先。
