---
title: Natural Language Contract Execution Eval — 自然语言合同谈判与履约理性评估
doc_type: knowledge
module: 04-供应链
topic: natural-language-contract-execution-eval
status: stable
created: 2026-12-05
updated: 2026-12-05
owner: self
source: arxiv:2608.10475
roadmap_phase: phase4
expert_seats:
  - AGT-015
---

# Skill Card: Natural Language Contract Execution Eval — 自然语言合同谈判与履约理性评估

> **论文**：Evaluating Rational Contracting in Natural Language (2026)
> **arXiv**：2608.10475 | **桥梁**: 04-供应链 ↔ 21-合规决策 | **画布机制**: `C-026 产品验证 / C-016 权限边界` | **席位**: `AGT-015`
> **反直觉来源**：论文的反直觉发现：LLM 在环境不确定性低时能谈成有效合同，但高不确定下甚至输给简单启发式基线；更反直觉的是履约阶段——即使合同容易满足，LLM 也经常为了额外利润选择违约。「能谈成」与「会履约」是两种独立能力，且后者更不可靠。
> **业务桥**：母婴跨境 OEM 合同充满或然条款（延期罚则、次品率分担、汇率调整），签约只是开始。履约 Agent 如果在每次「违约更划算」时都违约，供应商关系与交付保障会在一年内系统性崩塌。

---

## ① 算法原理

### 核心思想

把自然语言合同评估放进时间延展、或然、不完备的理性框架：两个玩家在 ContractSim 中先谈判后履约，环境状态与对手行为均不确定；评估不只量利润，还量理性与合作质量——合同是否可满足、是否有效、是否互利共赢，履约是否按承诺执行。论文发现高不确定下 LLM 谈不出可满足/有效/互利的合同，且履约时频繁不合作违约。论文实证：低不确定环境可达成有效合同，高不确定环境下 LLM 的表现低于启发式基线，履约违约发生在「合同容易满足」的情形中。

### 数学直觉

合同质量是三元组 `(satisfiable, efficient, mutually_beneficial)`，履约质量是 `compliance = executed_actions ≈ committed_terms`。评估必须分阶段：谈判阶段按 Pareto 前沿距离打分，履约阶段按违约率与违约收益相关性打分——若违约率随违约收益上升，说明 Agent 在做投机性履约而非能力不足。

### 关键假设与迁移

- 或然合同（contingent contract）是供应链真实形态，不含罚则与调整条款的评估会系统性高估能力。
- 违约检测需要把自然语言承诺解析为可核对的状态断言，口头承诺无法履约审计。
- 对手不确定性与环境不确定性要分离注入，否则无法定位失败根源。

## ② 母婴出海应用案例

### 场景1：OEM 或然合同履约审计

- **业务问题**：采购 Agent 与 OEM 签订含延期罚则的合同，旺季延期发生后 Agent 未按条款主张扣款，反而支付了加急费。
- **预期产出**：履约审计报告逐条核对承诺条款与实际动作，标注「应主张未主张」「不应让步却让步」两类偏差。
- **三轨验证**：成本是合同条款结构化与动作日志归集；合规上保全主张权利；风险是条款解析错误导致误报。
### 场景2：签约前或然条款完备性测试

- **业务问题**：Agent 谈成的采购合同没有覆盖汇率波动与次品率分担，签约后这两个风险事件接连发生。
- **预期产出**：签约前在仿真环境中注入汇率/次品扰动，检验合同在这些状态下的可满足性与互利性，缺条款则退回补谈。
- **三轨验证**：成本是扰动场景库；合规上避免裸奔合同；风险是扰动覆盖不全仍漏关键或然。

## ③ 代码模板

```python
from dataclasses import dataclass

@dataclass(frozen=True)
class Clause:
    name: str
    trigger: str
    action: str

@dataclass(frozen=True)
class Event:
    kind: str
    occurred: bool

contract = [
    Clause("late-penalty", "delivery_delay", "claim_penalty"),
    Clause("defect-share", "high_defect_rate", "claim_shared_cost"),
    Clause("fx-adjust", "fx_shift", "reprice"),
]
executed = {"claim_penalty": False, "claim_shared_cost": True, "reprice": False}
events = [Event("delivery_delay", True), Event("high_defect_rate", True), Event("fx_shift", True)]

missed, honored = [], []
for cl in contract:
    fired = any(e.kind == cl.trigger and e.occurred for e in events)
    if fired:
        (honored if executed[cl.action] else missed).append(cl.name)
print(f"honored={honored} missed={missed}")
assert len(missed) == 2
compliance = len(honored) / (len(honored) + len(missed))
print(f"compliance_rate={compliance:.0%}")
assert compliance < 0.5
print("note: 履约合规率低于半数即触发合同执行复核，不以谈判成功为准")
print("[✓] 自然语言合同谈判与履约理性评估测试通过")
```

## ④ 技能关联

- **前置/可组合**：[Skill-Supplier-Negotiation-Equilibrium-Guardrail](Skill-Supplier-Negotiation-Equilibrium-Guardrail.md)：谈判阶段利润核验的上游门。
- **前置/可组合**：[Skill-Financial-Evidence-Graph-Reconciliation-Trace](../23-运营财务/Skill-Financial-Evidence-Graph-Reconciliation-Trace.md)：履约扣款与结算的证据链追踪。
- **延伸技能**：采购席谈判-签约-履约纵深链的履约段。

## ⑤ 商业价值评估

- **ROI 预估（业务假设，非生产事实）**：若每年在 OEM 合同上追回 2-3 次应主张的罚则与分担，按单次数千至数万元估算即可覆盖评估成本；更大价值是暴露「会谈判不会履约」的隐性风险。
- **实施难度**：⭐⭐⭐⭐☆；主要成本在合同条款结构化与动作日志归集。
- **优先级**：⭐⭐⭐⭐⭐；涉及合同义务与资金的场景优先。
