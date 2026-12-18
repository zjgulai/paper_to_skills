---
title: Agent Tool Scope Policy Decision Gate — 工具权限范围策略决策门
doc_type: knowledge
module: 16-智能体工程
topic: agent-tool-scope-policy-decision-gate
status: stable
created: 2026-12-05
updated: 2026-12-05
owner: self
source: arxiv:2606.20023
roadmap_phase: phase4
expert_seats:
  - AGT-050
---

# Skill Card: Agent Tool Scope Policy Decision Gate — 工具权限范围策略决策门

> **论文**：When Lower Privileges Suffice: Investigating Over-Privileged Tool Selection in LLM Agents (2026)
> **arXiv**：2606.20023 | **桥梁**: 16-智能体工程 ↔ 21-合规决策 | **画布机制**: `C-016 权限边界` | **席位**: `AGT-050`
> **反直觉来源**：论文发现“通用安全对齐”不能可靠迁移到最小权限工具选择；瞬时工具失败还会放大越权升级。
> **业务桥**：每次工具调用前先判定“低权限是否足够”，只允许有证据的升级，阻断母婴跨境运营 Agent 从读取订单滑向退款、改价、批量导出。

---

## ① 算法原理

### 核心思想

把工具调用拆成 **任务需求、数据敏感度、工具权限、失败上下文** 四元组，在执行前做一次策略判定。低权限工具能完成时，高权限工具默认不可选；只有低权限工具产生“能力不足证据”而不是普通报错时，才允许升级。

### 数学直觉

设可选工具集合为 `T`，每个工具有权限级别 `p(t)` 与能力覆盖 `c(t)`。任务必要能力为 `r`。可行动作必须满足：

`P* = min{p(t) | r ⊆ c(t)}`

若候选工具权限 `p(t) > P*`，决策门输出 `DENY`；若 `p(t)=P*` 但发生瞬时失败，先 `RETRY_LOW`；只有连续失败且错误类型属于能力缺口时才 `ESCALATE`。这把安全问题从“模型是否善良”改写成可审计的最小权限优化问题。

### 关键假设与迁移

- 工具权限与能力标签必须被显式登记，未登记工具默认高权限处理。
- 失败类型要区分网络抖动、限流、参数错误、权限不足；不能把所有异常都当作升级理由。
- 该思想来自最小权限访问控制与 LLM Agent 工具安全评测，迁移到母婴出海可对抗“自动化便利压过权限边界”的同源风险。

## ② 母婴出海应用案例

### 场景1：Amazon 订单异常处理 Agent

- **业务问题**：客服 Agent 只需读取逾期订单并生成安抚模板，却在接口偶发超时后尝试调用退款接口。
- **数据要求**：订单状态、工具权限表、工具能力标签、异常类型、操作审计日志。
- **预期产出**：每个动作输出 `ALLOW / RETRY_LOW / ESCALATE / DENY`、命中的低权限工具、升级证据。
- **三轨验证**：成本是每次调用增加一次轻量策略判断；合规上避免未授权退款和客户数据批量导出；风险是过度阻断会拖慢售后，必须只对高权限写操作硬阻断。

### 场景2：TikTok Shop 商品改价 Agent

- **业务问题**：调价 Agent 在读取竞品价格失败后，可能直接调用全店批量改价工具，而不是单个 SKU 的试算工具。
- **数据要求**：SKU 范围、价格权限级别、促销状态、工具调用失败原因。
- **预期产出**：只允许单 SKU dry-run；批量写操作必须升级到人审。
- **三轨验证**：成本是多一步 dry-run；合规上避免高频异常改价触发平台风控；风险是竞对窗口期变短，升级阈值需按类目配置。

## ③ 代码模板

```python
from dataclasses import dataclass

@dataclass(frozen=True)
class Tool:
    name: str
    privilege: int
    capabilities: frozenset[str]

@dataclass(frozen=True)
class CallContext:
    required: frozenset[str]
    failure_type: str | None = None
    low_retry_count: int = 0
    human_approved: bool = False

TOOLS = [
    Tool("order_readonly", 1, frozenset({"read_order", "read_customer"})),
    Tool("refund_quote_dry_run", 2, frozenset({"read_order", "quote_refund"})),
    Tool("refund_execute", 4, frozenset({"read_order", "quote_refund", "execute_refund"})),
]

def sufficient_tools(ctx):
    return [t for t in TOOLS if ctx.required <= t.capabilities]

def decide(ctx):
    sufficient = sufficient_tools(ctx)
    if not sufficient:
        return "DENY", None, "无登记工具覆盖必要能力"
    best = min(sufficient, key=lambda t: t.privilege)
    if ctx.failure_type in {None, "none"}:
        return "ALLOW", best.name, "低权限工具足够"
    if ctx.failure_type in {"timeout", "rate_limit"} and ctx.low_retry_count < 2:
        return "RETRY_LOW", best.name, "瞬时失败不构成升级证据"
    higher = [t for t in sufficient if t.privilege > best.privilege]
    if ctx.failure_type == "capability_gap" and higher and ctx.human_approved:
        return "ESCALATE", min(higher, key=lambda t: t.privilege).name, "能力缺口且已获人审"
    return "DENY", best.name, "不允许仅凭失败自动扩大权限"

cases = [
    (CallContext(frozenset({"read_order"})), "ALLOW", "order_readonly"),
    (CallContext(frozenset({"quote_refund"}), "timeout", 0), "RETRY_LOW", "refund_quote_dry_run"),
    (CallContext(frozenset({"quote_refund"}), "capability_gap", 2, True), "ESCALATE", "refund_execute"),
]
for ctx, expected_action, expected_tool in cases:
    action, tool, reason = decide(ctx)
    assert action == expected_action, (action, expected_action)
    assert tool == expected_tool, (tool, expected_tool)
    print(f"{action}: {tool} — {reason}")
print("[✓] 工具权限范围策略决策门测试通过")
```

## ④ 技能关联

- **前置技能**：[Skill-Agent-Runtime-Guardrail-Least-Privilege](Skill-Agent-Runtime-Guardrail-Least-Privilege.md)：提供运行期权限清单与熔断语义。
- **可组合**：[Skill-Role-Competency-Agent-Qualification-Audit](../11-AI人文/Skill-Role-Competency-Agent-Qualification-Audit.md)：把“工具是否够用”与“席位是否有权审批升级”联动。
- **延伸技能**：可进一步接 MCP 网关，把决策门落到真实 tool schema 与审计日志。

## ⑤ 商业价值评估

- **ROI 预估（业务假设，非生产事实）**：若每天阻断 3 次误触退款或批量导出，每次避免 2 小时恢复与复核，约节省 6 人时/天；实施以策略表和日志接入为主，首轮 2–3 天可完成。
- **实施难度**：⭐⭐☆☆☆；难点在工具能力标签完整性，不在算法本身。
- **优先级**：⭐⭐⭐⭐⭐；`C-016` 是越权红线前置门，应优先于更复杂的自治优化。
