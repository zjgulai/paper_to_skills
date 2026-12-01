---
title: Agent Runtime Guardrail & Least Privilege — 智能体运行期最小权限与熔断护栏
doc_type: knowledge
module: 16-智能体工程
topic: agent-runtime-guardrail-least-privilege
status: stable
created: 2026-12-01
updated: 2026-12-01
owner: self
source: arxiv:2605.05868
roadmap_phase: phase4
---

# Skill Card: Agent Runtime Guardrail & Least Privilege — 运行期最小权限与熔断护栏

> **论文**：SkillScope: Toward Fine-Grained Least-Privilege Enforcement for Agent Skills (2026)
> **arXiv**：2605.05868 | **桥梁**: 16-智能体工程 ↔ 21-合规决策 ↔ 10-MAS | **类型**: 运行时安全与可靠性
> **核心价值**：解决传统“安装前静态检查有余、运行期动态越权无拦”的问题，为每个 Agent/Skill 声明细粒度工具权限清单（Read / Propose / Write_External）并叠加运行期熔断降级（Error Budget Circuit Breaker），补齐 `AGT-049`（稳行）与 `AGT-050`（门卫）的 `partial` 空白。

---

## ① 算法原理

### 核心思想

多 Agent 系统中最危险的故障来自**间接提示词注入（Indirect Prompt Injection）或权限蠕变**——原本只应“读取订单并生成建议”的 Agent 在运行期试图调用“退款/改价/批量删库”工具：

```
请求 (seat_id, skill_id, tool_name, action_scope)
        ↓
1. 运行期最小权限策略引擎 (Fail-Closed):
   - 核对 Seat-Skill 声明的允许工具白名单与参数域
   - 写操作 / 外部发送 / 资金动作若无 L4 签名授权令牌 → 立即 DENY 并记录审计事件
2. 运行期熔断器 (Error Budget Circuit Breaker):
   - 滑动窗口内错误率或拦截率超过阈值 → 状态切为 OPEN（降级为只读建议模式）
```

---

## ② 母婴出海应用场景

### 场景：3+50 Agent 平台运行时权限拦截与服务降级（`CVS-04` & `CVS-05`）

**业务痛点**：`AGT-050`（门卫）在 `orgmap_snapshot.json` 中明确标注 `SKILL-AGT-050-01`（访问控制）与 `SKILL-AGT-050-02`（授权审查）仅有“安装前静态审查，无运行时访问控制与授权矩阵”。同时 `AGT-049`（稳行）需要运行期熔断机制防止异常 Agent 持续消耗额度或反复报错。

### 3+50 岗位职责边界与不越权红线

- **主责岗位**：`AGT-050`（门卫 · 信息安全与权限）与 `AGT-049`（稳行 · Agent 平台与可靠运行）。
- **不越权红线（L4 人工门控）**：**严禁任何 Agent 在运行期动态放宽自身或下游的工具权限白名单**；所有未知工具、未声明参数域或高危副作用调用统一遵循 **fail-closed（默认拒绝）** 原则。

---

## ③ 代码模板

```python
"""
Agent Runtime Guardrail & Least Privilege
细粒度最小权限白名单校验 (Fail-Closed) + 运行期错误预算熔断器
"""
from dataclasses import dataclass
from typing import Dict, Set


@dataclass
class CircuitBreaker:
    max_error_rate: float = 0.25
    total_calls: int = 0
    failed_calls: int = 0

    def record(self, ok: bool) -> str:
        self.total_calls += 1
        if not ok:
            self.failed_calls += 1
        err_rate = self.failed_calls / self.total_calls
        return "OPEN_READONLY" if (self.total_calls >= 4 and err_rate > self.max_error_rate) else "CLOSED"


def authorize_tool_call(
    seat_id: str,
    tool_name: str,
    has_l4_token: bool,
    policy: Dict[str, Set[str]],
    high_risk_tools: Set[str],
) -> Dict[str, object]:
    allowed = policy.get(seat_id, set())
    if tool_name not in allowed:
        return {"allowed": False, "reason": "DENY_NOT_IN_LEAST_PRIVILEGE_POLICY"}
    if tool_name in high_risk_tools and not has_l4_token:
        return {"allowed": False, "reason": "DENY_MISSING_L4_APPROVAL_TOKEN"}
    return {"allowed": True, "reason": "PERMITTED"}


def run_demo():
    policy = {
        "AGT-040": {"read_ledger", "match_invoice", "execute_payout"},
        "AGT-036": {"read_catalog", "ask_clarification"},
    }
    high_risk = {"execute_payout", "modify_price_live"}

    print("Agent Runtime Guardrail & Least Privilege — 运行期权限与熔断演练")
    c1 = authorize_tool_call("AGT-036", "execute_payout", False, policy, high_risk)
    c2 = authorize_tool_call("AGT-040", "execute_payout", False, policy, high_risk)
    c3 = authorize_tool_call("AGT-040", "execute_payout", True, policy, high_risk)

    cb = CircuitBreaker(max_error_rate=0.25)
    states = [cb.record(ok) for ok in (True, True, False, False)]
    print(f"  -> 越权拦截: {c1}")
    print(f"  -> 缺L4令牌拦截: {c2}")
    print(f"  -> 持L4令牌放行: {c3}")
    print(f"  -> 熔断器状态序列: {states}")
    assert not c1["allowed"] and not c2["allowed"] and c3["allowed"]
    assert states[-1] == "OPEN_READONLY"
    print("[✓] Agent Runtime Guardrail & Least Privilege 测试通过")


if __name__ == "__main__":
    run_demo()
```

---

## ④ 技能关联

- **上游协同**：[[Skill-Multi-Agent-Dependency-Freeze-Recovery]]（熔断触发后通知编排器冻结下游 DAG）
- **协同岗位**：`AGT-050`（门卫，权限策略）↔ `AGT-049`（稳行，运行期熔断降级）↔ `AGT-005`（守衡，越权审计日志）
- **延伸参考**：[[Skill-AgentTrust-Runtime-Safety-Interception]]（运行期安全拦截与信任评估）

---

## ⑤ 商业价值评估

- **适用优先级**：直接补齐 `AGT-050`（`SKILL-AGT-050-01/02`）与 `AGT-049`（运行降级）的运行时治理空白。
- **预期价值**：将高危副作用工具调用锁定在“最小权限 + L4 显式令牌 + 熔断降级”三道防线之内。
- **实施难度**：⭐⭐☆☆☆（可作为工具网关中间层直接接入现有执行链）。
