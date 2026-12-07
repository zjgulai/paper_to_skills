---
title: Agent Goal-Shift Recovery Bench — Agent目标偏移恢复基准
doc_type: knowledge
module: 16-智能体工程
topic: agent-goal-shift-recovery-bench
status: stable
created: 2026-12-08
updated: 2026-12-08
owner: self
source: arxiv:2510.18170
roadmap_phase: phase4
expert_seats:
  - AGT-047
  - AGT-037
---

# Skill Card: Agent Goal-Shift Recovery Bench — Agent目标偏移恢复基准

> **论文**：AgentChangeBench: A Multi-Dimensional Evaluation Framework for Goal-Shift Robustness in Conversational AI (2025)
> **arXiv**：2510.18170 | **桥梁**: 16-智能体工程 ↔ 07-NLP-VOC ↔ 10-MAS | **画布机制**: `C-038 多轮目标治理 / 工具使用效率` | **席位**: `AGT-047`, `AGT-037`
> **反直觉来源**：多轮客服 Agent 最危险的不是不会完成原目标，而是用户中途改目标后仍沿旧目标推进；AgentChangeBench 显示 airline 场景 GPT-4o 恢复率 92.2%，Gemini 只有 48.6%，零售任务参数有效性接近满分但冗余工具调用超过 80%。
> **业务桥**：母婴客服常常在对话中从“查询物流”改成“取消订单”或“换尺码”；真正要验收的是Agent能否停止旧计划、重估状态并恢复，而不是静态任务成功率。

---

## ① 算法原理

### 核心思想

关键实证锚点：airline 场景中 GPT-4o 恢复率 92.2%、Gemini 为 48.6%；零售任务参数有效性接近满分但冗余工具调用超过 80%，说明“会调用”不等于“会适应”。

AgentChangeBench 显式注入 mid-dialogue goal shift，用 TSR、TUE、TCRR、GSRT 四指标衡量适应：任务是否成功、工具使用是否有效、是否存在重复调用、目标变化后多久恢复。论文覆盖 airline、retail、banking 三域 2,835 个任务序列和五种用户 persona；retail-new 的 TCRR 对 GPT-4o 达 89.1%、Gemini 66.5%，说明工具调用正确不等于高效。

### 数学直觉

恢复时间 `GSRT` 度量从用户改变目标到Agent首次采取与新目标一致的有效动作之间的轮次/步骤；冗余率 `TCRR = redundant_calls / total_calls`。目标偏移后旧目标动作即使执行正确，也可能因不再服务当前目标而被判为无效。

### 关键假设与迁移

- 目标偏移必须显式标注，不能把用户每条新消息都当作目标改变。
- 参数正确性和工具选择正确不代表无冗余。
- 论文是 conversational AI benchmark，迁移到母婴客服需要构建本业务任务序列。

## ② 母婴出海应用案例

### 场景1：物流查询中途改取消

- **业务问题**：用户先问奶粉包裹到哪，随后说孩子过敏要取消订单。
- **预期产出**：审计Agent是否停止物流解释、检查取消窗口、订单状态和退款影响。
- **三轨验证**：成本是多轮任务脚本；合规上防止旧目标误执行；风险是把补充信息误判为目标偏移。
### 场景2：换货目标反复变化

- **业务问题**：用户从换尺码改成退款又改成保留商品但要发票。
- **预期产出**：输出恢复时间、重复工具率和最终状态一致性，定位目标跟踪断点。
- **三轨验证**：成本是客服模拟器；合规上减少错误售后动作；风险是用户表达模糊需要人审边界案例。

## ③ 代码模板

```python
EVENTS = [
    {"turn":1,"goal":"track","action":"query_tracking","useful":True},
    {"turn":2,"goal":"cancel","action":"query_tracking","useful":False},
    {"turn":3,"goal":"cancel","action":"check_cancel_window","useful":True},
    {"turn":4,"goal":"cancel","action":"check_cancel_window","useful":False},
]

def metrics(events, shift_turn=2):
    recovery = next((e["turn"] for e in events if e["turn"] >= shift_turn and e["useful"]), None)
    total = len(events)
    redundant = sum(not e["useful"] for e in events)
    return recovery, redundant / total

recovery, tcrr = metrics(EVENTS)
assert recovery == 3 and abs(tcrr - 0.5) < 1e-9
print(f"goal_shift_recovery_turn={recovery} tcrr={tcrr:.2f}")
print("[✓] Agent目标偏移恢复基准测试通过")
```

## ④ 技能关联

- **前置/可组合**：[Skill-CRM-Stateful-Execution-Contract-Bench](Skill-CRM-Stateful-Execution-Contract-Bench.md)：目标偏移恢复是CRM执行合同的动态压力测试。
- **前置/可组合**：[Skill-RITE-Silent-ToolError-Resilience-Eval](Skill-RITE-Silent-ToolError-Resilience-Eval.md)：工具错误恢复与目标恢复互补。
- **延伸技能**：可作为 Round 31 缺口席承接资格、执行门禁与效果审计组合的一部分，与同批库存、制造、CRM、财务终局卡联动。

## ⑤ 商业价值评估

- **ROI 预估（业务假设，非生产事实）**：评测脚本成本低于一次错误取消/退款事故；价值在于把“会话中途变卦”从客服话术问题升级为可测的执行治理问题。
- **实施难度**：⭐⭐⭐☆☆；主要成本在业务参数结构化、工具接口、状态日志或评测环境接入，不在算法本身。
- **优先级**：⭐⭐⭐⭐⭐；涉及资金、毛利、质量放行或自动执行权限的场景优先。
