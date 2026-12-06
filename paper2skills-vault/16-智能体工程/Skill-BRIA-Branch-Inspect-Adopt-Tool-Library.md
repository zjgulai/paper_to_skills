---
title: BRIA Branch Inspect Adopt Tool Library — 大型工具库的分支探索与按需采纳
doc_type: knowledge
module: 16-智能体工程
topic: bria-branch-inspect-adopt-tool-library
status: stable
created: 2026-12-08
updated: 2026-12-08
owner: self
source: arxiv:2610.22688
roadmap_phase: phase4
expert_seats:
  - AGT-047
---

# Skill Card: BRIA — 1897 个工具摆在面前时，agent 该怎么挑

> **论文**：Explore Separately, Adopt Selectively: Execution-Guided Tool Use over Large Tool Libraries (2026)
> **arXiv**：2610.22688 | **画布机制**: `C-051 经营知识整理与维护` | **席位**: `AGT-047`
> **反直觉来源**：企业工具目录膨胀后，通行解法是「按需检索工具塞进上下文」——但检索太多撑爆上下文且让选择更难，检索太少又藏起后续必需的能力。BRIA 的证明：问题不在检索精度而在探索架构——BRanch（在独立分支里分别探索）、Inspect（执行验证）、Adopt（只采纳有执行证据支撑的结果），即插即用不需要微调，在 PlanBench-XL + MCP-Atlas 合编的 1897 工具目录上支撑长工作流。工具选用是执行问题不是检索问题：没跑过的工具描述写得再好也不该信。
> **业务桥**：系统集成与业务工具席（AGT-047 接桥）面对企业工具目录膨胀（内部 API + MCP server + SaaS 连接器轻易破百）时的 agent 工具治理架构；业务需求转可复用执行能力的第一道关口就是「选对工具」。

---

## ① 算法原理

### 核心思想

企业 LLM agent 的工具目录持续增长，工作流演化时既要暴露新能力又不能撑爆上下文或选错工具。自适应检索（如 MCP-Zero）可以暴露新能力，但本质仍是一次性下注。BRIA（BRanch–Inspect–Adopt）把工具探索改成分支架构：候选工具路径在**独立分支**中分别执行探索（互不污染上下文），Inspect 阶段用执行结果验证各分支，Adopt 阶段只把有执行证据的结果并回主流——被采纳的结果继续支撑剩余任务。无需 LLM 微调，即插即用。

### 关键机制

- **分支隔离探索**：每条候选工具路径在独立分支执行，失败探索不污染主上下文——解决「探索成本」与「上下文预算」的矛盾。
- **执行证据采纳**：工具结果的采纳依据是执行验证而非描述匹配——描述可以撒谎，执行结果不会。
- **长工作流支撑**：工具调用及其结果在长工作流中累积，BRIA 的分支结构控制累积速度。
- **1897 工具实测目录**：PlanBench-XL + MCP-Atlas 合编单一目录，企业级规模验证。

### 关键数字

1897 个工具的合编目录（PlanBench-XL + MCP-Atlas）；无需微调即插即用；分支探索-按需采纳架构。

---

## ② 母婴出海应用案例

**系统集成与业务工具席（AGT-047 接桥）的工具目录治理**：母婴出海 agent 体系的工具面正在膨胀——亚马逊 SP-API 60+ 端点、Shopify 40+、ERP/物流/支付各十几个、内部数据服务若干，合计轻松破百且继续增长。BRIA 架构落地的三条规约：第一，**工具目录注册制**——所有可用工具统一登记（名称/能力/成本/权限级别），agent 不直接持有全量工具列表，按任务阶段分支探索；第二，探索分支有预算上限——每个任务阶段的并行探索分支数设上限（如 3 条），探索成本计入任务成本分账，防止「为了省检索精度而无限探索」；第三，**采纳审计日志强制**——每次 Adopt 记录执行证据（调用参数、返回摘要、耗时），未执行验证的工具结果不得进入决策链；这条同时是后续 AT-AT 轨迹优化的数据源。红线：涉及写操作（改价/下单/退款）的工具禁止分支探索式试错——写操作工具必须在主流程显式授权后调用，分支探索只适用于只读工具。

---

## ③ 代码模板

```python
"""BRIA 工具治理：目录注册制、分支预算、执行证据采纳、写操作探索禁区"""

EXPLORATION_BRANCH_CAP = 3

def tool_registry_check(catalog: dict, task_tools: list) -> dict:
    unregistered = [t for t in task_tools if t not in catalog]
    return {"pass": not unregistered, "unregistered": unregistered,
            "note": "未登记工具禁止使用（目录注册制）"}

def exploration_budget(branches: list) -> dict:
    if len(branches) > EXPLORATION_BRANCH_CAP:
        return {"pass": False, "reason": f"分支 {len(branches)} > 上限 {EXPLORATION_BRANCH_CAP}，探索成本失控"}
    return {"pass": True, "cost_charged": len(branches)}

def adopt_gate(branch_result: dict) -> dict:
    """采纳门：执行证据是采纳的唯一依据"""
    if not branch_result.get("executed"):
        return {"adopt": False, "reason": "未执行验证，描述匹配不足为信（描述可以撒谎执行不会）"}
    evidence = branch_result.get("evidence", {})
    complete = all(k in evidence for k in ("params", "result_summary", "latency_ms"))
    return {"adopt": complete, "audit_log": evidence if complete else None,
            "reason": None if complete else "证据不全（需参数/结果摘要/耗时）"}

def write_op_guard(tool: dict, context: str) -> dict:
    """写操作工具禁止分支探索"""
    if tool.get("mutates") and context == "exploration_branch":
        return {"allow": False, "reason": "写操作禁止探索式试错，须主流程显式授权"}
    return {"allow": True}

# 场景 1：未注册工具拦截
catalog = {"sp_api_get_orders": {}, "shopify_get_products": {}}
r = tool_registry_check(catalog, ["sp_api_get_orders", "random_api"])
assert not r["pass"] and "random_api" in r["unregistered"]

# 场景 2：分支超限拦截
assert not exploration_budget([{"b": i} for i in range(5)])["pass"]
assert exploration_budget([{"b": 1}, {"b": 2}])["cost_charged"] == 2

# 场景 3：未执行结果拒绝采纳
assert not adopt_gate({"executed": False})["adopt"]
g = adopt_gate({"executed": True, "evidence": {"params": {"asin": "B0X"}, "result_summary": "库存 42", "latency_ms": 310}})
assert g["adopt"] and g["audit_log"]["result_summary"] == "库存 42"

# 场景 4：写操作分支探索拦截
assert not write_op_guard({"mutates": True, "name": "update_price"}, "exploration_branch")["allow"]
assert write_op_guard({"mutates": False, "name": "get_price"}, "exploration_branch")["allow"]
print(f"[✓] BRIA 治理：注册制、分支上限 {EXPLORATION_BRANCH_CAP}、执行证据采纳门、写操作探索禁区")
```


---

## ④ 技能关联

- 同席优化配对：[Skill-ATAT-Trace-Driven-Toolset-Optimization](Skill-ATAT-Trace-Driven-Toolset-Optimization.md)——本卡管「选对工具」、AT-AT 管「磨利工具」，采纳审计日志即为 AT-AT 轨迹优化数据源，AGT-047 双卡闭环
- 企业语料导航同席卡：[Skill-Enterprise-Corpus-Skill-Navigation-Compiler](Skill-Enterprise-Corpus-Skill-Navigation-Compiler.md)——技能导航编译与工具库治理的知识层互补
- 静默失败检测参照：[Skill-ArrivalBench-Pipeline-Replay-Silent-Failure](../22-数据采集工程/Skill-ArrivalBench-Pipeline-Replay-Silent-Failure.md)——执行证据优先于表面成功的同一哲学

---

## ⑤ 商业价值评估

| 维度 | 评估 |
|---|---|
| 落地难度 | 中——分支架构需执行框架支持，但无需模型微调 |
| 效果杠杆 | 中-高——工具目录膨胀是企业 agent 化的确定性趋势，架构先行避免重构 |
| 风险点 | 分支探索成本失控（已编码上限）；写操作试错事故（已编码禁区） |
| 母婴适配 | 多平台多系统工具面现状即破百，注册制+分支治理直接适用 |
