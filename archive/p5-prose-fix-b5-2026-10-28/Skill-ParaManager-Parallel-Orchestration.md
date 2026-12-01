---
title: ParaManager — 小模型主编排：Agent-as-Tool 并行子任务分解
doc_type: knowledge
module: 10-MAS
topic: paramanager-parallel-orchestration
status: stable
created: 2026-06-01
updated: 2026-10-28
owner: self
source: human+ai
roadmap_phase: phase3
---

# ParaManager — 小模型主编排：Agent-as-Tool 并行子任务分解

**来源**：Small Model as Master Orchestrator: Learning Unified Agent-Tool Orchestration with Parallel Subtask Decomposition | arXiv: 2604.17009 | 2026年4月
**核心模型**：ParaManager（Qwen3-4B），SFT + GRPO RL 训练

## ① 算法原理

**Agent-as-Tool 协议统一**：ParaManager 将传统系统中异构的 Agent（具有内部状态、多轮推理能力）和 Tool（无状态函数调用）统一为标准化的 `AgentAsTool` 接口。每个动作单元暴露相同的 `invoke(input) -> result` 接口，同时携带**显式状态反馈**（`status`, `progress`, `output`），让编排器无需了解底层实现差异即可统一调度。

**状态驱动的并行分解**：给定复合任务，`ParaManagerCore.decompose()` 基于当前任务状态（上下文、已完成子任务结果）动态分析依赖关系，将无依赖关系的子任务标记为同一执行批次，有依赖的子任务串联等待。这种「状态驱动 + 拓扑排序」的分解方式可适配多种任务结构。

**交叉验证减少错误**：并行执行完成后，`execute_parallel()` 对多个子结果进行交叉一致性验证——若两个子任务的输出存在矛盾（如市场空间数据与毛利预测方向冲突），自动触发重试或人工 flag，而串行执行因缺少对比基准无法发现此类错误。

**SFT + GRPO RL 训练**：ParaManager 通过 SFT 学习任务分解的基本模式，再用 GRPO（Group Relative Policy Optimization）强化学习优化编排奖励（任务完成率 + 并行效率），使 Qwen3-4B 在编排基准上超越 GPT-OSS-20B Majority Vote（+3.6 点），比串行编排提升 4.0 点。

## ② 母婴出海应用案例

### 场景一：WF-D 选品 5 维并行扫描

**问题**：选品分析需要市场空间、毛利测算、合规评估、KG 属性匹配、因果 Lift 预测 5 个维度，串行执行耗时约 5 分钟，严重影响选品决策效率。

**ParaManager 方案**：

```
任务分解（全部无依赖，同批并行执行）：
  SubTask-1: market_size_agent    → 市场空间评估（Amazon BSR + 搜索量趋势）
  SubTask-2: margin_calc_tool     → 毛利测算（FOB + 头程 + FBA 费用）
  SubTask-3: compliance_agent     → 合规检查（CPSC/FDA/CA Prop 65）
  SubTask-4: kg_attribute_tool    → KG 属性匹配（婴儿安全 / 年龄段标注）
  SubTask-5: causal_lift_agent    → 因果 Lift 预测（广告 ROAS lift 估计）

交叉验证：
  - SubTask-2 毛利 < 25% 且 SubTask-1 市场空间 < $10M → 自动 NO-GO
  - SubTask-3 合规阻塞 → 屏蔽 SubTask-2/4/5 结果，直接输出 BLOCKED

并行耗时：60s（vs 串行 300s，5× 加速）
```

**效果**：WF-D 选品扫描时间从 5 分钟降至 1 分钟，日处理选品数量从 12 → 60 个。

### 场景二：新品上架 SOP 并行化

**问题**：新品上架流程包含合规检查、图片生成、关键词研究三条串行流水线，总耗时约 45 分钟，阻塞上架节奏。

**ParaManager 方案**：

```
任务分解：
  批次 A（无依赖，并行执行）：
    SubTask-A1: compliance_3track_agent → 合规三轨验证（FDA/FTC/EPA）
    SubTask-A2: image_gen_agent         → 商业图片生成（Hero Shot × 6）
    SubTask-A3: keyword_research_tool   → 关键词研究（SP/SB 广告词）

  批次 B（依赖批次 A 全部完成）：
    SubTask-B1: listing_copy_agent  → 整合 A1~A3 结果生成 Listing 文案

ParaManager 协调：
  - A1 失败 → 标记 B1 为 BLOCKED，暂停上架
  - A2/A3 成功但 A1 仍在执行 → 继续等待，不提前汇总
```

**效果**：上架 SOP 总耗时从 45 分钟降至约 16 分钟（并行批次 A 约 15 分钟 + 批次 B 约 1 分钟）。

## ③ 代码模板

以下代码自包含（仅标准库 + `numpy`），内联复现三条核心机制：`AgentAsTool.invoke` 统一契约、`run_batches` 拓扑分层并行、`cross_validate` 并行结果交叉验证。演示用 `time.sleep` 模拟 Agent 耗时，用维度得分相对中位数的偏离替代论文的语义一致性检查；生产实现见 `paper2skills-code/mas/paramanager_parallel/model.py`。直接 `python3 -B -I` 可运行。

```python
"""ParaManager 自包含演示：Agent-as-Tool 统一契约 + 拓扑分层并行 + 交叉验证。"""

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from enum import Enum

import numpy as np


class Status(str, Enum):
    PENDING = "PENDING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    BLOCKED = "BLOCKED"


@dataclass
class SubTask:
    task_id: str
    agent: str
    deps: tuple[str, ...] = ()
    status: Status = Status.PENDING
    result: dict | None = None

    def ready(self, done: set[str]) -> bool:
        return all(dep in done for dep in self.deps)


class AgentAsTool:
    """有状态 Agent 与无状态 Tool 收敛为同一 invoke 契约：status / output / progress。"""

    def __init__(self, name: str, fn) -> None:
        self.name = name
        self._fn = fn

    def invoke(self, payload: dict) -> dict:
        try:
            return {"status": "success", "output": self._fn(**payload), "progress": 1.0}
        except Exception as exc:  # 单点失败不能拖垮整批并行
            return {"status": "failed", "output": None, "progress": 0.0, "error": str(exc)}


def run_batches(tasks: list[SubTask], agents: dict[str, AgentAsTool]) -> tuple[dict, list[str]]:
    """拓扑分层：无未完成依赖的任务同批并发，下一批等上一批全部落地。"""
    done: set[str] = set()
    results: dict = {}

    while True:
        batch = [t for t in tasks if t.status is Status.PENDING and t.ready(done)]
        if not batch:
            break
        with ThreadPoolExecutor(max_workers=len(batch)) as pool:
            outputs = list(pool.map(lambda t: (t, agents[t.agent].invoke({})), batch))
        for task, res in outputs:
            if res["status"] == "success":
                task.status, task.result = Status.COMPLETED, res["output"]
                done.add(task.task_id)
                results[task.task_id] = res["output"]
            else:
                task.status = Status.FAILED

    failed = {t.task_id for t in tasks if t.status is Status.FAILED}
    blocked: list[str] = []
    changed = True
    while changed:  # 不动点迭代，多级下游都要被阻塞
        changed = False
        for task in tasks:
            if task.status is Status.PENDING and failed & set(task.deps):
                task.status = Status.BLOCKED
                failed.add(task.task_id)
                blocked.append(task.task_id)
                changed = True
    return results, blocked


DIMENSIONS = ["market_size", "margin_calc", "compliance", "kg_attribute", "causal_lift"]


def cross_validate(results: dict) -> tuple[list[str], float]:
    """并行结果互为对照：规则冲突 + 维度得分相对中位数的偏离。"""
    flags: list[str] = []
    market, margin = results["market_size"], results["margin_calc"]
    if market["market_size_usd"] < 10_000_000 and margin["gross_margin_pct"] < 25:
        flags.append("LOW_MARKET_LOW_MARGIN")
    if results["compliance"]["blocked"]:
        flags.append("COMPLIANCE_BLOCKED")

    scores = np.array([results[k][s] for k, s in zip(
        DIMENSIONS, ["score", "score", "score", "match_score", "score"])])
    for task_id, dev in zip(DIMENSIONS, np.abs(scores - np.median(scores))):
        if dev > 0.25:
            flags.append(f"INCONSISTENT:{task_id}")
    return flags, float(np.average(scores))


def decide(flags: list[str], score: float) -> str:
    if "COMPLIANCE_BLOCKED" in flags:
        return "BLOCKED"
    if "LOW_MARKET_LOW_MARGIN" in flags:
        return "NO-GO"
    return "GO" if score >= 0.7 else "REVIEW"


def make_agents(*, scale: float = 1.0, compliance_raises: bool = False) -> dict[str, AgentAsTool]:
    """scale 只压时间不改结论；输出数据才是被校验的对象。"""

    def market_size():
        time.sleep(0.20 * scale)
        return {"market_size_usd": 50_000_000, "score": 0.85}

    def margin_calc():
        time.sleep(0.15 * scale)
        return {"gross_margin_pct": 38, "score": 0.80}

    def compliance():
        time.sleep(0.25 * scale)
        if compliance_raises:  # 执行失败才触发级联阻塞，业务判定 blocked 走交叉验证
            raise RuntimeError("CPSC 认证缺失，三轨验证无法完成")
        return {"blocked": False, "score": 0.90}

    def kg_attribute():
        time.sleep(0.10 * scale)
        return {"match_score": 0.72}

    def causal_lift():
        time.sleep(0.20 * scale)
        return {"roas_lift": 1.40, "score": 0.70}

    def image_gen():
        time.sleep(0.10 * scale)
        return {"images": 6}

    def keyword_research():
        time.sleep(0.10 * scale)
        return {"keywords": ["baby bottle sterilizer", "portable uv sterilizer"]}

    return {name: AgentAsTool(name, fn) for name, fn in [
        ("market_size_agent", market_size),
        ("margin_calc_tool", margin_calc),
        ("compliance_agent", compliance),
        ("kg_attribute_tool", kg_attribute),
        ("causal_lift_agent", causal_lift),
        ("image_gen_agent", image_gen),
        ("keyword_research_tool", keyword_research),
    ]}


def selection_tasks() -> list[SubTask]:
    return [SubTask("market_size", "market_size_agent"),
            SubTask("margin_calc", "margin_calc_tool"),
            SubTask("compliance", "compliance_agent"),
            SubTask("kg_attribute", "kg_attribute_tool"),
            SubTask("causal_lift", "causal_lift_agent")]


def listing_sop_tasks() -> list[SubTask]:
    return [SubTask("compliance_3track", "compliance_agent"),
            SubTask("image_gen", "image_gen_agent"),
            SubTask("keyword_research", "keyword_research_tool"),
            SubTask("listing_copy", "image_gen_agent",
                    deps=("compliance_3track", "image_gen", "keyword_research"))]


def main() -> None:
    print("=" * 64)
    print("ParaManager: Agent-as-Tool 契约 / 拓扑分层并行 / 交叉验证")
    print("=" * 64)

    agents = make_agents()

    t0 = time.perf_counter()
    for task in selection_tasks():
        agents[task.agent].invoke({})
    serial = time.perf_counter() - t0

    t0 = time.perf_counter()
    results, _ = run_batches(selection_tasks(), agents)
    parallel = time.perf_counter() - t0

    flags, score = cross_validate(results)
    verdict = decide(flags, score)
    print(f"\n[场景 A] WF-D 选品 5 维并行扫描")
    print(f"  维度结果: {sorted(results)}")
    print(f"  串行 {serial:.2f}s -> 并行 {parallel:.2f}s，加速 {serial / parallel:.1f}×")
    print(f"  综合分 {score:.3f} | 交叉验证: {flags or '无冲突'} | 结论: {verdict}")

    bad = {**results,
           "market_size": {"market_size_usd": 8_000_000, "score": 0.30},
           "margin_calc": {"gross_margin_pct": 18, "score": 0.28},
           "compliance": {"blocked": True, "score": 0.05}}
    bad_flags, bad_score = cross_validate(bad)
    print(f"  反例（市场 $8M + 毛利 18% + 合规阻塞）: {bad_flags} -> {decide(bad_flags, bad_score)}")

    sop_results, sop_blocked = run_batches(listing_sop_tasks(), make_agents(
        scale=0.4, compliance_raises=True))
    print(f"\n[场景 B] 新品上架 SOP：合规三轨执行失败")
    print(f"  批次 A 存活: {sorted(sop_results)} | 级联阻塞: {sop_blocked}")

    assert set(results) == set(DIMENSIONS), f"5 维结果不完整: {sorted(results)}"
    assert parallel < serial / 2, f"并行未生效: {parallel:.2f}s vs 串行 {serial:.2f}s"
    assert verdict == "GO" and not flags, f"健康商品误判 {verdict}: {flags}"
    assert "LOW_MARKET_LOW_MARGIN" in bad_flags, f"低市场低毛利未标记: {bad_flags}"
    assert "COMPLIANCE_BLOCKED" in bad_flags, f"合规阻塞未标记: {bad_flags}"
    assert decide(bad_flags, bad_score) == "BLOCKED", "合规阻塞优先级应高于 NO-GO"
    assert sop_blocked == ["listing_copy"], f"级联阻塞不符: {sop_blocked}"


main()
print("[✓] ParaManager-Parallel-Orchestration 测试通过")
```

## ④ 技能关联

**前置技能**（需先掌握）：
- [[Skill-Subagent-Decomposition]]：子 Agent 分解基础
- [[Skill-MAS-Orchestrator]]：MAS 编排基础模式
- （假设）[[Skill-DAG-Task-Decomposition-Planning]]：DAG 任务依赖建模
- （假设）[[Skill-Task-Adaptive-Topology]]：自适应拓扑编排

**延伸技能**（同批萃取，可直接组合）：
- [[Skill-SDOF-State-Constrained-Orchestration]]：状态机约束（同批萃取）
- [[Skill-Flowr-Supply-Chain-MAS]]：供应链场景的 MAS 实践

**可组合技能**：
- （假设）[[Skill-Cost-Aware-Agent-Scheduling]]：成本感知调度与并行预算控制
- （假设）[[Skill-Agentic-Workflow-Compilation]]：工作流编译优化
- （假设）[[Skill-Tool-Call-Decision-Framework]]：Tool 调用决策框架
- **关联**：[[Skill-Dynamic-Pricing-Elasticity]]

## ⑤ 商业价值

| 指标 | 数值 |
|------|------|
| vs 最强单模型基线（GPT-OSS-20B MV） | +3.6 点 |
| vs 串行编排 | +4.0 点 |
| WF-D 选品扫描加速 | 5× （5min → 1min）|
| 上架 SOP 加速 | 约 2.8×（45min → 16min）|
| 主编排模型规模 | Qwen3-4B（轻量可本地部署）|

**实施难度**：⭐⭐☆☆☆（Agent-as-Tool 接口统一为主要工作量）
**优先级**：⭐⭐⭐⭐⭐（所有多步骤工作流的并行化首选方案）
