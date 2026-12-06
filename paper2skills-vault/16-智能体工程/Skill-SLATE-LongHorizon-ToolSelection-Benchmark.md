---
title: SLATE Long-Horizon Tool Selection — 千级工具池里的长程执行：3B-12B 模型集体不达标
doc_type: knowledge
module: 16-智能体工程
topic: slate-longhorizon-toolselection-benchmark
status: stable
created: 2026-12-08
updated: 2026-12-08
owner: self
source: arXiv:2611.03982
roadmap_phase: phase4
expert_seats:
  - AGT-047
---

# Skill Card: SLATE — 工具库膨胀到千级时，小模型的失败不是选错而是中途迷路

> **论文**：SLATE: Benchmarking Long-Horizon API Selection and Tool Use (2026)
> **arXiv**：2611.03982 | **画布机制**: `C-048 系统集成与工具` | **席位**: `AGT-047`
> **反直觉来源**：现有工具使用 benchmark 几乎全是几十工具、几步调用的玩具规模。SLATE 是首个 **~1,000 工具池 × 长程多步 × 确定性结果验证**的基准——结论刺耳：3B-12B 参数的开源模型远不达标，失败模式不是单步选错 API 而是**长程执行中的目标漂移与上下文丢失**。工具数量与链长是双重非线性难度放大器。
> **业务桥**：系统集成与工具席（AGT-047 接桥）的 agent 工具架构边界——别指望小模型在膨胀的工具库里长程自治，工具分层与路由是架构责任不是模型责任。

---

## ① 算法原理

### 核心思想

工具使用能力评测的真实化需要三个维度同时到位：工具池规模（~1,000 逼近真实企业系统）、任务链长度（多步依赖）、结果可判定性（确定性验证非 LLM 评判）。SLATE 发现三者叠加后性能断崖——单步准确率尚可的模型在长程链条中复合失败。

### 关键机制

- **千级工具池**：检索与选择的搜索空间爆炸，相似工具混淆。
- **长程依赖链**：后续调用依赖前序输出，错误沿链传播。
- **确定性验证**：终态结果可程序判定，排除 LLM-as-judge 噪声。

### 关键数字

~1,000 工具；首个长程+确定性结果基准；3B-12B 模型集体远不达标。

---

## ② 母婴出海应用案例

**AGT-047 接桥的集成架构军规**：企业 agent 接入的系统在膨胀——ERP/广告后台/物流追踪/客服工单/库存/评论 API 轻松破百，内部封装后破千不是危言耸听。三条军规：第一，**工具分层路由**——千级工具绝不平铺给模型：按业务域分命名空间（ads/inventory/cs/logistics），路由层先选域、域内再选工具，把千级选择压缩成两级各几十级选择——**架构吃掉难度，别甩给模型**；第二，**长程任务断点续传**——超过 5 步的工具链必须中间落盘状态（每步输出+当前目标），断链重试从断点恢复而非从头再来，上下文丢失是长程失败主因；第三，**小模型适用边界**——本地/低成本小模型（3B-12B）只能用于单域内 3 步以内短链任务，跨域长程任务必须用旗舰模型或显式工作流编排——选型时用「最长链长×工具池规模」两轴定模型档位，别用单步准确率自欺。

---

## ③ 代码模板

```python
"""集成架构：分层路由压缩搜索、断点续传、模型档位两轴选型"""

def hierarchical_routing(task: str, namespaces: dict) -> dict:
    """千级工具两级压缩：先选域再选工具"""
    ns = route_to_namespace(task)  # 一级：域选择
    candidates = namespaces.get(ns, [])
    return {"namespace": ns, "pool_size": len(candidates),
            "rule": "千级选择压缩为两级各几十级——架构吃难度"}

def route_to_namespace(task: str) -> str:
    for kw, ns in [("广告", "ads"), ("库存", "inventory"), ("物流", "logistics")]:
        if kw in task:
            return ns
    return "general"

CHECKPOINT_THRESHOLD = 5

def checkpoint_policy(chain_length: int) -> dict:
    """超 5 步必须断点续传"""
    need = chain_length > CHECKPOINT_THRESHOLD
    return {"checkpoint_required": need,
            "rule": "断链从断点恢复——上下文丢失是长程失败主因" if need else "短链可直通"}

def model_tier_gate(chain_length: int, pool_size: int, model_size_b: int) -> dict:
    """两轴定档：链长×池规模"""
    if model_size_b <= 12 and (chain_length > 3 or pool_size > 100):
        return {"approved": False,
                "rule": "小模型仅限单域 3 步内短链——别用单步准确率自欺"}
    return {"approved": True}

# 场景 1：分层路由
r = hierarchical_routing("查广告投放状态", {"ads": ["a1"] * 40, "inventory": ["i1"] * 30})
assert r["namespace"] == "ads" and r["pool_size"] == 40

# 场景 2：断点策略
assert checkpoint_policy(8)["checkpoint_required"]
assert not checkpoint_policy(3)["checkpoint_required"]

# 场景 3：小模型边界
g = model_tier_gate(chain_length=6, pool_size=500, model_size_b=7)
assert not g["approved"]
assert model_tier_gate(chain_length=2, pool_size=20, model_size_b=7)["approved"]
print(f"[✓] SLATE 架构：分层路由池 {r['pool_size']}、断点阈值 5 步、两轴选型门禁")
```


---

## ④ 技能关联

- 同席工具治理配对：[Skill-ATAT-Trace-Driven-Toolset-Optimization](Skill-ATAT-Trace-Driven-Toolset-Optimization.md)——工具集瘦身降低池规模，与分层路由互为表里
- 工具库架构：[Skill-BRIA-Branch-Inspect-Adopt-Tool-Library](Skill-BRIA-Branch-Inspect-Adopt-Tool-Library.md)——1897 工具目录的组织经验
- 静默错误同域：[Skill-RITE-Silent-ToolError-Resilience-Eval](Skill-RITE-Silent-ToolError-Resilience-Eval.md)——长程链中的静默失败复合放大

---

## ⑤ 商业价值评估

| 维度 | 评估 |
|---|---|
| 落地难度 | 中——分层路由与断点机制需架构投入 |
| 效果杠杆 | 高——避免小模型长程任务的隐性失败成本 |
| 风险点 | 路由层自身的准确率成为新瓶颈 |
| 母婴适配 | 多平台多系统集成场景，工具膨胀最快 |
