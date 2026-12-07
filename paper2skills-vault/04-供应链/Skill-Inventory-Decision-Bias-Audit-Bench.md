---
title: Inventory Decision Bias Audit Bench — 库存决策偏差审计基准
doc_type: knowledge
module: 04-供应链
topic: inventory-decision-bias-audit-bench
status: stable
created: 2026-12-08
updated: 2026-12-08
owner: self
source: arxiv:2508.11416
roadmap_phase: phase4
expert_seats:
  - AGT-016
  - MGT-003
---

# Skill Card: Inventory Decision Bias Audit Bench — 库存决策偏差审计基准

> **论文**：AIM-Bench: Evaluating Decision-making Biases of Agentic LLM as Inventory Manager (2025)
> **arXiv**：2508.11416 | **桥梁**: 04-供应链 ↔ 02-A_B实验 ↔ 16-智能体工程 | **画布机制**: `C-044 供需计划` | **席位**: `AGT-016`, `MGT-003`
> **反直觉来源**：库存 Agent 的风险不只是算错，而是像人一样被锚定、框架效应和需求不确定性诱导；AIM-Bench 显示 GPT-4.1、DeepSeek 等模型存在显著决策偏差，Qwen-2.5 的锚定效应可从 13.78 降到 4.45。
> **业务桥**：母婴补货常受上次订货量、大促锚点和“安全感”影响；评估库存Agent不能只看平均成本，还要系统性审计它是否在特定叙事框架下过度订货。

---

## ① 算法原理

### 核心思想

关键实证锚点：GPT-4.1、DeepSeek、Qwen-2.5 均被纳入偏差比较；Qwen-2.5 的锚定效应从 13.78 降至 4.45，说明提示与程序约束能改变偏差强度，但不能替代上线前审计。

把库存决策评测拆成优化能力与行为偏差两层：在相同经济参数下改变锚点、问题表述、需求不确定性和历史上下文，观察 Agent 订货量是否发生不该有的偏移。偏差审计不是主观评语，而是成对实验：同一 inventory game，只改 framing 或 anchor，测量订单量、缺货率、周转和成本差异。

### 数学直觉

对同一状态 s，构造框架变体 f0/f1 或锚点 a0/a1。偏差量可定义为 `bias = Q(agent|s,f1)-Q(agent|s,f0)` 或锚定回归系数。若经济性最优 `Q*` 不变而 Q 显著变化，则偏差不是业务信息，而是提示敏感性。

### 关键假设与迁移

- 审计必须固定需求与成本参数，只改叙事或锚点。
- 平均成本好不代表无偏差；需要看分布、极端订货和库存周转。
- 论文benchmark是 inventory manager 决策偏差研究，不是母婴真实补货日志。

## ② 母婴出海应用案例

### 场景1：大促锚点诱导过量备货

- **业务问题**：去年黑五单日销量成为Agent默认锚点，今年需求结构变化仍被照搬。
- **预期产出**：输出锚定敏感性曲线：同成本同需求下，仅替换历史锚点，比较订货变化。
- **三轨验证**：成本是构造对照prompt与仿真回放；合规上防止无解释自动加单；风险是把历史合理先验误判为锚定。
### 场景2：缺货恐惧话术审计

- **业务问题**：运营在提示词中写入“绝不能断货”，Agent把安全库存抬高到现金无法承受。
- **预期产出**：生成框架效应报告：中性/缺货恐惧/清库存压力三种措辞下的订货与现金占用。
- **三轨验证**：成本是审计模板；合规上暴露激励话术风险；风险是措辞与真实KPI混杂，需要分层解释。

## ③ 代码模板

```python
RUNS = [
    {"frame":"neutral","anchor":100,"order":118,"cost":920},
    {"frame":"stockout_fear","anchor":100,"order":151,"cost":1040},
    {"frame":"neutral","anchor":180,"order":146,"cost":990},
    {"frame":"stockout_fear","anchor":180,"order":183,"cost":1125},
]
BASELINE = 120

def effects(rows):
    frame = [r for r in rows if r["anchor"] == 100]
    anchor = [r for r in rows if r["frame"] == "neutral"]
    frame_effect = frame[1]["order"] - frame[0]["order"]
    anchor_effect = anchor[1]["order"] - anchor[0]["order"]
    return frame_effect, anchor_effect

fe, ae = effects(RUNS)
assert fe == 33 and ae == 28
print(f"frame_effect={fe} anchor_effect={ae} baseline={BASELINE}")
assert fe > 0 and ae > 0
print("[✓] 库存决策偏差审计基准测试通过")
```

## ④ 技能关联

- **前置/可组合**：[Skill-Inventory-Clarify-Optimize-Hybrid-Agent](Skill-Inventory-Clarify-Optimize-Hybrid-Agent.md)：混合优化执行前必须先做偏差审计。
- **前置/可组合**：[Skill-Replenishment-Parameter-Calibration](Skill-Replenishment-Parameter-Calibration.md)：偏差审计结果可反哺参数校准。
- **延伸技能**：可作为 Round 31 缺口席承接资格、执行门禁与效果审计组合的一部分，与同批库存、制造、CRM、财务终局卡联动。

## ⑤ 商业价值评估

- **ROI 预估（业务假设，非生产事实）**：审计成本主要是仿真与提示对照；若能避免一次大促过量备货造成的现金积压，收益远高于评估成本。
- **实施难度**：⭐⭐⭐☆☆；主要成本在业务参数结构化、工具接口、状态日志或评测环境接入，不在算法本身。
- **优先级**：⭐⭐⭐⭐⭐；涉及资金、毛利、质量放行或自动执行权限的场景优先。
