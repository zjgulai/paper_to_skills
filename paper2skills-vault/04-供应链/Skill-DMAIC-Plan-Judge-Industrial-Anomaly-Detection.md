---
title: DMAIC Plan-Judge Industrial Anomaly Detection — DMAIC 先规划后裁判工业异常检测
doc_type: knowledge
module: 04-供应链
topic: dmaic-plan-judge-industrial-anomaly-detection
status: stable
created: 2026-12-05
updated: 2026-12-05
owner: self
source: arxiv:2606.04599
roadmap_phase: phase4
expert_seats:
  - AGT-018
---

# Skill Card: DMAIC Plan-Judge Industrial Anomaly Detection — DMAIC 先规划后裁判工业异常检测

> **论文**：Plan First, Judge Later, Run Better: A DMAIC-Inspired Agentic System for Industrial Anomaly Detection (2026)
> **arXiv**：2606.04599 | **桥梁**: 04-供应链 ↔ 09-DataAgent-LLM | **画布机制**: `C-026 产品验证 / C-050 候选形成` | **席位**: `AGT-018`
> **反直觉来源**：既有工业异常检测 agent 的主流是「上手就跑、边错边改」，论文反着来——真正的差距不在执行层而在策略层；先花一倍的规划时间反而总成本更低，因为一个预训练的 execution-free judge 能在不付运行代价的前提下把糟糕策略直接淘汰在纸面。
> **业务桥**：母婴代工厂 IQC 来料检验面对新项目总是要拿真实批次试错调参，错一次就是一批误放或误杀；把「试出来的经验」换成「先在纸面排序再上线」，本质是把质量成本从物理世界转移到仿真评估世界。

---

## ① 算法原理

### 核心思想

借鉴 DMAIC 质量管理框架（Define-Measure-Analyze-Improve-Control）把工业异常检测重构为「Plan First, Judge Later」：先把异构参考资料（数据手册、历史报告、工艺规范）蒸馏为标准化 SOP，再基于 SOP 生成候选检测策略，最后用预训练的 execution-free judge 对候选策略排序——不付真实运行代价就淘汰劣策略。论文在图像/时序/文本/表格四种模态上测得平均检测性能超可应用 agentic baseline 37.76%。关键机制是 judge 与执行的解耦：排序在策略空间完成，执行只在最优策略上发生一次。

### 数学直觉

策略选择的期望成本：`E[cost(pi)] = run_cost + miss_rate(pi) * miss_penalty + false_alarm(pi) * false_penalty`。execution-free judge 用代理分数 `J(pi, SOP)` 近似真实期望成本，只要排序保持单调，`argmin J` 与 `argmin E[cost]` 一致即可，不要求绝对精度——这是「免执行评估」可行的理论前提。

### 关键假设与迁移

- 37.76% 是相对可应用 baseline 的平均提升，依赖 SOP 蒸馏质量；参考文档缺失或过时的新产线，蒸馏先行投资不可省。
- judge 预训练分布外的策略形态（全新传感器组合）排序可靠性下降，需要定期用真实运行结果回灌校准。
- 「只执行最优策略一次」假设环境平稳；产线漂移快时须周期重跑 judge 排序。

## ② 母婴出海应用案例

### 场景1：新项目 IQC 来料检验策略纸面评审

- **业务问题**：新供应商硅胶奶嘴首批来料，检验策略直接照搬旧项目，把一批硬度超标的物料误放进产线。
- **预期产出**：检验策略评审报告列出 3-5 个候选策略（全检/抽检/AQL 组合+测量项组合），每个附 judge 评分、预期漏检率、单批检验成本，评审会直接在纸面上定案。
- **三轨验证**：成本是 SOP 蒸馏与历史检验数据整理；合规上安全关键物料必须保留人工复检位；风险是 judge 评分未覆盖供应商系统性造假。

### 场景2：多模态产线数据统一检测规划

- **业务问题**：产线同时有图像（外观）、时序（温度压力）、文本（巡检记录）、表格（工单），四套检测各自为政，跨模态异常漏判。
- **预期产出**：统一检测规划书按模态组合生成策略矩阵，标注每种组合的证据互补关系与冗余成本。
- **三轨验证**：成本是多模态数据对齐；合规上图像数据涉及工人肖像须脱敏；风险是模态间时间戳不齐导致伪相关。

## ③ 代码模板

```python
from dataclasses import dataclass

@dataclass(frozen=True)
class Strategy:
    name: str
    coverage: float
    unit_cost: float
    complexity: int

def execution_free_judge(s: Strategy, sop_requirements: dict) -> float:
    req_cov = sop_requirements["min_coverage"]
    budget = sop_requirements["budget"]
    if s.coverage < req_cov or s.unit_cost > budget:
        return -1.0
    score = s.coverage * 1000 - s.unit_cost - s.complexity * 2
    return round(score, 1)

sop = {"min_coverage": 0.9, "budget": 30.0}
candidates = [
    Strategy("full-inspection", 0.99, 45.0, 3),
    Strategy("aql-tightened", 0.95, 22.0, 2),
    Strategy("aql-normal", 0.88, 12.0, 1),
    Strategy("statistical-sampling", 0.93, 18.0, 2),
]
ranked = []
for s in candidates:
    j = execution_free_judge(s, sop)
    verdict = "eliminated-on-paper" if j < 0 else f"score={j}"
    print(f"{s.name}: {verdict}")
    if j >= 0:
        ranked.append((j, s.name))
ranked.sort(reverse=True)
assert len(ranked) == 2, "over-budget and under-coverage strategies must be eliminated before any physical trial"
winner = ranked[0][1]
print(f"paper-ranking winner: {winner} -> only this one earns a real production trial")
assert winner == "aql-tightened"
saved = len(candidates) - len(ranked)
print(f"physical trials avoided: {saved}/{len(candidates)} candidates never touched a real batch")
print("[✓] DMAIC 先规划后裁判工业异常检测测试通过")
```

## ④ 技能关联

- **前置/可组合**：[Skill-Manufacturing-Causal-Diagnostic-Copilot](Skill-Manufacturing-Causal-Diagnostic-Copilot.md)：本卡排序产出的最优策略由诊断流水线执行与归因。
- **前置/可组合**：[Skill-Enterprise-Transactional-Agent-Reliability-Gym](../16-智能体工程/Skill-Enterprise-Transactional-Agent-Reliability-Gym.md)：执行层事务可靠性评估。
- **延伸技能**：SOP 蒸馏方法可迁移到客服话术、合规审查等非制造场景的策略生成。

## ⑤ 商业价值评估

- **ROI 预估（业务假设，非生产事实）**：核心价值是把检验策略试错从物理批次转移到纸面评审，避免误放批次的客诉与召回风险敞口；次要价值是检验成本本身随策略优化下降。
- **实施难度**：⭐⭐⭐☆☆；SOP 蒸馏是文档工程，judge 校准需要历史检验记录。
- **优先级**：⭐⭐⭐⭐☆；新项目导入与供应商切换的高发期优先。
