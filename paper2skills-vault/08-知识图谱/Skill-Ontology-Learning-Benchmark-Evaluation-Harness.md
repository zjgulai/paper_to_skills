---
title: Ontology Learning Benchmark Evaluation Harness — 本体学习基准评估线束
doc_type: knowledge
module: 08-知识图谱
topic: ontology-learning-benchmark-evaluation-harness
status: stable
created: 2026-12-05
updated: 2026-12-05
owner: self
source: arxiv:2607.01977
roadmap_phase: phase4
expert_seats:
  - AGT-048
  - AGT-045
---

# Skill Card: Ontology Learning Benchmark Evaluation Harness — 本体学习基准评估线束

> **论文**：OntoLearner: A Modular Python Library for Ontology Learning with Large Language Models (2026)
> **arXiv**：2607.01977 | **桥梁**: 08-知识图谱 ↔ 12-ML基础 | **画布机制**: `C-054 阶段验证 / C-051 知识维护` | **席位**: `AGT-048`, `AGT-045`
> **反直觉来源**：论文强调本体学习失败模式会随 ontology 复杂度放大；只看一次 demo 或单域效果，不足以证明构建方法可用。
> **业务桥**：在把 LLM 自动建类目、属性、合规关系用于母婴知识库前，必须按 term typing、taxonomy discovery、relation extraction 三类任务分别验收。

---

## ① 算法原理

### 核心思想

把 ontology learning 当成可重复的 benchmark harness：统一数据集切分、统一任务输出、按复杂度和领域分层报告 precision/recall/F1，并设置不同任务的最低门禁。

### 数学直觉

对每个任务计算 `P=TP/(TP+FP)`, `R=TP/(TP+FN)`, `F1=2PR/(P+R)`。通过条件不是平均 F1 最高，而是关键任务分层达标：term typing 高精度、taxonomy 保结构、relation 允许较低召回但不得破坏 schema。

### 关键假设与迁移

- 评测集必须覆盖目标领域而不是只复用公开 demo。
- generated ontology 不得直接与 gold ontology 字符串比较，需考虑等价表达。
-  benchmark 结果只说明构建器能力，不证明业务知识正确。

## ② 母婴出海应用案例

### 场景1：母婴类目 ontology 构建器验收

- **业务问题**：LLM 可能正确识别 `CarSeat is-a ChildRestraint`，却漏掉 `harness` 与 `safety_standard` 的非分类关系。
- **预期产出**：输出三类任务分层 F1、失败样例和是否允许进入人工评审。
- **三轨验证**：成本是建设小型 gold set；合规上避免错误类目约束；风险是 gold set 过窄造成虚假高分。

### 场景2：供应商能力 ontology 评估

- **业务问题**：供应商能力关系比层级更重要，仅评估类别会把最关键风险漏掉。
- **预期产出**：relation extraction 单独设门禁并输出 schema violation。
- **三轨验证**：成本是标注与评审；合规上避免错误能力承诺；风险是领域漂移后阈值失效。

## ③ 代码模板

```python
from dataclasses import dataclass

@dataclass(frozen=True)
class Score:
    tp: int
    fp: int
    fn: int

def prf(s: Score) -> tuple[float, float, float]:
    p = s.tp / (s.tp + s.fp) if s.tp + s.fp else 0.0
    r = s.tp / (s.tp + s.fn) if s.tp + s.fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return round(p, 3), round(r, 3), round(f, 3)

def gate(task: str, s: Score) -> str:
    thresholds = {"term_typing": 0.80, "taxonomy": 0.65, "relation": 0.60}
    f = prf(s)[2]
    return "PASS" if f >= thresholds[task] else "REVIEW"

fixtures = {"term_typing": Score(9, 1, 1), "taxonomy": Score(7, 2, 3), "relation": Score(5, 3, 5)}
for task in sorted(fixtures):
    p, r, f = prf(fixtures[task])
    decision = gate(task, fixtures[task])
    print(f"{task}: P={p:.3f} R={r:.3f} F1={f:.3f} -> {decision}")
assert gate("term_typing", fixtures["term_typing"]) == "PASS"
assert gate("taxonomy", fixtures["taxonomy"]) == "PASS"
assert gate("relation", fixtures["relation"]) == "REVIEW"
print("[✓] 本体学习基准评估线束测试通过")
```

## ④ 技能关联

- **前置/可组合**：[Skill-Ontology-LLM-AutoBuild-SC](../24-标签工程/Skill-Ontology-LLM-AutoBuild-SC.md)：提供 LLM 自动建本体的既有实现。
- **前置/可组合**：[Skill-Ontology-Schema-Design](Skill-Ontology-Schema-Design.md)：提供人工设计本体 schema 基线。
- **前置/可组合**：[Skill-Model-Evaluation-Metrics](../12-ML基础/Skill-Model-Evaluation-Metrics.md)：提供分类/抽取指标解释口径。
- **延伸技能**：可作为 Round 12 知识库构建闭环的一环，与本轮其他构建、验证、演化卡组合使用。

## ⑤ 商业价值评估

- **ROI 预估（业务假设，非生产事实）**：首轮用 30 条 gold 样例挡住一次错误自动建库，可能避免数天返工；常态收益取决于 ontology 变更频率。
- **实施难度**：⭐⭐⭐☆☆；主要成本在 schema、fixture、审计接口或流程接入，不在算法本身。
- **优先级**：⭐⭐⭐⭐☆；涉及知识污染、权限、财务或合规红线的场景优先。
