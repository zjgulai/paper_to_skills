---
title: Expert Review Knowledge Expansion RoA Gate — 专家审阅知识扩边回报门
doc_type: knowledge
module: 08-知识图谱
topic: expert-review-knowledge-expansion-roa-gate
status: stable
created: 2026-12-05
updated: 2026-12-05
owner: self
source: arxiv:2609.04442
roadmap_phase: phase4
expert_seats:
  - AGT-048
  - AGT-005
---

# Skill Card: Expert Review Knowledge Expansion RoA Gate — 专家审阅知识扩边回报门

> **论文**：GRACE: Graph-Grounded Reflective Agent Copilot Engine for Expert-in-the-Loop Knowledge Expansion (2026)
> **arXiv**：2609.04442 | **桥梁**: 08-知识图谱 ↔ 21-合规决策 | **画布机制**: `C-050 经验候选 / C-054 阶段验证` | **席位**: `AGT-048`, `AGT-005`
> **反直觉来源**：论文把 hallucination 问题改写成知识扩边问题：最值得专家看的不是最低置信答案，而是高影响且处于知识边界的 atomic claim。
> **业务桥**：母婴合规、成分、适用年龄等高风险断言，先拆成 atomic claims 与可信先验对齐，再按 Return on Attention 分派专家。

---

## ① 算法原理

### 核心思想

GRACE 将回答拆为 atomic claims，并构建 claims 与 trusted knowledge priors 的加权二部图；按支持/反驳/边界关系分类，再用 RoA 目标把专家注意力分配给 priority-weighted uncertainty 最高的 claim。

### 数学直觉

`RoA(c)=priority(c)×uncertainty(c)/review_cost(c)`。`uncertainty` 不是越低越值得看；已确认 grounded 低价值，refuted 要阻断，boundary 才最需要专家扩张知识。

### 关键假设与迁移

- trusted priors 必须有来源和适用范围。
- atomic decomposition 会丢上下文，评审时必须保留原句。
- 专家结论要回流为新的 prior 或 boundary case，否则循环不学习。

## ② 母婴出海应用案例

### 场景1：婴童用品安全宣称审核

- **业务问题**：`适合新生儿`、`可机洗`、`符合 ASTM` 等宣称风险不同，不能统一让专家逐字审。
- **预期产出**：输出 Grounded/Refuted/Boundary、RoA 排序和专家队列。
- **三轨验证**：成本是 claims 拆解与 prior 建设；合规上优先阻断错误安全宣称；风险是 prior 不足导致大量 boundary。

### 场景2：新市场准入知识扩边

- **业务问题**：进入欧盟或中东市场时，已有美国规则知识不能直接套用，边界断言密集。
- **预期产出**：专家审阅结果写回受控知识库，形成下一轮先验。
- **三轨验证**：成本是专家排班；合规上防止跨区域错误迁移；风险是专家反馈未结构化。

## ③ 代码模板

```python
from dataclasses import dataclass

@dataclass(frozen=True)
class Claim:
    text: str
    priority: float
    support: float
    refute: float
    review_cost: float

def classify(c: Claim) -> str:
    if c.refute >= 0.60:
        return "REFUTED"
    if c.support >= 0.70 and c.refute < 0.20:
        return "GROUNDED"
    return "BOUNDARY"
def roa(c: Claim) -> float:
    uncertainty = 1.0 - abs(c.support - c.refute)
    return c.priority * uncertainty / c.review_cost

claims = [
    Claim("carrier meets cited ASTM clause", 0.9, 0.82, 0.05, 1.0),
    Claim("suitable from birth without conditions", 1.0, 0.30, 0.55, 1.0),
    Claim("EU importer accepts US CPC directly", 0.8, 0.42, 0.38, 2.0),
]
for c in claims:
    label = classify(c)
    score = round(roa(c), 3)
    action = "EXPERT_REVIEW" if label == "BOUNDARY" and score >= 0.2 else ("BLOCK" if label == "REFUTED" else "PASS")
    print(f"{label}: roa={score:.3f} action={action} claim={c.text}")
assert classify(claims[0]) == "GROUNDED"
assert classify(claims[1]) == "BOUNDARY"
assert classify(claims[2]) == "BOUNDARY"
print("[✓] 专家审阅知识扩边回报门测试通过")
```

## ④ 技能关联

- **前置/可组合**：[Skill-Experience-Candidate-Isolation-Quarantine-Workflow](Skill-Experience-Candidate-Isolation-Quarantine-Workflow.md)：承接 boundary claim 的隔离与晋升。
- **前置/可组合**：[Skill-Stage-Gate-Requirement-Traceability-Completeness](../04-供应链/Skill-Stage-Gate-Requirement-Traceability-Completeness.md)：提供阶段验证完整性口径。
- **前置/可组合**：[Skill-Regulatory-Change-Impact-Propagation](../24-标签工程/Skill-Regulatory-Change-Impact-Propagation.md)：适合承接法规变化后的 prior 更新。
- **延伸技能**：可作为 Round 12 知识库构建闭环的一环，与本轮其他构建、验证、演化卡组合使用。

## ⑤ 商业价值评估

- **ROI 预估（业务假设，非生产事实）**：若专家每周少审 20 条低价值 grounded claim，每条 3 分钟，约节省 1 人时/周；核心是降低漏审高风险 boundary claim。
- **实施难度**：⭐⭐⭐☆☆；主要成本在 schema、fixture、审计接口或流程接入，不在算法本身。
- **优先级**：⭐⭐⭐⭐☆；涉及知识污染、权限、财务或合规红线的场景优先。
