---
title: Provenance Preserving Knowledge Experiment Loop — 溯源保持的知识—实验双向闭环
doc_type: knowledge
module: 22-数据采集工程
topic: provenance-preserving-knowledge-experiment-loop
status: stable
created: 2026-12-05
updated: 2026-12-05
owner: self
source: arxiv:2611.29255
roadmap_phase: phase4
expert_seats:
  - AGT-048
  - AGT-003
---

# Skill Card: Provenance Preserving Knowledge Experiment Loop — 溯源保持的知识—实验双向闭环

> **论文**：NoeVera: Can Knowledge Guide Experiments and Experiments Refine Knowledge? (2026)
> **arXiv**：2611.29255 | **桥梁**: 22-数据采集工程 ↔ 02-A_B实验 | **画布机制**: `C-050 经验候选 / C-051 知识维护 / C-055 使用监控` | **席位**: `AGT-048`, `AGT-003`
> **反直觉来源**：论文的核心不是知识库越大越好，而是把 source evidence、reusable synthesis、agent memory 分成三层，实验结果也必须作为 scoped evidence 写回。
> **业务桥**：母婴经营中的论文/报告、平台规则、AB 实验和模拟结果不能混成一坨知识；每次决策都要能说明证据来自哪一层、适用哪个范围。

---

## ① 算法原理

### 核心思想

NoeVera 采用三平面知识库：source evidence 保存原始证据，reusable synthesis 保存可复用综合，agent memory 保存任务上下文；decision-aware retrieval 组装 evidence pack，实验 finding 以 scoped evidence record 写回。

### 数学直觉

证据记录可表示为 `e=(claim,scope,source_plane,provenance,confidence)`。检索得分 `rel(e,q)` 不能覆盖 provenance 缺失；写回必须满足 `scope_complete ∧ provenance_complete`，否则进入 quarantine。

### 关键假设与迁移

- 实验口径、样本、时间窗和适用边界必须结构化。
- synthesis 不能脱离 source evidence 独立成为事实。
- agent memory 只保存过程状态，不得反向污染 source evidence。

## ② 母婴出海应用案例

### 场景1：广告实验知识回流

- **业务问题**：一次 TikTok 广告实验只适用于特定类目、预算带和国家，不应泛化成全局规则。
- **预期产出**：实验 finding 写回 scoped evidence，后续检索必须带适用条件。
- **三轨验证**：成本是实验元数据标准化；合规上避免夸大因果结论；风险是 scope 填写成本高。

### 场景2：库存仿真与经营决策

- **业务问题**：库存模拟结果和真实销售证据属于不同平面，混用会让预测看似比实际更可靠。
- **预期产出**：evidence pack 明确标注 source/synthesis/experiment 层。
- **三轨验证**：成本是证据模型维护；合规上提升决策可解释性；风险是层间映射不一致。

## ③ 代码模板

```python
from dataclasses import dataclass

@dataclass(frozen=True)
class Evidence:
    claim: str
    plane: str
    scope: tuple[str, ...]
    provenance: tuple[str, ...]
    confidence: float

def pack(query_terms: set[str], records: list[Evidence]) -> list[Evidence]:
    hits = [e for e in records if set(e.claim.lower().split()) & query_terms]
    return sorted(hits, key=lambda e: (e.plane, -e.confidence, e.claim))
def writeback(e: Evidence) -> str:
    if not e.provenance:
        return "QUARANTINE:missing_provenance"
    if not e.scope:
        return "QUARANTINE:missing_scope"
    if e.plane not in {"source", "synthesis", "experiment", "memory"}:
        return "QUARANTINE:unknown_plane"
    return "WRITE:scoped_evidence"

records = [
    Evidence("tiktok experiment improved ctr", "experiment", ("baby", "us", "2026-11"), ("exp-118",), 0.72),
    Evidence("platform policy requires accurate age label", "source", ("amazon",), ("policy-p4",), 0.96),
    Evidence("unscoped experiment improved ctr", "experiment", (), (), 0.60),
]
result = pack({"ctr", "experiment"}, records)
assert result[0].plane == "experiment"
print("pack_first=", result[0].claim)
for e in records:
    print(writeback(e), "scope=", ",".join(e.scope) or "none")
assert writeback(records[2]).startswith("QUARANTINE")
print("[✓] 溯源保持知识实验闭环测试通过")
```

## ④ 技能关联

- **前置/可组合**：[Skill-Experiment-Logging-Observability](../02-A_B实验/Skill-Experiment-Logging-Observability.md)：提供实验记录与观测基础。
- **前置/可组合**：[Skill-Experiment-Data-Quality-Guard](../02-A_B实验/Skill-Experiment-Data-Quality-Guard.md)：提供实验数据质量前置门禁。
- **前置/可组合**：[Skill-Hash-Chained-Source-Document-Audit-Trail](Skill-Hash-Chained-Source-Document-Audit-Trail.md)：补充原始证据不可篡改链条。
- **延伸技能**：可作为 Round 12 知识库构建闭环的一环，与本轮其他构建、验证、演化卡组合使用。

## ⑤ 商业价值评估

- **ROI 预估（业务假设，非生产事实）**：若每月避免 2 次把局部实验误当全局规则，每次减少半天错误执行与回滚，约节省 8 人时/月；收益高度依赖实验治理成熟度。
- **实施难度**：⭐⭐⭐☆☆；主要成本在 schema、fixture、审计接口或流程接入，不在算法本身。
- **优先级**：⭐⭐⭐⭐☆；涉及知识污染、权限、财务或合规红线的场景优先。
