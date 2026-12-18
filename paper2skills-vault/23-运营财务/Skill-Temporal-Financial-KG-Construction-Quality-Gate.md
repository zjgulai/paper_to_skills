---
title: Temporal Financial KG Construction Quality Gate — 时序财务知识图谱构建质量门
doc_type: knowledge
module: 23-运营财务
topic: temporal-financial-kg-construction-quality-gate
status: stable
created: 2026-12-05
updated: 2026-12-05
owner: self
source: arxiv:2611.27835
roadmap_phase: phase4
expert_seats:
  - AGT-040
  - AGT-046
---

# Skill Card: Temporal Financial KG Construction Quality Gate — 时序财务知识图谱构建质量门

> **论文**：Auditable Financial Knowledge Graphs: Schema-Driven Construction and Intrinsic Quality Evaluation (2026)
> **arXiv**：2611.27835 | **桥梁**: 23-运营财务 ↔ 08-知识图谱 | **画布机制**: `C-007/008 原始依据 / C-040 口径与数据` | **席位**: `AGT-040`, `AGT-046`
> **反直觉来源**：论文把抽取出的实体和关系视为候选 graph mutation，而不是直接写库；财务 KG 的可信度来自 schema、时序、冲突和 provenance 的组合门禁。
> **业务桥**：把发票、结算单、财报和管理层commentary转成财务知识图时，必须保留报告期、issuer、页码证据和冲突状态。

---

## ① 算法原理

### 核心思想

构建流水线先按 schema 抽取结构化实体、定量 observation 和关系，再做 scope-aware entity resolution、temporal merge constraint、deterministic edge deduplication、conflict-aware property management 与 provenance preservation。质量评分决定是否允许入图。

### 数学直觉

质量分可简化成 `Q = schema + temporal + provenance + consistency - conflict_penalty`。其中 schema、temporal、provenance 是硬门槛，分数只用于排序复核，不得补偿硬失败。

### 关键假设与迁移

- 财务事实必须绑定 issuer、reporting period、source page/window。
- 同一期间同一指标的冲突值不能被覆盖，必须并存或进入复核。
- entity resolution 必须在 scope 内进行，跨 issuer 不得因名称相似而合并。

## ② 母婴出海应用案例

### 场景1：平台结算单知识化

- **业务问题**：Amazon、TikTok Shop、独立站结算口径不同，同一 GMV 数字可能属于不同报告期和费用口径。
- **预期产出**：输出接受、复核或隔离的财务 observation，并保留页码/窗口证据。
- **三轨验证**：成本是数据模型与窗口切分；合规上支持审计追踪；风险是过严门禁导致召回低，需要分层阈值。

### 场景2：供应商发票与付款对账

- **业务问题**：供应商更名或简称会导致发票主体重复，错误合并可能掩盖未付款差异。
- **预期产出**：在 issuer scope 内做实体归并，跨主体仅生成候选关系。
- **三轨验证**：成本是主体主数据维护；合规上避免错并付款对象；风险是历史 alias 不全。

## ③ 代码模板

```python
from dataclasses import dataclass

@dataclass(frozen=True)
class Observation:
    issuer: str
    metric: str
    value: float
    period: str
    source_page: int | None
    valid_temporal: bool
    conflicts: int

def quality(o: Observation) -> tuple[int, str]:
    score = 100
    hard = []
    if not o.issuer or not o.metric or not o.period:
        hard.append("schema_missing")
    if o.source_page is None:
        hard.append("provenance_missing")
    if not o.valid_temporal:
        hard.append("temporal_invalid")
    score -= 25 * o.conflicts
    if hard:
        return score, "QUARANTINE:" + "+".join(hard)
    if o.conflicts:
        return score, "REVIEW:conflict_preserved"
    return score, "ACCEPT"

cases = [
    (Observation("Amazon", "net_settlement", 10230.5, "2026-11", 4, True, 0), "ACCEPT"),
    (Observation("Amazon", "net_settlement", 10230.5, "2026-11", None, True, 0), "QUARANTINE"),
    (Observation("TikTok", "gmv", 8020.0, "2026-11", 2, True, 1), "REVIEW"),
]
for obs, expected in cases:
    score, decision = quality(obs)
    assert decision.startswith(expected), (obs, decision)
    print(f"{decision} score={score} metric={obs.metric}")
print("[✓] 时序财务知识图谱构建质量门测试通过")
```

## ④ 技能关联

- **前置/可组合**：[Skill-Financial-Evidence-Graph-Reconciliation-Trace](Skill-Financial-Evidence-Graph-Reconciliation-Trace.md)：承接结算差异追溯与证据图核对。
- **前置/可组合**：[Skill-Hash-Chained-Source-Document-Audit-Trail](../22-数据采集工程/Skill-Hash-Chained-Source-Document-Audit-Trail.md)：提供原始文档哈希链完整性。
- **前置/可组合**：[Skill-SKU-Master-Data-Golden-Record](../24-标签工程/Skill-SKU-Master-Data-Golden-Record.md)：提供主体/商品主数据 golden record 思路。
- **延伸技能**：可作为 Round 12 知识库构建闭环的一环，与本轮其他构建、验证、演化卡组合使用。

## ⑤ 商业价值评估

- **ROI 预估（业务假设，非生产事实）**：若每月减少 6 次财务口径返工，每次 1 小时，约节省 6 人时/月；更重要的是审计时可回溯到源页。
- **实施难度**：⭐⭐⭐☆☆；主要成本在 schema、fixture、审计接口或流程接入，不在算法本身。
- **优先级**：⭐⭐⭐⭐⭐；涉及知识污染、权限、财务或合规红线的场景优先。
