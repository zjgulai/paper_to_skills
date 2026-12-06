---
title: CatalogAgent Catalog Attribute Self-Learning — 商品目录结构化属性自学习补全
doc_type: knowledge
module: 22-数据采集工程
topic: catalogagent-catalog-attribute-self-learning
status: stable
created: 2026-12-08
updated: 2026-12-08
owner: self
source: arXiv:2607.14396
roadmap_phase: phase4
expert_seats:
  - AGT-021
---

# Skill Card: CatalogAgent — 目录质量是经营增长的地基：4.89M 缺失属性对的自学习补全

> **论文**：CatalogAgent: Supervisor-Mediated Self-Learning for Product Catalog Attribute Filling (2026)
> **arXiv**：2607.14396 | **画布机制**: `C-031 商品资料管理` | **席位**: `AGT-021`
> **反直觉来源**：卖家反馈并不总是对的——在卖家主动纠正系统属性值的反馈中，卖家提议值在 fit type / water resistance level / item form 三个属性上分别有 76.60% / 42.86% / 48.98% 是错误的。盲目「卖家即真理」的目录治理会把错误灌进地基；supervisor 介入的自学习系统（把监督者的调查结论以 context engineering 注入生成器与评估器）才能在规模上持续提升准确率。
> **业务桥**：Amazon 业务经营席（AGT-021 北辰）的目录资产观——材质、颜色、规格等结构化属性是搜索筛选、变体合并、合规申报的共同地基；4.89M 量级的缺失不是数据问题而是经营问题。

---

## ① 算法原理

### 核心思想

电商商品目录大量结构化属性缺失。CatalogAgent 的三角色架构：Generator 生成属性值、Evaluator 审核、Supervisor 调查被否决案例并提炼 learnings，再通过 context engineering 把监督智慧注入 worker LLM——系统能力随否决案例积累而自增强，无需重训。

### 关键机制

- **否决案例驱动学习**：从 4.89M Evaluator 否决对中抽样 50k 供 Supervisor 调查，learnings 沉淀为上下文资产。
- **监督者中介**：不是端到端微调而是调查-提炼-注入的知识传递链。
- **卖家反馈不能照单全收**：卖家提议值三属性错误率 76.60%/42.86%/48.98%——反馈是信号不是答案，需要同样的调查-验证工序。

### 关键数字

4.89M 否决对、50k 调查样本+50k 测试、23k 卖家反馈；卖家错误率最高 76.60%。

---

## ② 母婴出海应用案例

**AGT-021 北辰的目录治理规约**：母婴类目属性错误代价远超一般品类——材质属性错（聚酯标成棉）引发过敏投诉、规格错（年龄段/承重）引发安全事故。操作规约：第一，**属性治理季度审计**——抽取在售 SKU 的核心属性（材质/年龄段/认证/规格），缺失率与错误率分账记录，目录质量纳入经营例会而非后台杂务；第二，**否决案例即学习资产**——每次属性纠错（无论是被亚马逊驳回还是内部发现）必须追问「这类错误的模式是什么」，模式化结论沉淀进上架 SOP 的检查清单，而不是改完就忘；第三，**卖家/供应商反馈验证工序**——供应商提供的属性值按论文证据属于高错误率输入（最高 76.60%），关键安全属性必须凭证验证（检测报告编号、认证证书）才准入，**无凭证的属性值标注置信等级**。

---

## ③ 代码模板

```python
"""CatalogAgent 目录治理：反馈验证门、否决模式沉淀、属性质量分账"""

VERIFIED_SOURCE = {"cert_doc", "test_report", "physical_inspection"}

def seller_feedback_gate(attr: str, proposed: str, evidence: set) -> dict:
    """卖家/供应商反馈不是真理：无凭证高错误率"""
    verified = bool(evidence & VERIFIED_SOURCE)
    return {"attr": attr, "admitted": verified,
            "confidence": "high" if verified else "low-unverified",
            "rule": "卖家提议值 fit type 错误率 76.60%——无凭证不采信"}

def rejection_pattern_mine(rejections: list) -> dict:
    """否决案例模式化：同类错误聚类成 SOP 检查项"""
    patterns = {}
    for r in rejections:
        patterns.setdefault(r["error_type"], []).append(r["sku"])
    sop_items = [f"检查{k}（{len(v)}例）" for k, v in patterns.items()]
    return {"patterns": {k: len(v) for k, v in patterns.items()}, "sop_items": sop_items,
            "rule": "改完就忘=资产流失；模式沉淀=自学习"}

def catalog_health_report(skus: list) -> dict:
    """目录质量分账：缺失率与错误率分记"""
    total = len(skus)
    missing = sum(1 for s in skus if s.get("missing_core_attrs"))
    wrong = sum(1 for s in skus if s.get("attr_errors"))
    return {"missing_rate": round(missing/total, 4), "error_rate": round(wrong/total, 4),
            "verdict": "纳入经营例会" if missing/total > 0.05 else "健康"}

# 场景 1：无凭证供应商值降级
f = seller_feedback_gate("fit type", "slim fit", {"supplier_email"})
assert not f["admitted"] and f["confidence"] == "low-unverified"
f2 = seller_feedback_gate("material", "100% cotton", {"test_report"})
assert f2["admitted"]

# 场景 2：否决模式沉淀 SOP
m = rejection_pattern_mine([{"error_type": "材质混淆", "sku": "A"}, {"error_type": "材质混淆", "sku": "B"}, {"error_type": "年龄段错标", "sku": "C"}])
assert m["patterns"]["材质混淆"] == 2 and len(m["sop_items"]) == 2

# 场景 3：质量分账
h = catalog_health_report([{"missing_core_attrs": 1}] * 6 + [{}] * 4)
assert h["missing_rate"] == 0.6 and "例会" in h["verdict"]
print(f"[✓] CatalogAgent 治理：凭证门、模式沉淀 {len(m['sop_items'])} 项、缺失率 {h['missing_rate']:.0%}")
```


---

## ④ 技能关联

- 席位上下游：[Skill-SAMD2Q-Listing-Search-Demand-Alignment](../25-搜索流量工程/Skill-SAMD2Q-Listing-Search-Demand-Alignment.md)——目录属性是搜索对齐的原料，地基质量决定上层效果
- 自学习同族：[Skill-Globe-Listing-Behavior-Handbook-Evolution](../06-增长模型/Skill-Globe-Listing-Behavior-Handbook-Evolution.md)——经验资产化的另一条路径（listing 优化 vs 目录补全）
- 数据质量防线：[Skill-ArrivalBench-Pipeline-Replay-Silent-Failure](Skill-ArrivalBench-Pipeline-Replay-Silent-Failure.md)——静默错误重放在目录治理的对应物

---

## ⑤ 商业价值评估

| 维度 | 评估 |
|---|---|
| 落地难度 | 低——审计与 SOP 沉淀纯运营动作；自学习系统可渐进建设 |
| 效果杠杆 | 中高——属性质量直通搜索筛选可见性与变体合并正确率 |
| 风险点 | 供应商信任惯性（已编码凭证门）；纠错无沉淀（已编码模式化） |
| 母婴适配 | 安全属性错误=投诉+合规双重风险，品类适配度最高级 |
