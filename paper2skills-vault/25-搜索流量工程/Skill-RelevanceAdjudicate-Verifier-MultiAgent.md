---
title: Relevance Adjudicate — 电商相关性裁决：验证者引导的多智能体推理取代单模型打分
doc_type: knowledge
module: 25-搜索流量工程
topic: relevance-adjudicate-verifier-multiagent
status: stable
created: 2026-12-08
updated: 2026-12-08
owner: self
source: arXiv:2611.02758
roadmap_phase: phase4
expert_seats:
  - AGT-022
---

# Skill Card: Learning to Adjudicate——相关性判断从「打分」升级为「裁决」：验证者引导多智能体推理

> **论文**：Learning to Adjudicate: Verifier-Guided Multi-Agent Reasoning for E-Commerce Relevance (2026)
> **arXiv**：2611.02758 | **画布机制**: `C-005 搜索流量分发` | **席位**: `AGT-022`
> **反直觉来源**：电商相关性建模是搜索基石，演进路径从 BERT 编码器到 LLM 提示/微调——但都是**单模型一次性打分**。论文把相关性判断重构为**裁决过程**：多个 agent 从不同角度（查询意图、商品属性、类目匹配）提出证据与主张，验证者 agent 审查推理链质量并仲裁——**相关性不是相似度分数而是可被质询的判决**。边界 case（部分匹配/属性冲突/意图歧义）恰恰是最影响用户体验的 case，单模型打分在这些 case 上最不可靠。
> **业务桥**：搜索席（AGT-022 觅位）相关性体系——从离线指标优化到可解释裁决架构。

---

## ① 算法原理

### 核心思想

把相关性判断当法庭裁决：控辩双方（匹配证据/不匹配证据）举证，验证者审查推理链逻辑有效性，裁决基于证据质量而非单次前向打分。

### 关键机制

- **多智能体分角**：不同 agent 负责意图解析、属性核对、类目校验——专业化分工。
- **验证者仲裁**：审查推理链而非采信结论——错误推理链被识别打回。
- **裁决可解释**：每个判决附带证据链——bad case 分析从「分数低」变成「哪条证据链断了」。

### 业务含义

母婴搜索的边界相关性 case（「婴儿防晒霜」vs「儿童防晒霜」、「0 段奶粉」vs「早产儿奶粉」）——这些 case 的错误率是用户体验杀手，裁决架构的边际收益最高。

---

## ② 母婴出海应用案例

**AGT-022 觅位的相关性治理三闸**：母婴搜索相关性是信任敏感区——错误相关的母婴商品（年龄段错配/功效错配）直接伤害信任。第一闸，**边界 case 裁决化**——高频边界查询（年龄段相邻/功效相近/材质歧义）建立裁决流程：匹配证据与不匹配证据分别列举再判决，禁止单分数一刀切——「6 个月宝宝能吃吗」类查询的错误代价远高于普通商品；第二闸，**bad case 证据链归因**——相关性 bad case 复盘必须定位到具体证据链环节（意图解析错/属性核对错/类目错），而非笼统「模型不准」——归因精度决定修复精度，月度 bad case 按归因类型分布监控；第三闸，**验证者独立于人**——验证环节必须独立于打模型：自评自查的模型无法发现自己的推理错误——用不同模型/不同提示做验证者，交叉验证成本远低于错配信任的流失。

---

## ③ 代码模板

```python
"""相关性裁决：边界 case、证据链归因、独立验证"""

BOUNDARY_PATTERNS = ["月龄相邻", "功效相近", "材质歧义"]

def adjudicate(query: str, product: dict, evidence_for: list, evidence_against: list) -> dict:
    """裁决流程：举证-质询-判决"""
    is_boundary = any(p in query or p in str(product) for p in BOUNDARY_PATTERNS)
    if is_boundary and not (evidence_for and evidence_against):
        return {"verdict": None, "boundary": True, "rule": "边界 case 禁止单分数一刀切，必须双向举证"}
    score = len(evidence_for) - len(evidence_against)
    return {"verdict": "relevant" if score > 0 else "irrelevant",
            "evidence_chain": {"for": evidence_for, "against": evidence_against},
            "boundary": is_boundary}

ATTRIBUTION_TYPES = ["意图解析", "属性核对", "类目校验"]

def badcase_attribution(case: dict) -> dict:
    """bad case 必须归因到证据链环节"""
    if case.get("attribution") not in ATTRIBUTION_TYPES:
        return {"complete": False, "rule": "归因精度决定修复精度，笼统模型不准=无法修复"}
    return {"complete": True, "type": case["attribution"]}

def independent_verify(model_a_verdict: str, model_b_verdict: str) -> dict:
    """验证者必须独立"""
    if model_a_verdict == model_b_verdict:
        return {"confidence": "high", "rule": "交叉验证一致"}
    return {"confidence": "low", "action": "人工仲裁",
            "rule": "自评自查的模型无法发现自己的推理错误"}

# 场景 1：边界裁决
v1 = adjudicate("月龄相邻产品能用吗", {"title": "婴儿防晒霜"}, ["类目匹配"], [])
assert v1["verdict"] is None and v1["boundary"]
v2 = adjudicate("婴儿奶粉", {"title": "一段奶粉"}, ["类目匹配"], [])
assert v2["verdict"] == "relevant"

# 场景 2：归因
a = badcase_attribution({"attribution": "属性核对"})
assert a["complete"]
assert not badcase_attribution({"attribution": "模型不准"})["complete"]

# 场景 3：独立验证
assert independent_verify("relevant", "irrelevant")["action"] == "人工仲裁"
print("[✓] 相关性裁决三闸：边界双向举证、证据链归因、独立验证者人工仲裁兜底")
```


---

## ④ 技能关联

- 查询理解联动：[Skill-OneQuery-Multilingual-SeqToStructure](Skill-OneQuery-Multilingual-SeqToStructure.md)——查询理解输出是相关性裁决的输入
- 搜索对齐联动：[Skill-SAMD2Q-Listing-Search-Demand-Alignment](Skill-SAMD2Q-Listing-Search-Demand-Alignment.md)——供给与需求对齐后的匹配裁决层
- 证据冲突同族：[Skill-EviBench-Missing-Conflicting-Evidence](../22-数据采集工程/Skill-EviBench-Missing-Conflicting-Evidence.md)——证据冲突识别是裁决能力的上游

---

## ⑤ 商业价值评估

| 维度 | 评估 |
|---|---|
| 落地难度 | 中——多智能体架构增加推理成本，先用于边界 case 分层 |
| 效果杠杆 | 高——母婴信任敏感，错误相关代价远高于普通电商 |
| 风险点 | 推理成本 3-5 倍于单模型，需要分层调用策略 |
| 母婴适配 | 年龄段/功效/材质边界密集，裁决架构边际收益最高类目之一 |
