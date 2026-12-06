---
title: Prior Art Search LLM — 大模型在先技术检索的评估：专利语言的刻意模糊性是检索的根本障碍
doc_type: knowledge
module: 21-合规决策
topic: priorartsearch-llm-benchmark-eval
status: stable
created: 2026-12-08
updated: 2026-12-08
owner: self
source: arXiv:2611.35201
roadmap_phase: phase4
expert_seats:
  - AGT-043
---

# Skill Card: 在先技术检索——发明人刻意变换术语削弱词汇关联：专利检索是反关键词的游戏

> **论文**：Evaluating Prior Art Search with Large Language Models (2026)
> **arXiv**：2611.35201 | **画布机制**: `C-050 法务知识产权` | **席位**: `AGT-043`
> **反直觉来源**：专利信息检索研究强调专利语言表现出实质性变异与模糊性——即便描述相似技术概念。更致命的是 Larkey（1999）的观察：**发明人可能刻意变换术语以强调新颖性或区分既有在先技术，进一步削弱词汇间关系**。这意味着专利检索的根本障碍不是技术问题而是博弈问题——文档作者有动机让相似技术看起来不相似。论文系统评估 LLM 在先技术检索上的表现。核心洞察：**关键词匹配在专利领域是结构性失效的——检索必须穿透术语变异层到达概念层**，LLM 的语义理解第一次提供了这个穿透力，但评估揭示其仍受专利特有的长文档与技术密度挑战。
> **业务桥**：律衡席（AGT-043）检索层——母婴品牌出海的外观/实用新型/商标侵权风险排查与 FTO（自由实施）分析。

---

## ① 算法原理

### 核心思想

专利写作是一门「让相似技术看起来不相似」的技艺——术语变异是策略不是噪音。检索系统必须在概念层匹配而非词汇层匹配。

### 关键机制

- **术语变异博弈**：发明人有动机弱化与在先技术的词汇关联——关键词检索结构性失效。
- **概念层穿透**：LLM 语义理解可穿透术语变异，但受长文档与技术密度制约。
- **检索即攻防**：检索者的语义扩展 vs 撰写者的术语遮掩——评估必须按对抗性理解。

### 业务含义

母婴产品（吸奶器结构/安抚奶嘴设计/喂养监测算法）FTO 排查——竞争对手的专利刻意用了与你不同的术语体系，关键词检索会给你虚假的安全感。

---

## ② 母婴出海应用案例

**AGT-043 的在先技术检索三闸**：母婴产品出海前的知识产权风险排查（尤其欧美市场：专利诉讼成本极高）。第一闸，**概念层检索强制**——FTO 检索禁用纯关键词：必须做同义术语矩阵（「乳头/奶嘴/teat/nipple/feeding teat/orthodontic pacifier」）+上位概念扩展+功能等同描述——竞对专利刻意不用你的术语，关键词命不中≠不侵权，检索报告必须列出术语矩阵覆盖范围作为可信度声明；第二闸，**近似专利人工精读分层**——检索结果按相似度分层：top 高相似件必须人工精读权利要求书全文（不是摘要）——侵权判定的是权利要求而非说明书，自动化初筛只能用于排除明显无关、不能用于判定明显无关侵权之外的结论；第三闸，**自身撰写的反向利用**——理解术语变异的博弈性质后，自家专利撰写应反向操作：用多层次术语（技术上位+功能描述+俗名）编织权利要求网，让竞对的规避检索更难命中——撰写即攻防，防御性的术语多样性是专利质量的一部分。

---

## ③ 代码模板

```python
"""在先技术检索：术语矩阵、分层精读、撰写攻防"""

def terminology_matrix(term: str, expansions: dict) -> dict:
    """概念层术语矩阵强制"""
    matrix = expansions.get(term, [term])
    if len(matrix) < 3:
        return {"adequate": False,
                "rule": "竞对专利刻意不用你的术语——关键词命不中≠不侵权"}
    return {"adequate": True, "coverage": matrix}

def review_stratification(results: list) -> dict:
    """高相似必须人工精读权利要求全文"""
    high = [r for r in results if r.get("similarity", 0) > 0.8]
    for r in high:
        if not r.get("claims_manually_reviewed"):
            return {"valid": False,
                    "rule": "侵权判定的是权利要求而非说明书——自动初筛只能排除不能判定"}
    return {"valid": True, "auto_excluded": len([r for r in results if r.get("similarity", 0) < 0.3])}

def defensive_drafting(claim_draft: dict) -> dict:
    """防御性术语多样性"""
    layers = ["技术上位", "功能描述", "俗名"]
    missing = [l for l in layers if l not in claim_draft.get("terminology_layers", [])]
    if missing:
        return {"quality": "欠缺", "missing": missing,
                "rule": "术语多样性是专利质量的一部分——让规避检索更难命中"}
    return {"quality": "合格"}

# 场景 1：术语矩阵
assert not terminology_matrix("奶嘴", {"奶嘴": ["奶嘴"]})["adequate"]
assert terminology_matrix("奶嘴", {"奶嘴": ["奶嘴", "teat", "nipple", "orthodontic pacifier"]})["adequate"]

# 场景 2：分层精读
res = [{"similarity": 0.9, "claims_manually_reviewed": False}]
assert not review_stratification(res)["valid"]
res2 = [{"similarity": 0.9, "claims_manually_reviewed": True}, {"similarity": 0.2}]
assert review_stratification(res2)["valid"]

# 场景 3：防御性撰写
assert defensive_drafting({"terminology_layers": ["技术上位", "功能描述", "俗名"]})["quality"] == "合格"
assert defensive_drafting({"terminology_layers": ["俗名"]})["quality"] == "欠缺"
print(f"[✓] 检索三闸：术语矩阵、权利要求精读、防御性撰写")
```


---

## ④ 技能关联

- 权利要求生成联动：[Skill-PatentClaim-Verbalization-Bottleneck](Skill-PatentClaim-Verbalization-Bottleneck.md)——检索与撰写是专利攻防的两面
- 跨语数据集联动：[Skill-CrossLingualPatent-PCT-Drafting-Dataset](Skill-CrossLingualPatent-PCT-Drafting-Dataset.md)——多法域检索的数据基础
- 相关性裁决同源：[Skill-RelevanceAdjudicate-Verifier-MultiAgent](../25-搜索流量工程/Skill-RelevanceAdjudicate-Verifier-MultiAgent.md)——专利相关性判定同样是可质询判决

---

## ⑤ 商业价值评估

| 维度 | 评估 |
|---|---|
| 落地难度 | 低中——术语矩阵是方法不是技术 |
| 效果杠杆 | 高——漏检一件关键专利的代价是诉讼级 |
| 风险点 | 检索报告必须人工法律背书，AI 仅是放大器 |
| 母婴适配 | 婴幼儿产品安全结构专利密集、诉讼敏感 |
