---
title: Marketing-Bench Brand Voice Remediation — 营销内容五支柱修复力评估
doc_type: knowledge
module: 15-营销投放分析
topic: marketingbench-brandvoice-remediation-eval
status: stable
created: 2026-12-07
updated: 2026-12-07
owner: self
source: arxiv:2611.32012
roadmap_phase: phase4
expert_seats:
  - AGT-030
---

# Skill Card: Marketing-Bench — 品牌内容腐蚀-修复五支柱评估

> **论文**：Marketing-Bench: Evaluating Frontier Models and Agents on Real-World Marketing Capabilities (2026)
> **arXiv**：2611.32012 | **画布机制**: `C-030 内容生产` | **席位**: `AGT-030`
> **反直觉来源**：前沿模型远未解决营销内容任务——判别（检测腐蚀段落）与生成（修复原文）是两步独立能力，先检后修的两段式结构暴露了「写得漂亮」与「改得准确」之间的鸿沟；答案始终可验证是 benchmark 设计的关键约束。
> **业务桥**：内容与创意策划席（AGT-030）的内容 agent 准入尺；母婴品牌官网/帮助中心/产品页的内容质检直接可用。

---

## ① 算法原理

### 核心思想

营销内容评估长期依赖主观判断或通用语言 benchmark，缺少真实品牌场景的可验证任务。Marketing-Bench 的核心构造是**腐蚀-修复（remediation）范式**：取真实品牌官网页面（帮助中心、产品页等），对段落做受控腐蚀，要求 agent 先**判别**哪些段落被破坏（discriminative step），再**生成**修复（generative step）——两步分离评估，答案始终可验证。评估覆盖五支柱：**事实性（factuality）、一致性（consistency）、连贯性（coherence）、结构（structure）、品牌声音（brand voice）**。

### 关键机制

- **判别先生成后**：检测不到腐蚀就谈不上修复——两步错误不混淆， diagnostically 分离。
- **真实品牌素材**：页面来自真实品牌网站而非合成文本，品牌声音评估有了锚点。
- **可验证性约束**：所有任务设计保持答案可核验，拒绝开放式主观评分。

### 关键数字

前沿模型在 benchmark 上远未解决——判别与生成两步的复合通过率暴露了营销内容能力的真实水位。

---

## ② 母婴出海应用案例

**内容与创意策划席（AGT-030 叙事）的内容质检流水线**：母婴品牌内容场——产品页成分表、帮助中心喂养指南、品牌故事页——是腐蚀-修复范式的天然适配。落地为两层应用：第一层是**内容 agent 准入门**，候选内容生成 agent 必须先过腐蚀-修复测试（能检出「成分表数字被改动」「年龄段标注错误」才算具备基本质检能力）；第二层是**日常内容巡检**，对存量官网内容跑判别模式，检出漂移（过时信息/前后矛盾/品牌声音偏离）。席位红线：五支柱中**事实性在母婴场景一票否决**——成分、年龄段、安全认证的错误不论其他支柱多高分都禁止发布；品牌声音评估必须基于品牌自有内容语料校准，通用语料训出的「品牌感」不适用；修复建议进人工审校队列，agent 不直接改线上内容。

---

## ③ 代码模板

```python
"""Marketing-Bench 内容门禁：两步分离、事实性一票否决、品牌声音自校"""

PILLARS = ["factuality", "consistency", "coherence", "structure", "brand_voice"]

def two_step_verdict(detect_recall: float, repair_accuracy: float) -> dict:
    """判别与生成分离评估，复合不混淆"""
    return {"detect_ok": detect_recall >= 0.8,
            "repair_ok": repair_accuracy >= 0.7,
            "bottleneck": "detect" if detect_recall < 0.8 else ("repair" if repair_accuracy < 0.7 else "none")}

def factuality_veto(pillar_scores: dict) -> dict:
    """母婴场景事实性一票否决"""
    if pillar_scores.get("factuality", 0) < 0.95:
        return {"publish": False, "reason": "事实性未达 0.95——成分/年龄段/认证错误零容忍"}
    low = {p: s for p, s in pillar_scores.items() if s < 0.7}
    if low:
        return {"publish": False, "reason": f"支柱短板: {low}"}
    return {"publish": True}

def brand_voice_calibration(corpus_source: str) -> dict:
    if corpus_source != "brand-owned":
        return {"valid": False, "reason": "品牌声音必须用品牌自有语料校准"}
    return {"valid": True}

def publish_route(v: dict) -> str:
    return "human-review-queue" if not v.get("publish") else "human-review-queue-final"

v = two_step_verdict(0.85, 0.62)
assert v["bottleneck"] == "repair", "检出合格修复塌陷应归因 repair"

scores_bad = {"factuality": 0.88, "consistency": 0.9, "coherence": 0.9, "structure": 0.8, "brand_voice": 0.85}
assert not factuality_veto(scores_bad)["publish"], "事实性 0.88 必须否决"
scores_good = {"factuality": 0.97, "consistency": 0.9, "coherence": 0.85, "structure": 0.8, "brand_voice": 0.82}
assert factuality_veto(scores_good)["publish"]

assert not brand_voice_calibration("generic-web")["valid"]
assert brand_voice_calibration("brand-owned")["valid"]

assert publish_route({"publish": True}) == "human-review-queue-final", "发布必须经人工审校"
print(f"[✓] Marketing-Bench 门禁：瓶颈归因={v['bottleneck']}、事实性 0.88 否决/0.97 放行、"
      f"品牌声音自校、人工终审强制")
```

---

## ④ 技能关联

- 同席危机配对：[Skill-BrandEval-Crisis-Communication-Dual-Track](Skill-BrandEval-Crisis-Communication-Dual-Track.md)——日常内容质检与危机传播的 AGT-030 双卡闭环
- 创意链下游：[Skill-Creative-Gene-Experience-Memory-Ad-Video](../13-广告分析/Skill-Creative-Gene-Experience-Memory-Ad-Video.md)——CutAgent 创意生成后的质检闸门
- listing 内容呼应：[Skill-Globe-Listing-Behavior-Handbook-Evolution](../06-增长模型/Skill-Globe-Listing-Behavior-Handbook-Evolution.md)——生成式搜索优化与品牌声音一致性

---

## ⑤ 商业价值评估

| 维度 | 评估 |
|---|---|
| 落地难度 | 低——benchmark 开源含数据，巡检模式改造成本低 |
| 效果杠杆 | 中-高——内容质检自动化释放审校人力到终审环节 |
| 风险点 | 事实性阈值治理（已编码一票否决）；品牌声音语料偏差 |
| 母婴适配 | 成分/年龄段/安全认证三事实密集型内容，质检价值极高 |
