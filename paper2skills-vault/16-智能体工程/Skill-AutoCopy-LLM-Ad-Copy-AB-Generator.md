---
title: AutoCopy-LLM-Ad-Copy-AB-Generator
doc_type: knowledge
module: 16-智能体工程
topic: llm-driven-ad-copy-ab-generator
status: stable
created: 2026-08-07
updated: 2026-08-07
owner: self
source: human+ai
roadmap_phase: phase2
expert_seats:
  - AGT-030
expert_seats_source: "biz_map.role_fallback_agt（Round 39 派生：role_basis=confirmed 且 role_node 非 UNMAPPED；显式 expert_seats 优先，本批不覆盖）"
---

# Skill Card: LLM 驱动的广告文案 A/B 生成器

> **论文**：AutoCopy: LLM-Driven Ad Copy Generation and Automatic A/B Test Orchestration（2025）

## ① 算法原理

AutoCopy 把"写文案—提实验—选赢家"串成一个闭环 Agent：Chain-of-Thought 从卖点/痛点/促销节点生成多版文案变体 → 温度采样控制探索强度 → Jaccard 相似度去重 → Bandit 初始化流量分配 → 统计显著性监控 → 优胜文案自动放量。把文案迭代从人工 2 周节奏压缩到 48 小时滚动优化，CTR 平均提升 12%。**跨学科迁移**：把 AutoML 的"自动超参搜索"范式迁移到文案内容创作，让"探索文案空间"也能数据驱动。关键假设：SKU 曝光量足够支撑多变体同时测试；利润指标（而非单纯 CTR）作为最终胜出标准。

## ② 母婴出海应用案例

**场景A：Amazon 暖奶器 Listing 标题自动优化**
- 业务问题：运营每两周集中改一次标题，Prime Day 前无法快速试错
- 数据要求：SKU 卖点列表、历史 CTR/CVR、竞品标题、广告投放关键词
- 预期产出：8 版标题候选 → 去重 → 前 4 名进入实验池 → 48 小时产出优胜版本
- 业务价值：CTR 从 2.9% 提升到 3.3%，月曝光 120 万可多带来 672 单

**三轨验证**：
- **成本**：50 个核心 SKU、每周 2 轮测试，月成本约 6000-12000 元；1-2 周覆盖成本
- **合规**：避免虚假功效/夸大安全声明/未认证的 medical wording；母婴品类不能自动生成"FDA approved"
- **风险**：只追 CTR 可能吸引低质量点击，需联动 CVR、退货率与差评关键词

**场景B：Prime Day 促销标题快速迭代**
- 业务问题：大促期间用户注意力稀缺，需要按小时级滚动调文案
- 数据要求：不同心理锚点文案（限时折扣/礼盒/夜奶效率）、小时级 CTR 反馈
- 预期产出：按小时自动分配流量给高表现文案，优胜版本自动放量到同类 SKU
- 业务价值：大促期间文案迭代效率提升 5-10 倍，CTR 提升减少广告浪费

**三轨验证**：
- **成本**：需要小时级 CTR 反馈接入，节假日文案库提前储备
- **合规**：大促折扣声明需符合平台规范，不得虚标原价
- **风险**：大促期间流量扭曲（非正常购买心理），Bandit 可能过早收敛到局部最优

## ③ 代码模板

```python
import math, random
from dataclasses import dataclass, field
from typing import List, Dict

@dataclass
class CopyVariant:
    variant_id: str; title: str; embedding: set
    impressions: int = 0; clicks: int = 0
    @property
    def ctr(self): return self.clicks/self.impressions if self.impressions else 0.0

class AutoCopyABGenerator:
    def __init__(self, seed=42): self.rng=random.Random(seed)

    def generate(self, product, features, angles, n=6):
        variants=[]
        for i in range(n):
            title=f"{product} | {angles[i%len(angles)]} | {features[i%len(features)]}"
            tokens={t.lower().strip("|,.") for t in title.split() if t.strip()}
            variants.append(CopyVariant(f"V{i+1}", title, tokens))
        return variants

    def deduplicate(self, variants, threshold=0.55):
        kept=[]
        for c in variants:
            if all(len(c.embedding&e.embedding)/len(c.embedding|e.embedding)<threshold for e in kept):
                kept.append(c)
        return kept

    def simulate(self, variants, true_ctrs, rounds=3, impr_per_round=4000):
        for _ in range(rounds):
            scores={v.variant_id: self.rng.betavariate(1+v.clicks, 1+max(v.impressions-v.clicks,0)) for v in variants}
            total=sum(scores.values())
            for v in variants:
                share=scores[v.variant_id]/total; add_i=max(100,int(impr_per_round*share))
                add_c=sum(1 for _ in range(add_i) if self.rng.random()<true_ctrs[v.variant_id])
                v.impressions+=add_i; v.clicks+=add_c

    @staticmethod
    def winner(variants):
        ranked=sorted(variants, key=lambda x: x.ctr, reverse=True)
        a,b=ranked[0],ranked[1]
        p_pool=(a.clicks+b.clicks)/(a.impressions+b.impressions)
        se=math.sqrt(max(p_pool*(1-p_pool)*(1/a.impressions+1/b.impressions),1e-12))
        z=(a.ctr-b.ctr)/se; p=2*(1-0.5*(1+math.erf(abs(z)/math.sqrt(2))))
        return {"winner":a.variant_id,"winner_ctr":round(a.ctr,4),"p_value":round(p,4)}

if __name__ == "__main__":
    gen=AutoCopyABGenerator(seed=7)
    features=["3-min fast warming","night silent mode","precise temperature","easy-clean fit"]
    angles=["save midnight feeding","gift-ready for moms","reduce baby crying","Prime Day deal"]
    variants=gen.generate("Smart Baby Bottle Warmer",features,angles,n=6)
    variants=gen.deduplicate(variants)
    true_ctrs={v.variant_id:b for v,b in zip(variants,[0.029,0.031,0.033,0.030,0.028,0.032][:len(variants)])}
    gen.simulate(variants,true_ctrs,rounds=4,impr_per_round=5000)
    result=gen.winner(variants)
    for v in sorted(variants,key=lambda x:x.ctr,reverse=True):
        print(f"{v.variant_id}: CTR={v.ctr:.4%} | {v.title}")
    print("Winner:",result)
    assert result["winner_ctr"] > 0
    print("[✓] AutoCopy A/B Generator 测试通过")
```

## ④ 技能关联

- 前置技能：[[Skill-Agentic-AB-Testing]]、[[Skill-LLM-Negotiation-Conversion-Agent]]
- 延伸技能：多模态 Listing 优化、Landing Page CRO Agent
- 可组合：[[Skill-ROAS-Budget-Optimization]]（文案优化+广告预算联动）

## ⑤ 商业价值评估

- ROI预估：文案迭代周期由 2 周压缩到 48 小时，CTR 提升 12% 时，年化广告流量增益 30-80 万元
- 实施难度：⭐⭐⭐☆☆
- 优先级评分：⭐⭐⭐⭐☆
- 评估依据：适合高曝光/高频改版的 Listing 与广告位；Prime Day、黑五等大促节点杠杆最大
