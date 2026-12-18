---
title: Skill-Search-Ads-Quality-Score-Model — 搜索广告质量得分建模
doc_type: knowledge
module: 25-搜索流量工程
topic: search-ads-quality-score-model
status: stable
created: 2026-08-09
updated: 2026-08-09
owner: self
source: Ad Rank and Quality Score Modeling
roadmap_phase: phase2
expert_seats:
  - AGT-032
expert_seats_source: "biz_map.role_fallback_agt（Round 39 派生：role_basis=confirmed 且 role_node 非 UNMAPPED；显式 expert_seats 优先，本批不覆盖）"
---

# Skill Card: Skill-Search-Ads-Quality-Score-Model

> **论文**：Learning to Estimate Ad Quality for Sponsored Search | **年份**：2021
> **领域**：25-搜索流量工程 | **类型**: 广告质量分

## ① 算法原理
搜索广告排序通常服从 $AdRank = Bid \times Quality \times CTR$ 的近似框架，其中质量分可进一步由相关性、落地页体验和历史转化组成。它来自搜索广告竞价系统，但迁移到母婴跨境后更关键，因为婴儿背带、奶粉等词的 CPC 高，若 Listing 相关性差，单纯抬 bid 只会烧钱。关键假设：CTR、CVR、相关性标签能被稳定观测，且质量分可反映未来点击价值。

## ② 母婴出海应用案例
**场景：婴儿背带广告点击高但单量低**

- **业务问题**：美国站 baby carrier 词点击率不差，但广告 ACOS 持续偏高，团队只会加减价，没拆出是创意不准还是页面相关性差。
- **数据要求**：关键词、出价、CTR、CVR、落地页相关性评分、评价分、库存状态。
- **预期产出**：为每个搜索词训练质量分，识别“该降价、该换图、该改标题”的根因。
- **业务价值**：把预算从低质词转到高质量词，提升 paid search 回报率。

**三轨验证**
- **成本验证**：依赖现有广告报表即可起步，月均成本约 1000 元。
- **合规验证**：模型只影响出价与素材，不涉及违规操控排名；文案改写仍需过平台合规审核。
- **风险验证**：低量词样本不稳定，若直接按短期 CTR 下结论，会误杀新词探索机会。

## ③ 代码模板
```python
from typing import List, Dict


def quality_score(record: Dict[str, float]) -> float:
    return 0.4 * record["ctr"] + 0.35 * record["cvr"] + 0.25 * record["relevance"]


def ad_rank(record: Dict[str, float]) -> float:
    return record["bid"] * quality_score(record)


def main() -> None:
    ads: List[Dict[str, float]] = [
        {"keyword": "baby carrier", "bid": 1.6, "ctr": 0.032, "cvr": 0.094, "relevance": 0.88},
        {"keyword": "infant wrap", "bid": 1.8, "ctr": 0.028, "cvr": 0.051, "relevance": 0.62},
    ]
    ranks = {item["keyword"]: ad_rank(item) for item in ads}
    assert ranks["baby carrier"] > ranks["infant wrap"]
    print(ranks)
    print("[✓] 搜索广告质量得分建模测试通过")


if __name__ == "__main__":
    main()
```

## ④ 技能关联
- 前置：[[Skill-Search-Conversion-Rate-Predictor]]
- 前置：[[Skill-Search-Ad-Budget-ROI-Integration]]
- 延伸：[[Skill-Sponsored-Organic-Rank-Synergy]]

## ⑤ 商业价值评估
- ROI预估：若低质量词预算占比下降 15%，高质量词预算提升后 ACOS 下降 8-12%，年化可释放 20-45 万元广告利润。
- 实施难度：⭐⭐☆☆☆
- 优先级：⭐⭐⭐⭐☆
- 评估依据：数据现成、动作明确，对高 CPC 母婴词的降本增效非常直接。
