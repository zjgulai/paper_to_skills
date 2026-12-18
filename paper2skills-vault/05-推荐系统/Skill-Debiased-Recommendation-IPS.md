---
title: Skill-Debiased-Recommendation-IPS — IPS 去偏推荐
doc_type: knowledge
module: 05-推荐系统
topic: debiased-recommendation-ips
status: deprecated
created: 2026-08-09
updated: 2026-08-09
owner: self
source: Inverse Propensity Scoring for Unbiased Recommendation Evaluation
roadmap_phase: phase2
---

# Skill Card: Skill-Debiased-Recommendation-IPS

> **论文**：Unbiased Learning-to-Rank with Biased Feedback | **年份**：2018
> **领域**：05-推荐系统 | **类型**: 去偏推荐

> **R42 存根处置**：本卡为 prod-sync 空壳，主题已由同题正式卡 [[Skill-Position-Bias-Debiasing-Rec]] 实测覆盖（同域，卡名相似度/①节实质双重核验）；覆盖判定与站点引用一律以正式卡为准，本卡仅留档不单独计入领域能力（2026-12-19）。
## ① 算法原理
IPS 的核心是把“被看到的概率”反向加权，校正曝光偏差。若样本 $i$ 被点击，则无偏损失近似为 $\hat{L}=\frac{y_i\ell_i}{p_i}$，其中 $p_i$ 是该样本被曝光的 propensity。它来自因果推断和广告评估，迁移到母婴推荐后很关键，因为首页头部位置天然更容易被点击，模型若直接学习日志，会误把“排前面”学成“用户真喜欢”。关键假设是：propensity 能被合理估计，且极端小概率样本会做截断稳定训练。

## ② 母婴出海应用案例
**场景：首页推荐总推大牌奶粉，长尾辅食起不来**

- **业务问题**：推荐系统长期把头部奶粉放在第一屏，导致日志里它们点击很多，模型越来越不敢给小众辅食和安抚品曝光。
- **数据要求**：曝光位次、点击日志、商品属性、历史排序策略、用户会话上下文。
- **预期产出**：估计不同位置的曝光概率，用 IPS 重加权训练推荐模型，让真实偏好而非位置优势主导学习。
- **业务价值**：提升长尾优质商品的被发现概率，减少“赢家通吃”造成的流量浪费。

**三轨验证**
- **成本验证**：主要增加 propensity 估计和离线训练，月均成本约 1000-2000 元。
- **合规验证**：使用站内曝光日志即可，不涉及新增敏感数据。
- **风险验证**：如果 propensity 估计错误或极小，会让训练不稳定，必须做 clipping 和离线回放验证。

## ③ 代码模板
```python
from typing import List, Dict


def ips_score(samples: List[Dict[str, float]]) -> float:
    total = 0.0
    for sample in samples:
        clipped_propensity = max(sample["propensity"], 0.1)
        total += sample["click"] / clipped_propensity
    return total / len(samples)


def main() -> None:
    biased_samples = [
        {"click": 1.0, "propensity": 0.9},
        {"click": 0.0, "propensity": 0.8},
        {"click": 1.0, "propensity": 0.2},
    ]
    naive_ctr = sum(item["click"] for item in biased_samples) / len(biased_samples)
    debiased = ips_score(biased_samples)
    assert debiased > naive_ctr
    print({"naive_ctr": round(naive_ctr, 3), "ips_estimate": round(debiased, 3)})
    print("[✓] IPS 去偏推荐测试通过")


if __name__ == "__main__":
    main()
```

## ④ 技能关联
- 前置：[[Skill-Position-Bias-Debiasing-Rec]]
- 前置：[[Skill-Causal-Deconfounded-Recommendation]]
- 延伸：[[Skill-NeuralNDCG-Learning-to-Rank]]

## ⑤ 商业价值评估
- ROI预估：若长尾高毛利 SKU 曝光后贡献 3-6% 额外收入，年化可新增 20-45 万元毛利并降低头部流量依赖。
- 实施难度：⭐⭐⭐☆☆
- 优先级：⭐⭐⭐⭐☆
- 评估依据：是修正日志偏差的基础设施，对长期推荐质量非常关键。
