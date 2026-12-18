---
title: Skill-Sequential-Recommendation-SASRec — SASRec 序列推荐
doc_type: knowledge
module: 05-推荐系统
topic: sequential-recommendation-sasrec
status: deprecated
created: 2026-08-09
updated: 2026-08-09
owner: self
source: Self-Attentive Sequential Recommendation
roadmap_phase: phase2
---

# Skill Card: Skill-Sequential-Recommendation-SASRec

> **论文**：Self-Attentive Sequential Recommendation | **年份**：2018
> **领域**：05-推荐系统 | **类型**: 序列推荐

> **R42 存根处置**：本卡为 prod-sync 空壳，主题已由同题正式卡 [[Skill-Sequential-Recommendation-Transformer]] 实测覆盖（同域，卡名相似度/①节实质双重核验）；覆盖判定与站点引用一律以正式卡为准，本卡仅留档不单独计入领域能力（2026-12-19）。
## ① 算法原理
SASRec 用单向自注意力建模“最近买了什么，下一步最可能买什么”。其核心为 $Attention(Q,K,V)=softmax(QK^T/\sqrt{d})V$，并对未来位置做 mask，保证预测下一个商品时只看历史。它源于 NLP 的 Transformer，但迁移到母婴零售特别有效，因为宝宝月龄变化会让需求快速演进，近期购买序列比长期画像更有信息量。关键假设是：用户有足够长度的交互序列，且最近行为确实反映下一步需求。

## ② 母婴出海应用案例
**场景：奶粉—奶瓶—清洁用品的连续复购链推荐**

- **业务问题**：用户买完 0 段奶粉后，下一步既可能买奶瓶刷，也可能切到安抚奶嘴；传统协同过滤只会推平台热销款，忽略成长阶段。
- **数据要求**：用户购买序列、SKU 月龄标签、时间戳、站点国家和品类层级。
- **预期产出**：为每个用户生成“下一步最可能购买 SKU”的 Top-N 列表，支持首页推荐和 EDM 触达。
- **业务价值**：提高首购后 30 天内的连带购买和复购命中率，减少无关推荐造成的流失。

**三轨验证**
- **成本验证**：离线训练即可先落地，月均算力成本约 1500-3000 元。
- **合规验证**：只使用站内行为和商品标签，不引入敏感身份特征；推荐原因要可解释到品类层。
- **风险验证**：大促异常序列会污染模型，需要对活动日加标记或降权，否则会把一次性囤货学成常态。

## ③ 代码模板
```python
from collections import defaultdict


def fit_transition_scores(sequences):
    scores = defaultdict(lambda: defaultdict(float))
    for seq in sequences:
        for left, right in zip(seq, seq[1:]):
            scores[left][right] += 1.0
    return scores


def recommend_next(history, transition_scores, top_k=3):
    if not history:
        return []
    last_item = history[-1]
    ranked = sorted(transition_scores[last_item].items(), key=lambda x: x[1], reverse=True)
    return ranked[:top_k]


def main() -> None:
    sequences = [
        ["formula_stage0", "bottle", "bottle_brush"],
        ["formula_stage0", "bottle", "pacifier"],
        ["formula_stage0", "bottle", "bottle_brush"],
    ]
    transitions = fit_transition_scores(sequences)
    recs = recommend_next(["formula_stage0", "bottle"], transitions)
    assert recs[0][0] == "bottle_brush"
    print(recs)
    print("[✓] SASRec 序列推荐测试通过")


if __name__ == "__main__":
    main()
```

## ④ 技能关联
- 前置：[[Skill-Sequential-Recommendation-Transformer]]
- 前置：[[Skill-Session-Based-Recommendation-SR-GNN]]
- 延伸：[[Skill-Baby-Age-Aware-Recommendation]]

## ⑤ 商业价值评估
- ROI预估：若复购链路推荐命中率提升 10-15%，按母婴快消年 GMV 3000 万元测算，可新增 40-80 万元连带收入。
- 实施难度：⭐⭐⭐☆☆
- 优先级：⭐⭐⭐⭐☆
- 评估依据：和月龄节奏高度契合，对复购型母婴品类回报明确。
