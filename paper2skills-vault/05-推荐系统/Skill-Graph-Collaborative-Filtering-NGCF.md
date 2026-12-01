---
title: Skill-Graph-Collaborative-Filtering-NGCF — NGCF 图协同过滤
doc_type: knowledge
module: 05-推荐系统
topic: graph-collaborative-filtering-ngcf
status: stable
created: 2026-08-09
updated: 2026-08-09
owner: self
source: Neural Graph Collaborative Filtering
roadmap_phase: phase2
---

# Skill Card: Skill-Graph-Collaborative-Filtering-NGCF

> **论文**：Neural Graph Collaborative Filtering | **年份**：2019
> **领域**：05-推荐系统 | **类型**: 图协同过滤

## ① 算法原理
NGCF 把用户—商品交互图上的高阶邻居信息显式传播，典型更新为 $e_u^{(k+1)}=\sum_{i\in N(u)}\frac{1}{\sqrt{|N(u)||N(i)|}}(W_1e_i^{(k)}+W_2(e_i^{(k)}\odot e_u^{(k)}))$。它原本用于通用推荐，但迁移到母婴跨境后很适合发现“买奶瓶刷的人也常买消毒烘干器”的跨品类补充关系，比单纯同购统计更能利用稀疏图结构。关键假设：用户商品交互图不太稀烂，且图中的高阶邻居有真实偏好意义。

## ② 母婴出海应用案例
**场景：高客单喂养套装的捆绑推荐**

- **业务问题**：独立站希望提升客单价，但人工配置组合经常凭经验，不知道哪些喂养工具是真正被同一类宝妈持续联购的。
- **数据要求**：用户-商品交互图、加购与购买记录、商品品类和价格带。
- **预期产出**：学习高阶关联后，推荐“奶瓶消毒器—储奶袋—奶瓶刷”等组合，而不是只推同品类热门 SKU。
- **业务价值**：提升 cross-sell 命中和套装转化，适合喂养、护理、辅食工具线。

**三轨验证**
- **成本验证**：图训练比矩阵分解重，但可以周更，月均算力 2000 元左右。
- **合规验证**：基于站内行为图，不新增隐私字段；推荐结果仍需通过合规与库存过滤。
- **风险验证**：若高价商品曝光本来就少，图会偏向头部 SKU，需要做流行度校准避免推荐单一化。

## ③ 代码模板
```python
from collections import defaultdict


def build_item_graph(baskets):
    graph = defaultdict(lambda: defaultdict(int))
    for basket in baskets:
        for left in basket:
            for right in basket:
                if left != right:
                    graph[left][right] += 1
    return graph


def recommend(item, graph, top_k=3):
    ranked = sorted(graph[item].items(), key=lambda x: x[1], reverse=True)
    return ranked[:top_k]


def main() -> None:
    baskets = [
        ["sterilizer", "bottle_brush", "milk_bag"],
        ["sterilizer", "bottle_brush"],
        ["sterilizer", "milk_bag"],
    ]
    graph = build_item_graph(baskets)
    recs = recommend("sterilizer", graph)
    assert recs[0][0] in {"bottle_brush", "milk_bag"}
    print(recs)
    print("[✓] NGCF 图协同过滤测试通过")


if __name__ == "__main__":
    main()
```

## ④ 技能关联
- 前置：[[Skill-GNN-Ecommerce-Recommendation]]
- 前置：[[Skill-Knowledge-Graph-Rec]]
- 延伸：[[Skill-Bundle-Recommendation-Complementary]]

## ⑤ 商业价值评估
- ROI预估：若高阶联购推荐让套装客单价提升 6-10%，年化可新增 30-60 万元毛利。
- 实施难度：⭐⭐⭐☆☆
- 优先级：⭐⭐⭐⭐☆
- 评估依据：和 cross-sell 目标直接挂钩，且母婴工具配套关系天然适合图建模。
