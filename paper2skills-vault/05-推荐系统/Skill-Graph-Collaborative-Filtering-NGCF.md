---
title: Skill-Graph-Collaborative-Filtering-NGCF — NGCF 图协同过滤
doc_type: knowledge
module: 05-推荐系统
topic: graph-collaborative-filtering-ngcf
status: stable
created: 2026-08-09
updated: 2026-12-19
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
- **数据要求**：独立站 + Amazon 品牌旗舰店近 90 天购物篮（订单×SKU）、加购流、商品品类与价格带；构图用共现计数，1,200 个 SKU 量级下用邻接字典即可（③ 即此简化版）。
- **预期产出**：学出高阶关联后推"奶瓶消毒器—储奶袋—奶瓶刷"这类跨品类补充组合，而不是只推同品类热门 SKU。
- **决策动作**：每周重算共现图，Top-K 邻居进入商品页"搭配购买"模块与 Bundle 折扣候选池；对度数高的头部 SKU 施加 $\log(1+\deg)$ 流行度惩罚，避免推荐位被爆款垄断。
- **量级（③ 复算）**：3 张购物篮即可让 `sterilizer` 的 `bottle_brush`、`milk_bag` 以共现 2 次并列 Top-1——共现计数天然带并列，排序键必须加 SKU 名做二级键，否则 Top-K 逐轮抖动；真实 90 天图上单 SKU 邻居数会到数百，必须先按度归一化再截断。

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
    # 二级键 sku 名打破共现数并列，保证 Top-K 不随插入顺序抖动
    ranked = sorted(graph[item].items(), key=lambda x: (-x[1], x[0]))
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
- ROI预估：测算口径——喂养/护理工具线年 GMV 3,300 万元，商品页与购物车的搭配推荐位贡献 15%（约 495 万元）；高阶联购使这部分客单价提升 6-10%，年化增量 GMV 30-50 万元，按 35% 毛利口径净利 10-18 万元。
- 实施难度：⭐⭐⭐☆☆
- 优先级：⭐⭐⭐⭐☆（高）
- 评估依据：和 cross-sell 目标直接挂钩，且母婴工具配套关系天然适合图建模。
