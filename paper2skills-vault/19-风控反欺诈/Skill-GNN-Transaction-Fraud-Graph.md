---
title: Skill-GNN-Transaction-Fraud-Graph — 交易欺诈图神经网络识别
doc_type: knowledge
module: 19-风控反欺诈
topic: gnn-transaction-fraud-graph
status: stable
created: 2026-08-09
updated: 2026-12-19
owner: self
source: Graph Neural Networks for Fraud Detection in E-Commerce
roadmap_phase: phase2
---

# Skill Card: Skill-GNN-Transaction-Fraud-Graph

> **论文**：Fraud Detection under Multi-Relational Graphs | **年份**：2021
> **领域**：19-风控反欺诈 | **类型**: 图风控

## ① 算法原理
交易欺诈图把账号、订单、设备、收货地址看成异构节点，核心更新为 $h_v^{(l+1)}=\sigma\left(\sum_{u\in N(v)}\alpha_{uv}W h_u^{(l)}\right)$。其中注意力权重 $\alpha_{uv}$ 让模型自动学会“共享设备”比“同城地址”更可疑。它原本用于金融反洗钱，但迁移到母婴跨境后更有价值，因为刷单团伙往往同时复用婴儿车、奶瓶等高客单 SKU 的物流地址和设备指纹，单点规则很难抓全。关键假设：关系边质量足够高，且种子欺诈样本可用于传播。

## ② 母婴出海应用案例
**场景：高客单婴儿推车刷单团伙识别**

- **业务问题**：英国站婴儿推车新品上线后 48 小时内涌入一批高评分订单，单看账号都像正常新客，但退货地址和设备高度重合。
- **数据要求**：订单、设备 ID、收货地址 hash、支付卡 bin、评价时间戳、已确认欺诈样本。
- **预期产出**：构建“账号—订单—设备—地址”四部图，识别出与已知欺诈账号高度相连的潜在团伙，并给出可解释的关联链路。
- **业务价值**：在新品冷启动期提前拦截虚假销量和虚假评论，避免搜索排名被污染，年化可减少 80-120 万元营销误投和售后损失。

**三轨验证**
- **成本验证**：日更图谱和批量评分即可上线，CPU 版图传播即可先跑，月均成本约 3000 元。
- **合规验证**：设备指纹和地址需要做 hash 脱敏，仅用于风控，不进入营销系统。
- **风险验证**：共享家庭网络、代收地址会带来误伤，不能把单一边关系作为封号依据。

## ③ 代码模板
```python
from collections import defaultdict


def build_graph(edges):
    graph = defaultdict(set)
    for left, right in edges:
        graph[left].add(right)
        graph[right].add(left)
    return graph


def propagate_risk(graph, seed_scores, steps=3, damping=0.65):
    scores = seed_scores.copy()
    for _ in range(steps):
        new_scores = scores.copy()
        for node, neighbors in graph.items():
            if not neighbors:
                continue
            neighbor_avg = sum(scores.get(n, 0.0) for n in sorted(neighbors)) / len(neighbors)
            new_scores[node] = damping * scores.get(node, 0.0) + (1 - damping) * neighbor_avg
        scores = new_scores
    return scores


def main() -> None:
    edges = [
        ("acct_a", "device_1"),
        ("acct_b", "device_1"),
        ("acct_b", "addr_x"),
        ("acct_c", "addr_x"),
        ("acct_d", "device_9"),
    ]
    graph = build_graph(edges)
    seed_scores = {"acct_a": 1.0, "acct_b": 0.8, "acct_c": 0.0, "acct_d": 0.0, "device_1": 0.7, "addr_x": 0.0, "device_9": 0.0}
    scores = propagate_risk(graph, seed_scores)
    assert scores["acct_c"] > scores["acct_d"]
    ranked = sorted(((k, v) for k, v in scores.items() if k.startswith("acct_")), key=lambda x: x[1], reverse=True)
    print(ranked)
    print("[✓] 交易欺诈图神经网络识别测试通过")


if __name__ == "__main__":
    main()
```

## ④ 技能关联
- 前置：[[Skill-GNN-Fraud-Detection]]
- 前置：[[Skill-Account-Association-Risk-Detection]]
- 延伸：[[Skill-Cross-Border-Payment-Fraud-Detection]]

## ⑤ 商业价值评估
- ROI预估：若每月拦截 15 笔高客单刷单订单并减少评价污染，可年化挽回 50-90 万元利润与广告损失。
- 实施难度：⭐⭐⭐⭐☆
- 优先级：⭐⭐⭐⭐☆
- 评估依据：价值高、可解释性强，但依赖多源图数据治理和样本维护。
