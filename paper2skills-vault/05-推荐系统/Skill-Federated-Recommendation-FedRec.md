---
title: Skill-Federated-Recommendation-FedRec — FedRec 联邦推荐
doc_type: knowledge
module: 05-推荐系统
topic: federated-recommendation-fedrec
status: stable
created: 2026-08-09
updated: 2026-12-19
owner: self
source: Federated Collaborative Filtering for Privacy-Preserving Recommendation
roadmap_phase: phase2
---

# Skill Card: Skill-Federated-Recommendation-FedRec

> **论文**：Federated Collaborative Filtering for Privacy-Preserving Recommendation | **年份**：2020
> **领域**：05-推荐系统 | **类型**: 联邦推荐

## ① 算法原理
FedRec 把用户侧交互留在本地，只同步模型更新。其基础聚合仍是 $w_{t+1}=\sum_k\frac{n_k}{N}w_t^{(k)}$，但推荐场景常让商品嵌入在服务端、用户向量在本地更新。它来自隐私计算和移动推荐，迁移到母婴跨境后特别适合“App + 独立站 + 会员小程序”联合个性化，因为宝妈行为分散在多个触点，不适合直接合库。关键假设是：多端特征定义一致，且本地更新链路可靠。

## ② 母婴出海应用案例
**场景：App 与独立站联合做个性化辅食推荐**

- **业务问题**：用户在 App 里看辅食攻略，在独立站下单辅食机和果泥；若数据不联动，推荐系统只看到一半兴趣。
- **数据要求**：App SDK 端侧行为日志、独立站（Shopify）订单与会话、会员小程序浏览；三端统一 SKU 字典与用户 ID 映射；服务端只收梯度/模型增量，不收原始日志。
- **预期产出**：在不合并原始日志的前提下学到跨端兴趣向量，把"看攻略—买硬件"串成一条链路。
- **决策动作**：按 $n_k/N$ 加权做 FedAvg 聚合（③ 为等权退化版），每轮聚合后回灌召回；端侧连续 2 轮未上报或更新范数异常时该端退出本轮聚合，回退到站内独立模型。
- **量级（③ 复算）**：三端本地更新分别为 0.467 / 0.400 / 0.200，等权聚合得 0.356；若 App 端样本占 90%，按量加权应为 $0.9\times0.467+0.08\times0.400+0.02\times0.200=0.456$，与等权 0.356 差 0.100，所以生产必须按端样本量加权而非等权平均。

**三轨验证**
- **成本验证**：需要端侧 SDK、模型同步和聚合服务，初期月均成本约 4000 元以上。
- **合规验证**：数据不出端更利于满足隐私要求，但仍要获得个性化推荐授权。
- **风险验证**：端侧更新不稳定、设备在线率不足会拉低模型收敛，需要设计回退策略。

## ③ 代码模板
```python
from typing import List


def local_update(item_scores: List[float], feedback: List[int]) -> float:
    return sum(score * label for score, label in zip(item_scores, feedback)) / len(item_scores)


def aggregate(updates: List[float]) -> float:
    return sum(updates) / len(updates)


def main() -> None:
    app_update = local_update([0.8, 0.4, 0.6], [1, 0, 1])
    web_update = local_update([0.7, 0.3, 0.5], [1, 0, 1])
    mini_program_update = local_update([0.6, 0.2, 0.4], [1, 0, 0])
    global_update = aggregate([app_update, web_update, mini_program_update])
    assert global_update > 0.3
    print({"global_update": round(global_update, 3)})
    print("[✓] FedRec 联邦推荐测试通过")


if __name__ == "__main__":
    main()
```

## ④ 技能关联
- 前置：[[Skill-Federated-Cross-Seller-Recommendation]]
- 前置：[[Skill-LLM-Session-Personalization-Cache]]
- 延伸：[[Skill-Cross-Platform-Transfer-Rec]]

## ⑤ 商业价值评估
- ROI预估：测算口径——双端（App + 独立站）活跃会员 8,000 人、年均下单 2.6 次、客单价 $45，对应双端年 GMV 约 665 万元。跨端一致性使复购与加购率提升 4-7%，年化新增 25-55 万元收入，同时因原始日志不出端而降低隐私合规成本。
- 实施难度：⭐⭐⭐⭐☆
- 优先级：⭐⭐⭐☆☆（中）
- 评估依据：长期战略价值高，但涉及客户端工程与隐私治理，落地周期较长。
