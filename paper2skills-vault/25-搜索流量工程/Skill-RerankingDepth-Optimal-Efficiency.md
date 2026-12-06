---
title: Reranking Depth — 最优重排深度：oracle 深度选择效果 +7% 且平均深度缩 5 倍
doc_type: knowledge
module: 25-搜索流量工程
topic: reranking-depth-optimal-efficiency
status: stable
created: 2026-12-08
updated: 2026-12-08
owner: self
source: arXiv:2611.05908
roadmap_phase: phase4
expert_seats:
  - AGT-022
---

# Skill Card: 最优重排深度——重排不是越深越好：按查询自适应深度，效果 +7% 同时算力省 5 倍

> **论文**：Optimal Re-Ranking Depth (SIGIR'26, 2026)
> **arXiv**：2611.05908 | **画布机制**: `C-005 搜索流量分发` | **席位**: `AGT-022`
> **反直觉来源**：重排（re-ranking）深度是搜索系统的关键效率旋钮——深度越深候选越多但重排成本线性增长。论文发现：oracle 逐查询选择最优深度可以**同时**提升检索效果超 7% 并把平均重排深度压缩 5 倍（MSMARCO DEV）——**固定深度策略在两头都输**：简单查询浪费算力、困难查询深度不够。深度应该是逐查询的决策变量而非全局超参。
> **业务桥**：搜索席（AGT-022 觅位）效率执行层——与 QPP（质量测量）/实验激励（测量治理）组成搜索测量-效率纵深闭环。

---

## ① 算法原理

### 核心思想

不同查询的最优重排深度差异巨大：头部清晰查询前 10 就够，歧义/长尾查询需要更深候选池。预测每个查询的最优深度=用最少算力拿最大效果。

### 关键机制

- **逐查询深度决策**：深度是 per-query variable 不是全局 hyperparameter。
- **效果-成本双优**：+7% 效果与 5× 深度缩减可同时成立——固定深度在两端都浪费。
- **深度预测可学习**：查询特征预测最优深度。

### 关键数字

oracle 深度选择效果 +7%、平均重排深度缩 5 倍（MSMARCO DEV，SIGIR'26）。

---

## ② 母婴出海应用案例

**AGT-022 觅位的搜索效率三闸**：母婴搜索查询两极分化——品牌词/品类大词（「帮宝适」「奶粉」）头部清晰，症状/场景长尾（「新生儿红屁股用什么」「6个月宝宝夜醒频繁」）需要更深候选挖掘。第一闸，**重排深度分层审计**——拉取当前固定深度下的效果分布：头部查询的深排是否浪费（top10 已满分仍排 100）、长尾查询是否深度不足（好商品在 100 名外没被重排捞起）——审计一周查询日志就能算出浪费与损失的量级；第二闸，**深度预算再分配**——总重排算力固定下，把头部查询省下的深度预算转移给长尾：简单查询浅排+困难查询深排——同样的机器承载更多流量或同样流量效果更好，这道算术题不做就是白烧机器；第三闸，**效果验收双指标**——深度策略变更必须同时验收效果（NDCG/转化率）与成本（延迟/算力）：只看效果的优化把成本推向失控，只看成本的节约把效果推向平庸——母婴长尾症状查询是转化金矿，深度不足=把金矿埋掉。

---

## ③ 代码模板

```python
"""重排深度：分层审计、预算再分配、双指标验收"""

def depth_audit(query_logs: list, fixed_depth: int) -> dict:
    """审计浪费与不足"""
    waste = sum(1 for q in query_logs if q.get("type") == "头部清晰" and fixed_depth > 30)
    starved = sum(1 for q in query_logs if q.get("type") == "长尾症状" and fixed_depth < 100)
    return {"wasted_queries": waste, "starved_queries": starved,
            "rule": "固定深度策略在两头都输：简单查询浪费算力、困难查询深度不够"}

def reallocate_budget(total_budget: int, head_share: float) -> dict:
    """头部省下的转移给长尾"""
    head_cost, tail_cost = total_budget * head_share, total_budget * (1 - head_share)
    # 头部浅排省 60%，转移给长尾
    saved = head_cost * 0.6
    return {"tail_new_budget": tail_cost + saved,
            "rule": "同样的机器承载更多流量——算术题不做就是白烧机器"}

def dual_metric_gate(ndcg_delta: float, cost_delta: float) -> dict:
    """效果+成本双验收"""
    if ndcg_delta > 0 and cost_delta > 0.5:
        return {"approved": False, "rule": "只看效果的优化把成本推向失控"}
    if ndcg_delta < -0.02:
        return {"approved": False, "rule": "母婴长尾症状查询是转化金矿，深度不足=把金矿埋掉"}
    return {"approved": True}

# 场景 1：审计
a = depth_audit([{"type": "头部清晰"}, {"type": "长尾症状"}], 50)
assert a["wasted_queries"] == 1 and a["starved_queries"] == 1

# 场景 2：再分配
r = reallocate_budget(1000, 0.7)
assert r["tail_new_budget"] == 300 + 420

# 场景 3：双指标验收
assert not dual_metric_gate(0.05, 0.8)["approved"]
assert dual_metric_gate(0.05, 0.1)["approved"]
assert not dual_metric_gate(-0.05, -0.3)["approved"]
print(f"[✓] 深度三闸：浪费 {a['wasted_queries']}/饥饿 {a['starved_queries']}、长尾预算 {r['tail_new_budget']:.0f}、双指标门禁")
```


---

## ④ 技能关联

- 质量测量联动：[Skill-QPP-DistributionShape-RetrievalQuality](Skill-QPP-DistributionShape-RetrievalQuality.md)——QPP 预测查询难度是深度决策的天然输入
- 相关性裁决联动：[Skill-RelevanceAdjudicate-Verifier-MultiAgent](Skill-RelevanceAdjudicate-Verifier-MultiAgent.md)——裁决架构成本需要深度分层控制
- 查询理解联动：[Skill-OneQuery-Multilingual-SeqToStructure](Skill-OneQuery-Multilingual-SeqToStructure.md)——理解输出结构化程度也是深度信号

---

## ⑤ 商业价值评估

| 维度 | 评估 |
|---|---|
| 落地难度 | 中——分层审计容易，自适应深度需要预测模型 |
| 效果杠杆 | 高——算力节约与效果提升同向的罕见双赢 |
| 风险点 | 深度预测错误时长尾受损，需要兜底最小深度 |
| 母婴适配 | 症状/场景长尾密集品类，深度再分配收益放大 |
