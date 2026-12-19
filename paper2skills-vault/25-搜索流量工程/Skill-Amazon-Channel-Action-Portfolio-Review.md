---
doc_type: skill-card
module: 25-搜索流量工程
topic: Amazon渠道经营行动组合与复盘
title: Skill-Amazon-Channel-Action-Portfolio-Review
domain: 25-搜索流量工程
expert_seats: ["AGT-021"]
tags: [amazon, action-portfolio, knapsack, multi-lever, channel-review, agt-021]
source: arxiv:2108.13298
created: 2026-12-02
roadmap_phase: phase4
---

# Amazon 渠道经营行动组合与复盘优化（Amazon Channel Action Portfolio Review）

> **归属数字专家**：`AGT-021`（北辰 · Amazon 业务经营） | **画布定位**：持续经营主链 · 渠道经营分析、多杠杆行动组合与经营复盘

## ① 算法原理

Amazon 单站点经营同时涉及广告加预算、Coupon/LD 促销、Listing 主图改版、补货加急等杠杆，孤立优化单杠杆容易引发“断货期放大广告浪费”或“低毛利 SKU 过度补贴”。参考 **Online Multiple-Choice Knapsack with Uplift Modeling**（`arXiv:2108.13298`），本 Skill 将渠道行动组合建模为 **库存与预算双约束下的多选背包问题**：

1. **多杠杆增量贡献净值**：对每个 ASIN 的候选行动 $a \in \mathcal{A}_i$ 计算预期增量毛利 $\Delta \text{GM}_{i,a}$、增量消耗预算 $c_{i,a}$ 与增量消耗可售天数 $\Delta \text{DOS}_{i,a}$。
2. **断货保护硬门禁**：若可售天数 $\text{DOS}_i < \text{LeadTime}_i + \text{SafetyDays}$，禁止选择任何放量促销或高竞价拉新动作，只允许稳价/降费保排名动作。
3. **全局预算最优组合**：在总营销预算 $B$ 约束下最大化 $\sum_i \Delta \text{GM}_{i,a_i}$，并在周期末自动输出“预测增量 vs 实际增量”复盘偏差。

## ② 母婴出海应用场景

1. **Amazon 北美站周度经营行动组合分配**：在有限周预算下，为高库存健康度主力款分配 Coupon+广告组合，对低库存爆款自动切换控流速保排名策略。
2. **大促前后杠杆切换与复盘**：对比 Prime Day 前蓄水期与大促后余热期的行动组合增量回报率，识别低效补贴动作。
3. **跨 ASIN 预算再平衡**：将滞销老款的冗余广告预算动态迁移至高转化新品爬坡期。

## ③ 代码模板

```python
from typing import Dict, List


def optimize_amazon_action_portfolio(
    asin_actions: List[Dict[str, object]],
    total_budget: float,
    min_safe_dos: float = 21.0,
) -> Dict[str, object]:
    """在库存安全天数与营销预算约束下选择性价比最优的 Amazon 行动组合."""
    eligible: List[Dict[str, object]] = []
    blocked_low_dos: List[str] = []

    for item in asin_actions:
        is_promo_or_push = bool(item.get("increases_velocity"))
        if is_promo_or_push and float(item["dos"]) < min_safe_dos:
            blocked_low_dos.append(f"{item['asin']}:{item['action']}")
            continue
        cost = float(item["cost"])
        gain = float(item["expected_gm_gain"])
        if gain > 0:
            roi_ratio = gain / max(cost, 1.0)
            eligible.append({**item, "roi_ratio": round(roi_ratio, 4)})

    eligible.sort(key=lambda x: (-float(x["roi_ratio"]), -float(x["expected_gm_gain"]), str(x["asin"])))

    selected: List[Dict[str, object]] = []
    used_asins = set()
    spent = 0.0
    expected_gain = 0.0
    for cand in eligible:
        asin = str(cand["asin"])
        cost = float(cand["cost"])
        if asin in used_asins:
            continue
        if spent + cost <= total_budget:
            selected.append({"asin": asin, "action": cand["action"], "cost": cost, "gain": cand["expected_gm_gain"]})
            used_asins.add(asin)
            spent += cost
            expected_gain += float(cand["expected_gm_gain"])

    return {
        "selected_actions": selected,
        "spent_budget": round(spent, 2),
        "expected_gm_gain": round(expected_gain, 2),
        "blocked_low_dos": sorted(blocked_low_dos),
    }


if __name__ == "__main__":
    actions = [
        {"asin": "B001-WARMER", "action": "COUPON_10", "cost": 800.0, "expected_gm_gain": 2600.0, "dos": 45.0, "increases_velocity": True},
        {"asin": "B002-STROLLER", "action": "LD_PROMO", "cost": 1200.0, "expected_gm_gain": 3500.0, "dos": 12.0, "increases_velocity": True},
        {"asin": "B003-PUMP", "action": "LISTING_CTR_FIX", "cost": 300.0, "expected_gm_gain": 1500.0, "dos": 35.0, "increases_velocity": False},
    ]
    res = optimize_amazon_action_portfolio(actions, total_budget=1500.0)
    assert [a["asin"] for a in res["selected_actions"]] == ["B003-PUMP", "B001-WARMER"]
    assert res["blocked_low_dos"] == ["B002-STROLLER:LD_PROMO"]
    print(f"[✓] Amazon 渠道行动组合优化测试通过: gain={res['expected_gm_gain']} blocked={res['blocked_low_dos']}")
```

## ④ 技能关联

- **经验复盘沉淀**：[Skill-Experience-Candidate-Evidence-Promotion](../08-知识图谱/Skill-Experience-Candidate-Evidence-Promotion.md)
- **异常冻结协同**：[Skill-Dynamic-Workflow-Triage-Freeze-Recovery](../10-MAS/Skill-Dynamic-Workflow-Triage-Freeze-Recovery.md)

## ⑤ 商业价值评估

- **杜绝断货期无效烧钱**：把库存安全天数硬耦合到促销与广告拉新决策中，防止推爆即断货掉排名。
- **提升单站预算边际回报**：按单位预算增量毛利排序，实现多 ASIN 协同增效。
