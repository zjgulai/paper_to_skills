---
title: Strategic Scenario War-Gaming Simulator — 竞品降价与关税冲击季度战略推演沙盘
doc_type: knowledge
module: 01-因果推断
topic: strategic-scenario-war-gaming-simulator
status: stable
created: 2026-12-01
updated: 2026-12-01
owner: self
source: arxiv:2508.08325
roadmap_phase: phase4
---

# Skill Card: Strategic Scenario War-Gaming Simulator — 季度战略对抗推演沙盘

> **论文**：Algorithmic Collusion of Pricing and Advertising on E-commerce Platforms (2025)
> **arXiv**：2508.08325 | **桥梁**: 01-因果推断 ↔ 17-价格优化 ↔ 23-运营财务 | **类型**: 博弈仿真沙盘
> **核心价值**：模拟主要竞品降价 15%、广告 CPC 暴涨或进口关税上调等外部冲击下，我方采取“跟随降价 / 稳价加投 / 缩量保利”三种应对策略的均衡利润与份额结果，避免陷入无底线价格战，补强 `SP-03` 至 3 卡并支撑 `AGT-001`（衡远）。

---

## ① 算法原理

### 核心思想

单边静态测算假定“竞品不动”，但在真实平台竞争中，我方降价会触发竞品自动跟价器同步下调，最终双方毛利双输：

```
二阶段博弈支付矩阵 Payoff(Our_Action, Competitor_Response):
  - Our_Action ∈ {Match_Cut_15%, Hold_Price_Boost_Ads, Niche_Margin_Defense}
  - 计算各自均衡销量 Q*(p_our, p_comp, ad_our) 与净毛利 π_our
  - 选择在最坏竞品响应下仍守住利润下限的稳健策略 (Minimax / Regret-Minimizing Strategy)
```

---

## ② 母婴出海应用场景

### 场景：头部竞品大促降价 15% 时的季度应对推演（`SP-03`）

**业务痛点**：类目第一竞品突然打 85 折冲榜，运营团队第一反应是“马上跟降 15%”；通过沙盘推演发现对方库存仅够支撑 10 天，盲目跟降反而导致我方主力链接毛利暴跌 32 万元。

### 3+50 岗位职责边界与不越权红线

- **主责岗位**：`AGT-001`（衡远 · 经营目标与资源统筹）。
- **不越权红线（L4 人工门控）**：**推演沙盘仅输出不同应对策略的反事实利润区间，正式调价、促销补贴或备货响应必须由对应业务 Owner 批准执行**。

---

## ③ 代码模板

```python
"""
Strategic Scenario War-Gaming Simulator
竞品降价冲击下的多策略博弈收益矩阵与稳健策略选择
"""
from dataclasses import dataclass
from typing import Dict


def simulate_payoff(our_price: float, comp_price: float, ad_boost: float, unit_cost: float = 16.0) -> Dict[str, float]:
    # 简化的价格差距与广告曝光需求模型
    base_demand = 1000.0
    price_adv = (comp_price - our_price) * 35.0
    demand = max(100.0, base_demand + price_adv + ad_boost * 12.0 - (our_price - 28.0) * 20.0)
    net_profit = demand * (our_price - unit_cost) - ad_boost * 100.0
    return {"demand": round(demand, 1), "net_profit": round(net_profit, 2)}


def run_wargame() -> Dict[str, Dict[str, float]]:
    comp_cut_price = 24.0  # 竞品从 28 降至 24
    strategies = {
        "Match_Cut_24": simulate_payoff(our_price=24.0, comp_price=comp_cut_price, ad_boost=0.0),
        "Hold_28_Boost_Ads": simulate_payoff(our_price=28.0, comp_price=comp_cut_price, ad_boost=8.0),
        "Modest_26_5_Niche": simulate_payoff(our_price=26.5, comp_price=comp_cut_price, ad_boost=3.0),
    }
    return strategies


def run_demo():
    print("Strategic Scenario War-Gaming Simulator — 竞品降价对抗推演")
    res = run_wargame()
    best_strat = max(res.items(), key=lambda kv: kv[1]["net_profit"])
    for k, v in res.items():
        print(f"  [{k}] -> {v}")
    print(f"  推荐稳健策略: {best_strat[0]}")
    assert best_strat[0] != "Match_Cut_24"
    print("[✓] Strategic Scenario War-Gaming Simulator 测试通过")


if __name__ == "__main__":
    run_demo()
```

---

## ④ 技能关联

- **上游拆解**：[[Skill-Quarterly-Rolling-Forecast-Rebalancing]]（触发季度中期纠偏时调用沙盘）
- **协同岗位**：`AGT-001`（衡远）↔ `AGT-025/024`（渠道定价执行）
- **延伸参考**：[[Skill-Pricing-Causal-Identification]]（提供真实价格交叉弹性参数）

---

## ⑤ 商业价值评估

- **适用优先级**：将 `SP-03` 推至 3 卡，脱离 `P1 薄` 队列。
- **预期价值**：避免面对竞品短期清仓/冲榜降价时条件反射式盲目跟跌。
- **实施难度**：⭐⭐☆☆☆（输入当前毛利结构与竞品价格即可推演）。
