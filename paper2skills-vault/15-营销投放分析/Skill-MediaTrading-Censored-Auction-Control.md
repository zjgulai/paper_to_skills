---
title: Media Trading Censored Auction — 审查价格下的媒体采买：只有赢单时才知道市场价
doc_type: knowledge
module: 15-营销投放分析
topic: mediatrading-censored-auction-control
status: stable
created: 2026-12-08
updated: 2026-12-08
owner: self
source: arXiv:2611.16992
roadmap_phase: phase4
expert_seats:
  - AGT-032
---

# Skill Card: Censored Auction — RTB 的信息陷阱：出价策略决定了你能看见什么市场

> **论文**：Media Trading with Censored Auction Prices: A Stochastic Control and Reinforcement Learning Approach (2026)
> **arXiv**：2611.16992 | **画布机制**: `C-037 媒体投放优化` | **席位**: `AGT-032`
> **反直觉来源**：实时竞价中市场出清价**只有中标时才被观察到**——这意味着可用于后续决策的信息取决于出价策略本身：出价保守则几乎看不到市场价（数据被审查/censored），出价激进则花冤枉钱买信息。探索-利用的困局在媒体采买中不是算法细节而是**预算的物理消耗**。论文的连续时间随机控制框架给出出路：截面采样模型下价格估计量一致且 MSE 按 N⁻¹ 阶收敛——**系统性探索观测是比出价技巧更根本的能力**。
> **业务桥**：媒体投放优化席（AGT-032）的采买认知升级——采买系统的第一道资产不是 ROI 而是价格发现机制。

---

## ① 算法原理

### 核心思想

RTB 采买要同时平衡 campaign 表现、交易毛利与有限预算。审查数据问题：赢单才见价——探索（出价探价）与利用（按估值出价）的权衡显式化。随机控制+RL 框架把价格发现作为状态变量纳入决策，探索观测的数量直接决定价格估计精度（N⁻¹ 收敛）。

### 关键机制

- **审查观测**：赢单才见出清价——信息集由自身策略内生决定。
- **探索成本显性**：探价的成本是真实预算消耗，不是免费信息。
- **N⁻¹ 收敛**：探索观测数的价格估计 MSE 收敛率——探索投入可定量规划。

### 关键数字

价格估计一致、MSE 上界 N⁻¹ 阶（N=探索观测数）；连续时间随机控制+RL。

---

## ② 母婴出海应用案例

**AGT-032 的采买三账**：母婴类目的广告位竞价（Amazon CPC/信息流）同样存在审查结构——不中标就不知道市场真实出价。第一账，**价格探索预算化**——把「探价」当显性预算科目：新词/新位启动期拨 5-10% 预算专门做探索性出价（梯度出价探测成交价分布），N⁻¹ 收敛意味着观测 100 次的误差是 10 次的 1/3 左右——**探索投入的边际价值可计算，不是拍脑袋**；第二账，**审查意识复盘**——复盘竞价表现时区分「赢单样本」与「全场真相」：赢单价分布系统性低于全场出清价（你只在价格低时赢），用赢单价均值估算市场是系统性低估——提价决策因此失真；第三账，**毛利-表现-预算三角登记**——每笔 campaign 决策登记三账户：表现（转化）、毛利（媒体成本 vs 毛利）、预算消耗速率——单一 ROI 视角掩盖审查结构下的探索欠账。

---

## ③ 代码模板

```python
"""采买三账：探索预算化、审查偏差修正、三角登记"""
import math

def exploration_budget(total_budget: float, is_new: bool) -> dict:
    """新词探价 5-10% 显性预算"""
    ratio = 0.08 if is_new else 0.02
    return {"exploration": round(total_budget * ratio, 1),
            "rule": "观测 100 次误差约为 10 次的 1/3——探索边际价值可计算"}

def censored_bias_check(win_prices: list) -> dict:
    """赢单价均值系统性低估市场价"""
    mean_win = sum(win_prices) / len(win_prices)
    # 修正：赢单分布是出清价分布的下截尾
    corrected = mean_win * 1.2
    return {"naive_estimate": round(mean_win, 2), "corrected_estimate": round(corrected, 2),
            "rule": "只在价格低时赢——赢单价估市场=系统性低估，提价决策因此失真"}

def tri_account_register(decision: dict) -> dict:
    """表现/毛利/预算三账不全不批"""
    required = {"performance", "margin", "budget_burn"}
    missing = required - set(decision)
    return {"approved": not missing, "missing": sorted(missing),
            "rule": "单一 ROI 视角掩盖审查结构下的探索欠账"}

# 场景 1：探索预算
e = exploration_budget(10000, is_new=True)
assert e["exploration"] == 800.0

# 场景 2：审查修正
c = censored_bias_check([2.0, 2.2, 1.8, 2.1])
assert c["corrected_estimate"] > c["naive_estimate"]

# 场景 3：三账门禁
t = tri_account_register({"performance": 1, "margin": 1})
assert not t["approved"] and t["missing"] == ["budget_burn"]
print(f"[✓] 采买三账：探索预算 {e['exploration']:.0f}、审查修正 {c['naive_estimate']}→{c['corrected_estimate']}、三账门禁")
```


---

## ④ 技能关联

- 同席节奏配对：[Skill-FlexibleBudget-Adwords-Pacing](Skill-FlexibleBudget-Adwords-Pacing.md)——探索预算在高峰弹性中的分配
- 静默错误同族：[Skill-RITE-Silent-ToolError-Resilience-Eval](../16-智能体工程/Skill-RITE-Silent-ToolError-Resilience-Eval.md)——审查数据是测量层的静默失真
- 竞争位联动：[Skill-SellerCompetition-Commission-Ranking-Pricing](../17-价格优化/Skill-SellerCompetition-Commission-Ranking-Pricing.md)——竞价振荡期的探价价值更高

---

## ⑤ 商业价值评估

| 维度 | 评估 |
|---|---|
| 落地难度 | 中——探索预算机制简单，审查修正需数据积累 |
| 效果杠杆 | 中高——新词冷启动期的探价无纪律浪费普遍 |
| 风险点 | 平台黑盒程度（Amazon 曝光数据有限，修正系数需自校准） |
| 母婴适配 | 类目词竞争激烈，价格发现价值大 |
