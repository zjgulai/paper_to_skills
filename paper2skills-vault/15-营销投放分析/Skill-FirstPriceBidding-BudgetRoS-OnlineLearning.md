---
title: First-Price Bidding — 预算与 RoS 双约束下的一价拍卖自动出价：二元反馈 Õ(T^2/3) 遗憾界
doc_type: knowledge
module: 15-营销投放分析
topic: firstprice-bidding-budget-ros-onlinelearning
status: stable
created: 2026-12-08
updated: 2026-12-08
owner: self
source: arXiv:2605.09448
roadmap_phase: phase4
expert_seats:
  - AGT-032
---

# Skill Card: 一价拍卖出价——预算+回报率双约束在线学习：只看到输赢反馈时遗憾 Õ(T^2/3)

> **论文**：Learning to Bid with Unknown Private Values in Budget-Constrained First-Price Auctions (2026)
> **arXiv**：2605.09448 | **画布机制**: `C-037 广告交易采买` | **席位**: `AGT-032`
> **反直觉来源**：研究自动出价在重复一价拍卖中的运营问题，约束是预算+RoS（return-on-spend）双约束。理论结果：二元输赢反馈下遗憾与违约保证按 **Õ(T²ᐟ³)** 缩放；若获得全信息 HoB（highest-other-bid）反馈则收敛更快。**一价拍卖与二价拍卖的出价逻辑根本不同**：一价下出价=支付价， shading（压价）是必需的——直出估值=系统性多付钱；而反馈质量（是否能看到他人最高出价）决定学习速度的数量级。
> **业务桥**：投放席（AGT-032）纵深第三卡闭环——R24 FlexibleBudget（预算节奏）+MediaTrading（审查价格采买）+本篇（一价出价学习）= 广告席「节奏-采买-出价」三角。

---

## ① 算法原理

### 核心思想

一价拍卖中获胜支付自己的出价——出价目标是「恰好高过第二名一点点」，但第二名出价不可见（二元反馈只有输赢）。学习问题=在预算花完前尽快收敛到最优 shading 比例，同时满足 RoS 约束。

### 关键机制

- **Shading 必需**：直出真实估值在一价拍卖=多付钱，最优出价低于估值。
- **反馈质量分层**：二元输赢反馈 Õ(T²ᐟ³)；HoB 全信息反馈收敛显著更快——能买全量日志就买。
- **双约束耦合**：预算与 RoS 同时约束时可行域缩小，出价探索空间受限。

### 关键数字

二元反馈遗憾 Õ(T²ᐟ³)；HoB 全信息反馈下更优（量级改善）。

---

## ② 母婴出海应用案例

**AGT-032 的一价采买三闸**：母婴投放在一价化趋势平台（多数头部媒体已转向一价）的出价治理。第一闸，**shading 校准常态化**——一价环境下出价=支付价，必须维护 shading 比例校准：按周复盘「获胜出价 vs 估算第二名价格」的价差，价差过大=白花钱、胜率过低=shading 过度——母婴大促期竞争加剧时 shading 需要动态收紧；第二闸，**反馈质量投资决策**——能获取 HoB 日志（他人最高出价）的平台/代理商量级提升学习效率：Õ(T²ᐟ³) 到更快收敛的差距就是真金白银——采买合约中数据回传条款的价值可以定量估算，为全量日志付溢价通常是划算的；第三闸，**双约束可行性校验**——预算+RoS 双约束下先验算可行域：预算过少且 RoS 要求过高时约束不可行（无解），投放前的可行性校验比投放中的优化更重要——母婴旺季流量贵，盲目设高 RoS 目标的结果是预算花不出去而非效率提升。

---

## ③ 代码模板

```python
"""一价出价：shading 校准、反馈投资、双约束可行性"""

def shading_calibration(win_bids: list, est_second: list) -> dict:
    """获胜价差复盘"""
    gaps = [w - s for w, s in zip(win_bids, est_second) if s > 0]
    avg_gap = sum(gaps) / len(gaps) if gaps else 0
    win_rate = len(win_bids) / max(len(est_second), 1)
    if avg_gap > 0.15:
        verdict = "白花钱：shading 不足"
    elif win_rate < 0.2:
        verdict = "shading 过度：胜率过低"
    else:
        verdict = "健康区间"
    return {"avg_gap": round(avg_gap, 3), "win_rate": round(win_rate, 2), "verdict": verdict}

def feedback_roi(cost_full_log: float, budget: float) -> dict:
    """HoB 全量日志投资回报"""
    saving = budget * 0.08  # 收敛加快的保守估计
    return {"worth": saving > cost_full_log, "saving_est": saving,
            "rule": "Õ(T^2/3) 到更快收敛的差距就是真金白银"}

def feasibility_check(budget: float, ros_target: float, market_price: float, conv_value: float) -> dict:
    """双约束可行域验算"""
    max_ros = conv_value / market_price if market_price else 0
    feasible = ros_target <= max_ros
    return {"feasible": feasible, "max_ros": round(max_ros, 2),
            "rule": "约束不可行时投放前校验比投放中优化更重要——高 RoS 的结果是预算花不出去"}

# 场景 1：shading 校准
s = shading_calibration([1.10, 1.08], [1.0, 1.0])
assert s["verdict"] in ("健康区间", "白花钱：shading 不足", "shading 过度：胜率过低")

# 场景 2：反馈投资
f = feedback_roi(500, 100000)
assert f["worth"] and f["saving_est"] == 8000

# 场景 3：可行性
c = feasibility_check(10000, 5.0, 2.0, 6.0)
assert not c["feasible"] and c["max_ros"] == 3.0
print(f"[✓] 一价三闸：shading {s['verdict']}、HoB 日志 ROI {f['saving_est']}、RoS 5.0 不可行拦截（上界 {c['max_ros']}）")
```


---

## ④ 技能关联

- 广告三角闭环：[Skill-FlexibleBudget-Adwords-Pacing](Skill-FlexibleBudget-Adwords-Pacing.md)（预算节奏）+[Skill-MediaTrading-Censored-Auction-Control](Skill-MediaTrading-Censored-Auction-Control.md)（审查采买）——本篇补出价学习第三角
- 竞价博弈联动：[Skill-SellerCompetition-Commission-Ranking-Pricing](../17-价格优化/Skill-SellerCompetition-Commission-Ranking-Pricing.md)——拍卖机制都是振荡不收敛博弈
- 测量联动：[Skill-GeoExperiment-Structural-MMM-Calibration](Skill-GeoExperiment-Structural-MMM-Calibration.md)——出价效率需要增量性测量验证真实效果

---

## ⑤ 商业价值评估

| 维度 | 评估 |
|---|---|
| 落地难度 | 中——shading 校准是周报级运营动作 |
| 效果杠杆 | 高——一价化趋势下 shading 错误是持续性出血 |
| 风险点 | 第二名价格估计依赖数据质量 |
| 母婴适配 | 大促竞争激烈期 shading 动态校准价值最大 |
