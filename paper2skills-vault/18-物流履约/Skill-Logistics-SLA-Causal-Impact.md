---
title: 物流SLA变更的因果影响 — 时效承诺对复购率的DiD分析
doc_type: knowledge
module: 18-物流履约
topic: logistics-sla-causal-impact
status: stable
created: 2026-07-17
updated: 2026-12-19
owner: self
source: prod-sync
expert_seats:
  - AGT-019
expert_seats_source: "biz_map.role_fallback_agt（Round 39 派生：role_basis=confirmed 且 role_node 非 UNMAPPED；显式 expert_seats 优先，本批不覆盖）"
roadmap_phase: phase4
---

# Skill-Logistics-SLA-Causal-Impact

## ① 算法原理

物流 SLA（Service Level Agreement）变更的因果影响分析，采用双重差分法（DifferenceinDifferences, DiD）识别时效承诺变化对用户复购率的净效应，排除同期其他因素干扰。

## ② 母婴出海应用案例

**场景：美东仓把承诺时效从 7-9 天缩到 5-7 天，要不要全量上**

- **业务问题**：运营看到美东订单复购率从干预前 21.2% 升到上线后 24.6%，判断"提速有效"，准备对全部订单开加急兑现新承诺。同期恰逢 Q4 大促与会员日 EDM，前后对比把季节效应一起算进了因果，结论会高估。
- **数据源**：Shopify 订单流水 + TikTok Shop 订单导出、承运商与 17TRACK 轨迹（实际签收天数）、90 天复购标签。分组变量用**发货仓**（美东改了承诺、美西未改），不是用户自选，避免自选择偏差。
- **决策动作**：先跑干预前两期的平行趋势安慰剂，再算 DiD 净复购效应；把净效应代入「增量复购毛利 − 加急运费」，反解出加急占比阈值，决定对哪一层客户开快承诺、哪一层维持原价慢承诺。
- **可核对量级**：③ 实测 DiD 净复购效应 **+2.42pp**（SE 0.750%，t=3.2，95%CI [0.95pp, 3.89pp]），干预前趋势差 +0.38pp（t=0.5，通过）；12,000 人/月复购基数下增量毛利 41.1 万元，加急占比 ≤36.6% 时净 **+7.4 万元/年**，全量加急（45%）反而 **−9.5 万元/年**。

## ③ 代码模板

```python
"""物流 SLA 变更的因果影响 — 2×2 双重差分估复购净效应（仅标准库）"""

import math
import random

# 数据生成真值：pre2/pre 为干预前两期（用来验平行趋势），post 为上线后一期
TRUTH = {("treated", "pre2"): 0.208, ("treated", "pre"): 0.212, ("treated", "post"): 0.246,
         ("control", "pre2"): 0.196, ("control", "pre"): 0.198, ("control", "post"): 0.201}
N_PER_CELL = 12000
COHORT = 12000          # 每月进入复购窗口的客户基数


def gen_panel(seed=20261219):
    """造面板：treated=美东仓订单（承诺时效 7-9 天 → 5-7 天），control=美西仓订单（未改）。"""
    rng = random.Random(seed)
    return {k: [1 if rng.random() < p else 0 for _ in range(N_PER_CELL)] for k, p in TRUTH.items()}


def rate(cell):
    return sum(cell) / len(cell)


def did(panel, early="pre", late="post"):
    """DiD = (处理组后−处理组前) − (对照组后−对照组前)；SE 为四格二项方差之和的开方。"""
    cells = [panel[(g, p)] for g in ("treated", "control") for p in (early, late)]
    effect = (rate(panel[("treated", late)]) - rate(panel[("treated", early)])
              - rate(panel[("control", late)]) + rate(panel[("control", early)]))
    se = math.sqrt(sum(rate(c) * (1 - rate(c)) / len(c) for c in cells))
    return effect, se, effect / se


def net_value(effect_pp, cohort_month=COHORT, aov_usd=52.0, margin=0.32,
              rush_share=0.30, rush_cost_usd=1.1, fx=7.1):
    """净收益 = 增量复购毛利 − 为兑现更快承诺要多付的加急运费。单位：万元/年。"""
    gain_wan = effect_pp * cohort_month * 12 * aov_usd * margin * fx / 10000
    cost_wan = rush_share * cohort_month * 12 * rush_cost_usd * fx / 10000
    return gain_wan, cost_wan, gain_wan - cost_wan


def breakeven_rush_share(gain_wan, cohort_month=COHORT, rush_cost_usd=1.1, fx=7.1):
    """加急订单占比的最大可接受值：超过它，更快的承诺就是净亏钱。"""
    return gain_wan * 10000 / (cohort_month * 12 * rush_cost_usd * fx)


def main() -> None:
    panel = gen_panel()
    for k, p in TRUTH.items():
        assert abs(rate(panel[k]) - p) < 0.012, (k, rate(panel[k]), p)       # 抽样偏差可控

    trend, tse, tt = did(panel, "pre2", "pre")                               # 平行趋势安慰剂
    assert abs(tt) < 2, (trend, tt)                                          # 干预前两组趋势无显著差异
    gap = rate(panel[("treated", "pre")]) - rate(panel[("control", "pre")])  # 水平差异，由 DiD 吸收

    effect, se, t = did(panel)
    lo, hi = effect - 1.96 * se, effect + 1.96 * se
    assert t > 2.5 and lo > 0, (effect, se, t)
    truth = (TRUTH[("treated", "post")] - TRUTH[("treated", "pre")]
             - TRUTH[("control", "post")] + TRUTH[("control", "pre")])
    assert abs(effect - truth) < 2 * se, (effect, truth, se)                 # 对已知真值无偏

    gain, cost, net = net_value(effect)
    be = breakeven_rush_share(gain)
    all_in = net_value(effect, rush_share=0.45)
    assert 0.3 < be < 0.5 and all_in[2] < 0 < net, (be, all_in)
    print(f"干预前水平差 {gap:+.2%}（DiD 吸收）｜干预前趋势差 {trend:+.2%}（t={tt:.1f}，通过平行趋势）")
    print(f"DiD 净复购效应 {effect:+.2%}（SE {se:.3%}, t={t:.1f}, 95%CI [{lo:.2%}, {hi:.2%}]）")
    print(f"按 {COHORT:,} 人/月复购基数：增量毛利 {gain:.1f} 万 − 加急运费 {cost:.1f} 万 = 净 {net:.1f} 万元/年")
    print(f"决策阈值：加急占比 ≤ {be:.1%} 才划算；全量加急（45%）反而 {all_in[2]:+.1f} 万元/年")
    print("[✓] Skill-Logistics-SLA-Causal-Impact 测试通过")


if __name__ == "__main__":
    main()
```

## ④ 技能关联

- [[Skill-DiD-Difference-in-Differences]] — 前置方法：本卡所用 DiD 估计技术本体
- [[Skill-Delivery-Promise-Optimization]] — 同一时效承诺主题，其输出即本卡的干预变量


## ⑤ 商业价值评估

- **ROI 预估**：年化影响区间 **−9.5 ~ +7.4 万元**（③ 实测，取决于加急占比落在 45% 还是 ≤36.6%）。本卡价值首先是拦下一个净亏决策——不做因果度量直接全量提速会亏约 9.5 万元/年；按阈值做分层承诺则是 +7.4 万元/年，两端都由 ③ 的 `net_value()` 给出。
- **实施难度**：⭐⭐⭐☆☆ — 估计量本身是四格均值差，几十行代码；难在拿到未被同期活动污染的对照组（需要一个未改承诺的仓或地区）和 90 天复购标签的口径统一。
- **优先级**：高 — 承诺时效改版就在下一轮大促前，且误判的方向是净亏钱而不是少赚钱；分层阈值的结论可直接写进物流报价决策，复用 ④ 的 Delivery Promise 卡输出。
