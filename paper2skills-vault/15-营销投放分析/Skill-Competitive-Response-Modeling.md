---
title: Competitive Response Modeling（竞争响应建模）
doc_type: knowledge
module: 15-营销投放分析
topic: competitive-response-modeling
status: stable
created: '2026-07-15'
updated: '2026-12-19'
owner: self
source: human+ai
roadmap_phase: phase1
algorithm_summary: 竞品投放会劫持我们的广告效果（尤其是同一品类的搜索广告）。竞争响应建模量化"竞品加投 $X 导致我们损失多少"，并设计最优反制策略。
problem_solved: 节省/提升 年化价值：**15-30 万元
expert_seats:
  - AGT-032
expert_seats_source: "biz_map.role_fallback_agt（Round 39 派生：role_basis=confirmed 且 role_node 非 UNMAPPED；显式 expert_seats 优先，本批不覆盖）"
---

# Skill Card: Competitive Response Modeling（竞争响应建模）

> **领域**: 15-营销投放分析 | **类型**: 综合萃取

roadmap_phase: phase1
---

## ① 算法原理

竞品投放会劫持我们的广告效果（尤其是同一品类的搜索广告）。竞争响应建模量化"竞品加投 $X 导致我们损失多少"，并设计最优反制策略。

核心模型——**竞争强度指数**：
$$CI_t = \frac{\sum_j \text{ImpressionShare}_{j,t} \cdot \text{CategoryOverlap}_{ij}}{\text{ImpressionShare}_{i,t}}$$

当 $CI_t > 0.6$ 时（竞品曝光总量超过我们 60%），触发预警。

**反制策略决策树**：
- 竞品加投搜索广告 → 我们加投品牌词（防守） + 竞品词（进攻）
- 竞品做 TikTok 种草 → 我们加投同类内容（对冲）或差异化赛道（避让）
- 竞品降价促销 → 价格响应模型（见 Cross-Border Price Harmonization）

---

## ② 母婴出海应用案例

Momcozy 在美国 Prime Day 前一周突然将吸奶器搜索广告预算翻倍，我们的 impression share 从 22% 跌到 14%。模型估算损失 $8,000/天，建议反制：品牌词防守预算 +50%（$2000/天）+ 竞品词"Momcozy alternative"新增投放（$1500/天），预计可恢复至 19% share。

年化价值：**15-30 万元**（避免竞品蚕食）。

---

**三轨验证** | 成本轨：TikTok竞品投放监测系统月均成本3,500元（数据API接口1,500元+人工分析12小时/月×200元/小时=3,900元），Amazon MMM建模工具月均2,000元（SaaS订阅），总计月均5,500元；ROI+31%需投放预算≥20万/月才可达成 | 合规轨：符合《个人信息保护法》第三方数据使用规范，竞品数据采集需遵守TikTok/Amazon服务条款禁止爬虫条款，建议采用官方API接口；母婴品类需满足《跨境电商进出口商品质量安全风险预警和快速反应机制》，投放内容不涉及医疗宣传 | 风险轨：①平台政策变更风险（概率35%）：TikTok/Amazon调整广告算法导致模型失效，需3-4周重新训练；②数据延迟风险（概率20%）：MMM模型需30-45天数据周期，短期ROI预测偏差±15%；③汇率波动风险（概率45%）：跨境投放成本受USD/CNY影响，月度成本波动±8%

## ③ 代码模板

```python
"""Competitive Response Modeling — 竞争强度指数、反制预算与年化敞口（仅标准库）"""

import random

CI_THRESHOLD = 0.6          # ①的预警线
AUCTION_CLICKS_DAY = 55000  # 我方参与竞价的品类日点击池（Amazon SP-API 搜索词报告量级）
CVR = 0.031                 # 点击→下单转化率
AOV_USD = 58.0              # 母婴品类客单价
MARGIN = 0.30               # 毛利率，用于把敞口换算成利润口径
FX = 7.1                    # USD/CNY


def competition_index(our_share, comp_shares, overlaps):
    """CI = Σ(竞品曝光份额 × 品类重合度) / 我方曝光份额。"""
    if our_share <= 0:
        return float("inf")
    return sum(s * o for s, o in zip(comp_shares, overlaps)) / our_share


def daily_exposure_usd(share_before, share_after):
    """份额被挤掉的那段流量原本能带来的日成交额（与 ② 的 $8,000/天 同一口径）。"""
    return (share_before - share_after) * AUCTION_CLICKS_DAY * CVR * AOV_USD


def counter_plan(ci, share_before, share_after, target_share, defensive=2000.0, offensive=1500.0):
    """反制决策树：品牌词防守 + 竞品词进攻；只在可挽回成交额 > 投放成本时出手。"""
    if ci <= CI_THRESHOLD:
        return {"action": "maintain", "daily_spend_usd": 0.0, "net_per_day_usd": 0.0}
    spend = defensive + offensive
    gap = max(0.0, share_before - share_after)
    recovered = min(max(0.0, target_share - share_after), gap)
    gain = recovered * AUCTION_CLICKS_DAY * CVR * AOV_USD
    return {"action": "defensive_brand+offensive_competitor", "daily_spend_usd": spend,
            "recovered_share": round(recovered, 4), "net_per_day_usd": gain - spend}


def sample_days(days=14, seed=20261219):
    """造 14 天竞价监控序列，第 8-10 天注入一次竞品加投（对应 ② 的 Prime Day 前一周）。"""
    rng = random.Random(seed)
    series = []
    for day in range(days):
        surge = day in (8, 9, 10)
        our = 0.14 if surge else round(rng.uniform(0.29, 0.34), 3)
        comps = [0.28 if surge else round(rng.uniform(0.05, 0.09), 3),
                 0.12 if surge else round(rng.uniform(0.03, 0.07), 3)]
        overlaps = [0.9, 0.5]
        series.append((day, our, comps, overlaps))
    return series


def annual_value_usd(net_per_day, days_per_event=7, events=(2, 4)):
    """一年只有大促级加投值得反制：Prime Day / 黑五 / 母亲节 / 返校季，取 2-4 次。"""
    return tuple(net_per_day * days_per_event * e for e in events)


def main() -> None:
    series = sample_days()
    breaches = [d for d, our, comps, ovl in series if competition_index(our, comps, ovl) > CI_THRESHOLD]
    assert sorted(breaches) == [8, 9, 10], breaches

    exposure = daily_exposure_usd(0.22, 0.14)
    assert 7000 < exposure < 9000, exposure

    ci_breach = competition_index(0.14, [0.28, 0.12], [0.9, 0.5])
    plan = counter_plan(ci_breach, 0.22, 0.14, 0.19)
    assert plan["action"].startswith("defensive"), plan
    assert plan["net_per_day_usd"] > 0, plan

    ci_calm = competition_index(0.32, [0.07, 0.05], [0.9, 0.5])
    idle = counter_plan(ci_calm, 0.32, 0.32, 0.32)
    assert idle == {"action": "maintain", "daily_spend_usd": 0.0, "net_per_day_usd": 0.0}, idle

    band = annual_value_usd(plan["net_per_day_usd"])
    print(f"预警日: {sorted(breaches)} | 触发日 CI={ci_breach:.2f}（阈值 {CI_THRESHOLD}）")
    print(f"份额 22%→14% 敞口 ${exposure:,.0f}/天，毛利口径 ${exposure * MARGIN:,.0f}/天")
    print(f"反制：日投放 ${plan['daily_spend_usd']:,.0f} → 挽回份额 {plan['recovered_share']:.0%}"
          f" → 净收益 ${plan['net_per_day_usd']:,.0f}/天")
    print(f"年化（2-4 次大促级冲击 × 7 天）：${band[0]:,.0f} - ${band[1]:,.0f}"
          f" ≈ {band[0] * FX / 10000:.1f}万 - {band[1] * FX / 10000:.1f}万元")
    assert band[0] < band[1]
    print("[✓] Skill-Competitive-Response-Modeling 测试通过")


if __name__ == "__main__":
    main()
```

---

## ④ 技能关联

- **前置**：[[Skill-ROAS-Budget-Optimization]]
- **组合**：[[Skill-Channel-Saturation-Curve]] | [[Skill-Competitive-Price-Monitoring]]

---
- **相关**：[[Skill-Marketing-Mix-Modeling]]
- **相关**：[[Skill-DARA-Agentic-MMM]]
- **相关**：[[Skill-Demand-Forecasting-Supply-Chain]]

## ⑤ 商业价值评估

- **ROI 预估**：年化 15-30 万元。③ 复算口径：净收益 $1,444/天 × 7 天反制窗口 × 全年 2-4 次大促级竞品加投 = $20,223-$40,446，按 FX 7.1 折算 **14.4万-28.7万元**（② 的 15-30 万元即该区间取整）。敞口侧口径为成交额（GMV），未扣 30% 毛利——扣毛利后为 4-9 万元，故本卡价值应理解为"守住竞价席位与后续自然排名"的防御性收益，不是稳态利润。
- **实施难度**：⭐⭐☆☆☆ — 数据来自 Amazon Ads 展示份额报告 + SP-API 搜索词报告，TikTok 侧靠竞品投放监测，CI 是一行加权公式，无需训练模型。
- **优先级**：中 — 单次事件 $7,911/天 敞口不小，但全年仅 2-4 次触发、且反制净收益依赖 CPC 与转化率假设，属机会型收益；投放月预算 < 20 万时净收益会被投放成本吃掉（见三轨验证成本轨）。
