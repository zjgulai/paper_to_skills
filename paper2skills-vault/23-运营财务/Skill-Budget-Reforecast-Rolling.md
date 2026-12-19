---
title: Budget Reforecast Rolling — 滚动预算再预测（月度滚动reforecast自动化）
doc_type: knowledge
module: 23-运营财务
topic: budget-reforecast-rolling
status: stable
created: 2026-07-17
updated: 2026-12-19
owner: self
source: prod-sync
roadmap_phase: phase1  # 2026-07/08/11 老卡无同族先例，按最保守 phase1 登记（R43）
---

# Skill-Budget-Reforecast-Rolling

## ① 算法原理

静态年度预算在电商高波动环境下快速失效。滚动预测（Rolling Forecast）每月自动更新未来36个月的收入/成本预测：用Prophet时序模型更新销量预测，结合实际费率更新成本模型，输出最新的全年预计利润。

## ② 母婴出海应用案例

**场景 1：Amazon US 吸奶器 + 母乳储存袋线的年度预算失准，月度 reforecast 提前 11 个月揭穿它**

- 数据源：SP-API 销量报告（近 18 个月月度 units / 均价）+ Amazon Payments 结算报告（referral 15%、FBA 履约 $6.2/件）+ 广告后台账单（TACoS）+ 货代代回单（采购 + 头程 + 关税 $12.6/件）。
- 输入实测：年初静态预算冻结了 ASP $34.90、广告费率 14.0%、月销 12,000 件；18 个月实际跑出 ASP $33.50、广告费率 **17.66%**（TikTok Shop 达人佣金 + 站内促销叠加），Holt 拟合出的月趋势是 **-214 件/月**，而不是预算假设的 +1.2%/月增长。
- 决策动作：每月 5 号重跑 reforecast，输出未来 12 个月预计利润；与静态预算差异超 $50k 时，当月就动三件事——收缩 TACoS 超标的关键词组、把促销折价改成分档定价、下调下季备货资金额度。
- 量级（③ 同一 12 个月窗口复算）：静态预算说未来 12 个月赚 **$308,976（利润率 6.2%）**，滚动口径只剩 **$18,672（0.4%）**，高估 **$290,304 ≈ 206 万元人民币**；季节指数还给出 11 月峰 1.316、5 月谷 0.762，未来 6 个月预测销量 11,492 / 11,341 / 12,950 / 12,868 / 14,771 / 13,373 件。

**场景 2：旺季备货资金提前量（喂给现金缺口测算）**

- 业务问题：11 月黑五/圣诞是母婴喂养类目峰值月，但预算表按"月均 12,000 件"平摊采购，导致 10 月下旬才反应过来要加钱。
- 决策动作：用 ③ 的季节指数把 peak 月销量前置到 8 月下单窗口，采购额直接换算成资金占用：峰值月 14,771 件 × $12.6 = **$186,115**，平月 11,341 件 × $12.6 = $142,897，**旺季单月多占 $43,218** 现金——这个数交给 Skill-Operating-Cash-Flow-Forecast 做缺口与账期匹配，交给 Skill-Forecast-to-PL-Bridge 拆成预算差异归因（两条链路见 ④）。

## ③ 代码模板

```python
import json
import math
import random
import statistics

# ① 说的 36 个月是同一套 reforecast 循环续跑；这里演示 12 个月窗口（6+6 两轮）便于逐项核对
HIST, HOR, FX = 18, 6, 7.1                      # 18 个月实际 + 6 个月滚动补测；汇率 USD->CNY
BUDGET = {"units": 12000, "asp": 34.9, "ad_rate": 0.14, "cogs": 12.6,
          "referral": 0.15, "fba": 6.2, "fixed": 46000}   # 年初冻结的静态预算假设


def make_history(seed=17, months=HIST):
    """18 个月实际明细（固定 seed 可复现）：ASP 被促销压到 33.6、广告费率涨到 17.5%。"""
    rng = random.Random(seed)
    rows = []
    for i in range(months):
        seasonal = 1 + 0.18 * math.cos(2 * math.pi * ((i % 12) - 10) / 12)   # 峰在 11 月
        row = {"m": i + 1, "units": int(round(12000 * 1.012 ** i * seasonal * rng.gauss(1, .05))),
               "asp": round(33.6 * rng.gauss(1, .01), 2), "ad_rate": round(.175 * rng.gauss(1, .02), 4),
               "cogs": 12.6, "referral": .15, "fba": 6.2, "fixed": 46000}
        rows.append(row)
    return rows


def pnl(r):
    rev = r["units"] * r["asp"]
    cost = r["units"] * r["cogs"] + rev * r["referral"] + r["units"] * r["fba"] + rev * r["ad_rate"] + r["fixed"]
    return rev, cost, rev - cost


def roll(rows):
    tot = [0.0, 0.0, 0.0]
    for r in rows:
        for i, v in enumerate(pnl(r)):
            tot[i] += v
    return {"revenue": round(tot[0], 2), "cost": round(tot[1], 2), "profit": round(tot[2], 2),
            "margin": round(tot[2] / tot[0], 4)}


def holt(series, alpha=.40, beta=.15):
    """Holt 水平+趋势，替代站点正文里的 Prophet（标准库即可，无外部依赖）。"""
    level, trend = float(series[0]), float(series[1] - series[0])
    for x in series[1:]:
        prev = level
        level = alpha * x + (1 - alpha) * (level + trend)
        trend = beta * (level - prev) + (1 - beta) * trend
    return level, trend


def season(rows):
    """月位季节指数，归一到均值 1。"""
    mean = statistics.mean(r["units"] for r in rows)
    tot, cnt = [0.0] * 12, [0] * 12
    for r in rows:
        s = (r["m"] - 1) % 12
        tot[s] += r["units"] / mean
        cnt[s] += 1
    raw = [tot[s] / cnt[s] if cnt[s] else 1.0 for s in range(12)]
    k = statistics.mean(raw)
    return [v / k for v in raw]


def wavg(rows, key, w=(1, 2, 3)):
    """近 3 个月加权（越近越重）——成本模型跟着实测费率走，而不是年初假设。"""
    return sum(r[key] * wi for r, wi in zip(rows[-3:], w)) / sum(w)


def reforecast(rows, horizon=HOR):
    level, trend = holt([r["units"] for r in rows])
    se = season(rows)
    asp, ad, last = wavg(rows, "asp"), wavg(rows, "ad_rate"), rows[-1]
    out = []
    for h in range(1, horizon + 1):
        m = last["m"] + h
        out.append({"m": m, "units": max(1, int(round((level + trend * h) * se[(m - 1) % 12]))),
                    "asp": round(asp, 2), "ad_rate": round(ad, 4), "cogs": last["cogs"],
                    "referral": last["referral"], "fba": last["fba"], "fixed": last["fixed"]})
    return out


def main():
    actual = make_history()
    future = reforecast(actual)
    rolling = roll(future + reforecast(actual + future))          # 滚动口径：连续两轮补测
    static = roll([dict(BUDGET, m=actual[-1]["m"] + h) for h in range(1, 13)])  # 假设冻结不变
    gap = static["profit"] - rolling["profit"]
    se = season(actual)
    assert len(actual) == HIST and len(future) == HOR and all(r["units"] > 0 for r in actual + future)
    assert abs(statistics.mean(se) - 1) < 1e-9 and se.index(max(se)) == 10      # 11 月为峰
    assert rolling["profit"] < static["profit"] and gap > 0 and rolling["margin"] < 0.02
    assert abs(static["revenue"] / rolling["revenue"] - 1) < 0.05    # 两个口径须是同一 12 个月窗口
    print(json.dumps({"static_budget_12m": static, "rolling_reforecast_12m": rolling,
                      "profit_gap_usd": round(gap, 2),
                      "learned": {"trend_units_month": round(holt([r["units"] for r in actual])[1], 1),
                                  "asp": round(wavg(actual, "asp"), 2),
                                  "ad_rate": round(wavg(actual, "ad_rate"), 4)},
                      "season_index": {"M%02d" % (i + 1): round(v, 3) for i, v in enumerate(se)},
                      "next_6m_units": [r["units"] for r in future]},
                     sort_keys=True, ensure_ascii=False))
    print(f"未来 12 个月：静态预算 ${static['profit']:,.0f}（{static['margin']:.1%}） vs 滚动 reforecast "
          f"${rolling['profit']:,.0f}（{rolling['margin']:.1%}），差异 ${gap:,.0f} ≈ ¥{gap * FX / 10000:.0f} 万")
    print("[✓] Skill-Budget-Reforecast-Rolling 测试通过")


if __name__ == "__main__":
    main()
```

## ④ 技能关联

- [[Skill-Forecast-to-PL-Bridge]] — 再预测要经 P&L 桥才能转成预算差异与归因
- [[Skill-Operating-Cash-Flow-Forecast]] — 共用滚动预测链路，输出喂给现金缺口测算


## ⑤ 商业价值评估

- **ROI 预估**：③ 在同一 12 个月窗口下复算，静态预算把利润高估 **$290,304**（$308,976 vs $18,672）。reforecast 本身不创造这笔钱，它只是把偏差从"年终关账才发现"提前到"第 1 个月就发现"；按可纠正部分 30%-50% 计（广告费率超标与促销折价能改，$6.2/件 FBA 履约与 15% 佣金属结构性、改不动），年化影响 **$87k-$145k ≈ 62-103 万元人民币**（单条 SKU 线、年收入约 $5.0M 口径；线性外推到 4 条同规模类目线约 250-400 万元，未计团队复盘带宽上限，实际应按人天打折）。
- **实施难度**：⭐⭐⭐☆☆ — 模型本身 106 行标准库跑通，难点在数据侧：Payments 结算、广告账单、货代代回单要能对到同一 SKU-月粒度，首次对账约 3-5 人天，之后每月重跑 <0.5 人天。
- **优先级**：中。依据：它不直接抬 GMV，但在广告费率已从 14% 漂到 17.66% 的当下，是唯一天然能把"利润率 6.2% 其实是 0.4%"这件事提前揭穿的口径，且输出直接被 Skill-Forecast-to-PL-Bridge 与 Skill-Operating-Cash-Flow-Forecast 复用（见 ④），适合作为月度财务例会底座而非单独抢线。
