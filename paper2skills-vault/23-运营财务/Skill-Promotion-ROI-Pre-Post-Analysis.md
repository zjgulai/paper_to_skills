---
title: 促销 ROI 前后对比（DiD）— 促销期涨 30% 不等于净增量 30%
doc_type: knowledge
module: 23-运营财务
topic: promotion-roi-pre-post-analysis
status: stable
created: 2026-07-17
updated: 2026-10-04
owner: self
source: human+ai
roadmap_phase: phase3
expert_seats:
  - AGT-035
expert_seats_source: "biz_map.role_fallback_agt（Round 39 派生：role_basis=confirmed 且 role_node 非 UNMAPPED；显式 expert_seats 优先，本批不覆盖）"
---

# Skill Card: 促销 ROI 前后对比（DiD）— 大促后看到的涨幅不是净增量

> **依据**：促销净增量只能由统计口径给出（DiD：处理组变化 − 对照组变化），不是「促销期涨幅」这个观察值｜**统计口径**：前后对照 + 平行趋势检验 + 回落期归并
> **桥梁**: 23-运营财务 ↔ AD-07 效果评估 ↔ TP-06 成本与贡献 | **类型**: 业务规则型（非论文萃取）
> **反直觉来源**：大促结束后看到销量 +30%，就把它当作促销的净增量——但其中含自然增长与提前购买（pull-forward）。③ 实测同一份数据：促销期涨幅 **30.0%**，DiD 净增量只有 **22.0%**；只算促销窗口 ROI **+15.5%**，把回落期并进同一口径后变成 **−299.5%**，符号直接翻转。对照组同期若也大涨（外溢），平行趋势失效，**DiD 不可识别，必须拒判**。

---

## ① 算法原理

### 为什么「促销期涨幅」不是净增量

促销期销量从日均 100 涨到 130，涨幅 **30.0%**，这是**观察值**不是**因果量**。它至少混进三样东西：
大盘自然增长与季节性、提前购买（消费者把促销后的需求挪到促销期）、以及对照组同期的共同冲击。
把它当净增量，等于把「本来就要发生的」与「从未来借来的」都记成促销挣来的。

### DiD 口径：减掉对照组，才剩下促销的增量

差分中差（Difference-in-Differences）用**同期未参加、可比**的对照组吸收共同趋势：
- 促销窗口净增量 = `（处理组窗口日均 − 处理组基线日均）× 窗口天数 −（对照组窗口日均 − 对照组基线日均）× 窗口天数`
- 含回落期净增量 = `（处理组全窗口实际量 − 基线速率外推量）−（对照组全窗口实际量 − 基线速率外推量）`

前者只问「促销那几天多卖了多少」，后者问「这次促销把一个来回改动了多少」。**两个问题，两个答案，符号可能相反。**

### ③ 实测数字（同一份夹具）

处理组（参加大促的畅销款）：基线日均 100、促销日均 130、回落日均 70；对照组：基线日均 80、促销日均 88、回落日均 80。
- 促销期涨幅 = `130 / 100 − 1` = **30.0%**（最容易被直接采纳的那个数）
- DiD 窗口净增量 = `30 × 7 − 8 × 7` = **154 件**，折基线只有 **+22.0%** —— 与 30.0% 差 **8 个百分点**
- 含回落期净增量 = `(−210) − (56)` = **−266 件** —— 促销 + 回落整体比基线外推**少卖 266 件**
- 提前购买量 = `(100 − 70) × 14` = **420 件**（回落期低于基线的部分，正是被挪走的未来需求）
- ROI（窗口）= `(154 × 9 − 1200) / 1200` = **+15.5%**；ROI（全窗口）= `(−266 × 9 − 1200) / 1200` = **−299.5%**

### 两条必须遵守的边界

**回落期必须并进同一口径。** 只算促销窗口，等于把提前购买算成净增量：窗口看着多卖 154 件、ROI 为正，把促销后吐回的销量补上就转成净亏。促销 ROI 的分母是「整次促销的全部投入」，分子就必须是「整次促销的净改变」，两头不能跨窗口。

**对照组同期也动，就不能报数。** DiD 依赖平行趋势：若对照组窗口涨幅超过阈值（本卡取 **15%**），说明存在外溢 / 市场级大促 / 流量套利，处理组的变化不再可归因，应判 **NOT_IDENTIFIABLE** 拒判，而不是给一个看起来精确的净增量。实测对照涨幅 10.0% 时可识别；把它抬到 20% 即触发拒判。

⚠️ ③ 的销量、天数、单件贡献与促销投入都是**测试夹具**，非真实大促数据；投产需接平台订单级销量、可信对照组选取与增量投入归集，并把「对照组选取 / 阈值 / 回落窗口」登记为口径项（属 C-040 治理范围）。

---

## ② 母婴出海应用案例

### 场景 A：618 大促后「销量涨 30%」，剥离自然增长与提前购买后净增量缩水、ROI 转负

**业务问题**：哺乳枕在 618 期间日均销量从 100 涨到 130，运营据此汇报「促销拉动 +30%」。但同期大盘（对照组）自然增长 +10%，且促销后两周日均回落到 70（消费者提前囤货）。按 DiD，窗口净增量只有 **154 件（+22.0%）**，把回落期并进来全窗口是 **−266 件**；按单件贡献 9 元、促销投入 1200 元算，窗口口径 ROI **+15.5%**、全窗口口径 **−299.5%**。若按 +30% 的现象做「明年加大投入」的决定，方向就是错的。

**数据要求**：处理 SKU 与可比对照组 SKU 的**分期销量与天数**（基线 / 促销 / 回落三段）；单件贡献毛利；本次促销的增量投入（券补 + 活动广告费）。
**预期产出（量化）**：输出促销期涨幅、DiD 窗口净增量、含回落期净增量、提前购买量与两套 ROI，并显式标出「窗口口径为正、全窗口为负」的符号翻转。
**业务价值**：避免把自然增长与提前购买记成促销功劳；把回落期写进正式口径后，「加大/缩减促销预算」的复议次数下降。

### 场景 B：对照组同期也参加平台级大促（外溢）→ 必须拒判而不是硬报净增量

**业务问题**：Prime Day 是平台级活动，运营选的「未参加促销对照款」也被平台流量带涨（窗口 +20%）。此时处理组与对照组的窗口变化无法区分是促销还是平台，平行趋势假设失效；若仍套 DiD 公式计算，会得到一个被对照涨幅严重污染的净增量并据此定预算。

**数据要求**：对照组的窗口涨幅（用于平行趋势 / 外溢检验）；对照组是否为同期未参加且未被平台活动带动的可比款。
**预期产出（量化）**：对照组窗口涨幅 10.0% 时判可识别并给净增量；抬到 20.0%（超 15% 阈值）时返回 **NOT_IDENTIFIABLE:control_spillover**，不出任何净增量与 ROI 数字。
**业务价值**：把「算不出可信数」当成一个合法结论，避免用污染的净增量为下一年促销预算背书。

---

## ③ 代码模板

```python
"""促销 ROI 前后对比（DiD）：促销期涨幅 != 净增量，回落期必须进同一口径。

三个真实陷阱：
  1) 把「促销期销量涨幅」直接当成净增量——它同时含自然增长与提前购买（pull-forward）。
     正确口径是 DiD：处理组变化 − 对照组变化（对照组吸收自然增长 / 季节性与大盘）。
  2) 对照组在促销窗口同期也明显变化（外溢 / 市场级大促 / 流量套利）时，平行趋势假设失效，
     DiD 不可识别，必须拒判，不能硬给一个「净增量」。
  3) 只算促销窗口会高估 ROI：提前购买把促销后的销量抽走，回落期必须进同一口径。
     实测同一份数据，只算窗口 ROI 为正、含回落期为负——符号都会翻转。
缺基线 / 字段不足 / 零天数一律拒判，不用 0 填充。
"""

UNIT_CONTRIBUTION = 9.0        # 单件贡献毛利（元）
PROMO_COST = 1200.0            # 本次促销的增量投入（券补 + 活动广告费）
SPILLOVER_LIFT_LIMIT = 0.15    # 对照组自身窗口涨幅超过此值即判外溢
MIN_PRE_DAYS = 7               # 基线期最少天数，太短不足以估基线速率
REQUIRED_PERIODS = ("pre", "promo", "post")

# 处理组（参加大促的畅销款）与对照组（同期未参加、可比款）的「期总销量 / 天数」
TREATMENT = {"pre": (1400.0, 14), "promo": (910.0, 7), "post": (980.0, 14)}
CONTROL = {"pre": (1120.0, 14), "promo": (616.0, 7), "post": (1120.0, 14)}


def _rate(period):
    """期总销量 / 天数 = 日均速率；缺项或零天数拒判。"""
    total, days = period
    if total is None or days is None:
        return None, "UNKNOWN_SPEC"
    if days <= 0:
        return None, "UNZERO_BASE:days"
    return total / days, None


def _rates(series):
    out = {}
    for p in REQUIRED_PERIODS:
        if p not in series:
            return None, "UNKNOWN_PERIOD:" + p
        r, err = _rate(series[p])
        if err:
            return None, err + ":" + p
        out[p] = r
    return out, None


def naive_promo_lift(t_rates):
    """促销期涨幅 = 促销日均 / 基线日均 − 1。最容易被直接当成净增量的那个数。"""
    if t_rates["pre"] <= 0:
        return None, "UNKNOWN_BASELINE"
    return t_rates["promo"] / t_rates["pre"] - 1.0, None


def spillover_check(c_rates):
    """对照组自身窗口涨幅；超过阈值判外溢（平行趋势失效，DiD 不可识别）。"""
    if c_rates["pre"] <= 0:
        return None, "UNKNOWN_BASELINE"
    lift = c_rates["promo"] / c_rates["pre"] - 1.0
    if lift > SPILLOVER_LIFT_LIMIT:
        return lift, "NOT_IDENTIFIABLE:control_spillover"
    return lift, None


def did_promo_window(t_rates, c_rates, t_days, c_days):
    """只看促销窗口的 DiD 净增量：处理组窗口增量 − 对照组窗口增量。"""
    t_delta = (t_rates["promo"] - t_rates["pre"]) * t_days
    c_delta = (c_rates["promo"] - c_rates["pre"]) * c_days
    return t_delta - c_delta, t_delta, c_delta


def did_full_window(t_rates, c_rates, series_t, series_c):
    """含回落期的全窗口 DiD：促销 + 回落作为整体，与基线速率外推值对照。"""
    days = lambda s: sum(s[p][1] for p in REQUIRED_PERIODS)
    actual = lambda s: sum(s[p][0] for p in REQUIRED_PERIODS)
    exp_t = t_rates["pre"] * days(series_t)
    exp_c = c_rates["pre"] * days(series_c)
    return (actual(series_t) - exp_t) - (actual(series_c) - exp_c)


def pull_forward(t_rates, series_t):
    """提前购买量 = 促销后日均低于基线的部分 × 回落天数。"""
    if t_rates["pre"] <= 0:
        return None, "UNKNOWN_BASELINE"
    gap = t_rates["pre"] - t_rates["post"]
    return max(0.0, gap) * series_t["post"][1], None


def roi(net_units, promo_cost=PROMO_COST, unit_contribution=UNIT_CONTRIBUTION):
    """ROI = (净增量 × 单件贡献 − 促销投入) / 促销投入。"""
    if promo_cost <= 0:
        return None, "UNZERO_BASE:promo_cost"
    return (net_units * unit_contribution - promo_cost) / promo_cost, None


def analyze(treatment, control):
    """完整口径；任一步拒判即返回 (None, 拒判原因)。"""
    t_rates, e1 = _rates(treatment)
    c_rates, e2 = _rates(control)
    if e1 or e2:
        return None, e1 or e2
    if treatment["pre"][1] < MIN_PRE_DAYS:
        return None, "INSUFFICIENT_PRE_DAYS"
    lift, err = naive_promo_lift(t_rates)
    if err:
        return None, err
    c_lift, err = spillover_check(c_rates)
    if err:
        return None, err
    t_days, c_days = treatment["promo"][1], control["promo"][1]
    net_win, t_delta, c_delta = did_promo_window(t_rates, c_rates, t_days, c_days)
    net_full = did_full_window(t_rates, c_rates, treatment, control)
    pf, _ = pull_forward(t_rates, treatment)
    roi_win, _ = roi(net_win)
    roi_full, _ = roi(net_full)
    return {
        "naive_promo_lift": round(lift, 6),
        "control_lift": round(c_lift, 6),
        "did_window_units": round(net_win, 4),
        "did_rate_vs_baseline": round(net_win / (t_rates["pre"] * t_days), 6),
        "treatment_delta": round(t_delta, 4),
        "control_delta": round(c_delta, 4),
        "did_full_units": round(net_full, 4),
        "pull_forward_units": round(pf, 4),
        "roi_window": round(roi_win, 6),
        "roi_full": round(roi_full, 6),
    }, None


def run_demo():
    r, err = analyze(TREATMENT, CONTROL)
    assert err is None, err

    # --- 陷阱 1：促销期涨幅与 DiD 净增量是两个不同的数 ---
    assert r["naive_promo_lift"] == 0.30, r           # 促销期日均 130 vs 基线 100
    assert r["did_rate_vs_baseline"] == 0.22, r        # DiD 只有 +22%
    assert round(r["naive_promo_lift"] - r["did_rate_vs_baseline"], 6) == 0.08, r
    assert r["did_window_units"] == 154.0, r           # 30*7 − 8*7 = 210 − 56
    assert r["treatment_delta"] == 210.0 and r["control_delta"] == 56.0, r

    # --- 陷阱 3：含回落期后净增量转负，ROI 符号翻转 ---
    assert r["did_full_units"] == -266.0, r            # (−210) − (56) = −266
    assert r["did_window_units"] > 0 > r["did_full_units"], r
    assert r["roi_window"] == 0.155, r                 # (154*9 − 1200)/1200
    assert r["roi_full"] == -2.995, r                  # (−266*9 − 1200)/1200
    assert r["roi_window"] > 0 > r["roi_full"], r      # 只算窗口判「值得做」是错的
    assert r["pull_forward_units"] == 420.0, r         # (100−70)*14

    # --- 陷阱 2：对照组同期也大涨 → 外溢，DiD 不可识别 ---
    assert r["control_lift"] == 0.10, r                # 10% < 15% 阈值，本次可识别
    spilled = {**CONTROL, "promo": (672.0, 7)}         # 对照日均 96 → +20%
    r2, err2 = analyze(TREATMENT, spilled)
    assert r2 is None and err2 == "NOT_IDENTIFIABLE:control_spillover", (r2, err2)

    # --- 拒判：缺字段 / 零基线 / 零天数 / 基线期过短都不出数 ---
    broken = {**TREATMENT, "promo": (None, 7)}
    assert analyze(broken, CONTROL)[1] == "UNKNOWN_SPEC:promo"
    zero_base = {"pre": (0.0, 14), "promo": (910.0, 7), "post": (980.0, 14)}
    assert analyze(zero_base, CONTROL)[1] == "UNKNOWN_BASELINE"
    zero_days = {**TREATMENT, "post": (980.0, 0)}
    assert analyze(zero_days, CONTROL)[1] == "UNZERO_BASE:days:post"
    short_pre = {**TREATMENT, "pre": (300.0, 3)}
    assert analyze(short_pre, CONTROL)[1] == "INSUFFICIENT_PRE_DAYS"
    assert roi(154.0, promo_cost=0.0)[1] == "UNZERO_BASE:promo_cost"

    print("[diag] 促销期涨幅 30.0% vs DiD 净增量 22.0%"
          " / 窗口 154 件 全窗口 -266 件")
    print("[diag] ROI 窗口 +15.5% 全窗口 -299.5% / 提前购买 420 件 / 对照涨幅 10.0%")
    print("[✓] Skill-Promotion-ROI-Pre-Post-Analysis 测试通过")


if __name__ == "__main__":
    run_demo()
```

---

## ④ 技能关联

- **前置**：[[Skill-Promotional-Lift-Decomposition]]（把促销期涨幅拆成基线 / 季节 / 促销分量，是本卡「减掉自然增长」的上游口径）
- **可组合**：[[Skill-Promotion-Effectiveness]]（促销效果评估的口径必须与本人共用同一对照组与回落窗口，否则两处结论打架）
- **可组合**：[[Skill-Promo-ROI-Attribution-Supply-Side]]（供给侧的促销 ROI 归因与本卡的财务口径对齐后才能共用一份净增量）
- **可组合**：[[Skill-Advertising-TACOS-PnL-Integration]]（活动广告费同时进 TACOS 与本次促销投入，两者必须同源）
- **延伸**：[[Skill-Unit-Economics-Decomposition]]（单件贡献是净增量的原子项，其口径决定 ROI 的高低）

---

## ⑤ 商业价值评估

- **ROI 预估**：
  - 纠正一次「用促销期涨幅当净增量」的预算决定：③ 实测同一份数据窗口口径 ROI 为 **+15.5%**、全窗口为 **−299.5%**，
    差异来自 420 件提前购买与自然增长；按单件贡献 9 元、促销投入 1200 元量级放大到全年多场大促，
    单 SKU 年度错配 **¥5~20 万**（视类目单量与贡献毛利）；
  - 外溢场景拒判避免用被污染的净增量为下一年促销预算背书，减少一次错误 Scale-up；
  - **年化综合 ROI：¥8~25 万**（含错判纠偏与预算再分配，不含系统改造）
  - 口径：金额 = (全窗口 ROI 与窗口 ROI 之差) × 单 SKU 年度促销投入 × 覆盖 SKU 数；
    未验证项：对照组选取与平行趋势阈值需按类目核定（③ 用的是 10% / 15% 夹具），
    真实单件贡献与增量投入归集口径未核验。
- **实施难度**：⭐⭐⭐☆☆（公式简单，难在**选对可比对照组**并把回落期写进正式口径）
- **优先级**：⭐⭐⭐⭐☆（TP-06 是「这次促销到底挣没挣」的裁决口径；口径不定时下一年预算全是噪声）
- **依据**：③ 实测促销期涨幅 30.0% 而 DiD 净增量仅 22.0%、含回落期净增量 −266 件、
  ROI 由 +15.5% 翻转为 −299.5%，以及对照组涨幅超 15% 时返回 NOT_IDENTIFIABLE。
