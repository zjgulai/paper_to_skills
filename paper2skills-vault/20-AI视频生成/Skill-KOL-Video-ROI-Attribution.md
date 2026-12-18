---
title: KOL Video ROI Attribution — KOL视频ROI归因（网红营销效果因果估计）
doc_type: knowledge
module: 20-AI视频生成
topic: kol-video-roi-attribution
status: stable
created: 2026-07-17
updated: 2026-12-18
owner: self
expert_seats: ["AGT-033"]
source: prod-sync
roadmap_phase: phase4
---

# Skill-KOL-Video-ROI-Attribution

> **席位**：`AGT-033` 结伴（达人与联盟合作），落地 `SKILL-AGT-033-01` 达人筛选 / `SKILL-AGT-033-02` 联盟运营 / `SKILL-AGT-033-03` 合作复盘
> **桥梁**：20-AI视频生成 ↔ 01-因果推断 ↔ 13-广告分析
> **补强记录**：R38 / U-8。本卡原为 prod-sync 空壳，②③⑤ 只有跳转说明、④ 为空，现按 [[Skill-TikTok-Creator-ROI-Attribution]] 的正文结构补全五模块

## ① 算法原理

KOL合作效果归因难题：网红推广后的销量增长有多少是自然趋势，有多少是真实带动？使用合成控制法（SCM）构建反事实基准，识别KOL内容发布的净增量效果，计算真实ROAS。

### 为什么前后一比会把达人算贵

达人视频上线后的销量抬升混合了三个来源：品类自然趋势、平台大盘与周末季节性、视频净增量。投放前后一比对，前两者会被一起记到达人头上。合成控制法（Abadie et al.）用未合作该达人的其他 SKU×站点日销序列加权拟合出一条反事实基准，把三者拆开。

③ 的 fixture 实测了两种场景：真增量场景表观增长 148.1 件、SCM 净增 114.5 件，真实抬升 113 件，表观口径虚增约 29%，SCM 残差 1.3%；零增量场景（品类本身在上行）表观增长 42.4 件、SCM 只剩 1.2 件。

### 方法三步

1. **供体池**：同类目、未合作该达人的 SKU×站点日销序列，至少 4 条，与被合作 SKU 共享周末与趋势结构。
2. **权重求解**：只在投放前窗口拟合，约束 $w_j \ge 0,\ \sum_j w_j = 1$，最小化 $\sum_t(\sum_j w_j x_{jt}-y_t)^2$。用 Frank-Wolfe 精确线搜索，250 步内前窗 RMSPE 压到 0.004 量级。
3. **反事实差值**：投放后每日“实际销量 − 基准销量”，在归因窗内累加得净增量件数，乘客单价得净增量 GMV。

### R38 补强（U-8，席位 `AGT-033`）：六条证据门

原卡只写“使用 SCM 构建反事实基准”，没写基准不可信时怎么办，那是最容易出事的半件：拟合失败的合成控制照样吐得出一个 ROAS 数字。补全为六条 blocker，任一命中则结论固定为 `NO_DECISION_INSUFFICIENT_EVIDENCE`，不输出 ROAS。

| blocker | 触发条件 | 挡住的错误 |
|---|---|---|
| `DONOR_POOL_INSUFFICIENT` | 供体序列少于 4 条 | 一条序列冒充基准 |
| `POST_WINDOW_TOO_SHORT` | 投放后日销少于 3 天 | 把周末脉冲当增长 |
| `PRE_FIT_POOR` | 投放前 RMSPE / 前期均值 > 0.20 | 结构不同的 SKU 硬套基准 |
| `SINGLE_DONOR_DOMINANCE` | 单供体权重 > 0.60 | 基准退化成一条对照序列 |
| `CONCURRENT_CONFOUND_UNSEPARATED` | 同窗口叠加大促或其他投放动作 | 把大促增量记给达人 |
| `PLACEBO_NOT_SIGNIFICANT` | leave-one-out 排名检验 p > 0.15 | 把供体间自然离散当效应 |

归因窗口另立一条口径：`attribution_window_days` 之外的长尾单列，不进 ROAS。例 1 窗口外 9.4 件被剔出，避免把第 8 天以后的复购与品牌词搜索沉淀都算作这条视频的功劳。

### 关键假设

- 供体不受处理污染：达人视频不会外溢到其他 SKU 的搜索与转化。
- 前期拟合可外推：投放后品类趋势结构不变。
- 检验精度受供体数限制：排名检验 p 的下界是 $1/(N+1)$，8 条供体最好只能到 0.111。

## ② 母婴出海应用案例

**场景A：婴儿推车 TikTok 达人续约定价（`AD-04` / `AGT-033`）**

- 业务问题：`@babygear_amy` 报价 $3,200/条，视频发布后 10 天推车日销从日均 51.6 件涨到 66.5 件，联盟运营按表观口径算出 1.29 倍增长，要不要据此续约并涨价。
- 数据要求：被合作 SKU 投放前 15 天与投放后 10 天的聚合日销、同站未合作 SKU 日销至少 4 条、成本明细（现金费 / 样品与国际物流 / 素材二次授权）、达人档期与大促重叠标记。
- 预期产出：净增 114.5 件（表观 148.1 件），净增量 GMV $17,059，扣全成本 $4,300 后净毛利贡献 $1,500，ROAS 3.97x，判 `RENEW`。同时给出基准主权重四项：哺乳枕 0.28、奶瓶 0.24、辅食机 0.22、湿巾 0.19（其余四条各约 0.02），供合作复盘时核对基准讲不讲得通。
- 业务价值：把“要不要续约”变成报价阶梯对照。同一份证据下报价 $12,000 判 `RENEGOTIATE`（ROAS 1.30x）、报价 $20,000 判 `STOP`（ROAS 0.81x），谈价目标由数据给出而不是由达人报价给出。

**三轨验证**

- **成本**：日销面板与达人档期打标接入约 3 人日（$2,400）；求解器用标准库实现，单次归因实跑 0.4 秒 CPU，无商业优化器与 `libomp` 依赖。
- **合规**：只用自有 SKU 的聚合日销，不涉及用户级数据，GDPR / CCPA 个人数据面为零；权重清单会暴露其他 SKU 的销售结构，对外谈判与达人沟通时不得附送，内部限联盟运营与财务。
- **风险**：8 条供体时 p 最小 0.111，`显著` 不等于 5% 水平，续约涨价仍需人工判断；同窗口叠加大促时唯一正确输出是拒判，业务方要接受“这条视频算不清”也是一种交付，不能拿表观数字补位。

**场景B：15 位达人年度复盘与预算重分配（`AD-04` / `AD-07` / `AGT-033`）**

- 业务问题：年度合作 15 位母婴达人，只有平台后台 GMV 和前后对比，无统一净增量口径，续约靠关系和历史印象。
- 数据要求：15 条合作的发布日期、成本明细、各自 SKU 投放前后 25 天日销、大促与站内广告加码重叠标记、每条的归因窗设定。
- 预期产出：每条合作一张“净增量件数 / ROAS / verdict”记录，把例 2 型（表观涨但净增量不显著，判 `NO_DECISION`）与例 8 型（增量真实但报价压不住毛利，判 `STOP`）分到两套处置：前者不进 ROI 台账、当期不续约；后者保留合作、下一期改分佣或压价。
- 业务价值：无效支出与高价合作两类问题被分开定价，避免用同一刀砍掉所有腰部达人。

**三轨验证**

- **成本**：15 条历史合作的数据回填与打标约 $1,500；每季度重跑一次约 $300 人力。
- **合规**：横向对比结果仅限内部使用，不得与其他品牌交换达人评级（反垄断联合抵制风险）；与达人结算只引用该达人自己那条的净增量与其他 SKU 无关字段。
- **风险**：小类目供体池不足时 `PRE_FIT_POOR` 与 `DONOR_POOL_INSUFFICIENT` 会误杀有效合作，处置方式是扩站点供体池后重跑，而不是把门调松；误杀率需在台账里按季度回看。

## ③ 代码模板

```python
"""
KOL Video ROI Attribution / 合成控制法（SCM）反事实归因
AGT-033 结伴（达人与联盟合作）：达人视频发布后的销量增长，有多少是自然趋势、多少是视频真带动？
反事实基准、净增量 GMV、归因窗口裁剪、续约谈判决策；证据不足时只出拒判、不出 ROAS。
"""
from dataclasses import dataclass
from typing import Dict, List, Sequence

PRE_DAYS = 15
POST_DAYS = 10
N_DAYS = PRE_DAYS + POST_DAYS
MIN_DONORS = 4                 # 供体池下限：低于此权重退化成一两个供体的复制
MIN_POST_DAYS = 3              # 观测窗下限：少于 3 天分不清脉冲与趋势
MAX_PRE_FIT_RMSPE = 0.20       # 前期相对拟合误差门（RMSE / 前期均值）
MAX_SINGLE_DONOR_WEIGHT = 0.60 # 单供体权重集中度门
PLACEBO_ALPHA = 0.15           # 排名检验显著性（下界 1/(N+1)，见 placebos 注释）


def _panel(level: float, trend: float, weekly: float, phase: int) -> List[float]:
    """日销序列 = 基线 + 线性趋势 + 周末效应 + 确定性波动（可复算，无随机源）。"""
    return [
        level
        + trend * d
        + weekly * (1.0 if (d + phase) % 7 in (5, 6) else 0.0)
        + (((d + 1) * (phase + 3)) % 5 - 2) * 0.6
        for d in range(N_DAYS)
    ]


def _combos(weights: Dict[str, float]) -> List[float]:
    """按给定权重把供体序列线性组合成一条序列（用于造“无真实增量”对照组）。"""
    names = sorted(weights)
    return [sum(weights[n] * DONOR_PANEL[n][t] for n in names) for t in range(N_DAYS)]


DONOR_PANEL: Dict[str, List[float]] = {
    "SKU-BOTTLE-US": _panel(40.0, 0.30, 4.0, 1),
    "SKU-WIPES-US": _panel(55.0, 0.12, 6.0, 2),
    "SKU-CARSEAT-US": _panel(26.0, 0.42, 3.0, 3),
    "SKU-NURSING-PILLOW-US": _panel(48.0, 0.24, 5.0, 4),
    "SKU-BABYMONITOR-US": _panel(33.0, 0.36, 4.0, 5),
    "SKU-SOLIDS-MAKER-US": _panel(61.0, 0.09, 7.0, 6),
    "SKU-BOTTLE-CA": _panel(22.0, 0.20, 2.0, 0),
    "SKU-WIPES-CA": _panel(37.0, 0.16, 3.0, 7),
}


@dataclass
class KolCampaign:
    """一次达人视频合作的成本与口径参数（全部为业务假设，见 ⑤）。"""
    sku: str
    creator: str
    sales: List[float]                 # 被合作 SKU 的日销序列，前 PRE_DAYS 天为投放前
    unit_price: float                  # 单件售价 USD
    kol_fee: float                     # 达人现金合作费
    sample_logistics_cost: float       # 样品+国际物流
    content_rights_cost: float         # 素材二次授权/剪辑（投放素材复用）
    margin_rate: float                 # 毛利率（扣平台佣金与头程后）
    attribution_window_days: int       # 计入 ROAS 的归因窗（超出部分单列，不计）
    concurrent_confounds: List[str]    # 同窗口内其他无法拆分的动作


def _mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs)


def _rmse(pred: Sequence[float], actual: Sequence[float]) -> float:
    if len(pred) != len(actual):
        raise ValueError(f"序列长度不等: {len(pred)} vs {len(actual)}")
    return (sum((p - a) ** 2 for p, a in zip(pred, actual)) / len(actual)) ** 0.5


def fit_scm_weights(target: Sequence[float], donors: Dict[str, List[float]],
                    exclude: str = "", iters: int = 250) -> Dict[str, float]:
    """Frank-Wolfe（精确线搜索）求解 min_w ‖Dw − y‖²，仅用投放前窗口拟合，s.t. w ∈ Δ。"""
    names = sorted(k for k in donors if k != exclude)
    y = target[:PRE_DAYS]
    D = [donors[k][:PRE_DAYS] for k in names]
    m = len(names)
    w = [1.0 / m] * m
    for _ in range(iters):
        resid = [sum(w[j] * D[j][t] for j in range(m)) - y[t] for t in range(PRE_DAYS)]
        grad = [2.0 * sum(D[j][t] * resid[t] for t in range(PRE_DAYS)) for j in range(m)]
        vtx = min(range(m), key=lambda j: grad[j])          # 线性化顶点，平局取先出现的
        d = [(1.0 if j == vtx else 0.0) - w[j] for j in range(m)]
        Ad = [sum(D[j][t] * d[j] for j in range(m)) for t in range(PRE_DAYS)]
        den = 2.0 * sum(x * x for x in Ad)
        step = -sum(grad[j] * d[j] for j in range(m)) / den if den > 1e-12 else 0.0
        gamma = min(max(step, 0.0), 1.0)
        w = [(1.0 - gamma) * w[j] + (gamma if j == vtx else 0.0) for j in range(m)]
    return dict(zip(names, w))


def counterfactual(weights: Dict[str, float], donors: Dict[str, List[float]]) -> List[float]:
    return [sum(w * donors[k][t] for k, w in sorted(weights.items())) for t in range(N_DAYS)]


def placebo_pvalue(campaign: KolCampaign, donors: Dict[str, List[float]]) -> float:
    """leave-one-out 排名检验：把每个供体当作“被合作者”重跑 SCM，比较前后 RMSE 比值。

    shortcut: p 的下界是 1/(N+1)，8 个供体最小只能到 0.111；要拿到 p ≤ 0.05 需供体池 ≥ 19，
    升级条件是接入全站 SKU×站点面板（供体数上百）后重跑，而不是把 alpha 调松。
    """
    def ratio(series: List[float], exclude: str) -> float:
        w = fit_scm_weights(series, donors, exclude=exclude)
        pool = {k: v for k, v in donors.items() if k != exclude} if exclude else donors
        cf = counterfactual(w, pool)
        pre = max(_rmse(cf[:PRE_DAYS], series[:PRE_DAYS]), 0.05)
        post = _rmse(cf[PRE_DAYS:], series[PRE_DAYS:])
        return post / pre

    treated = ratio(campaign.sales, exclude="")
    others = sorted(ratio(donors[k], exclude=k) for k in sorted(donors))
    rank = 1 + sum(1 for r in others if r >= treated)
    return rank / (len(others) + 1)


def attribute_kol_video(campaign: KolCampaign,
                        donors: Dict[str, List[float]] = DONOR_PANEL) -> Dict[str, object]:
    """SCM 归因主流程：先过拟合与口径门控，再算净增量、裁剪归因窗，最后出决断。"""
    blockers: List[str] = []
    names = sorted(donors)
    post_len = len(campaign.sales) - PRE_DAYS
    if len(names) < MIN_DONORS:
        blockers.append("DONOR_POOL_INSUFFICIENT")
    if post_len < MIN_POST_DAYS:
        blockers.append("POST_WINDOW_TOO_SHORT")
    if campaign.concurrent_confounds:
        blockers.append("CONCURRENT_CONFOUND_UNSEPARATED")

    weights = fit_scm_weights(campaign.sales, donors)
    used = {k: round(w, 4) for k, w in sorted(weights.items(), key=lambda kv: -kv[1]) if w >= 0.01}
    cf = counterfactual(weights, donors)
    pre_rmse = _rmse(cf[:PRE_DAYS], campaign.sales[:PRE_DAYS])
    pre_level = max(_mean(campaign.sales[:PRE_DAYS]), 1e-9)
    rmspe = pre_rmse / pre_level
    if rmspe > MAX_PRE_FIT_RMSPE:
        blockers.append("PRE_FIT_POOR")
    if used and max(used.values()) > MAX_SINGLE_DONOR_WEIGHT:
        blockers.append("SINGLE_DONOR_DOMINANCE")

    end = min(len(campaign.sales), len(cf))
    daily_gap = [campaign.sales[t] - cf[t] for t in range(PRE_DAYS, end)]
    window = max(0, min(campaign.attribution_window_days, len(daily_gap)))
    inc_units = sum(daily_gap[:window])
    tail_units = sum(daily_gap[window:])
    inc_gmv = inc_units * campaign.unit_price
    naive_units = (sum(campaign.sales[PRE_DAYS:end])
                   - sum(campaign.sales[:PRE_DAYS]) * len(daily_gap) / PRE_DAYS)

    p_value = 1.0
    if not blockers:
        p_value = placebo_pvalue(campaign, donors)
        if p_value > PLACEBO_ALPHA:
            blockers.append("PLACEBO_NOT_SIGNIFICANT")

    total_cost = campaign.kol_fee + campaign.sample_logistics_cost + campaign.content_rights_cost
    roas = inc_gmv / total_cost if total_cost > 0 else 0.0
    net_profit = inc_gmv * campaign.margin_rate - total_cost
    verdict = "NO_DECISION_INSUFFICIENT_EVIDENCE"
    if not blockers:
        if roas >= 1.5 and net_profit > 0:
            verdict = "RENEW"
        elif roas >= 1.0:
            verdict = "RENEGOTIATE"
        else:
            verdict = "STOP"
    return {
        "sku": campaign.sku, "creator": campaign.creator, "weights": used,
        "pre_fit_rmspe": round(rmspe, 4), "placebo_p": round(p_value, 4),
        "naive_uplift_units": round(naive_units, 1), "inc_units": round(inc_units, 1),
        "tail_units_excluded": round(tail_units, 1), "inc_gmv": round(inc_gmv, 2),
        "total_cost": round(total_cost, 2), "roas": round(roas, 3),
        "net_profit": round(net_profit, 2), "blockers": blockers, "verdict": verdict,
    }


def _run() -> None:
    print("=== KOL 视频 ROI 归因（合成控制法 SCM） ===")

    # 供体序列必须有上升趋势，否则“表观增长”这个对照组不成立
    assert sum(DONOR_PANEL["SKU-BOTTLE-US"][PRE_DAYS:]) / POST_DAYS > \
        sum(DONOR_PANEL["SKU-BOTTLE-US"][:PRE_DAYS]) / PRE_DAYS

    # 例 1（真增量）：视频发布后每天多卖约 18 件，衰减到窗口外
    ramp = [18.0, 20.0, 19.0, 17.0, 15.0, 13.0, 11.0, 4.0, 3.0, 2.0]
    base = _combos({"SKU-BOTTLE-US": 0.35, "SKU-NURSING-PILLOW-US": 0.30,
                    "SKU-SOLIDS-MAKER-US": 0.20, "SKU-WIPES-US": 0.15})
    truth = [base[t] + (ramp[t - PRE_DAYS] if t >= PRE_DAYS else 0.0) for t in range(N_DAYS)]
    c1 = KolCampaign("SKU-STROLLER-US", "@babygear_amy", truth, 149.0,
                     3200.0, 480.0, 620.0, 0.34, 7, [])
    r1 = attribute_kol_video(c1)
    assert r1["blockers"] == [], r1
    assert r1["verdict"] == "RENEW", r1
    assert 100.0 <= r1["inc_units"] <= 125.0, r1        # 约等于窗口内真实抬升 113 件
    assert r1["tail_units_excluded"] > 6.0, r1           # 窗口外的长尾被剔出 ROAS

    # 例 2（零真增量）：目标由供体线性组合而成（含上升趋势），表观增长全是自然趋势
    only_drift = _combos({"SKU-CARSEAT-US": 0.40, "SKU-BABYMONITOR-US": 0.35,
                          "SKU-WIPES-CA": 0.25})
    r2 = attribute_kol_video(KolCampaign("SKU-STROLLER-US", "@tinytok_reviews", only_drift,
                                         149.0, 3200.0, 480.0, 620.0, 0.34, 10, []))
    assert r2["naive_uplift_units"] > 35.0, r2           # 前后一比对“涨了”，正是误判来源
    assert abs(r2["inc_units"]) < 3.0, r2                # 反事实基准吃掉趋势后只剩拟合残差
    assert r2["naive_uplift_units"] > 10 * abs(r2["inc_units"]), r2  # 表观增长九成以上是自然趋势
    assert r2["blockers"] == ["PLACEBO_NOT_SIGNIFICANT"], r2  # 没有异常跳升，就不判“没效果”
    assert r2["verdict"] == "NO_DECISION_INSUFFICIENT_EVIDENCE", r2

    # 例 3（前期拟合差）：结构不同的 SKU 冒充被合作者，基准不可信则拒判
    c3 = KolCampaign("SKU-PUMPS-US", "@momlife_daily",
                     _panel(95.0, 1.60, 14.0, 3), 89.0, 1500.0, 200.0, 300.0, 0.40, 7, [])
    r3 = attribute_kol_video(c3)
    assert r3["verdict"] == "NO_DECISION_INSUFFICIENT_EVIDENCE", r3
    assert "PRE_FIT_POOR" in r3["blockers"], r3

    # 例 4（同窗口叠加平台大促）：增量拆不开，不给 ROAS
    r4 = attribute_kol_video(KolCampaign("SKU-STROLLER-US", "@babygear_amy", list(truth), 149.0,
                                         3200.0, 480.0, 620.0, 0.34, 7, ["PRIME_DAY_OVERLAP"]))
    assert r4["blockers"] == ["CONCURRENT_CONFOUND_UNSEPARATED"], r4
    assert r4["verdict"] == "NO_DECISION_INSUFFICIENT_EVIDENCE", r4

    # 例 5：供体池过小
    r5 = attribute_kol_video(c1, {k: DONOR_PANEL[k] for k in ("SKU-BOTTLE-US", "SKU-WIPES-US")})
    assert "DONOR_POOL_INSUFFICIENT" in r5["blockers"], r5

    # 例 6（单供体主导）：基准退化成一条对照序列，权重集中度必须出声
    r6 = attribute_kol_video(KolCampaign("SKU-BOTTLE-US", "@dup_case",
                                         list(DONOR_PANEL["SKU-BOTTLE-US"]), 25.0,
                                         800.0, 60.0, 40.0, 0.30, 7, []))
    assert r6["blockers"] == ["SINGLE_DONOR_DOMINANCE"], r6
    assert max(r6["weights"].values()) > MAX_SINGLE_DONOR_WEIGHT, r6

    # 例 7、例 8：同一份证据、不同报价，三档决策只由成本轴推动
    r7 = attribute_kol_video(KolCampaign("SKU-STROLLER-US", "@top_tier_kol", list(truth), 149.0,
                                         12000.0, 480.0, 620.0, 0.34, 7, []))
    r8 = attribute_kol_video(KolCampaign("SKU-STROLLER-US", "@mega_kol", list(truth), 149.0,
                                         20000.0, 480.0, 620.0, 0.34, 7, []))
    assert r7["inc_units"] == r1["inc_units"] == r8["inc_units"], (r1, r7, r8)
    assert r7["blockers"] == [] and r7["verdict"] == "RENEGOTIATE", r7
    assert 1.0 <= r7["roas"] < 1.5, r7                   # 增量够但毛利盖不住报价
    assert r8["blockers"] == [] and r8["verdict"] == "STOP", r8
    assert r8["roas"] < 1.0 and r8["net_profit"] < 0.0, r8

    # 例 9（投放后观测不足）：数据只回传 2 天，撑不起增量结论
    r9 = attribute_kol_video(KolCampaign("SKU-STROLLER-US", "@babygear_amy", list(truth[:17]),
                                         149.0, 3200.0, 480.0, 620.0, 0.34, 7, []))
    assert r9["blockers"] == ["POST_WINDOW_TOO_SHORT"], r9
    assert r9["verdict"] == "NO_DECISION_INSUFFICIENT_EVIDENCE", r9

    print(f"  例1 真增量  净增 {r1['inc_units']} 件 / 表观 {r1['naive_uplift_units']} 件"
          f" / ROAS {r1['roas']}x / 窗口外长尾 {r1['tail_units_excluded']} 件 / {r1['verdict']}")
    print(f"  例2 零增量  净增 {r2['inc_units']} 件 / 表观 {r2['naive_uplift_units']} 件"
          f" / 拒判 {r2['blockers']}")
    print(f"  价格阶梯    例7 费 12000 ROAS {r7['roas']}x {r7['verdict']}"
          f" / 例8 费 20000 ROAS {r8['roas']}x {r8['verdict']}")
    print(f"  拒判分支    例3 {r3['blockers']} / 例4 {r4['blockers']}"
          f" / 例5 {r5['blockers']} / 例6 {r6['blockers']} / 例9 {r9['blockers']}")
    print(f"  权重稀疏度  例1 有效供体（权重≥1%）{len(r1['weights'])} 个"
          f" / 例1 p={r1['placebo_p']} 例2 p={r2['placebo_p']}")
    print("[✓] KOL视频ROI归因 测试通过")


_run()
```

### R38 补强 fixture（U-8）：输入到期望输出

9 例全部由 ③ 末尾 assert 钉住，改任一阈值或分支都会红。

| 例 | 输入要点 | 期望 blockers | 期望 verdict |
|---|---|---|---|
| 1 | 供体组合基线 + 投放后每日抬升 18 到 11 件，衰减 4/3/2 件；费 $3,200，窗口 7 天 | 空 | `RENEW`，净增 114.5 件（真值 113），表观 148.1 件，ROAS 3.967x |
| 2 | 目标纯由供体线性组合（含上行趋势），无真实抬升 | `PLACEBO_NOT_SIGNIFICANT` | `NO_DECISION`，净增 1.2 件对表观 42.4 件 |
| 3 | 高位高趋势的不同结构 SKU 冒充被合作者 | 含 `PRE_FIT_POOR` | `NO_DECISION` |
| 4 | 同例 1，但 `concurrent_confounds=["PRIME_DAY_OVERLAP"]` | `CONCURRENT_CONFOUND_UNSEPARATED` | `NO_DECISION`，不出 ROAS |
| 5 | 供体池裁到 2 条 | 含 `DONOR_POOL_INSUFFICIENT` | `NO_DECISION` |
| 6 | 目标与某供体逐日相同，权重全部集中该供体 | `SINGLE_DONOR_DOMINANCE` | `NO_DECISION` |
| 7 | 同例 1 证据，报价 $12,000 | 空 | `RENEGOTIATE`，ROAS 1.302x |
| 8 | 同例 1 证据，报价 $20,000 | 空 | `STOP`，ROAS 0.808x，净毛利 −$15,300 |
| 9 | 投放后日销只回传 2 天（序列长 17） | `POST_WINDOW_TOO_SHORT` | `NO_DECISION` |

### R38 补强复跑记录（U-8，席位 `AGT-033`）

- **抽取方式**：把 ③ 代码块原样写入 `/Users/pray/project/paper_to_skills/tmp/scratch/r38-u8/card-code-kol-video-roi-attribution-u8.py`（文件名带卡名与本项 id 后缀防并行覆写），复跑命令 `python3 -I -W error`（随机盐三跑）与 `PYTHONHASHSEED=<1|7|42> python3 -S -W error`（真定盐三跑，须去掉 `-I`，因 `-I` 隐含 `-E` 会屏蔽该环境变量），Python 3.12.13；原记的 `-X hashseed=<1|7|42>` 钉不住种子——CPython 3.12 既不识别 `hashseed` 也不识别 `hash_seed`，未知 `-X` 键被静默收下只落进 `sys._xoptions`，所谓「三跑」其实是三次随机盐跑。
- **哈希口径如实写**：`-I` 已隐含 `-E`（同时屏蔽环境变量与脚本目录进 `sys.path`），所以下面「三 seed 结果」那三跑是三次**随机盐**跑，原记「哈希随机化由 `-X hashseed` 显式固定」不成立（该键与 `hash_seed` 均不被 CPython 3.12 识别，静默落进 `sys._xoptions`）；钉盐必须走环境变量并去掉 `-I`，即 `PYTHONHASHSEED=<1|7|42> python3 -S -W error`。按此定盐复跑三颗，stdout MD5 与随机盐三跑同为 `ae463982aeeca8d19739fcfbbbc0e884`，退出码 0、stderr 0 字节、末行仍以 `[✓]` 开头，故结论是**输出与哈希盐无关**而非「三颗种子一致」。全部标准库，无 numpy；供体序列由 `_panel` 闭式生成，无随机源；打印只走 list 与按名排序的 dict，dict 保序，无 set 参与打印。
- **三 seed 结果**：退出码 `0 / 0 / 0`，stderr 三段均 0 字节（`-W error` 下无告警），stdout MD5 均为 `ae463982aeeca8d19739fcfbbbc0e884`（逐字节一致），末行均为 `[✓] KOL视频ROI归因 测试通过`。
- **分支咬住说明**：六条 blocker 各被独立命中一次以上，`DONOR_POOL_INSUFFICIENT`（例 5）、`POST_WINDOW_TOO_SHORT`（例 9）、`CONCURRENT_CONFOUND_UNSEPARATED`（例 4）、`PRE_FIT_POOR`（例 3）、`SINGLE_DONOR_DOMINANCE`（例 6 单独命中，例 3 与例 5 同时命中第二条）、`PLACEBO_NOT_SIGNIFICANT`（例 2，p=0.2222 对 alpha 0.15）；四档 verdict 全覆盖，例 1 `RENEW`、例 7 `RENEGOTIATE`、例 8 `STOP`、例 2/3/4/5/6/9 `NO_DECISION`。例 1、7、8 用同一条 `truth` 序列断言 `inc_units` 三者相等，把“决策只由成本轴推动、不由归因口径漂移”钉住；例 1 断言净增区间 100 到 125 件（真值 113）与窗口外长尾大于 6 件（真值 9），使归因窗裁剪与 SCM 估计各自可失败。
- **未做**：没有接真实 ERP 日销与达人档期表，供体序列是生成数据；`concurrent_confounds` 只按非空判定，未做重叠天数与影响量的分级；`margin_rate` 未按 SKU 分层。

## ④ 技能关联

- **前置（prerequisite）**：[[Skill-KOL-ROI-Causal-Attribution]]（KOL 合作因果归因的基础口径与混淆清单）
- **前置（prerequisite）**：[[Skill-ClusterSC-Synthetic-Control]]（供体聚类与合成控制权重求解，本卡的 `fit_scm_weights` 是其单供体窗版）
- **可组合（combinable）**：[[Skill-TikTok-Creator-ROI-Attribution]]（PSM 在用户级拆主播粉丝流量与投流，本卡在 SKU 日销级拆趋势与净增量，两条识别路径交叉验证同一场合作）
- **延伸（extends）**：[[Skill-Counterfactual-Incrementality-Holdout-Builder]]（供体池不足时改用留出组实验设计，把观察性基准换成可控对照）
- **可组合（combinable）**：[[Skill-Creator-Economy-ROI-Model]]（净增量件数喂给达人分级与内容衰减曲线，替代按后台 GMV 排名）

## ⑤ 商业价值评估

- **ROI预估**：按年 12 条合作计。其中 4 条属例 2 型（表观增长但净增量不显著），SCM 拦住无效支出 4 × $4,300 = $17,200；2 条属例 7 型（增量真实但报价 $12,000 使 ROAS 只有 1.30x），按 `RENEGOTIATE` 压到 $8,000 节省 $8,000。年避免支出合计 $25,200，首年成本 $3,600（接入 $2,400 + 4 次季度复盘 $1,200），首年净收益 $21,600，投入产出 6.0x；次年起成本 $1,200，投入产出 20.0x。口径是避免支出与谈价收益，不是新增 GMV。
- **业务假设口径**（替换任一项需重算 ROI）：

| 假设项 | 取值 | 来源 |
|---|---|---|
| 婴儿推车客单价 | $149/件 | ③ fixture `unit_price` |
| 单条合作全成本 | $4,300（现金 $3,200 + 样品物流 $480 + 素材授权 $620） | ③ fixture 例 1 |
| 毛利率 | 34%（扣平台佣金与头程后） | 与 23-运营财务 P&L 口径一致 |
| 归因窗 | 7 天，窗口外长尾单列不进 ROAS | ③ `attribution_window_days` |
| 决策阈值 | `RENEW` 需 ROAS ≥ 1.5 且净毛利 > 0；ROAS < 1.0 判 `STOP` | ③ verdict 分支 |
| 年合作结构 | 12 条中 4 条零净增量、2 条报价过高 | 业务假设，非实测 |

- **实施难度**：⭐⭐⭐（3/5，数据侧要自建 SKU×站点日销面板并给达人档期打标，模型侧 250 步 Frank-Wolfe 全标准库，无外部求解器）
- **优先级评分**：⭐⭐⭐（3/5，`AD-04` 达人联盟运营主责、`AGT-033` 合作复盘直接消费其结论；收益是省钱而非新增营收，故不给满档）
- **评估依据**：单条量级全部来自 ③ 代码三 seed 实跑输出（净增 114.5 件、净增量 GMV $17,059、ROAS 3.967x、表观虚增 29%）；年合作条数、零净增量占比 4/12 与谈价空间 $4,000/条 是业务假设，上线前需用自有 12 条历史合作回填复算后再进 ROI 台账。
- **上线验收门槛**：投放前 RMSPE ≤ 0.20、供体 ≥ 4 条、单供体权重 ≤ 0.60、安慰剂 p ≤ 0.15、归因窗 ≤ 7 天；任一不满足该条合作只出 `NO_DECISION_INSUFFICIENT_EVIDENCE`，不计入 ROI 台账，也不进与达人的结算依据。
