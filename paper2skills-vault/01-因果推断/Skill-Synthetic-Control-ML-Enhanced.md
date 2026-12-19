---
title: 机器学习增强合成控制法 — Doudchenko &amp; Imbens 方法与 ML 扩展
doc_type: knowledge
module: 01-因果推断
topic: synthetic-control-ml-enhanced
status: stable
created: 2026-07-17
updated: 2026-12-19
owner: self
source: prod-sync
roadmap_phase: phase1  # 2026-07/08/11 老卡无同族先例，按最保守 phase1 登记（R43）
---

# Skill-Synthetic-Control-ML-Enhanced

## ① 算法原理

经典合成控制法（Abadie et al. 2010）：用控制单元的加权组合构造处理单元的反事实：

$$\hat{Y}_{1t}(0) = \sum_{j=2}^{J+1} w_j Y_{jt}, \qquad \min_{w \ge 0,\ \sum w = 1} \sum_{t \le T_0} \left( Y_{1t} - \sum_j w_j Y_{jt} \right)^2$$

它的两个硬约束正是误差来源：**权重非负且和为 1**，意味着反事实必须落在供体池的凸包内。跨境业务里供体池常常只有 3–5 个站点，处理单元（主力站）的体量与弹性往往**高于所有供体**，此时最优凸解会塌成「照抄最像的那一个站」（③ 场景 A：活跃供体 1/5、最大权重 1.000），预处理期 RMSE 高出数量级，处理期外推把效应估偏。

**Doudchenko & Imbens 松弛**把权重问题改写为带截距、允许任意实权重、加惩罚的回归：

$$\big(\hat{\alpha}, \hat{w}\big) = \arg\min_{\alpha,\,w} \sum_{t \le T_0}\big(Y_{1t} - \alpha - \textstyle\sum_j w_j Y_{jt}\big)^2 + \lambda \lVert w \rVert^2$$

三项各自解决一件事：$\alpha$ 吸收处理单元与供体池的**水平差**（体量差），去掉非负/和为 1 后权重可以外推去匹配**斜率差**（弹性差），岭惩罚 $\lambda$ 控制外推幅度不让它变成噪声拟合。**ML 扩展**就是在这个骨架上换求解器与先验：$\lambda$ 由交叉验证选、供体多到接近样本量时改稀疏惩罚（把权重压到少数几个站）、供体序列含非线性时用核/树模型替代线性组合。

关键取舍：$\lambda \to 0$ 退化成无约束回归（短面板必过拟合），$\lambda \to \infty$ 权重归零、反事实退化成处理单元自身均值；业务里最常见的「拿其他站平均一下」连 $\alpha$ 都没有，③ 场景 A 里它偏差 70.08 千美元/周，是松弛解偏差（1.74）的 40 倍。所以 $\lambda$ **必须由留出的预处理后期选**，不能由拟合窗选——拟合窗越好看越危险。

关键假设：处理单元在未处理时与供体池共享同一组公共因子（否则任何权重都救不了）、无预期效应（处理前单元未被预告影响）、供体池不含同期受扰单元。

## ② 母婴出海应用案例

**场景 1：Amazon 欧洲站「以旧换新」独享活动的增量复核（供体池只有 5 个站）**

- **业务问题**：婴儿推车品牌在 Amazon.de 独享上线「旧车折抵 $40」12 周，需要用 法/意/西/荷/波 5 个站构造德国站的反事实。德国站体量与折扣弹性都高于其余各站（凸包外），运营用现成合成控制跑出 ATT **+53.5 千美元/周**（真值 +12.0），单次活动虚报增量 **$498,317**，据此把折抵额度再提高一档。
- **数据源**：各站点周销量取自 SP-API Sales And Traffic Report（`GET_SALES_AND_TRAFFIC_REPORT` 的品牌视图口径，退款前 GMV）、活动排期表、站点汇率；供体序列只做周粒度聚合，不下钻到个人。
- **决策动作**：同时输出三个口径并加门禁——① 凸权重解（附预处理期 RMSE 与活跃供体数）、② D&I 松弛解（α + 岭惩罚，λ 由留出窗选，③ 实测 λ\*=100、RMSE 3.28、ATT +10.26）、③ 供体等权口径（ATT +82.08，仅作对照）。预处理期 RMSE 超过基线销量 15% 时判 `POOR_PRE_FIT`，禁止把该 ATT 写进复盘；本例两个口径相差 5.2 倍（+53.53 vs +10.26），按松弛解批预算。
- **可核对量级**：单次 12 周活动避免虚报 **$498,317 GMV（约 354 万元）**；按每年 2–4 次欧洲站独享活动，年化避免虚报 **$99.7 万–199.3 万美元（约 708–1,415 万元）**。

**场景 2：TikTok Shop 欧洲新渠道上线 16 周的效果评估（供体多、历史短）**

- **业务问题**：新渠道（英国 TikTok Shop 自营店）上线 16 周就要给预算结论，供体池有 9 个可比单元（3 个其他站点 + 6 个渠道）。拟合窗只有 11 周、却要定 9 个权重 + 截距。团队按拟合窗表现挑了无惩罚回归（λ=0）：拟合窗 RMSE **0.35**，好看得不像话；把它放到留出的预处理后期，RMSE 冲到 **10.45**，比惩罚解（λ\*=100，留出 RMSE 4.41）差 **2.4 倍**。
- **数据源**：抖店周销 + 千川投放明细 + 各单元上线日期；供体池按「同期无独享活动」筛，剔除大促重叠周。
- **决策动作**：新单元评估强制「拟合窗 + 留出窗」双段，λ 网格的留出 RMSE 表随结论一起出；留出窗不过关（RMSE 高于惩罚解）就把结论降级为「样本不足」，改走 CausalImpact 式单市场时序口径（见 ④ 可组合项），而不是拿内插结果去要预算。本例松弛解 ATT +13.33（真值 +12.0）与凸解 +13.84 一致，说明供体够用时时序口径可放心降级使用。
- **可核对量级**：λ=0 的留出窗 RMSE 10.45，与要测的增量（真值 +12.0 千美元/周）同量级——反事实比效应本身还噪，据此给下一季度 90 万美元级的渠道预算等于没有依据；选惩罚后留出窗 RMSE 降到 4.41。

**三轨验证** | 成本轨：需 5–9 个单元的周粒度销量序列（已有 BI 表，首期取数与对齐 16 小时），求解用标准库回归即可，无需上 Synth/Synthdid 依赖；每次评估 2 小时人工复核，年化 1.5 万元 | 合规轨：全程使用店铺自有的聚合级经营数据，不含个人标识，GDPR 与《个保法》无额外义务；跨站点对比表注意汇率与含税口径统一，避免把税差读成活动效应 | 风险轨：供体池同期受扰（欧盟 GPSR 生效、平台佣金调整）会让任何权重都失效（概率 25%，需在排期表里标同期事件并做安慰剂检验）；λ\* 落到网格端点（0 或 1e6）说明供体数与样本量不匹配，需扩窗、加密网格或换稀疏惩罚（概率 20%；③ 场景 C 的 λ\*=1000 仍在网格内部，属健康）；α 吸收了真实的需求水平漂移，导致把趋势当成活动效应（概率 15%，用处理前期置零的 placebo 时段检验）

## ③ 代码模板

```python
"""Synthetic Control ML Enhanced（Doudchenko & Imbens 松弛 + 惩罚选权）— 标准库实现。

三条结论，逐条由断言钉住（单位：千美元/周）：
  R1 凸组合不是万灵药：处理单元落在供体池凸包之外时，Abadie 式「非负 + 和为 1」权重在
     **预处理期**就拟合不上（RMSE 高出数量级），处理期外推把效应估偏。
  R2 D&I 松弛 = 截距 α + 任意实权重 + 权重岭惩罚 λ‖w‖²：α 吸收水平差、惩罚把外推幅度压回
     可控，同一份数据 ATT 回到真值附近；代价是权重不再是「可解释的配比」。
  R3 λ 必须由**留出的预处理后期**选：λ=0 在短面板上拟合窗近乎完美、留出窗崩掉；
     λ→∞ 权重归零，反事实退化成处理单元自身均值；供体等权平均则是业务最常用的偷懒口径。
"""
import math
import random
import statistics

WEEKS_PRE, WEEKS_POST = 28, 12
PRE_SHORT, CUT_SHORT = 16, 11      # 情形 B：新站历史短（拟合窗 11 周 vs 9 个供体 + 截距）
TREAT = 12.0                       # 真值：处理期每周增量 GMV（千美元），作用于德国站
LAMBDA_GRID = [0.0, 1.0, 10.0, 100.0, 1000.0, 1e4, 1e5, 1e6]
FX_USD_CNY = 7.1


def solve(mat, vec):
    """带主元的高斯消元；秩不足时抛错而不是静默给兜底解。"""
    p = len(vec)
    a = [row[:] for row in mat]
    b = vec[:]
    for col in range(p):
        piv = max(range(col, p), key=lambda r: abs(a[r][col]))
        if abs(a[piv][col]) < 1e-9:
            raise ZeroDivisionError(f"第 {col} 列主元为 0：供体矩阵秩不足，权重不唯一（需加惩罚）")
        a[col], a[piv] = a[piv], a[col]
        b[col], b[piv] = b[piv], b[col]
        for r in range(col + 1, p):
            factor = a[r][col] / a[col][col]
            if factor:
                for c in range(col, p):
                    a[r][c] -= factor * a[col][c]
                b[r] -= factor * b[col]
    out = [0.0] * p
    for r in reversed(range(p)):
        out[r] = (b[r] - sum(a[r][c] * out[c] for c in range(r + 1, p))) / a[r][r]
    return out


def gram(x_cols, y, intercept):
    """设计矩阵 [1 | X] 的 X'X 与 X'y。"""
    k, n = len(x_cols), len(y)
    dim = k + (1 if intercept else 0)
    shift = 1 if intercept else 0
    col_of = lambda i: [1.0] * n if (intercept and i == 0) else x_cols[i - shift]
    xtx = [[0.0] * dim for _ in range(dim)]
    for i in range(dim):
        ci = col_of(i)
        for j in range(i, dim):
            cj = col_of(j)
            xtx[i][j] = xtx[j][i] = sum(ci[t] * cj[t] for t in range(n))
    xty = [sum(col_of(i)[t] * y[t] for t in range(n)) for i in range(dim)]
    return xtx, xty


def simplex_weights(x_cols, y, iters=4000):
    """Abadie 合成控制：min ‖y − Xw‖² s.t. w ≥ 0、Σw = 1（Frank–Wolfe 精确线搜索）。"""
    k = len(x_cols)
    xtx, xty = gram(x_cols, y, False)
    w = [1.0 / k] * k
    for _ in range(iters):
        grad = [2.0 * (sum(xtx[i][j] * w[j] for j in range(k)) - xty[i]) for i in range(k)]
        arg = min(range(k), key=lambda i: grad[i])
        d = [(1.0 if i == arg else 0.0) - w[i] for i in range(k)]
        dd = sum(d[i] * sum(xtx[i][j] * d[j] for j in range(k)) for i in range(k))
        step = 0.0 if dd <= 1e-12 else max(0.0, min(1.0, -sum(grad[i] * d[i] for i in range(k)) / dd))
        w = [w[i] + step * d[i] for i in range(k)]
    return w


def penalized_weights(x_cols, y, lam, intercept=True):
    """D&I 松弛：min ‖y − α − Xw‖² + λ‖w‖²；λ=0 即无约束回归，λ→∞ 退化成只用 α。"""
    k = len(x_cols)
    xtx, xty = gram(x_cols, y, intercept)
    dim = k + (1 if intercept else 0)
    off = 1 if intercept else 0
    for i in range(off, dim):        # 截距 α 不惩罚
        xtx[i][i] += lam
    beta = solve(xtx, xty)
    return (beta[0], beta[1:]) if intercept else (0.0, beta)


def predict(alpha, w, x_cols, t):
    return alpha + sum(w[j] * x_cols[j][t] for j in range(len(w)))


def rmse(pred, obs):
    return math.sqrt(sum((p - o) ** 2 for p, o in zip(pred, obs)) / len(obs))


def fitted(alpha, w, x_cols, lo, hi):
    return [predict(alpha, w, x_cols, t) for t in range(lo, hi)]


def att(alpha, w, x_cols, y_t, pre):
    return statistics.mean([y_t[t] - predict(alpha, w, x_cols, t) for t in range(pre, len(y_t))])


def make_panel(donors, seed, outside_hull, short_pre=False):
    """公共因子模型 y_it = μ_i + β_i·F_t + ε；outside_hull=True 时处理单元体量与弹性都高于供体。"""
    rng = random.Random(seed)
    pre = PRE_SHORT if short_pre else WEEKS_PRE
    n = pre + WEEKS_POST

    def factor(t):
        return 100.0 + 1.8 * t + 14.0 * math.sin(2 * math.pi * t / 13.0)

    beta_d = [0.90 + 0.05 * j for j in range(donors)]
    mu_d = [60.0 + 11.0 * (j % 4) + rng.gauss(0.0, 4.0) for j in range(donors)]
    beta_t = 1.28 if outside_hull else statistics.mean(beta_d)
    mu_t = statistics.mean(mu_d) + (26.0 if outside_hull else 0.0)
    x_cols = [[mu_d[j] + beta_d[j] * factor(t) + rng.gauss(0.0, 3.0) for t in range(n)]
              for j in range(donors)]
    y_t = [mu_t + beta_t * factor(t) + rng.gauss(0.0, 3.0) + (TREAT if t >= pre else 0.0)
           for t in range(n)]
    return x_cols, y_t, pre


def run_case(tag, donors, seed, outside_hull, short_pre=False):
    x_cols, y_t, pre = make_panel(donors, seed, outside_hull, short_pre)
    cut = CUT_SHORT if short_pre else int(pre * 0.7)
    full = [[x_cols[j][t] for t in range(pre)] for j in range(donors)]
    fit = [[x_cols[j][t] for t in range(cut)] for j in range(donors)]
    hold = [[x_cols[j][t] for t in range(cut, pre)] for j in range(donors)]
    pre_y, fit_y, hold_y = y_t[:pre], y_t[:cut], y_t[cut:pre]

    w_s = simplex_weights(full, pre_y)
    att_s = att(0.0, w_s, x_cols, y_t, pre)
    rmse_s = rmse(fitted(0.0, w_s, full, 0, pre), pre_y)
    att_eq = att(0.0, [1.0 / donors] * donors, x_cols, y_t, pre)

    best = None
    for lam in LAMBDA_GRID:
        a_fit, w_fit = penalized_weights(fit, fit_y, lam)
        err = rmse(fitted(a_fit, w_fit, hold, 0, len(hold_y)), hold_y)
        if best is None or err < best[1] - 1e-12:
            best = (lam, err, rmse(fitted(a_fit, w_fit, fit, 0, cut), fit_y))
    lam, hold_star, fit_star = best
    a_d, w_d = penalized_weights(full, pre_y, lam)
    att_d = att(a_d, w_d, x_cols, y_t, pre)
    a_ols, w_ols = penalized_weights(fit, fit_y, 0.0)   # 与 λ* 同一训练窗，才可比

    print(f"{tag}（供体 {donors} 个｜拟合窗 {cut} 周｜留出 {pre - cut} 周）")
    print(f"    R1 凸权重：ATT {att_s:+.2f}（真值 {TREAT:+.1f}）预处理 RMSE {rmse_s:.2f}，"
          f"活跃供体 {sum(1 for v in w_s if v > 1e-3)}/{donors}、最大权重 {max(w_s):.3f}")
    print(f"    R2 D&I 松弛：ATT {att_d:+.2f}，α {a_d:+.2f}，λ*={lam:g}，预处理 RMSE "
          f"{rmse(fitted(a_d, w_d, full, 0, pre), pre_y):.2f}，"
          f"负权重 {sum(1 for v in w_d if v < -1e-6)} 个、最小 {min(w_d):+.4f}、权重和 {sum(w_d):.3f}")
    ols_hold = rmse(fitted(a_ols, w_ols, hold, 0, len(hold_y)), hold_y)
    ols_fit = rmse(fitted(a_ols, w_ols, fit, 0, cut), fit_y)
    print(f"    R3 λ 证据：λ*={lam:g} 拟合窗 RMSE {fit_star:.2f} → 留出窗 {hold_star:.2f}；"
          f"λ=0 无惩罚拟合窗 {ols_fit:.2f} → 留出窗 {ols_hold:.2f}"
          f"（内样本更好看、外推差 {ols_hold / hold_star:.1f} 倍）；供体等权口径 ATT {att_eq:+.2f}")
    return (att_s, att_d, lam, hold_star, ols_hold, w_d, att_eq, fit_star, ols_fit)


def main():
    print(f"真值：处理期每周增量 {TREAT:+.1f} 千美元"
          f"（Amazon 德国站独享「以旧换新」，站点基线约 220 千美元/周）")
    a = run_case("A 供体 5 个·处理单元在凸包外", 5, 2026, True)
    b = run_case("B 供体 9 个·预处理期仅 16 周", 9, 77, False, True)
    c = run_case("C 供体 8 个·处理单元在凸包内", 8, 5, False)

    assert abs(a[0] - TREAT) > 4.0, f"凸包外时凸权重必须明显偏：{a[0]:+.2f}"
    assert abs(a[1] - TREAT) < 3.0, f"D&I 松弛应把 ATT 拉回真值：{a[1]:+.2f}"
    assert min(a[5]) < -1e-3 or sum(a[5]) > 1.05, "松弛必须露出凸包外的证据：负权重或权重和 > 1"
    assert abs(b[0] - TREAT) < 3.0 and abs(b[1] - TREAT) < 3.0
    assert b[2] > 0.0 and b[3] < b[4], f"短面板需惩罚：λ*={b[2]:g}，留出 {b[3]:.2f} < 无惩罚 {b[4]:.2f}"
    assert b[8] < b[3] and b[4] > b[3], f"过拟合特征：λ=0 内样本 {b[8]:.2f} 优于 λ* 留出 {b[3]:.2f}，但外推更差"
    assert abs(c[0] - TREAT) < 3.0 and abs(c[1] - TREAT) < 3.0, "凸包内两种解都应可用"
    assert abs(a[6] - TREAT) > abs(a[1] - TREAT) + 1.0, "等权偷懒口径应显著劣于选出的 λ*"

    over, campaigns = a[0] - TREAT, 2
    print(f"口径差：A 的凸权重每周多算 {over:+.2f} 千美元 → 单次 12 周活动虚报 "
          f"${abs(over) * WEEKS_POST * 1000:,.0f}；一年 {campaigns} 次欧洲站独享活动 → 年化虚报 "
          f"${abs(over) * WEEKS_POST * campaigns * 1000:,.0f}"
          f"（约 {abs(over) * WEEKS_POST * campaigns * 1000 * FX_USD_CNY / 10000:.0f} 万元 GMV）")
    print(f"    等权口径每周多算 {a[6] - TREAT:+.2f} 千美元；B 若不惩罚，留出窗误差是选惩罚后的 "
          f"{b[4] / b[3]:.1f} 倍")
    print("[✓] Skill-Synthetic-Control-ML-Enhanced 测试通过")


if __name__ == "__main__":
    main()
```

## ④ 技能关联

- **前置（prerequisite）**：[[Skill-DiD-Difference-in-Differences]] — SCM 是 DiD 的多供体加权推广
- **可组合（combinable）**：[[Skill-Causal-Time-Series-CausalImpact]] — 单市场时序用 CausalImpact，多市场对照用 SCM

## ⑤ 商业价值评估

- **ROI 预估**：年化避免的增量虚报 **$50 万–200 万美元 GMV（约 354–1,415 万元）**——单次 12 周独享活动，凸权重口径比松弛口径多报 41.53 千美元/周 → 虚报 $498,317；按每年 2–4 次欧洲站独享活动外推。业务现用的「其他站等权平均」口径误差更大（③ 实测 +82.08 vs 真值 +12.0，偏差 5.8 倍），换成松弛解后单次评估的 ATT 误差从 3.5 倍降到 0.15 倍。影响区间 **$50 万–200 万美元/年（约 354–1,415 万元 GMV）**
- **实施难度**：⭐⭐⭐（数据只要 5–9 个单元的周粒度销量，标准库回归即可求解，不需装 Synth/Synthdid；难点在流程——必须强制留出窗选 λ 和预处理期 RMSE 门禁，否则结论仍会被内样本骗过）
- **优先级**：**中高** — 不影响日常报表，但直接决定大促/新渠道的预算批不批，且错向是**单向高估**（凸包外场景必然虚报增量），会持续把预算推向其实无效的活动；应在下一次欧洲站大促复盘前接入
- **评估依据**：③ 场景 A（5 个供体、处理单元在凸包外）凸权重 ATT +53.53、预处理 RMSE 37.02、活跃供体塌成 1 个；D&I 松弛 λ\*=100 后 ATT +10.26、预处理 RMSE 3.28（真值 +12.0），两者之差 41.53 千美元/周 × 12 周 × 2–4 次/年 = $99.7 万–199.3 万美元。场景 B（9 供体、拟合窗 11 周）给出 λ 证据：λ=0 拟合窗 RMSE 0.35 → 留出窗 10.45，λ\*=100 留出窗 4.41（2.4 倍差），证明 λ 只能由留出窗定
