---
title: 观测数据策略学习 — 去混淆、成本比阈值与赢家诅咒
doc_type: knowledge
module: 01-因果推断
topic: policy-learning-observational
status: stable
created: 2026-07-17
updated: 2026-10-07
owner: self
source: human+ai
roadmap_phase: phase3
expert_seats:
  - AGT-035
expert_seats_source: "biz_map.role_fallback_agt（Round 39 派生：role_basis=confirmed 且 role_node 非 UNMAPPED；显式 expert_seats 优先，本批不覆盖）"
---

# Skill-Policy-Learning-Observational

> **依据**: 观测数据上的策略学习与 DR-AIPW 离线策略评估属方法口径，本卡不引用具体文献号；全部数值由 ③ 在合成总人群（n=90000，留出层 n=40000）上实跑得到 ／ **桥梁**: 01-因果推断 ↔ AD-07 效果评估（受益方 OL-08 触达执行为辅）——把「历史发券数据能不能学出一条值得执行的分配规则」拆成五道能失败的检验 ／ **类型**: 业务规则型（非论文萃取） ／ **反直觉来源**: 未调整组间差 0.2298 是真实 ATE 0.0680 的 3.38 倍，照它选人反而净亏 -3.46 元/人；而「发不改券」的阈值不该是 0，应是成本比 0.1000——阈值取 0 时全量触达的真实价值是 -6.36 元/人 ／ **③ 实测**: DR/AIPW 与真值之差 -0.0072；去混淆规则真实价值 4.90 元/人（触达 23.4%，被触达者人均 21.00 元），比朴素名单高 8.36 元/人；同一份样本既选规则又估价值时插件值 5.26 元/人 vs 留出层 DR 3.34 元/人（高估 1.92 元/人，1.58 倍）；深度 1-4 的插件值 2.90 / 4.46 / 5.00 / 5.26 单调上升，而留出真值 3.76 / 4.90 / 4.24 / 4.09 在深度 2 见顶；bootstrap 后 n=40000 的 95% CI=[3.38, 5.04] 判 IMPROVEMENT_CONFIRMED，n=160 试点的 95% CI=[-4.08, 9.14] 横跨 0 判 UNKNOWN_POLICY_VALUE。

## ① 算法原理

Policy Learning（策略学习）解决的核心问题：给定历史观测数据（包含混淆偏差），如何学习一个最优的个体化决策策略 π(x)，使平均结果最大化？

**难点全在「观测数据」四个字上。** 历史名单不是随机分配的：谁被发过券，取决于运营当时看得见的信号。如果这个信号同时也在推高自然转化，那么「发过券的人转化更好」这句话里大部分不是券的功劳。策略学习要交付的不是一个漂亮的准确率，而是**一条分配规则加它的价值判断**，所以它必须连着过五道能失败的检验——③ 逐道实跑。

**第一道门：混淆会把人选错。** ③ 的合成人群里，紧迫度 sev 同时决定「历史上被发券的概率」和「自然转化率」，而券的真实提升只长在沉默度 dorm 与客单价 basket 上。后果是未调整组间差 **0.2298**，是真实 ATE **0.0680** 的 **3.38** 倍；用交叉拟合的 DR/AIPW 估计器得到 **0.0607**（留出层 0.0649），与真值之差只有 **-0.0072**。照「在历史发券人群上拟合响应模型、取 Top 35%」这条常规做法选人，命中人群的自然转化率 0.5048（全池只有 0.250），但他们的平均真实提升只有 **0.0506**，低于成本比阈值 0.1000——于是这条策略的**真实价值是 -3.46 元/人**（用去混淆的 DR 估计器复算它得 -3.65 元/人，同号；说明评估器不是靠真值作弊）。换成去混淆学出的规则（交叉拟合伪结果 + 深度 2 CATE + 阈值 0.1000），真实价值 **+4.90 元/人**，两条策略差 **8.36 元/人**。

**第二道门：用同一份样本既选规则又估价值 = 赢家诅咒。** ③ 在 24 个候选（深度 1-4 × 阈值 6 档）里，用**同一份拟合样本**选又估，赢家是深度 4、插件值 **5.26 元/人**；把同一个赢家放到留出层，DR 只有 **3.34 元/人**、真值 4.09 元/人，**高估 1.92 元/人（1.58 倍）**。改成在选择层选、在留出层估，赢家变成深度 2、阈值 0.1000，留出 DR 4.17 元/人、真值 4.90 元/人。这就是**三层切分（拟合 / 选择 / 留出）**存在的理由：本仓库已知的坑正是「用挑切断的那份样本来评价切断的效果」——纯噪声特征也能被挑出「改善」。

**第三道门：阈值是成本比，不是 0。** 发券的判据应当是边际收益 ≥ 边际成本，即 τ̂(x) ≥ c = 成本 / 毛利。③ 取成本 20 元（券面按发出计提，含未核销）、增量毛利 200 元，**c = 0.1000**。把阈值放宽到 0：留出层触达 **100.0%**、真实价值 **-6.36 元/人**（DR -7.01 元/人）——预算全花在 τ 低于成本比的人身上。把阈值打在 0.1000：触达降到 **23.4%**、真实价值 **+4.90 元/人**，被触达者人均 **21.00 元**（③ 对「全体池人均 ÷ 触达占比」与「毛利 × 命中真 τ 0.2050 − 成本」两个口径设了一致性断言，容差 0.02 元）。作为校准锚：若阈值直接打在真 τ 上，全网格最优 **5.0878 元/人** 恰好就是 c=0.1000 那一档（触达 24.2%）——**成本比不是拍脑袋的超参数，而是这个决策问题的解析最优阈值**。

**第四道门：规则越复杂越「好看」，真值却有峰值。** 深度 1 / 2 / 3 / 4 的插件值 **2.90 → 4.46 → 5.00 → 5.26 单调不减**，留出真值却是 **3.76 → 4.90 → 4.24 → 4.09，峰值在深度 2**；留出层 DR 曲线 **3.51 → 4.17 → 3.48 → 3.34** 与真值同峰。含义很直接：**内样本指标只能用来筛掉欠拟合，不能用来定复杂度**；DR 估计在留出层上才能认出「深度 3、4 是在拟合伪结果的噪声」，而本卡这条规则的复杂度按 ③ 实测就应当停在深度 2。

**第五道门：置信区间跨 0 就不许宣称提升。** 对 DR 策略价值做 600 次 bootstrap：留出层 n=40000 得 4.17 元/人、**95% CI=[3.38, 5.04]** → 输出 IMPROVEMENT_CONFIRMED；同一策略、同一估计器只把样本量压到试点层 **n=160**，点估计 2.28 元/人看着仍然是正的，但 **95% CI=[-4.08, 9.14] 横跨 0** → 代码输出 UNKNOWN_POLICY_VALUE，不输出「提升」。**试点期负责收集数据，不负责宣布成功**。

**交付的规则长什么样。** ③ 打印深度 2 树的叶值：dorm ≤ 0.2643 一侧为 0.0060 与 0.0902，dorm > 0.2643 且 basket ≤ -0.2091 一侧为 0.0536，dorm > 0.2643 且 basket > -0.2091 一侧为 **0.1970**。按 c = 0.1000 只有最后一个叶被选中，即「沉默足够久 **且** 客单价足够高」的家长才值得发券，留出层触达 23.4%。这条规则连同它的 DR 价值与置信区间，才是本卡的交付物；单给一个模型分数不算交付。

## ② 母婴出海应用案例

### 场景 A：把「去年发券响应名单」当成「高提升人群名单」继续投（美国站复购券）

**痛点**：美国站的婴儿辅食与纸尿裤复购券，运营沿用去年的做法——在「发过券且下单」的人群上训练一个响应模型，今年按模型分从高到低继续发 Top 35%。这份名单的表观指标极好：③ 实测命中人群的自然转化率 **0.5048**，而全池只有 **0.250**。但它是响应模型不是提升模型：这批人恰恰是紧迫度高、沉默度低（命中人群 dorm 均值 **-0.383**）的家长，**本来就要买**。他们的平均真实提升只有 **0.0506**，低于成本比阈值 **0.1000**，于是这条策略的**真实价值是 -3.46 元/人**；更麻烦的是，运营手里的「发过券的人 − 没发券的人」这个数（未调整组间差 **0.2298**）是真实 ATE **0.0680** 的 **3.38** 倍，用它做预算测算会把亏损算成收益。

**数据要求**：历史触达标记 T、结果 Y（是否下单）、以及**必须把驱动历史选择的变量本身放进数据**（紧迫度、近 30 天活跃分、加购次数；不调整等于没收集）；提升侧要沉默时长与客单价。另需记录名单的产生规则，否则无法判断倾向模型的裁剪影响——③ 的真实倾向范围 min **0.013** / max **0.986**，按 [**0.05**, **0.95**] 裁剪后只影响 **0.003** 的样本，DR 估计因此能与真值差 **-0.0072** 量级；若历史上几乎只对一类人发券，这条流水线就没有可用的重叠区，必须先做小流量随机化。

**量化产出**：一条「谁该被处理」的规则（③ 深度 2 树：dorm > **0.2643** 且 basket > **-0.2091**，叶值 **0.1970**）+ 该规则的价值判断：留出层真实价值 **+4.90 元/人**、被触达者人均 **21.00 元**、触达占比 **23.4%**，DR 估计 **4.17 元/人**、95% CI **[3.38, 5.04]**；相对朴素名单的差值是 **8.36 元/人**。执行侧（OL-08 触达执行）拿到的就是这个「人群条件 + 覆盖比例 + 区间」三件套，不是一个分数。

### 场景 B：德国站新客「加购后沉默」券的 160 人试点（不能据试点宣布成功）

**痛点**：德国站想对「加购后沉默的新客」发 20 元券。团队先跑 160 人试点，回收结果算出来的策略价值是 **+2.28 元/人**——方向为正，很容易被写成「试点验证成功、申请全量预算」。同时他们还想在同一批试点数据上顺手挑「最优阈值」和「最复杂的规则」，因为内样本指标确实最高（③：深度 4 的插件值 **5.26 元/人** 高于深度 2 的 **4.46 元/人**）。

**数据要求**：试点期只做收集，不做判定；三层切分落到实处——规则在拟合层学、阈值与复杂度在选择层选、价值只在留出层估。成本口径必须写明 **20 元**是「发出即计提」（含未核销的沉没让利）、**200 元**是单件增量毛利，二者之比 **0.1000** 就是决策阈值，不允许事后为了多花钱而调低它。

**量化产出**：③ 对 n=160 的试点给出 95% CI **[-4.08, 9.14]**，横跨 0，判定 **UNKNOWN_POLICY_VALUE**（同一策略在 n=40000 上区间才是 [3.38, 5.04]）——输出的是「不得宣称提升 + 需要扩样」，不是「差不多赢了」。复杂度按留出真值定档：深度 2 的 **4.90 元/人** 高于深度 3 的 4.24 与深度 4 的 **4.09 元/人**，插件值的单调上升（**2.90 / 4.46 / 5.00 / 5.26**）在这里是**警示信号而不是成绩**。同时给出阈值扫描的两端对照：c=0 时触达 **100.0%**、真实价值 **-6.36 元/人**；c=0.1000 时触达 **23.4%**、真实价值 **+4.90 元/人**。

## ③ 代码模板

```python
"""Skill-Policy-Learning-Observational -- observational policy learning, DR(AIPW)-guarded.

只用 numpy + sklearn: DR/AIPW 与 CATE 全部手写, 不依赖 econml / causalml.
确定性: default_rng 固定种子, 不使用内建 hash().
三层切分: 拟合(fit) / 选择(select) / 留出(holdout) -- 选阈值与报数值不能共用同一份样本.
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeRegressor, export_text

MARGIN = 200.0             # 每单增量毛利, 元
COST = 20.0                # 每个被触达用户的券面计提成本, 元 (发出即计提, 含未核销)
TAU_BREAK = COST / MARGIN  # 决策阈值 = 成本 / 毛利
SEED = 20261007
E_CLIP = (0.05, 0.95)
N_ALL, N_FIT, N_SEL = 90000, 25000, 25000
LEAF = 400
DEPTH = (1, 2, 3, 4)
THS = (0.0, 0.04, 0.07, TAU_BREAK, 0.13, 0.16)

NAMES = ["sev", "act", "dorm", "basket", "cart", "ten", "nz1", "nz2"]
SEV, ACT, DORM, BASKET, CART = 0, 1, 2, 3, 4


def expit(z):
    return 1.0 / (1.0 + np.exp(-z))


def simulate(n, rng):
    z1 = rng.normal(0.0, 1.0, n)
    z2 = rng.normal(0.0, 1.0, n)
    sev = z1                                                # 紧迫度: 混淆变量
    dorm = -0.45 * z1 + np.sqrt(1.0 - 0.45 ** 2) * z2       # 沉默程度: 提升的真实驱动
    act = 0.90 * sev + rng.normal(0.0, 0.44, n)            # 近30天活跃分, sev 的可观测代理
    basket = rng.normal(0.0, 1.0, n)                        # 客单价: 提升的第二驱动
    cart = 0.50 * sev + rng.normal(0.0, 0.87, n)
    ten = rng.normal(0.0, 1.0, n)
    nz1 = rng.normal(0.0, 1.0, n)
    nz2 = rng.normal(0.0, 1.0, n)
    X = np.column_stack([sev, act, dorm, basket, cart, ten, nz1, nz2])
    e_true = expit(0.70 * sev + 0.20 * cart - 0.30 * dorm + 0.10)
    b_true = expit(-2.05 + 1.45 * sev + 0.40 * cart + 0.35 * act - 0.10 * dorm)
    tau_true = (0.015
                + 0.045 * (dorm > 0.25)
                + 0.145 * ((dorm > 0.25) & (basket > -0.25)))
    T = rng.binomial(1, e_true).astype(float)
    p = np.clip(b_true + T * tau_true, 1e-6, 1 - 1e-6)
    Y = rng.binomial(1, p).astype(float)
    return X, T, Y, tau_true, e_true, b_true


def fit_nuisance(Xf, Tf, Yf):
    pm = LogisticRegression(max_iter=3000, C=1.0).fit(Xf, Tf)
    m1 = LogisticRegression(max_iter=3000, C=1.0).fit(Xf[Tf == 1], Yf[Tf == 1])
    m0 = LogisticRegression(max_iter=3000, C=1.0).fit(Xf[Tf == 0], Yf[Tf == 0])
    return pm, m1, m0


def predict_nuisance(models, X):
    pm, m1, m0 = models
    return (np.clip(pm.predict_proba(X)[:, 1], *E_CLIP),
            m1.predict_proba(X)[:, 1], m0.predict_proba(X)[:, 1])


def dr_pseudo(Xe, Te, Ye, nuis):
    e_hat, mu1, mu0 = nuis
    return (mu1 - mu0
            + Te * (Ye - mu1) / e_hat
            - (1.0 - Te) * (Ye - mu0) / (1.0 - e_hat))


def crossfit_pseudo(Xa, Ta, Ya, seed):
    fold = np.random.default_rng(seed).integers(0, 2, len(Xa)).astype(int)
    psi = np.empty(len(Xa))
    for k in (0, 1):
        tr, te = fold != k, fold == k
        mdl = fit_nuisance(Xa[tr], Ta[tr], Ya[tr])
        psi[te] = dr_pseudo(Xa[te], Ta[te], Ya[te], predict_nuisance(mdl, Xa[te]))
    return psi


def dr_policy_value(psi, decide):
    # DR 估计的提升价值(元/人) = MARGIN * E[tau * 1pi] - COST * E[1pi]
    return MARGIN * float(np.mean(psi * decide)) - COST * float(np.mean(decide))


def plugin_value(tau_hat, th):
    dec = tau_hat >= th
    return MARGIN * float(np.mean(tau_hat * dec)) - COST * float(np.mean(dec))


def true_policy_value(tau, decide):
    return float(np.mean((MARGIN * tau - COST) * decide))


def bootstrap_ci(psi, decide, reps, seed):
    rng = np.random.default_rng(seed)
    n = len(psi)
    vals = np.empty(reps)
    for b in range(reps):
        idx = rng.integers(0, n, n)
        vals[b] = dr_policy_value(psi[idx], decide[idx])
    return float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))


def cate_tree(depth, Xa, psi):
    return DecisionTreeRegressor(max_depth=depth, min_samples_leaf=LEAF,
                                 random_state=SEED).fit(Xa, psi)


def sweep_rows(tau_hat, tau, psi, ths):
    rows, seen = [], []
    for th in ths:
        dec = tau_hat >= th
        cov = float(dec.mean())
        if any(abs(cov - c) < 1e-9 for c in seen):
            continue
        seen.append(cov)
        mt = float(np.mean(tau[dec])) if dec.any() else float("nan")
        rows.append((float(th), cov, true_policy_value(tau, dec),
                     dr_policy_value(psi, dec), mt))
    return rows


def main():
    rng = np.random.default_rng(SEED)
    X, T, Y, tau_true, e_true, b_true = simulate(N_ALL, rng)

    order = np.random.default_rng(SEED + 1).permutation(N_ALL)
    i_fit = order[:N_FIT]
    i_sel = order[N_FIT:N_FIT + N_SEL]
    i_ho = order[N_FIT + N_SEL:]
    n_ho = len(i_ho)

    models_fit = fit_nuisance(X[i_fit], T[i_fit], Y[i_fit])
    psi_sel = dr_pseudo(X[i_sel], T[i_sel], Y[i_sel], predict_nuisance(models_fit, X[i_sel]))
    psi_ho = dr_pseudo(X[i_ho], T[i_ho], Y[i_ho], predict_nuisance(models_fit, X[i_ho]))
    psi_fit = crossfit_pseudo(X[i_fit], T[i_fit], Y[i_fit], SEED + 9)

    trees = {d: cate_tree(d, X[i_fit], psi_fit) for d in DEPTH}
    p_fit = {d: trees[d].predict(X[i_fit]) for d in DEPTH}
    p_sel = {d: trees[d].predict(X[i_sel]) for d in DEPTH}
    p_ho = {d: trees[d].predict(X[i_ho]) for d in DEPTH}

    ate_naive = float(np.mean(Y[T == 1]) - np.mean(Y[T == 0]))
    ate_dr = float(np.mean(psi_fit))
    ate_dr_ho = float(np.mean(psi_ho))
    ate_true = float(np.mean(tau_true))
    print("== 0. 未调整组间差 vs DR ATE ==")
    print("n=%d  留出 n=%d  触达率=%.3f  转化率=%.3f" % (N_ALL, n_ho, T.mean(), Y.mean()))
    print("未调整 treated均值-控制均值 = %.4f" % ate_naive)
    print("DR/AIPW ATE (拟合层交叉拟合) = %.4f   留出层 = %.4f" % (ate_dr, ate_dr_ho))
    print("真实 ATE                    = %.4f" % ate_true)
    print("未调整组间差是真实 ATE 的 %.2f 倍; DR/AIPW 与真值之差 = %.4f"
          % (ate_naive / ate_true, ate_dr - ate_true))
    print("真实倾向 min=%.3f max=%.3f  需裁剪比例=%.3f  裁剪区间=[%.2f, %.2f]"
          % (float(np.min(e_true)), float(np.max(e_true)),
             float(np.mean((e_true < E_CLIP[0]) | (e_true > E_CLIP[1]))),
             E_CLIP[0], E_CLIP[1]))
    print("决策阈值 tau* = 成本/毛利 = %.4f  成本=%.0f 元  毛利=%.0f 元"
          % (TAU_BREAK, COST, MARGIN))

    # ---- 1. 混淆把人选错 ----
    resp = LogisticRegression(max_iter=3000, C=1.0)
    treated_fit = i_fit[T[i_fit] == 1]
    resp.fit(X[treated_fit], Y[treated_fit])
    score_ho = resp.predict_proba(X[i_ho])[:, 1]
    q = 0.35
    k = int(round(q * n_ho))
    pick = np.argsort(-score_ho, kind="stable")[:k]
    dec_naive = np.zeros(n_ho, dtype=bool)
    dec_naive[pick] = True

    dec_dr = p_ho[2] >= TAU_BREAK
    v_naive_true = true_policy_value(tau_true[i_ho], dec_naive)
    v_naive_dr = dr_policy_value(psi_ho, dec_naive)
    v_dr_true = true_policy_value(tau_true[i_ho], dec_dr)
    v_dr_dr = dr_policy_value(psi_ho, dec_dr)
    sev_top = float(np.mean(X[i_ho][pick, SEV]))
    sev_oth = float(np.mean(np.delete(X[i_ho][:, SEV], pick)))
    dorm_top = float(np.mean(X[i_ho][pick, DORM]))
    base_top = float(np.mean(b_true[i_ho][pick]))
    tau_top = float(np.mean(tau_true[i_ho][pick]))
    print("\n== 1. 混淆挑错人 ==")
    print("朴素策略(在历史发券人群上拟合响应模型, 取 Top %.0f%%)" % (q * 100))
    print("  命中人群 紧迫度均值=%.3f 其余=%.3f 沉默度均值=%.3f 自然转化率均值=%.4f"
          % (sev_top, sev_oth, dorm_top, base_top))
    print("  命中人群 平均真实提升 tau=%.4f  (阈值 tau*=%.4f)" % (tau_top, TAU_BREAK))
    print("  价值: DR 估计=%.2f 元/人  真值=%.2f 元/人" % (v_naive_dr, v_naive_true))
    print("去混淆策略(交叉拟合伪结果 + 深度2 CATE, 阈值取 tau*)")
    print("  触达=%.1f%%  价值: DR 估计=%.2f 元/人  真值=%.2f 元/人"
          % (100 * dec_dr.mean(), v_dr_dr, v_dr_true))
    print("真值差距(去混淆 - 朴素) = %.2f 元/人  符号 = %s"
          % (v_dr_true - v_naive_true, "正" if v_dr_true > v_naive_true else "负"))

    # ---- 2. 同一份样本既选规则又估价值 = 赢家诅咒 ----
    cands = []
    for d in DEPTH:
        for th in THS:
            cands.append((d, th, plugin_value(p_fit[d], th),
                          dr_policy_value(psi_sel, p_sel[d] >= th),
                          dr_policy_value(psi_ho, p_ho[d] >= th),
                          true_policy_value(tau_true[i_ho], p_ho[d] >= th)))
    plug_arr = np.array([c[2] for c in cands])
    sel_arr = np.array([c[3] for c in cands])
    w, h = int(np.argmax(plug_arr)), int(np.argmax(sel_arr))
    print("\n== 2. 插件值高估(赢家诅咒) ==")
    print("候选策略数=%d (深度 1-4 x 阈值 %d 档)" % (len(cands), len(THS)))
    print("在同一份拟合样本上既选又估的赢家: 深度=%d 阈值=%.4f  插件值=%.2f 元/人"
          % (cands[w][0], cands[w][1], cands[w][2]))
    print("  同一赢家在留出层: DR=%.2f 元/人  真值=%.2f 元/人  高估=%.2f 元/人(%.2f 倍)"
          % (cands[w][4], cands[w][5], cands[w][2] - cands[w][4],
             cands[w][2] / max(cands[w][4], 1e-9)))
    print("在选择层选 / 留出层估的赢家: 深度=%d 阈值=%.4f  留出 DR=%.2f 元/人  真值=%.2f 元/人"
          % (cands[h][0], cands[h][1], cands[h][4], cands[h][5]))

    # ---- 3. 决策阈值是成本比, 不是 0 ----
    th_list = sorted(set([0.0, TAU_BREAK]) | set([float(v) for v in np.unique(p_ho[2])]))
    rows = sweep_rows(p_ho[2], tau_true[i_ho], psi_ho, th_list)
    print("\n== 3. 阈值 = 成本比, 不是 0 ==")
    print("深度2 CATE 在留出层按候选阈值扫描 (每档对应一组叶节点)")
    for th, cov, tv, dv, mt in rows:
        star = " <- tau*" if abs(th - TAU_BREAK) < 1e-9 else ""
        print("  c=%7.4f  触达=%5.1f%%  真实价值=%7.2f 元/人  DR=%7.2f 元/人  命中真tau=%.4f%s"
              % (th, 100 * cov, tv, dv, mt, star))
    th_arr = np.array([r[0] for r in rows])
    tv_arr = np.array([r[2] for r in rows])
    cov_arr = np.array([r[1] for r in rows])
    zero_i = int(np.argmin(np.abs(th_arr)))
    best_i = int(np.argmax(tv_arr))
    print("阈值 0: 触达=%.1f%% 真实价值=%.2f 元/人 -> 券撒在 tau 低于成本比的人群上"
          % (100 * cov_arr[zero_i], tv_arr[zero_i]))
    print("估计规则下的最优阈值 c=%.4f  真实价值=%.2f 元/人  触达占比=%.1f%%  命中真 tau=%.4f"
          % (th_arr[best_i], tv_arr[best_i], 100 * cov_arr[best_i], rows[best_i][4]))
    th_tb = int(np.argmin(np.abs(th_arr - TAU_BREAK)))
    v_per_treated = tv_arr[th_tb] / cov_arr[th_tb]
    print("阈值取 tau* 时: 全体池人均 %.2f 元  被触达者人均 %.2f 元  "
          "= 毛利*命中真tau - 成本 = %.2f 元  (两口径必须一致)"
          % (tv_arr[th_tb], v_per_treated, MARGIN * rows[th_tb][4] - COST))
    assert abs(v_per_treated - (MARGIN * rows[th_tb][4] - COST)) < 0.02
    o_gr = np.unique(np.concatenate([np.arange(0.0, 0.24, 0.001), [TAU_BREAK]]))
    o_tv = np.array([true_policy_value(tau_true[i_ho], tau_true[i_ho] >= g) for g in o_gr])
    o_cov = np.array([float(np.mean(tau_true[i_ho] >= g)) for g in o_gr])
    o_best = int(np.argmax(o_tv))
    o_tb = float(true_policy_value(tau_true[i_ho], tau_true[i_ho] >= TAU_BREAK))
    o_tb_cov = float(np.mean(tau_true[i_ho] >= TAU_BREAK))
    print("oracle 校准: 阈值直接打在真 tau 上, 全网格最优 = %.4f 元/人 (触达 %.1f%%),"
          " 而 c=tau*=%.4f 给出 %.4f 元/人 (触达 %.1f%%) -> 成本比就是最优阈值"
          % (o_tv[o_best], 100 * o_cov[o_best], TAU_BREAK, o_tb, 100 * o_tb_cov))

    # ---- 4. 规则复杂度权衡 ----
    print("\n== 4. 规则复杂度权衡 ==")
    depth_rows = []
    for d in DEPTH:
        dec = p_ho[d] >= TAU_BREAK
        depth_rows.append((d, plugin_value(p_fit[d], TAU_BREAK),
                           dr_policy_value(psi_ho, dec),
                           true_policy_value(tau_true[i_ho], dec), float(dec.mean())))
        print("  深度 %d: 插件值=%7.2f  留出 DR=%7.2f  留出真值=%7.2f  触达=%.1f%%"
              % (d, depth_rows[-1][1], depth_rows[-1][2], depth_rows[-1][3],
                 100 * depth_rows[-1][4]))
    plug_seq = [r[1] for r in depth_rows]
    dr_seq = [r[2] for r in depth_rows]
    true_seq = [r[3] for r in depth_rows]
    peak_i = int(np.argmax(true_seq))
    peak_d = depth_rows[peak_i][0]
    print("  插件值随深度单调不减 = %s" % bool(np.all(np.diff(plug_seq) >= 0)))
    print("  留出 DR 随深度单调不减 = %s" % bool(np.all(np.diff(dr_seq) >= 0)))
    print("  留出真值峰值在深度 %d, 更深反而下降 (%.2f -> %.2f)"
          % (peak_d, true_seq[peak_i], true_seq[-1]))

    # ---- 5. 不确定性闸门 ----
    final_tree = trees[peak_d]
    tau_final = p_ho[peak_d]
    dec_final = tau_final >= TAU_BREAK
    v_full = dr_policy_value(psi_ho, dec_final)
    lo_full, hi_full = bootstrap_ci(psi_ho, dec_final, 600, SEED + 2)
    verdict_full = "IMPROVEMENT_CONFIRMED" if lo_full > 0 else "UNKNOWN_POLICY_VALUE"
    n_pilot = 160
    v_pilot = dr_policy_value(psi_ho[:n_pilot], dec_final[:n_pilot])
    lo_p, hi_p = bootstrap_ci(psi_ho[:n_pilot], dec_final[:n_pilot], 600, SEED + 3)
    verdict_pilot = "IMPROVEMENT_CONFIRMED" if lo_p > 0 else "UNKNOWN_POLICY_VALUE"
    print("\n== 5. 不确定性闸门 ==")
    print("留出层 n=%d: DR 值=%.2f 元/人  95%% CI=[%.2f, %.2f]  判定=%s"
          % (n_ho, v_full, lo_full, hi_full, verdict_full))
    print("试点层 n=%d: DR 值=%.2f 元/人  95%% CI=[%.2f, %.2f]  判定=%s"
          % (n_pilot, v_pilot, lo_p, hi_p, verdict_pilot))
    if verdict_pilot == "UNKNOWN_POLICY_VALUE":
        print("  同一个策略同一套估计器, 只是样本量差 %d 倍: 试点层区间横跨 0,"
              " 不得宣称提升, 需扩样后再判" % (n_ho // n_pilot))

    print("\n== 6. 交付: 谁该被处理 (深度 %d 分配规则) ==" % peak_d)
    print(export_text(final_tree, feature_names=NAMES, decimals=4).rstrip())
    print("规则口径: 叶节点 CATE 估计 >= tau*=%.4f 才发券" % TAU_BREAK)
    print("留出层实际触达 %.1f%%, 人均净贡献 %.2f 元"
          % (100 * dec_final.mean(), true_policy_value(tau_true[i_ho], dec_final)))

    # ---- 断言 ----
    assert ate_naive > 3.0 * ate_dr, (ate_naive, ate_dr)
    assert abs(ate_dr - ate_true) < 0.015, (ate_dr, ate_true)
    assert abs(ate_dr_ho - ate_true) < 0.015, (ate_dr_ho, ate_true)

    assert v_naive_true < 0.0, v_naive_true
    assert v_dr_true > 0.0, v_dr_true
    assert v_dr_true - v_naive_true > 5.0, (v_dr_true, v_naive_true)
    assert tau_top < TAU_BREAK, (tau_top, TAU_BREAK)
    assert abs(v_naive_dr - v_naive_true) < 5.0, (v_naive_dr, v_naive_true)
    assert sev_top > sev_oth + 0.5, (sev_top, sev_oth)

    assert cands[w][2] - cands[w][4] > 1.0, (cands[w][2], cands[w][4])

    assert tv_arr[zero_i] < 0.0, tv_arr
    assert tv_arr[best_i] > 0.0, tv_arr
    assert best_i != zero_i
    assert cov_arr[zero_i] > cov_arr[best_i] + 0.05, (cov_arr[zero_i], cov_arr[best_i])
    assert abs(o_tv[o_best] - o_tb) < 1e-9, (o_tv[o_best], o_tb)
    assert abs(o_cov[o_best] - o_tb_cov) < 1e-9

    assert bool(np.all(np.diff(plug_seq) >= 0)), plug_seq
    assert 1 < peak_d < 4, (peak_d, true_seq)
    assert true_seq[-1] < true_seq[peak_i], true_seq
    assert true_seq[peak_i] > true_seq[0], true_seq

    assert lo_full > 0.0, (lo_full, hi_full)
    assert verdict_full == "IMPROVEMENT_CONFIRMED", verdict_full
    assert lo_p <= 0.0 <= hi_p, (lo_p, hi_p)
    assert verdict_pilot == "UNKNOWN_POLICY_VALUE", verdict_pilot

    print("\n[✓] Skill-Policy-Learning-Observational 测试通过")


main()
```

## ④ 技能关联

**前置技能**（需先掌握）：

- [[Skill-Uplift-Modeling]]：先讲清「提升 ≠ 响应」这个目标函数，本卡讲的是在**观测数据**上怎么不因混淆而把目标学歪。
- [[Skill-Double-Debiased-ML-Price]]：DR / 双重稳健的干扰项估计口径。本卡的伪结果 ψ 与策略价值估计用的就是同一条公式，只是把对象从「价格弹性」换成「发券分配」。
- [[Skill-DML-Cohort-Causal-Effect]]：交叉拟合（cross-fitting）的纪律来源；③ 在拟合层内部再做 2 折交叉拟合才生成伪结果。

**延伸 / 可组合技能**：

- [[Skill-Causal-Forest-User-Segmentation-Precision-Operations]]：把 ③ 的手写 CATE 树换成因果森林，可在同一套 DR 价值口径下比较规则形态；本卡的「复杂度必须按留出层定档」对它同样适用。
- [[Skill-Conformal-ROI-Prediction]]：本卡的第五道门用 bootstrap 分位数区间做判定，conformal 给出有覆盖保证的替代；两者都服从「区间跨 0 就不许宣称提升」。
- [[Skill-Empirical-Bayes-Multiple-Testing]]：24 个候选里挑赢家本质是多重比较，赢家插件值 **1.58 倍** 的高估就是没校正的代价；这条卡提供校正侧的通用工具。
- [[Skill-Sensitivity-Analysis-Causal]]：本卡假设有记录的混淆可调整；若历史上还有一层未记录的选客规则，用 Rosenbaum 界量「它要多强才能推翻这条分配规则的结论」。
- [[Skill-RFM-to-Action-Policy-Engine]]：交付侧衔接——本卡产出「人群条件 + 覆盖 23.4% + 价值区间」，那张卡负责把它落到 OL-08 的触达执行动作。
- [[Skill-Counterfactual-Evaluation]]：离线策略评估的上位框架，本卡是它在「有混淆 + 有成本比阈值」条件下的具体判据。

## ⑤ 商业价值评估

- **口径**：本卡交付的是**一条分配规则 + 它的 DR 策略价值与置信区间**，不是模型精度，也不是「券有效」的证明。所有单价值均按**全体候选池人均**计（③ 口径），换算到被触达者需除以触达占比 23.4%；成本按「发出即计提」含未核销让利，毛利按单件增量毛利。
- **ROI 算式**：年化净贡献 = N × v，其中 N = 年度可评估候选池人数，v = ③ 实测的全体池人均真实价值 **4.90 元/人**。取 N = 400,000（口径示例，非企业实测）→ 400000 × 4.90 ÷ 10000 ≈ **196 万元/年**；按被触达者口径核对：400000 × 23.4% × 21.00 ÷ 10000 ≈ **196 万元/年**（两式同值，是同一件事的两种口径）。
- **对照基线（这才是本卡的省钱项）**：沿用朴素响应名单 Top 35% → 400000 × (-3.46) ÷ 10000 ≈ **-138 万元/年**；把阈值放宽到 0（全量发券）→ 400000 × (-6.36) ÷ 10000 ≈ **-254 万元/年**。即本卡的判据相对两种常规做法分别避免约 **334 万元/年** 与 **450 万元/年** 的负贡献——注意这是**避免的亏损**，不是新增利润，且随 N、成本、毛利线性缩放。
- **未验证项**：① N=400,000、成本 20 元、毛利 200 元全是口径示例，**未用企业真实数据核验**；② ③ 的结论建立在「紧迫度、沉默度、客单价均已被记录且进了调整集」之上，真实 CRM 里若历史选客规则含未记录字段（如客服人工圈人），DR 估计会与本卡的合成场景偏离，需另做敏感性分析；③ 阶梯型 CATE（dorm × basket）是构造设定，真实提升面大概率更平滑，深度档位与阈值需按真实数据重估，**不可照搬 0.1000 与深度 2**；④ 试点层 n=160 判 UNKNOWN_POLICY_VALUE 的「够不够」依赖真实方差，扩样量需按实测区间重算；⑤ 年化数值未扣券带来的品牌/价格锚定副作用，也未考虑触达通道容量上限。
- **实施难度**：⭐⭐⭐⭐☆（DR 伪结果、交叉拟合、三层切分、成本比阈值、bootstrap 闸门五件事必须同时成立；缺任一道的结果都能正常出报表，却都会把人带偏。难点在数据侧要把「驱动历史选择的变量」真的收进调整集。）
- **优先级**：⭐⭐⭐⭐⭐（这是券/触达预算的入口判据：它决定钱发给谁、发多少比例、以及「试点能不能宣布成功」，且与本库 AD-07 的既有评估资产可直接复用。）
- **依据**：观测数据策略学习与 DR-AIPW 离线策略评估为方法口径（不引用具体文献号）；上文全部数字取自 ③ 在 cwd=仓库根、`PYTHONPATH=.` 下的实测 stdout，`PYTHONHASHSEED` 取 1 / 7 / 42 与未设共四遍输出逐字节一致（可核对的行如「未调整组间差是真实 ATE 的 3.38 倍」「被触达者人均 21.00 元」「判定=UNKNOWN_POLICY_VALUE」）。

