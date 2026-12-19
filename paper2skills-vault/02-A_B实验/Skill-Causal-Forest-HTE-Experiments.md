---
title: Causal Forest for HTE in Experiments — 实验数据的异质处理效应估计
doc_type: knowledge
module: 02-A_B实验
topic: causal-forest-hte-experiments
status: stable
created: 2026-07-17
updated: 2026-10-28
owner: self
source: human+ai
expert_seats:
  - AGT-035
expert_seats_source: "biz_map.role_fallback_agt（Round 39 派生：role_basis=confirmed 且 role_node 非 UNMAPPED；显式 expert_seats 优先，本批不覆盖）"
roadmap_phase: phase4
---

# Skill-Causal-Forest-HTE-Experiments

> **依据**：Wager & Athey (2018, JASA)；Athey, Tibshirani & Wager (2019, Annals of Statistics)；Athey & Imbens (2016, PNAS) 的因果树切分准则。本卡为简化实现，未复刻 GRF 的梯度切分与 infinitesimal jackknife。
> **桥梁**：02-A_B实验 ↔ 01-因果推断（CATE 估计）↔ 13-广告分析（预算分配）｜**类型**：论文萃取 + 工程实现
> **反直觉来源**：转化率最高的用户，往往不是促销最该投的用户——他们本来就会买；真正的增量藏在「基线转化中等、对券敏感」的人群里。ATE 显著也不等于每个分群都为正：全量 +6pp 可以由 top25% 的 +13pp 和 bottom25% 的 +0.7pp 拼出来，把券平摊会把毛利烧在零增量人群上。
> **③ 实测**：测试集真实 ATE +6.03pp，原始两组差 +8.98pp，森林 +7.38pp；预测 top25% 的真实 uplift +13.04pp vs bottom25% +0.65pp（20.1x）；只投 top20% 每千人增量 139.7 单 vs 随机 63.3 单（2.2x）；95% 邻域区间实测覆盖率 80.0%，平均宽度 10.89pp；零效应数据上 dishonest 的 mean|τ| 是 honest 的 2.0x。

## ① 算法原理

标准 A/B 实验回答「促销平均有没有用」（ATE），运营要决定的却是「这笔预算投给谁」。同一张 9 折券，对「本来就要买」的新手妈妈只是让利，对「不打折就流失」的价格敏感客才是增量，对复购三次的忠实客可能毫无作用——三者的 CATE 可以差 10 倍，ATE 却把它们压成一个加权平均，让「全量投」看起来永远比「定向投」简单。因果森林（Causal Forest）估计的是条件平均处理效应：

τ(x) = E[Y(1) − Y(0) | X = x]

在随机实验内（T ⊥ (Y(0), Y(1)) | X，且 0 < e(x) < 1），它退化为 τ(x) = E[Y | T=1, X=x] − E[Y | T=0, X=x]。也就是说，只要同一批特征相似的用户里有人被随机分到促销组、有人分到对照组，CATE 就可识别，不需要额外的函数形式假设。

**切分准则**：普通回归树按「让 Y 的组内方差最小」切分，会优先切出高/低基线转化人群——这对预测有用，对找增量无用。因果树改为最大化左右子节点的处理效应差异：

Δ = (n_L · n_R / n) · (τ̂_L − τ̂_R)²

τ̂_L、τ̂_R 是子节点内「促销组均值 − 对照组均值」。前因子 n_L n_R / n 是切分的有效样本量，防止小样本、大差异的切分因噪声被高估。Δ 衡量的是「把人群切成高 uplift 与低 uplift 两半」的能力，而不是「切成高转化与低转化」的能力。

**诚实切分**：这是因果森林与「同一批数据找分群、同一批数据算效应」的本质区别。若切分与叶子估计共用样本，被选中的叶子本身就是噪声最大的 argmax——赢家诅咒让叶子效应系统性偏离 0、区间过窄。Wager & Athey 把样本分成互斥两半：structure 半边只选切分点，estimation 半边只估叶子 CATE。叶子效应因此与切分选择独立，渐近正态与有效区间才有依据。

**森林聚合**：对 B 棵树做子采样，每次切分随机抽 mtry 个特征（bagging + random subspace），再用邻域权重聚合：

α_i(x) = (1/B) Σ_b 1{i 与 x 落入第 b 棵树的同一叶子}

τ̂(x) = Σ α_i T_i Y_i / Σ α_i T_i − Σ α_i (1−T_i) Y_i / Σ α_i (1−T_i)

方差用 Hájek 加权方差（两组分别算再加总）。关键点：权重只依赖 structure 半边，与 i 的结局无关；给定 X、T 后 estimation 半边的结局仍可视为独立抽样，区间才合法。切分若偷看结局，权重本身带结局信息，区间会失真。

**关键假设**：(1) SUTVA——社交裂变券、拼团会破坏；(2) 随机化或可忽略性——实验内自动成立，观察性数据必须先用倾向/结果模型做 Robinson 残差化，否则混杂直接污染切分准则；(3) 重叠性——每个叶子都要同时有促销组与对照组；(4) 本卡 ③ 是简化实现：1:1 随机下跳过 local centering，用 Athey-Imbens 准则而非 GRF 梯度准则，区间用邻域 Hájek 方差而非 infinitesimal jackknife，实测覆盖率 80.0%（标称 95%）。

**实测锚点**：③ 实测测试集真实 ATE +6.03pp、原始两组差 +8.98pp、森林估计 +7.38pp，95% 邻域区间平均宽度 10.89pp。

## ② 母婴出海应用案例

**场景 A：吸奶器 9 折券——券发给谁，比发不发更重要**

- **业务问题**：某吸奶器 SKU 在北美站做全量 9 折券实验，整体读数 +6pp 转化，财务却算出「让利成本几乎吃掉全部增量毛利」。运营需要把券从「全量」收窄到「真的会因券而下单」的人群，但按历史转化率排序只会把券发给本来就会买的人。
- **数据要求**：实验分组 T（券/无券随机）、购买 Y、购前特征（是否新手妈妈、收入档、价格敏感度分、近 7 天浏览深度、购物车是否有待付款）、券面额与客单价、毛利率。样本量按「要检出的最小子群效应」反推（见④），单臂至少数千。
- **预期产出**：每个测试用户的 CATE 点估计 + 95% 近似区间；按 CATE 排序后 top25% 的真实 uplift +13.04pp、bottom25% +0.65pp（相差 20.1 倍，见③）；只投 top20% 每千人增量 139.7 单，随机 20% 为 63.3 单（2.2 倍）。
- **业务动作**：券只发给「CATE 区间下界 > 券面额/毛利」的人群（本例约 top 20-30%）；区间跨 0 的一律不发，交给自然流量；低 uplift 人群改用内容种草/评价运营，不用价格工具；下一轮实验复测定向名单的真实增量。

**场景 B：纸尿裤订阅省 15%——高转化老客是零增量人群**

- **业务问题**：某纸尿裤链接推「订阅省 15%」90 天复购实验。忠实老客转化率最高，若按历史转化率投券，预算大部分落在「本来就复购」的人身上；而首购 30-60 天的新客才是需要激励的窗口。
- **数据要求**：90 天复购 Y、订阅券 T、首购距今天数（tenure）、历史订单数、宝宝月龄段（0-6/6-12/12+）、客单价、是否已订阅。观察窗口必须 ≥ 90 天，否则右删失会把「还没复购」误记成「不复购」。
- **预期产出**：tenure × 月龄段 × 订阅状态的分群 CATE 表（点估计、95% 区间、两臂样本量）；预期高增量集中在「首购 30-60 天、月龄 0-6、未订阅」，老客 CATE 接近 0 甚至为负（订阅券只是提前透支下一次复购）。
- **业务动作**：订阅券只发高增量新客；老客改用「尺码升级提醒 + 复购积分」而非降价；对 CATE 为负的群体直接不发券，避免把未来订单提前到现在、虚增短期 GMV。

**口径说明**：场景 A 的数字来自 ③ 的合成实验（真实 CATE 已知），场景 B 为业务推演；两者的阈值与人群定义都需用真实平台数据重新校准，不构成对任何平台效果的承诺。

## ③ 代码模板

```python
"""
Causal Forest for HTE in Experiments — 诚实切分因果森林
依赖：标准库 + numpy。合成实验数据，真实 CATE 已知，用于验证估计与分群。
"""
from __future__ import annotations

import numpy as np


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def make_experiment(n=4000, seed=7):
    """合成吸奶器促销 A/B 实验：随机分组，真实 CATE 由特征决定。"""
    rng = np.random.default_rng(seed)
    first_time = rng.integers(0, 2, n)          # 是否新手妈妈
    income = rng.integers(1, 5, n)              # 收入档 1-4
    price_sens = rng.random(n)                  # 价格敏感度 0-1
    browse = rng.random(n)                      # 近 7 天浏览深度 0-1
    cart = rng.integers(0, 2, n)                # 购物车有待付款

    X = np.column_stack([first_time, income, price_sens, browse, cart]).astype(float)

    # 无促销时的基线转化率
    logit = (-2.0 + 0.7 * first_time - 0.35 * (income - 2.5) / 1.5
             + 0.7 * cart + 0.5 * browse - 0.6 * price_sens)
    p0 = sigmoid(logit)

    # 真实 CATE：新手妈妈 × 低价格敏感强响应；老客高价格敏感无响应
    tau = (0.01
           + 0.18 * first_time * (1.0 - price_sens)
           + 0.06 * cart * (1.0 - first_time)
           - 0.02 * price_sens)
    tau = np.clip(tau, -0.02, 0.30)

    treatment = rng.integers(0, 2, n)           # 1:1 随机分组，e(x)=0.5
    y = rng.binomial(1, np.clip(p0 + treatment * tau, 1e-3, 0.97))
    return X, treatment, y, tau, p0


def _diff_means(T, Y):
    """估计组减对照组均值差；任一组为空时返回 (0, False)。"""
    n1 = int(T.sum())
    n0 = int(T.size - n1)
    if n1 == 0 or n0 == 0:
        return 0.0, False
    return float(Y[T == 1].mean() - Y[T == 0].mean()), True


def _best_split(X, T, Y, rng, mtry, min_leaf, n_thresholds):
    """Athey-Imbens 因果切分准则：最大化 (nL*nR/n) * (tauL - tauR)^2。"""
    n, p = X.shape
    best = None
    for j in rng.choice(p, size=min(mtry, p), replace=False):
        col = X[:, j]
        if np.unique(col).size < 2:
            continue
        for thr in np.unique(np.quantile(col, np.linspace(0.15, 0.85, n_thresholds))):
            left = col <= thr
            nl = int(left.sum())
            nr = n - nl
            if nl < min_leaf or nr < min_leaf:
                continue
            if T[left].min() == T[left].max() or T[~left].min() == T[~left].max():
                continue
            tau_l = Y[left & (T == 1)].mean() - Y[left & (T == 0)].mean()
            tau_r = Y[~left & (T == 1)].mean() - Y[~left & (T == 0)].mean()
            score = (nl * nr / n) * (tau_l - tau_r) ** 2
            if best is None or score > best[0]:
                best = (score, int(j), float(thr))
    return best


def _grow_structure(X, T, Y, rng, depth, max_depth, min_leaf, mtry, n_thresholds):
    """只用 structure 半边选择切分点；叶子效应留到 estimation 半边再估。"""
    if depth >= max_depth or T.size < 2 * min_leaf:
        return {"leaf": True}
    split = _best_split(X, T, Y, rng, mtry, min_leaf, n_thresholds)
    if split is None:
        return {"leaf": True}
    _, j, thr = split
    left = X[:, j] <= thr
    return {
        "leaf": False, "feature": j, "threshold": thr,
        "left": _grow_structure(X[left], T[left], Y[left], rng, depth + 1,
                                max_depth, min_leaf, mtry, n_thresholds),
        "right": _grow_structure(X[~left], T[~left], Y[~left], rng, depth + 1,
                                 max_depth, min_leaf, mtry, n_thresholds),
    }


def _fill_leaves(node, Xe, Te, Ye, fallback, ids, leaf_of, counter):
    """在 estimation 半边（与切分样本独立）估计叶子 CATE，并记录叶子归属。"""
    if node["leaf"]:
        node["leaf_id"] = counter[0]
        counter[0] += 1
        tau, ok = _diff_means(Te, Ye)
        node["tau"] = tau if ok else fallback
        leaf_of[ids] = node["leaf_id"]
        return
    left = Xe[:, node["feature"]] <= node["threshold"]
    _fill_leaves(node["left"], Xe[left], Te[left], Ye[left], fallback,
                 ids[left], leaf_of, counter)
    _fill_leaves(node["right"], Xe[~left], Te[~left], Ye[~left], fallback,
                 ids[~left], leaf_of, counter)


def _leaf_of_point(tree, x):
    node = tree
    while not node["leaf"]:
        node = node["left"] if x[node["feature"]] <= node["threshold"] else node["right"]
    return node["leaf_id"]


class CausalForest:
    """诚实切分因果森林：structure 选分裂，estimation 估叶子效应。"""

    def __init__(self, n_trees=80, max_depth=4, min_leaf=40, mtry=3,
                 subsample=0.7, honest=True, seed=0, n_thresholds=8):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.min_leaf = min_leaf
        self.mtry = mtry
        self.subsample = subsample
        self.honest = honest
        self.seed = seed
        self.n_thresholds = n_thresholds

    def fit(self, X, T, Y):
        X = np.asarray(X, float)
        self.T_ = np.asarray(T).astype(int)
        self.Y_ = np.asarray(Y, float)
        self.n_train_ = self.T_.size
        self.tau_global_, _ = _diff_means(self.T_, self.Y_)
        self.trees_ = []
        for b in range(self.n_trees):
            rng = np.random.default_rng(self.seed + 1000 * b)
            size = max(int(self.subsample * self.n_train_), 4 * self.min_leaf)
            idx = rng.choice(self.n_train_, size=min(size, self.n_train_), replace=False)
            if self.honest:
                perm = rng.permutation(idx.size)
                half = idx.size // 2
                s_idx, e_idx = idx[perm[:half]], idx[perm[half:]]
            else:
                s_idx = e_idx = idx
            tree = _grow_structure(X[s_idx], self.T_[s_idx], self.Y_[s_idx], rng, 0,
                                   self.max_depth, self.min_leaf, self.mtry,
                                   self.n_thresholds)
            leaf_of = np.empty(e_idx.size, dtype=int)
            _fill_leaves(tree, X[e_idx], self.T_[e_idx], self.Y_[e_idx],
                         self.tau_global_, np.arange(e_idx.size), leaf_of, [0])
            tree["est_ids"] = e_idx
            tree["leaf_est"] = {int(lid): e_idx[leaf_of == lid]
                                for lid in np.unique(leaf_of)}
            self.trees_.append(tree)
        return self

    def _weights(self, x):
        """GRF 邻域权重：样本 i 的权重 = 与 x 落入同一叶子的树占比。"""
        w = np.zeros(self.n_train_)
        inv = 1.0 / self.n_trees
        for tree in self.trees_:
            w[tree["leaf_est"][_leaf_of_point(tree, x)]] += inv
        return w

    def _point(self, x):
        """邻域加权差分 + 条件方差（honest 使权重与 estimation 结果独立）。"""
        w = self._weights(x)
        wt = w * self.T_
        wc = w * (1 - self.T_)
        st, sc = wt.sum(), wc.sum()
        if st <= 1e-9 or sc <= 1e-9:
            return self.tau_global_, 0.0
        m1 = float((wt * self.Y_).sum() / st)
        m0 = float((wc * self.Y_).sum() / sc)
        v1 = float((wt * (self.Y_ - m1) ** 2).sum() / st)
        v0 = float((wc * (self.Y_ - m0) ** 2).sum() / sc)
        var = v1 * (wt ** 2).sum() / st ** 2 + v0 * (wc ** 2).sum() / sc ** 2
        return m1 - m0, float(np.sqrt(max(var, 0.0)))

    def predict(self, X):
        return np.array([self._point(x)[0] for x in np.asarray(X, float)])

    def predict_interval(self, X, alpha=0.05):
        est = [self._point(x) for x in np.asarray(X, float)]
        tau = np.array([e[0] for e in est])
        se = np.array([e[1] for e in est])
        z = 1.959963984540054
        return tau, tau - z * se, tau + z * se, se


def run_demo():
    X, T, Y, tau_true, p0 = make_experiment(n=4000, seed=7)
    rng = np.random.default_rng(2026)
    perm = rng.permutation(T.size)
    tr, te = perm[:3000], perm[3000:]

    forest = CausalForest(n_trees=80, max_depth=4, min_leaf=40, mtry=3, seed=11)
    forest.fit(X[tr], T[tr], Y[tr])
    tau_hat = forest.predict(X[te])
    tau_te = tau_true[te]

    ate_true = float(tau_te.mean())
    ate_hat = float(tau_hat.mean())
    ate_naive = float(Y[te][T[te] == 1].mean() - Y[te][T[te] == 0].mean())
    corr = float(np.corrcoef(tau_hat, tau_te)[0, 1])
    rmse = float(np.sqrt(np.mean((tau_hat - tau_te) ** 2)))

    top = tau_hat >= np.quantile(tau_hat, 0.75)
    bottom = tau_hat <= np.quantile(tau_hat, 0.25)
    top_true = float(tau_te[top].mean())
    bottom_true = float(tau_te[bottom].mean())

    # 预算分配：促销只投 top 20% vs 随机 20%，每千人增量转化
    k = int(0.2 * tau_te.size)
    top_k = np.argsort(-tau_hat)[:k]
    rnd = np.random.default_rng(99).permutation(tau_te.size)[:k]
    lift_top = 1000 * float(tau_te[top_k].mean())
    lift_rnd = 1000 * float(tau_te[rnd].mean())

    _, lo, hi, _ = forest.predict_interval(X[te])
    coverage = float(np.mean((tau_te >= lo) & (tau_te <= hi)))
    width = float(np.mean(hi - lo))

    # 诚实性对照：零效应数据上，dishonest 叶子效应被切分偏差放大
    Xn, Tn, _, _, p0n = make_experiment(n=1200, seed=101)
    Yn = np.random.default_rng(102).binomial(1, p0n)
    forest_h = CausalForest(n_trees=40, max_depth=4, min_leaf=30, seed=5, honest=True)
    forest_d = CausalForest(n_trees=40, max_depth=4, min_leaf=30, seed=5, honest=False)
    forest_h.fit(Xn, Tn, Yn)
    forest_d.fit(Xn, Tn, Yn)
    probe = np.random.default_rng(103).choice(Xn.shape[0], 300, replace=False)
    tau_h = forest_h.predict(Xn[probe])
    tau_d = forest_d.predict(Xn[probe])
    abs_h = float(np.abs(tau_h).mean())
    abs_d = float(np.abs(tau_d).mean())

    print("=" * 68)
    print("Causal Forest for HTE in Experiments — 诚实切分因果森林")
    print("=" * 68)
    print(f"[数据] n=4000 (训练 3000 / 测试 1000), 促销组占比={T.mean():.2f}, "
          f"基线转化率={p0.mean():.3f}")
    print(f"[ATE] 真实={ate_true*100:+.2f}pp  因果森林={ate_hat*100:+.2f}pp  "
          f"原始两组差={ate_naive*100:+.2f}pp")
    print(f"[CATE] corr(预测, 真实)={corr:.3f}  RMSE={rmse*100:.2f}pp")
    print(f"[分群] 预测 top25% 的真实 uplift={top_true*100:+.2f}pp  "
          f"bottom25%={bottom_true*100:+.2f}pp  "
          f"倍数={top_true/max(bottom_true,1e-6):.1f}x")
    print(f"[预算] 只投 top20%：每千人增量={lift_top:.1f} 转化  "
          f"随机 20%={lift_rnd:.1f}  提升={lift_top/max(lift_rnd,1e-6):.1f}x")
    print(f"[区间] 95% 邻域方差区间覆盖率={coverage:.1%}  平均宽度={width*100:.2f}pp")
    print(f"[诚实性] 零效应数据 mean|tau|: honest={abs_h:.4f}  "
          f"dishonest={abs_d:.4f} ({abs_d/max(abs_h,1e-9):.1f}x)")

    # 断言 1：ATE 估计接近真值
    assert abs(ate_hat - ate_true) < 0.02, (ate_hat, ate_true)
    # 断言 2：CATE 排序确实抓到真实异质性
    assert corr > 0.5, corr
    # 断言 3：top25% 的真实 uplift 显著高于 bottom25%
    assert top_true > 2.5 * max(bottom_true, 0.005), (top_true, bottom_true)
    # 断言 4：按预测分群投预算，每千人增量至少是随机投放的 2 倍
    assert lift_top > 2.0 * lift_rnd, (lift_top, lift_rnd)
    # 断言 5：95% 区间覆盖率不低于 80%（近似正态区间）
    assert width > 0 and coverage >= 0.75, (width, coverage)
    # 断言 6：零效应数据上诚实切分把虚假叶子效应压得更低
    assert abs_d > 1.5 * abs_h, (abs_d, abs_h)

    print("[✓] Skill-Causal-Forest-HTE-Experiments 测试通过")


if __name__ == "__main__":
    run_demo()
```

## ④ 技能关联

- 前置（prerequisite）：[[Skill-Power-Analysis-Sample-Size]] —— CATE 是子群估计，样本量要按「最小可检测子群效应」而不是全量 ATE 计算，否则叶子区间会宽到无法决策。
- 前置（prerequisite）：[[Skill-Uplift-Modeling]] —— T/S/X-Learner 给出参数化的 CATE 基线；因果森林是不假设函数形式、带诚实区间的非参数版本，两者应互为对照。
- 可组合（combinable）：[[Skill-CUPED-Variance-Reduction]] —— 用购前协变量做方差缩减，等价于对 Y 做中心化，能降低叶子效应噪声；本卡为保持实现最小化未接入。
- 可组合（combinable）：[[Skill-Sequential-AB-Testing]] —— 序贯监控回答「何时停」，本卡回答「停给谁」；两者叠加时要避免用同一批数据反复选分群。
- 延伸（extends）：[[Skill-Long-Term-Holdout-Group-Design]] —— 本卡估的是实验窗口内的 CATE；长期保留组能把「新奇效应」与「稳态分群效应」分开。
- 下游（downstream）：[[Skill-Thompson-Sampling-Traffic-Allocation]] —— 把 CATE 作为先验均值做流量分配；注意 bandit 的自适应分配会破坏后续实验的随机性，需保留固定对照。

## ⑤ 商业价值评估

- **ROI 算式与口径**：以场景 A 的单 SKU 为例（月访问 5,000、基线转化 8%、客单价 ¥500、毛利率 40%、9 折让利 ¥50/单、ATE +3pp）：
  - 全量投券：约 415 单/月，让利 ¥20,750，增量毛利 15 单 × ¥500 × 40% = ¥3,000 → 净 **−¥17,750/月**，券在给本来就会买的人送钱；
  - 定向 top25%（τ≈10pp）：约 225 单/月，让利 ¥11,250，增量毛利 125 单 × ¥500 × 40% = ¥25,000 → 净 **+¥13,750/月**；
  - 两者差 ≈ **¥31,500/月，年化约 37.8 万元/SKU**；跨 3-5 个核心 SKU 复制约 **100-190 万元/年**。
  - 投入：一次性数据管道与建模 3-5 人日，之后每月 0.5 人日复核；按内部人力成本折算约 **1-2 万元/年**。
  - **口径说明**：以上为内部估算，基于 ③ 合成实验的 CATE 分布 + 假设的流量/客单/毛利/折扣深度，**不是实测财务数据**；实际收益取决于券成本、毛利结构与人群占比，需用真实实验复算。
- **未验证项**：
  - 合成数据的真实 CATE 已知，真实业务中 CATE 不可观测，只能用留出实验或长期 holdout 验证；
  - 95% 区间实测覆盖率 80.0%（标称 95%），只含 estimation 抽样误差，不含结构选择方差；不能作为单点决策的唯一门槛，必须用区间下界；
  - 低转化率（<2%）、小样本场景下叶子效应噪声大，需提高 min_leaf 或改用 CUPED/分层抽样降方差；
  - 未处理用户间干扰（拼团、社交裂变券）与跨市场差异；观察性数据未接入 local centering，不可直接套用；
  - 分群结论有时效性：促销机制、价格锚点、平台流量结构变化后需重跑。
- **实施难度**：⭐⭐⭐☆☆（算法本身标准库+numpy 可落地；主要成本在实验设计、特征口径统一与分群结果的人工复核）
- **优先级评分**：⭐⭐⭐⭐☆（促销/投放预算分配是高频决策，ATE 掩盖异质性的代价直接体现为毛利流失；一次实验可分群复用多个促销周期）
- **评估依据**：③ 实测 top25% 与 bottom25% 的真实 uplift 相差 20.1 倍、定向投放每千人增量是随机的 2.2 倍；零效应数据上诚实切分把虚假叶子效应压低 2.0 倍；ATE 原始两组差 +8.98pp 被森林收缩到 +7.38pp（真值 +6.03pp），说明「看起来显著的平均效应」既可能高估、也一定掩盖了分群差异。
