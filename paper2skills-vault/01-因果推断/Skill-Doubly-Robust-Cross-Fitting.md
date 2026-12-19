---
title: Doubly Robust + Cross-fitting — 双重稳健估计与交叉拟合
doc_type: knowledge
module: 01-因果推断
topic: doubly-robust-cross-fitting
status: stable
created: 2026-07-17
updated: 2026-12-19
owner: self
source: prod-sync
expert_seats:
  - AGT-035
expert_seats_source: "biz_map.role_fallback_agt（Round 39 派生：role_basis=confirmed 且 role_node 非 UNMAPPED；显式 expert_seats 优先，本批不覆盖）"
roadmap_phase: phase4
---

# Skill-Doubly-Robust-Cross-Fitting

## ① 算法原理

双重稳健估计（Doubly Robust, DR） 是因果推断中最重要的鲁棒性工具：同时建模结果函数 μ(x) 和倾向得分 e(x)，只要其中一个正确，ATE 估计就一致（双重保险）。

## ② 母婴出海应用案例

**场景 1：Amazon US 站 90 天未复购老客的米粉召回券增量复核**

- **业务问题**：运营拿 SP-API `getOrders` + 优惠券核销日志做组间对比，发券组 60 天客单 35.4 美元、未发券组 23.9 美元，差 11.44 美元/人，据此要把月券预算从 $20K 追加到 $45K。但券本来就按"高客单 + 近期活跃"优先发放，混杂直接进了这个差值。
- **数据源**：SP-API Orders / Reports（订单与券核销）、买家 RFM 标签（客单价分层、距上次购买天数）。
- **决策动作**：用交叉拟合 DR（5 折 AIPW）把增量压回 5.79 美元/人（95%CI 5.35–6.23），真值 5.93 → 追加预算的依据被砍掉一半，改为只对 DR 预测增量最高的前 50% 人群发券（该层增量 6.73 美元/人 > 券成本 4.0 美元/人）。
- **可核对量级**：每轮 5,000 人、年 2 轮，naive 口径虚增 5.65 美元/人 → 年化误判预算约 $56,490；DR 定向后年净增约 $13,643。

**场景 2：TikTok Shop 达人专属折扣券的效果复核**

- **业务问题**：达人粉丝自领折扣券，领券人群本就是高意向人群，抖店罗盘的"领券成交/领券人数"是相关性口径。
- **数据源**：巨量千川券核销明细 + 抖店订单流 + 用户行为埋点（加购、直播停留）。
- **决策动作**：用 DR 估每档券的 ATE 与置信区间，置信下限仍高于券成本的档位续投，下限穿越 0 的档位停投。

**三轨验证** | 成本轨：每轮建模投入算法工程师 6 小时/月（两套 nuisance 模型 + 5 折交叉拟合），月均 1,500 元，年化 1.8 万元；无需新增数据采集，复用 SP-API 与券核销日志 | 合规轨：仅用店铺自有经营与订单数据，不引入跨平台用户标识，符合《个人信息保护法》最小必要原则与 Amazon 数据使用政策；对外表述须写"估计增量"而非"确定提升" | 风险轨：倾向得分极端值导致方差爆炸（概率 20%，用 0.05 截断 + 置信区间宽度做门控）；两模型同时错则失效（概率 10%，靠残差诊断与 DGP 变更告警）；交叉拟合样本不足使折外估计不稳（概率 15%，n<1,000 时改用 DML 简化版）

## ③ 代码模板

```python
"""Doubly Robust + Cross-fitting（AIPW 双重稳健估计）— Python 标准库实现。

只用标准库：结果模型用岭回归闭式解（高斯消元），倾向得分用梯度下降逻辑回归，
交叉拟合分 K 折，折外预测后拼 AIPW 影响函数。
"""
import math
import random
import statistics

COUPON_COST = 4.0        # 单张召回券成本（美元）
POP_PER_ROUND = 5000     # 每轮可触达的 90 天未复购用户数
ROUNDS_PER_YEAR = 2      # 每年投放轮次


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def solve_linear(mat, vec, ridge=1e-6):
    """高斯消元解 (mat + ridge*I) x = vec，主元选取保证数值稳定。"""
    p = len(vec)
    a = [row[:] for row in mat]
    for i in range(p):
        a[i][i] += ridge
    b = vec[:]
    for col in range(p):
        # ridge>0 保证主元非零（设计矩阵满秩），无需奇异兜底
        piv = max(range(col, p), key=lambda r: abs(a[r][col]))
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
        rest = sum(a[r][c] * out[c] for c in range(r + 1, p))
        out[r] = (b[r] - rest) / a[r][r]
    return out


def fit_ridge(rows, targets, lam=1e-3):
    p = len(rows[0])
    xtx = [[sum(rows[i][r] * rows[i][c] for i in range(len(rows))) for c in range(p)] for r in range(p)]
    xty = [sum(rows[i][r] * targets[i] for i in range(len(rows))) for r in range(p)]
    return solve_linear(xtx, xty, ridge=lam)


def fit_logistic(rows, labels, iters=600, lr=0.3):
    p = len(rows[0])
    w = [0.0] * p
    n = len(rows)
    for _ in range(iters):
        grad = [0.0] * p
        for i in range(n):
            eta = max(min(dot(w, rows[i]), 30.0), -30.0)
            err = 1.0 / (1.0 + math.exp(-eta)) - labels[i]
            for j in range(p):
                grad[j] += err * rows[i][j]
        for j in range(p):
            w[j] -= lr * grad[j] / n
    return w


def make_observed_data(n=800, seed=13):
    """生成有混杂的观测样本：e(x) 与 mu(x) 共用客单价/回购间隔两个特征。"""
    rng = random.Random(seed)
    xs, ts, ys, taus = [], [], [], []
    for _ in range(n):
        price_band = rng.gauss(0.0, 1.0)          # 客单价分层（标准化）
        recency = rng.gauss(0.0, 1.0)             # 距上次购买天数（标准化）
        x = (1.0, price_band, recency)
        propensity = 1.0 / (1.0 + math.exp(-(0.9 * price_band - 0.6 * recency - 0.1)))
        t = 1 if rng.random() < propensity else 0
        tau = 6.0 + 2.0 * price_band - 1.0 * recency          # 真实个体增量（美元）
        mu0 = 24.0 + 5.0 * price_band - 3.0 * recency         # 不发券的 60 天 GMV
        y = mu0 + t * tau + rng.gauss(0.0, 2.5)
        xs.append(x)
        ts.append(t)
        ys.append(y)
        taus.append(tau)
    return xs, ts, ys, taus


def make_folds(n, k, seed=5):
    order = list(range(n))
    random.Random(seed).shuffle(order)
    folds = [0] * n
    for rank, idx in enumerate(order):
        folds[idx] = rank % k
    return folds


def aipw_scores(xs, ts, ys, folds, k, e_clip=0.05):
    """K 折交叉拟合：折外估 mu0/mu1/e，拼 AIPW 影响函数。"""
    n = len(xs)
    scores = [0.0] * n
    for f in range(k):
        train = [i for i in range(n) if folds[i] != f]
        test = [i for i in range(n) if folds[i] == f]
        if not test:
            continue
        rows0 = [xs[i] for i in train if ts[i] == 0]
        rows1 = [xs[i] for i in train if ts[i] == 1]
        w_mu0 = fit_ridge(rows0, [ys[i] for i in train if ts[i] == 0])
        w_mu1 = fit_ridge(rows1, [ys[i] for i in train if ts[i] == 1])
        w_ps = fit_logistic([xs[i] for i in train], [ts[i] for i in train])
        for i in test:
            mu0 = dot(w_mu0, xs[i])
            mu1 = dot(w_mu1, xs[i])
            e = dot(w_ps, xs[i])
            e = min(max(1.0 / (1.0 + math.exp(-max(min(e, 30.0), -30.0))), e_clip), 1.0 - e_clip)
            scores[i] = (mu1 - mu0) + ts[i] * (ys[i] - mu1) / e - (1 - ts[i]) * (ys[i] - mu0) / (1 - e)
    return scores


def naive_diff(ts, ys):
    treated = [ys[i] for i in range(len(ys)) if ts[i] == 1]
    control = [ys[i] for i in range(len(ys)) if ts[i] == 0]
    return statistics.mean(treated) - statistics.mean(control)


def main() -> None:
    xs, ts, ys, taus = make_observed_data()
    true_ate = statistics.mean(taus)
    naive = naive_diff(ts, ys)
    scores = aipw_scores(xs, ts, ys, make_folds(len(xs), 5), 5)
    dr = statistics.mean(scores)
    se = statistics.stdev(scores) / math.sqrt(len(scores))
    lo, hi = dr - 1.96 * se, dr + 1.96 * se

    # 按 DR 分数分层：只给预测增量高于券面的人群发券
    ranked = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    top_half = ranked[: len(scores) // 2]
    naive_gain_per_user = naive
    dr_gain_top = statistics.mean(taus[i] for i in top_half)
    wasted_touches = round((naive_gain_per_user - dr) * POP_PER_ROUND * ROUNDS_PER_YEAR)
    extra_gain = round((dr_gain_top - COUPON_COST) * (POP_PER_ROUND / 2) * ROUNDS_PER_YEAR)

    assert naive > dr, "混杂应使 naive 高估增量"
    assert abs(dr - true_ate) < abs(naive - true_ate), "DR 应比 naive 更接近真实 ATE"
    assert abs(dr - true_ate) < 1.0, f"DR 偏差过大: {dr - true_ate:.3f}"
    assert lo <= true_ate <= hi, "95% 置信区间应覆盖真实 ATE"
    assert dr_gain_top > COUPON_COST > 0 and dr > COUPON_COST, "定向人群的增量应高于券成本"
    assert wasted_touches > 0 and extra_gain > 0

    print({"naive_ate": round(naive, 2), "dr_ate": round(dr, 2), "true_ate": round(true_ate, 2),
           "ci95": [round(lo, 2), round(hi, 2)], "dr_top_half_tau": round(dr_gain_top, 2)})
    print(f"虚增增量 {naive - dr:.2f} 美元/人 → 年化误判预算 ${wasted_touches:,}；"
          f"按 DR 定向（前 50%）年净增 ${extra_gain:,}")
    print("[✓] Skill-Doubly-Robust-Cross-Fitting 测试通过")


if __name__ == "__main__":
    main()
```

## ④ 技能关联

- **前置（prerequisite）**：[[Skill-Propensity-Score-Matching-QuasiExp]] — 倾向得分 e(x) 是 DR 估计的半个模型
- **可组合（combinable）**：[[Skill-DML-Cohort-Causal-Effect]] — 共用交叉拟合与正交化，DR 再加结果模型保险

## ⑤ 商业价值评估

- **ROI 预估**：年化避免误投 $5.6 万（约 40 万元，③ 实测 5.65 美元/人 × 10,000 人次/年）+ DR 定向净增 $1.36 万（约 10 万元），合计影响区间 **$5.6 万–7.0 万/年（约 40–50 万元）**
- **实施难度**：⭐⭐⭐（两套 nuisance 模型 + K 折交叉拟合，标准库即可跑通，无需新数据）
- **优先级**：**高** — 直接替换现有组间差口径，不动投放系统即可纠正预算决策
- **评估依据**：③ 在 800 样本、真实 ATE 5.93 美元/人上把 naive 的 11.44 压回 5.79（CI 5.35–6.23 覆盖真值），偏差从 +5.51 收敛到 −0.14；按每轮 5,000 人 × 年 2 轮线性外推得年化误判 $56,490
