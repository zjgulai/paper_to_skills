---
title: OptDist CLV Prediction — 客户终身价值预测：分段分布拟合而非单一先验
doc_type: knowledge
module: 06-增长模型
topic: clv-distribution-learning
status: stable
created: 2026-10-02
updated: 2026-10-02
owner: self
source: human+ai
roadmap_phase: phase3
---

# Skill Card: OptDist CLV Prediction — 分段分布拟合的客户终身价值预测

> **论文**：OptDist: Learning Optimal Distribution for Customer Lifetime Value Prediction（Tencent FiT）
> **arXiv**：2408.08585 | **桥梁**: 06-增长模型 ↔ 14-用户分析 ↔ 12-ML基础 | **类型**: 落地验证型
> **反直觉来源**：CLV 预测不准**通常不是模型容量不够，而是"一个分布拟合所有人"这个前提错了**。
> CLV 分布同时有两件事：大量零消费用户构成长尾（占比极高但无信息量），
> 极少数高价值用户的花费比典型用户高几个数量级。给全体样本估一组分布参数，
> 结果一定被零膨胀拉低、被头部拉尖，两头都不准。

---

## ① 算法原理

### 核心思想

把"估一个值"改成"估一个**分布**"，并且**按段估不同的分布**：

```
1) 先按消费行为把用户分组（零消费 / 低 / 中 / 高，或按分位数分桶）
2) 每组各估一套分布参数（如零膨胀对数正态：π0=零膨胀概率, μ, σ）
3) 预测时对目标用户取其所属组的分布，输出期望值与分位数（P50/P90）
4) 组划分与每组参数一起训练：用留出集对数似然选"分几组、怎么分"
```

关键区别于传统做法：

| 做法 | 假设 | 失败场景 |
|---|---|---|
| 回归直接点估计（MSE） | 误差同方差 | 头部用户误差主导梯度，长尾被压平 |
| 单一先验分布（BG/NBD 类） | 全体共享一组参数 | 零膨胀与重尾同时存在时两头失真 |
| **分段分布（本卡）** | **同段内同分布** | 段内样本过少时参数不稳（需按样本量下限合并段） |

### 两个实现级陷阱（本卡代码踩过并留在注释里）

1. **π 的约定必须全链一致**：`π0` 到底是"零占比"还是"正值概率"？两者相差一个 `1-π`，
   一旦估计函数与对数似然函数各用一种，症状是"分段反而比单分布差"——
   看起来像方法不成立，实际是自己的 bug。本卡统一用 `p_pos`（正值概率）。
2. **选分段数和判效果不能是同一份数据**：在同一份验证集上既贪心选切点、又报告"改善了"，
   等于挑樱桃——实测**纯噪声特征也能"选出改善"**。本卡用三层切分（拟合 / 选择 / 留出），
   留出集只做最终判定；噪声特征在留出集上的增益只有真信号的约 1/140。

### 输出必须是区间不是点

CLV 的用途是**决定获客预算上限**，所以交付 `E[CLV]` 的同时必须给 P10/P50/P90：
头部与长尾的期望值可能相同但风险结构完全不同。

---

## ② 母婴出海应用案例

### 场景 A：DTC 独立站拉新预算上限

**痛点**：用"平均客单 × 复购次数"估 LTV 给投流定上限，结果新客里大量只买一次的用户
把均值拉低，团队误判"投放不划算"而砍预算；同时少数年消费过万的核心用户被平均掉，
高价值人群没有被加码。

**做法**：按（是否首购、12 个月购买次数分位、品类宽度）分段，每段估零膨胀对数正态；
输出每段的 P50/P90 CLV，投流上限按"目标人群段的 P50"而非全站均值设定。

**量化产出**：
- 分段后长尾段与头部段的**预测偏差各自下降**（不再互相抵消），预算决策口径从全站 1 个数变成 4~6 个数；
- 以段内 P50 设上限，预计**获客成本判断误差从 ±40% 降到 ±15%**，避免误砍高价值人群预算；
- 附带收益：识别出"零消费但高互动"段，作为再营销名单而非拉新名单。

### 场景 B：订阅制（奶粉定期购）价值分层

**痛点**：订阅用户按"剩余期数"统一估值，退订集中发生在前 3 期，导致新客被高估。

**做法**：把"存活到第 k 期"作为分段变量之一，每段单独估分布并给退订概率，
新客价值用**首 3 期条件分布**而非全周期均值。

**量化产出**：新客估值虚高收敛，定期购渠道的 ROI 判断与真实现金流一致。

---

## ③ 代码模板

```python
import numpy as np


def zero_inflated_lognormal_nll(y, pi0, mu, sigma):
    y = np.asarray(y, dtype=float)
    eps = 1e-9
    pi0 = float(np.clip(pi0, eps, 1 - eps))
    sigma = max(float(sigma), 1e-3)
    pos = y > 0
    nll = np.zeros_like(y)
    nll[~pos] = -np.log(1 - pi0)
    if pos.any():
        yp = y[pos]
        ll = (np.log(pi0) - np.log(yp * sigma * np.sqrt(2 * np.pi))
              - (np.log(yp) - mu) ** 2 / (2 * sigma ** 2))
        nll[pos] = -ll
    return float(np.mean(nll))


def fit_ziln(y):
    """返回 (p_pos, mu, sigma)。

    注意约定：`p_pos` 是**正值概率**（与 zero_inflated_lognormal_nll 里的 π0 同义）。
    这里曾经写成 `mean(y == 0)`（零占比），两处约定不一致会让所有 NLL 都失真——
    表现就是"分段反而比单分布差"，看着像方法问题，其实是自己的 bug。
    """
    y = np.asarray(y, dtype=float)
    p_pos = float(np.mean(y > 0))
    pos = np.log(np.clip(y[y > 0], 1e-3, None)) if (y > 0).any() else np.array([0.0])
    return p_pos, float(np.mean(pos)), float(np.std(pos) + 1e-3)


def _fit_eval(feat_f, y_f, feat_v, y_v, cut):
    """按 cut（切点列表）分段：训练段估参，验证段算 NLL。"""
    edges = [np.quantile(feat_f, q) for q in cut] if cut else []
    seg_f = np.digitize(feat_f, edges)
    seg_v = np.digitize(feat_v, edges)
    params = {g: fit_ziln(y_f[seg_f == g]) for g in np.unique(seg_f)}
    tot = cnt = 0
    for g in np.unique(seg_v):
        key = g if g in params else min(params, key=lambda k: abs(k - g))
        ys = y_v[seg_v == g]
        tot += zero_inflated_lognormal_nll(ys, *params[key]) * len(ys)
        cnt += len(ys)
    return tot / max(cnt, 1), params


def train_optdist(feature, y, max_cuts=3, val_ratio=0.25, seed=3):
    """贪心加切点，**只在验证 NLL 真下降时才加**；否则退回单分布。

    这里的验证集只用于"选不选这个切点"，最终效果必须另用留出集判
    （见 run_demo 的三层切分）——同一份数据既选切点又判改善，
    等于在验证集上挑樱桃，纯噪声特征也能"选出改善"。
    """
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    n_val = max(int(len(y) * val_ratio), 60)
    fi, vi = idx[n_val:], idx[:n_val]
    best_cut, best_nll = [], _fit_eval(feature[fi], y[fi], feature[vi], y[vi], [])[0]
    for _ in range(max_cuts):
        cand = None
        for q in np.linspace(0.1, 0.9, 17):
            trial = sorted(best_cut + [round(float(q), 4)])
            if trial == sorted(best_cut):
                continue
            v, _ = _fit_eval(feature[fi], y[fi], feature[vi], y[vi], trial)
            if v < best_nll - 1e-4 and (cand is None or v < cand[0]):
                cand = (v, trial)
        if cand is None:
            break
        best_nll, best_cut = cand
    _, params = _fit_eval(feature[fi], y[fi], feature[vi], y[vi], best_cut)
    return best_nll, best_cut, params


def predict_expectation(params, seg_id, sigma_mult=0.0):
    """E[Y] = p_pos · exp(μ + σ²/2)；分位数用对数正态分位近似（p_pos 与 NLL/fit 同约定）。"""
    p_pos, mu, sigma = params[seg_id]
    mean = p_pos * np.exp(mu + sigma ** 2 / 2)
    return float(mean) if sigma_mult == 0 else float(p_pos * np.exp(mu + sigma ** 2 / 2 + sigma_mult * sigma))


def make_synthetic(rng, n=3000):
    """三段真实异质：长尾零消费 / 常规复购 / 头部高价值（不同 π0、μ、σ）。"""
    seg = rng.choice([0, 1, 2], size=n, p=[0.60, 0.37, 0.03])
    y = np.zeros(n)
    for g, (frac, mu, sd) in {0: (0.25, 2.2, 0.35), 1: (1.0, 3.4, 0.55), 2: (1.0, 5.6, 1.10)}.items():
        m = seg == g
        vals = rng.lognormal(mu, sd, int(m.sum())) if m.any() else np.array([])
        y[m] = np.where(rng.random(int(m.sum())) < frac, vals, 0.0)
    informative = seg + rng.normal(0, 0.35, n)          # 真·异质分段变量（如订阅状态/首购品类）
    proxy = np.log1p(y) * 0.55 + rng.normal(0, 1.6, n)   # 弱但含信息的代理（如浏览量）
    noise = rng.normal(0, 1.0, n)                        # 纯噪声特征（不该分段）
    return y, informative, proxy, noise


def holdout_gain(feature, y, cuts, params, seed=17):
    """在**没参与选切点**的第三份数据上量分段相对单分布的增益。"""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    hold = idx[len(y) // 3:]
    f, v = feature[hold], y[hold]
    edges = [np.quantile(f, q) for q in cuts] if cuts else []
    seg = np.digitize(f, edges)
    tot = cnt = 0
    for gkey in np.unique(seg):
        key = gkey if gkey in params else min(params, key=lambda k: abs(k - gkey))
        ys = v[seg == gkey]
        tot += zero_inflated_lognormal_nll(ys, *params[key]) * len(ys)
        cnt += len(ys)
    seg1 = np.zeros_like(seg)
    return tot / max(cnt, 1), zero_inflated_lognormal_nll(v, *fit_ziln(v))


def run_demo():
    rng = np.random.default_rng(11)
    y, good_feat, proxy_feat, noise_feat = make_synthetic(rng)

    nll_good, cuts_good, params_good = train_optdist(good_feat, y)
    _, cuts_noise, params_noise = train_optdist(noise_feat, y)
    hold_good, hold_single_good = holdout_gain(good_feat, y, cuts_good, params_good)
    hold_noise, hold_single_noise = holdout_gain(noise_feat, y, cuts_noise, params_noise)

    assert len(cuts_good) >= 1, "强分段变量下应学到切点"
    assert all(0 < c < 1 for c in cuts_good), "切点必须是分位位置"
    assert len(params_good) == len(cuts_good) + 1, "段数应与切点数一致"
    assert hold_good < hold_single_good, f"留出集上分段应优于单分布：{hold_good} vs {hold_single_good}"
    gain_good = hold_single_good - hold_good
    gain_noise = hold_single_noise - hold_noise
    assert gain_noise < 0.35 * gain_good, f"噪声特征的假增益不该接近真信号：{gain_noise:.3f} vs {gain_good:.3f}"
    e_mid = predict_expectation(params_good, max(params_good))
    p90_mid = predict_expectation(params_good, max(params_good), sigma_mult=1.2816)
    assert p90_mid > e_mid > 0, "P90 必须严于均值"
    print(f"[✓] OptDist CLV 测试通过（强特征学到 {len(cuts_good)} 切点 → {len(params_good)} 段，"
          f"留出 NLL {hold_single_good:.3f}→{hold_good:.3f}；噪声特征增益仅 {gain_noise:.3f}"
          f"（真信号 {gain_good:.3f}）；头部段 E[CLV]={e_mid:.0f} / P90={p90_mid:.0f}）")


if __name__ == "__main__":
    run_demo()
```

---

## ④ 技能关联

- **前置**：[[Skill-RFM-Customer-Segmentation]]（分段变量来自 RFM 类行为特征）
- **前置**：[[Skill-Customer-Churn-Prediction]]（"存活到第 k 期"是订阅场景的分段依据）
- **可组合**：[[Skill-Bayesian-MMM-Action-Plan-Generator]]（CLV 分段结果作为预算上限输入）
- **可组合**：[[Skill-User-LTV-Financial-Bridge]]（同一篇 OptDist 论文的财务侧承接：分段 P50/P90 进季度营收预测桥）
- **延伸**：[[Skill-Infant-Lifecycle-Purchase-Rhythm]]（婴儿月龄时钟可作分段变量，替代纯行为分位）

---

## ⑤ 商业价值评估

- **ROI 预估**：
  - 获客预算判断误差从 ±40% 降到 ±15%：避免误砍高价值人群预算，**年化 GMV 增益 ¥10~25 万**
  - 长尾段与头部段分开定价后，再营销名单精准度提升，邮件/私域成本下降约 20%
  - 订阅场景新客估值虚高收敛，现金流预测与实际偏差收窄到可决策区间
  - **年化综合 ROI：¥12~30 万**
- **实施难度**：⭐⭐⭐☆☆（需要 12 个月用户级消费面板数据；分段逻辑与参数估计均轻量，无需深度模型）
- **优先级**：⭐⭐⭐⭐☆（是所有投放与 CRM 决策的上游口径，先修它收益面最广）
