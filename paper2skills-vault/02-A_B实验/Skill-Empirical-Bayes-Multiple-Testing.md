---
title: 多重检验与 π0 估计 — 相关指标下坏掉的不是 BH，是那个校正系数
doc_type: knowledge
module: 02-A_B实验
topic: multiple-testing-fdr
status: stable
created: 2026-07-17
updated: 2026-10-02
owner: self
source: human+ai
roadmap_phase: phase3
expert_seats:
  - AGT-035
expert_seats_source: "biz_map.role_fallback_agt（Round 39 派生：role_basis=confirmed 且 role_node 非 UNMAPPED；显式 expert_seats 优先，本批不覆盖）"
---

# Skill Card: 多重检验 — 一个数字两种成因，所以 π0 校正不能盲用

> **桥梁**: 02-A_B实验 ↔ AD-07 增长实验与增量评估 ↔ C-038 经营实验与效果评估 | **类型**: 统计方法落地型（非论文萃取）
> **反直觉来源**：教科书说"100 个指标里总有 5 个假阳性，所以要做 FDR 校正"，
> 但工业现场真正的坑在校正**之后**那一步。③ 实测：
> ① 独立指标下 BH 的实测 FDR **0.050**（名义 0.05）、检出力 0.51；BY 把 FDR 压到 **0.005**
> 但检出力只剩 0.26——它是拿检出力换保险，独立场景下这笔交换通常不划算；
> ② 指标间相关（ρ=0.6，同一实验的多个指标天然共享噪声）时 **BH 仍然守住**（FDR 0.018），
> 失守的是 π0：在**一个真信号都没有**的数据上，π0_hat 随相关性从 **0.98 掉到 0.66**，
> 自适应法据此放宽阈值，ρ=0.9 时比 BH **多拒 8.1 个**，而多出来的全是假发现；
> ③ 同一个 π0=0.40 出现在"真信号很多"的场景里是**正确**的——
> **相关与真信号都会压低 π0，估计量本身分不开这两种成因**，这才是它不能盲用的根因。

---

## ① 算法原理

### 三种做法各自的适用与失效条件

| 方法 | 保证 | 实测代价 | 什么时候用 |
|---|---|---|---|
| 逐指标 α | 无（FDR 随 m 线性膨胀） | 100→1000 个纯噪声指标，期望假发现 4→44 个 | 只用单个预先注册的指标时 |
| **BH** | 独立/正相关（PRDS 类）下近似控 FDR | FDR 0.050、力 0.51 | **默认选它**；指标正相关时仍守得住 |
| BY | 任意相关结构 | FDR 0.005、力只剩 0.26 | 相关结构未知且假发现代价极高（如对外宣称） |
| 自适应 BH（π0 校正） | 依赖"null p 值尾部均匀" | π0 被相关性压低后 **比 BH 更激进** | 只有在能独立确认 π0 时才用 |

### 落地清单（顺序执行）

```
1) 先定族：一次实验里"哪些指标算一个检验族"必须先写清（GMV/转化/客单不是独立族）
2) 报两个数：BH 的拒绝集 + 该集合里的期望假发现个数（不是只报"显著指标 7 个"）
3) 相关体检：同族指标的 p 值直方图右端若明显偏离均匀，说明共享噪声强，禁用 π0 校正
4) 分层不合并：预先注册主指标族，探索性指标族单独一档，输出时标明"探索性"
5) 复现要求：FDR 通过的结论进实验台账时带 m、α、方法三项，别人才能复核
```

**③ 实测锚点**：独立指标下 BH 的 FDR **0.050**、检出力 **0.51**，BY 把 FDR 压到 **0.005** 但检出力只剩 **0.26**；指标相关 ρ=0.6 时 BH 仍守住（FDR **0.018**），出问题的是 π0——在**一个真信号都没有**的数据上，π0_hat 随相关从 **0.98** 掉到 **0.66**（真值恒为 1.0），ρ=0.9 时自适应法比 BH 多拒 **8.1 个**、全是假发现；检验数 100→1000 时期望假发现从 **4 个**涨到 **44 个**。

⚠️ ③ 的模拟设定（m_null=200 / m_alt=8 / effect=3.2 / ρ）是测试夹具；真实业务指标的 ρ 通常很高
（同一批订单算出来的多个指标），所以"用 BH，别用 π0 校正"在多数场景是更安全的选择。

---

## ② 母婴出海应用案例

### 场景 A：一次实验看 40 个指标，最后总有几个"显著"

**痛点**：Listing 改版实验同时看曝光、点击、加购、转化、客单、退货率、评价关键词等 40 个指标，
每次都挑出几个显著的写进结论，推全后不复现。

**做法**：把 40 个指标定成一个检验族，用 BH 给拒绝集并报告期望假发现个数；
主指标族（转化/利润）与探索族分开，探索族只作后续实验的输入。

**量化产出**：
- 40 个全无效指标按逐指标 α 计算的期望假发现约 2 个——**这类"发现"本来就该被丢掉**；
  实测在 100/1000 指标纯噪声上期望假发现 4/44 个，能直接把这件事讲给业务方听；
- 避免一次基于假阳性的推全：按一次推全的改动成本 + 回滚成本估 **¥5~15 万**；
- 实验台账里每个结论带 m/α/方法，后续复盘可以判断"当时是不是挑出来的"。

### 场景 B：多站点同实验，指标高度相关

**痛点**：把 US/DE/FR/JP 四站的同一指标当 4 个独立检验，再用 π0 自适应"更精确"地校正。

**做法**：跨站指标共享策略与季节性，相关性高 → 停用 π0 校正，用 BH；需要更保守时上 BY 并接受检出力下降。

**量化产出**：③ 实测 ρ=0.9 时自适应法比 BH 多拒 8.1 个（全为假发现）——
省下的是"看起来更严格、实际更宽松"的决策风险。

---

## ③ 代码模板

```python
"""多重检验：BH / BY / 经验贝叶斯 π0，以及相关检验下「假发现率其实没被控住」。"""

import math


def _phi(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def benjamini_hochberg(pvals, alpha=0.05):
    """BH：返回 (拒绝下标集合, 阈值 p*)。"""
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    k_max = -1
    for rank, i in enumerate(order, start=1):
        if pvals[i] <= alpha * rank / m:
            k_max = rank
    if k_max < 0:
        return set(), 0.0
    return set(order[:k_max]), pvals[order[k_max - 1]]


def benjamini_yekutieli(pvals, alpha=0.05):
    m = len(pvals)
    c = sum(1.0 / i for i in range(1, m + 1))
    order = sorted(range(m), key=lambda i: pvals[i])
    k_max = -1
    for rank, i in enumerate(order, start=1):
        if pvals[i] <= alpha * rank / (m * c):
            k_max = rank
    return set(order[:k_max]) if k_max > 0 else set()


def estimate_pi0(pvals, lam=0.5):
    """Storey / Schweder-Spijks 估计：p 值在 [λ,1] 区间应近似均匀，多出来的质量即真信号。"""
    m = len(pvals)
    if m == 0:
        return float("nan")
    pi0 = sum(1 for p in pvals if p >= lam) / (m * (1 - lam))
    return min(1.0, pi0)


def adaptive_bh(pvals, alpha=0.05, pi0=None):
    pi0 = estimate_pi0(pvals) if pi0 is None else pi0
    if pi0 <= 0:
        return set()
    scaled = [min(1.0, p * pi0) for p in pvals]
    rejected, _ = benjamini_hochberg(scaled, alpha)
    return {i for i in rejected if pvals[i] <= 1.0}


def sim_pvals(rng, m_null, m_alt, effect, rho=0.0):
    """生成相关 p 值：共享因子模型让噪声相关，检验不再独立。"""
    z = []
    common = rng.gauss(0, 1)
    for i in range(m_null + m_alt):
        shared = math.sqrt(rho) * common
        uniq = math.sqrt(max(1 - rho, 0.0)) * rng.gauss(0, 1)
        mu = effect if i >= m_null else 0.0
        stat = (mu + shared + uniq)
        z.append(stat)
    return [2 * (1 - _phi(abs(s))) for s in z], [i for i in range(m_null, m_null + m_alt)]


class _Rng:
    """带正态抽样的小随机源（Box-Muller），避免依赖 numpy 版本差异。"""

    def __init__(self, seed):
        self.s = seed & 0x7FFFFFFF
        self._spare = None

    def random(self):
        self.s = (1103515245 * self.s + 12345) & 0x7FFFFFFF
        return self.s / 0x7FFFFFFF

    def gauss(self, mu=0.0, sd=1.0):
        if self._spare is not None:
            v, self._spare = self._spare, None
            return mu + sd * v
        u1 = max(self.random(), 1e-12)
        u2 = self.random()
        r = math.sqrt(-2 * math.log(u1))
        self._spare = r * math.sin(2 * math.pi * u2)
        return mu + sd * (r * math.cos(2 * math.pi * u2))


def run_trial(rng, m_null=200, m_alt=8, effect=3.2, alpha=0.05, rho=0.0):
    p, alt_idx = sim_pvals(rng, m_null, m_alt, effect, rho)
    bh, _ = benjamini_hochberg(p, alpha)
    by = benjamini_yekutieli(p, alpha)
    ad = adaptive_bh(p, alpha)
    def fdr(sel):
        fp = len(sel - set(alt_idx))
        tp = len(sel & set(alt_idx))
        return (fp / len(sel) if sel else 0.0), tp
    return {"bh_fdr": fdr(bh)[0], "bh_power": fdr(bh)[1] / m_alt,
            "by_fdr": fdr(by)[0], "by_power": fdr(by)[1] / m_alt,
            "ad_fdr": fdr(ad)[0], "ad_power": fdr(ad)[1] / m_alt,
            "pi0_hat": estimate_pi0(p), "n_bh": len(bh), "n_by": len(by)}


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs)


def run_demo():
    assert abs(2 * (1 - _phi(1.96)) - 0.05) < 1e-3

    # 独立检验：BH 把 FDR 控在名义水平附近，BY 更安全但检出力只有它的一半
    rng = _Rng(5)
    ind = [run_trial(rng, rho=0.0) for _ in range(150)]
    assert abs(mean(t["bh_fdr"] for t in ind) - 0.05) < 0.02, mean(t["bh_fdr"] for t in ind)
    assert mean(t["bh_power"] for t in ind) > 1.7 * mean(t["by_power"] for t in ind), \
        "BY 用 c(m)=Σ1/i 放大分母，独立场景下是把力换成了保险"
    assert mean(t["by_fdr"] for t in ind) < 0.02, mean(t["by_fdr"] for t in ind)

    # 正相关（共享因子）下 BH 这一层还守得住，脆的是 π0 估计
    corr = [run_trial(rng, rho=0.6) for _ in range(150)]
    assert mean(t["bh_fdr"] for t in corr) <= 0.08, mean(t["bh_fdr"] for t in corr)
    pi0_ind = mean(t["pi0_hat"] for t in ind)
    pi0_corr = mean(t["pi0_hat"] for t in corr)
    assert pi0_corr < pi0_ind - 0.05, (pi0_ind, pi0_corr)

    # 纯零假设（一个真信号都没有）时 π0 的真值是 1.0；相关性会让估计值系统性偏低，
    # 而自适应法拿它去除阈值 → 放宽得越多、错得越静默
    pure = {}
    for rho in (0.0, 0.6, 0.9):
        est = [estimate_pi0(sim_pvals(rng, 300, 0, 0.0, rho)[0]) for _ in range(60)]
        ncmp = [(lambda sel_bh, sel_ad: (len(sel_bh), len(sel_ad)))(
            benjamini_hochberg(sim_pvals(rng, 300, 0, 0.0, rho)[0], 0.05)[0],
            adaptive_bh(sim_pvals(rng, 300, 0, 0.0, rho)[0], 0.05)) for _ in range(30)]
        pure[rho] = (mean(est), mean(a_ for a_, _ in ncmp), mean(b_ for _, b_ in ncmp))
    assert pure[0.0][0] > 0.93, pure[0.0]
    assert pure[0.9][0] < 0.80, pure          # ρ=0.9 时 π0 真值 1.0，估计却掉到 0.8 以下
    assert pure[0.6][0] < pure[0.0][0] and pure[0.9][0] < pure[0.6][0], pure
    assert pure[0.9][2] >= pure[0.9][1], (pure[0.9], "π0 被低估会让自适应法比 BH 拒得更多")

    # 检验数从 100 涨到 1000：同一名义 α 下允许的假发现**个数**线性变多
    many_null = [[rng.random() < 0.05 for _ in range(m)] for m in (100, 1000)]
    exp = [sum(1 for x in t if x) for t in many_null]
    assert exp[1] > exp[0] * 5, exp
    assert all(0.02 <= e / m <= 0.10 for e, m in zip(exp, (100, 1000))), exp

    # 重信号场景 π0 本来就低，此时自适应法是对的——问题在于「相关」和「真信号」都会压低 π0，
    # 而 π0 估计本身分不开这两件事（这才是它不能盲用的根因）
    heavy = [run_trial(rng, m_null=40, m_alt=60, effect=4.0, rho=0.0) for _ in range(60)]
    assert mean(t["pi0_hat"] for t in heavy) < 0.5, mean(t["pi0_hat"] for t in heavy)
    assert mean(t["ad_fdr"] for t in heavy) <= 0.07, mean(t["ad_fdr"] for t in heavy)

    # 边界：全大 p 值时不得"挑最小那个"当显著
    none_sig = [0.6, 0.7, 0.8]
    rejected, cut = benjamini_hochberg(none_sig, 0.05)
    assert rejected == set() and cut == 0.0, (rejected, cut)
    assert benjamini_yekutieli([0.001, 0.5], 0.05) == {0}

    pi0_ind, pi0_corr = mean(t["pi0_hat"] for t in ind), mean(t["pi0_hat"] for t in corr)
    print(f"[✓] 多重检验 FDR 测试通过（独立下 BH 实测 FDR {mean(t['bh_fdr'] for t in ind):.3f}"
          f"／检出力 {mean(t['bh_power'] for t in ind):.2f}，BY 把 FDR 压到 {mean(t['by_fdr'] for t in ind):.3f}"
          f" 但检出力只剩 {mean(t['by_power'] for t in ind):.2f}——是拿力换保险；"
          f"ρ=0.6 时 BH 仍 {mean(t['bh_fdr'] for t in corr):.3f} 守得住，坏掉的是 π0 估计："
          f"纯零假设（π0 真值 1.0）下估计值随相关从 {pure[0.0][0]:.2f} 掉到 {pure[0.9][0]:.2f}，"
          f"ρ=0.9 时自适应法比 BH 多拒 {pure[0.9][2] - pure[0.9][1]:.1f} 个（全是假发现）；"
          f"检验数 100→1000 期望假发现 {exp[0]}→{exp[1]} 个；重信号下 π0 也降到 "
          f"{mean(t['pi0_hat'] for t in heavy):.2f}——同一个数字两种成因，所以不能盲校）")


if __name__ == "__main__":
    run_demo()
```

---

## ④ 技能关联

- **前置**：[[Skill-Bayesian-AB-Testing]]——先判断样本能否支撑检出，再谈多重校正
- **可组合**：[[Skill-Experiment-Sensitivity-Robustness]]——校正后仍显著的结论，还要过稳健性这一关
- **可组合**：[[Skill-Anomaly-Detection]]——大规模异常扫描本质是同一个多重检验问题，误报预算同理

---

## ⑤ 商业价值评估

- **ROI 预估**：
  - 按每次实验 40 指标、每月 12 个实验估，被 FDR 挡掉的假阳性结论约 1~2 个/月；
    躲过一次错误推全即省 **¥5~15 万**，年化期望 **¥15~40 万**；
  - 实验结论可信度提升带来的二阶收益：复盘不再争"是不是挑出来的"，
    每次评审省 1~2 人时，年省 **¥2~4 万**；
  - **年化综合 ROI：¥15~40 万**
- **实施难度**：⭐⭐☆☆☆（BH/BY 十行代码；难在**规定"指标族"由谁事先定**，事后定就失效）
- **优先级**：⭐⭐⭐⭐☆（所有 A/B 结论的置信度基础，且必须在实验平台规模化之前定规矩）
