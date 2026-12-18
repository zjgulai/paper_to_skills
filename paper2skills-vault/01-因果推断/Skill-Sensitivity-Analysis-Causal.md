---
title: 敏感性分析（Rosenbaum 界）— 因果结论能被多强的隐藏偏倚推翻
doc_type: knowledge
module: 01-因果推断
topic: sensitivity-analysis-causal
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

# Skill Card: 敏感性分析（Rosenbaum 界）— 因果结论能被多强的隐藏偏倚推翻

> **依据**：本文为方法口径（Rosenbaum 敏感性分析 / Wilcoxon 符号秩界），不引用具体文献号；全部数值由本卡 ③ 在合成匹配对上实跑得到，并与 scipy 精确符号秩检验逐位对账。
> **桥梁**: 01-因果推断 ↔ AD-07 效果评估 | **类型**: 业务规则型（非论文萃取）
> **反直觉来源**：敏感性分析给的不是「效应有多大」，而是「结论能被多强的偏倚推翻」。而且同一个 Γ 格子，**结论显著时它是「能信任到哪一步」，结论不显著时它是「多弱的偏倚就能凭空造出显著」**——两件事方向相反，不能只实现显著那一支。
> **③ 实测**：n=20 匹配对、α=0.05。正效应分支 T_obs=182、Γ=1 时上界 p=0.001356（= scipy 精确符号秩 p），临界 `Γ*=2.078` 翻成不显著（Γ=2.077 仍显著）；真无效应分支 Γ=1 时 p=0.378083，`Γ_rev=1.985` 时下界 p 从 0.050015 跌到 0.049916；Γ=2 的 p 值区间 = [0.000007, 0.043495]。

## ① 算法原理

**未测量混淆（hidden confounding）是因果推断的核心威胁。** 即使控制了全部可观测协变量，仍可能有遗漏变量同时影响处理分配与结果。Rosenbaum 敏感性分析（Rosenbaum 2002）不去假装这个威胁不存在，而是把它参数化成一个可计算的量并反问：**「需要多强的未测量混淆，才能推翻我现在的因果结论？」**

**Γ 的含义是「同一匹配对内两个个体处理几率之比的上界」。** 在匹配对设计里，若配对内的处理分配真的随机（配对内可忽略），那么对任意一对，谁是处理组、谁是对照组的几率相等。Rosenbaum 允许这个几率被隐藏偏倚扭曲，但限定扭曲幅度：一对中两人接受处理的几率比不超过 Γ（Γ ≥ 1）。**Γ = 1 即无未测量混淆**，此时分析必须严格退回原始检验；Γ = 2 表示「某人被处理的几率可能是另一人的两倍」仍不足以推翻结论；Γ 越大，允许的偏倚越强，结论可被信任的程度越低。

**Wilcoxon 符号秩界的口径。** 对 n 个匹配对取组间差 d_i，只保留 d_i ≠ 0 的对，按 |d_i| 升序记秩 q_i，检验统计量 T = Σ_{d_i>0} q_i（正号对的秩和）。配对内随机化下每对贡献正号的概率恰为 1/2，于是 T 是权为 q_i 的 Bernoulli(1/2) 之和——这正是原始符号秩检验的分布。引入 Γ 后，在「最大偏倚」方向每对贡献正号的概率可达 p⁺ = Γ/(1+Γ)，在「反向极端」降至 p⁻ = 1/(1+Γ)。把这些独立概率做**精确卷积（Poisson-binomial）**即可得到 T 在两条极端分配下的完整分布，并读出 **p 值的上界 P⁺ = P_Γ(T ≥ T_obs) 与下界 P⁻**。上界是「在偏倚不超过 Γ 的前提下结论能坏到什么程度」的严格保证；P⁺ 随 Γ 单调不减，因此必然存在一个临界 `Γ*`，跨过它结论就翻面。

**③ 实测（n=20 匹配对、α=0.05）。** 确有正效应的分支：T_obs=182、秩和上限 210，Γ=1 时 P⁺=P⁻=**0.001356**，与 scipy 精确符号秩检验逐位相同（0.001356），判定「显著」。把 Γ 推大，上界单调上升，到 `Γ*=2.078` 首次越过 0.05——Γ=2.077 仍显著、Γ=2.078 翻成不显著，即该结论只能承受到约两倍的隐藏偏倚。真无效应那一支则**意义相反**：Γ=1 时 P⁺=0.378083（不显著，没有正结论可推翻），此时要算的是「多大偏倚能凭空造出显著」，实测 `Γ_rev=1.985` 时下界 p 从 Γ=1.984 的 0.050015 跌到 0.049916，即约 1.99 倍的偏倚就足以把一个纯噪声结果伪装成显著。Γ=2 的 p 值区间 [0.000007, 0.043495] 也点明了界的性质：**当区间横跨 0.05 时，结论取决于你愿意相信多少偏倚，而不是数据本身。**

## ② 母婴出海应用案例

### 场景 A：详情页改版上线效果评估（匹配对，结论显著）

**痛点**：某婴儿推车的详情页改版在一个子类目灰度上线，运营想评估「改版是否提升了加购率」，但改版组的入选不是随机的——系统优先挑给了评分更高、上架更久的 SKU。用倾向得分按价格段、评分、上架月龄匹配出 20 对可比 SKU，得到显著的正向差异（p≈0.0014），但「是否被选中」还受未被记录的因素影响（负责该 SKU 的供应链经理更积极、主图素材更好），配对内可忽略性站不住，谁也不敢直接按这个效应放量。

**做法与数据要求**：只需 20 对的组间差（每对两个可比 SKU 的加购率差），不看任何协变量。以 Γ=1 复核是否复现原始显著性，再逐步加大 Γ 找临界值。**量化产出**：实测 T_obs=182、Γ=1 上界 p=0.001356，`Γ*=2.078` 才翻面——业务上「未记录因素让改版 SKU 被选中的几率超过可比 SKU 的 2.08 倍」是极难辩护的，因此结论稳健，可放量；若 `Γ*` 落在 1.1~1.3 这种「随手就能想到一个混杂」的量级，则应退回做随机分流实验。

### 场景 B：大促后「会员专享券是否提升复购」复盘（匹配对，结论不显著）

**痛点**：大促后复盘「会员专享券是否真的拉动了复购」。用券与未用券的用户本就不同（高活跃、高客单更可能领券），存在强烈自选择。按用户画像匹配 20 对后，复购率差异不显著（p≈0.378）。此时若照搬场景 A 的读法就会得出「无效应、券没用」——但**不显著的结果做敏感性分析，问的是反过来的问题**。

**做法与数据要求**：同样只输入 20 对差，但要读**下界**：Γ=1 时 p=0.378083（没有正结论可推翻），逐步加大 Γ 看**下界何时跌破 α**。**量化产出**：实测 `Γ_rev=1.985`——还没到 2 倍偏倚，纯噪声就能被包装成显著。结论不是「券无效」，而是「**这个观测设计根本没能力判断券是否有效**」，正确处置是改做带 holdout 的随机实验，而不是把不显著当成「证明无效」写进复盘。

## ③ 代码模板

```python
# Skill-Sensitivity-Analysis-Causal — Rosenbaum 敏感性分析（Wilcoxon 符号秩界）业务规则型演示
# 只用标准库 + numpy + scipy；确定性（default_rng(42)）；无 hash(str)
import numpy as np
from scipy.stats import rankdata, wilcoxon

ALPHA = 0.05


def signed_rank_pmf(ranks, p):
    # T = sum_i s_i * ranks[i]，s_i ~ Bernoulli(p) 独立；精确卷积（Poisson-binomial）
    total = int(round(float(np.sum(ranks))))
    pmf = np.zeros(total + 1)
    pmf[0] = 1.0
    for w in ranks:
        w = int(round(float(w)))
        new = (1.0 - p) * pmf
        new[w:] += p * pmf[:total + 1 - w]
        pmf = new
    return pmf


def bounds_pvalues(diffs, gamma):
    # 返回 (上界 p, 下界 p, 观测统计量 T, 秩和上限)
    d = np.asarray(diffs, dtype=float)
    nz = d[d != 0.0]
    ranks = rankdata(np.abs(nz))
    t_obs = int(round(float(np.sum(ranks[nz > 0]))))
    p_hi = gamma / (1.0 + gamma)   # 最大偏倚下每对贡献正号的概率上限
    p_lo = 1.0 / (1.0 + gamma)     # 反向极端的概率下限
    up = float(signed_rank_pmf(ranks, p_hi)[t_obs:].sum())
    low = float(signed_rank_pmf(ranks, p_lo)[t_obs:].sum())
    return up, low, t_obs, int(round(float(np.sum(ranks))))


def verdict(p):
    return '显著' if p < ALPHA else '不显著'


def main():
    rng = np.random.default_rng(42)
    n = 20
    d_sig = rng.normal(0.80, 1.0, n)    # 分支 1：真有正效应，Γ=1 应显著
    d_null = rng.normal(0.00, 1.0, n)   # 分支 2：真无效应，Γ=1 应不显著

    grid = np.round(np.arange(1.0, 6.0001, 0.001), 4)

    print('== 分支 1：确有正效应的匹配对 ==')
    up, low, t_obs, tmax = bounds_pvalues(d_sig, 1.0)
    std_p = float(wilcoxon(d_sig, alternative='greater', method='exact').pvalue)
    print('n=%d  T_obs=%d  秩和上限=%d  Γ=1 上界 p=%.6f  下界 p=%.6f' % (n, t_obs, tmax, up, low))
    print('scipy 精确符号秩 p（Γ=1 对照）= %.6f' % std_p)

    up_sig = np.array([bounds_pvalues(d_sig, g)[0] for g in grid])
    idx = np.where(up_sig >= ALPHA)[0]
    gstar = float(grid[idx[0]]) if idx.size else float('inf')
    print('Γ=1 判定=%s；临界 Γ*=%.3f（首个上界 p>=%.2f 的 Γ）' % (verdict(up), gstar, ALPHA))

    print('== 分支 2：真无效应的匹配对（Γ=1 不显著，问题反向）==')
    upn, lown, tnull, tmaxn = bounds_pvalues(d_null, 1.0)
    std_pn = float(wilcoxon(d_null, alternative='greater', method='exact').pvalue)
    print('n=%d  T_obs=%d  Γ=1 上界 p=%.6f  下界 p=%.6f  scipy p=%.6f' % (n, tnull, upn, lown, std_pn))
    low_null = np.array([bounds_pvalues(d_null, g)[1] for g in grid])
    idxr = np.where(low_null < ALPHA)[0]
    grev = float(grid[idxr[0]]) if idxr.size else float('inf')
    print('Γ=1 判定=%s；制造显著所需偏倚 Γ_rev=%.3f（首个下界 p<%.2f 的 Γ）' % (verdict(upn), grev, ALPHA))

    # 断言 1：Γ=1 必须回到原始显著性结论（否则整个分析基线就是错的）
    assert abs(up - std_p) < 1e-9, 'Γ=1 上界 p 必须等于原始精确符号秩 p'
    assert up < ALPHA and std_p < ALPHA, '分支 1 在 Γ=1 应显著'
    assert upn >= ALPHA and std_pn >= ALPHA, '分支 2 在 Γ=1 应不显著'
    assert abs(low - up) < 1e-12 and abs(lown - upn) < 1e-12, 'Γ=1 时上下界必须重合'

    # 断言 2：上界 p 随 Γ 单调不减，且确实在变大
    assert np.all(np.diff(up_sig) >= -1e-12), '上界 p 必须随 Γ 单调不减'
    assert up_sig[-1] > up_sig[0], '上界 p 随 Γ 应确实上升'

    # 断言 3：存在临界 Γ* 让结论翻面，且翻面前后判定相反
    assert idx.size > 0, '必须存在让结论翻面的 Γ*'
    assert up_sig[idx[0] - 1] < ALPHA <= up_sig[idx[0]], 'Γ* 必须是判定翻面的那一步'
    print('翻面确认：Γ=%.3f → %s；Γ=%.3f → %s'
          % (gstar - 0.001, verdict(up_sig[idx[0] - 1]), gstar, verdict(up_sig[idx[0]])))

    # 断言 4：不显著分支的意义不同 —— 要算的是「多大偏倚能凭空造出显著」
    assert idxr.size > 0, '不显著分支必须实现反向搜索（Γ_rev 存在）'
    assert low_null[0] >= ALPHA, '不显著分支的起点必须是不显著'
    assert np.all(np.diff(low_null) <= 1e-12), '下界 p 必须随 Γ 单调不增'
    assert low_null[idxr[0] - 1] >= ALPHA > low_null[idxr[0]], 'Γ_rev 必须是下界 p 跌破 α 的那一步'
    print('反向确认：Γ=%.3f 下界 p=%.6f（仍不显著）；Γ=%.3f 下界 p=%.6f（已被偏倚推成显著）'
          % (grev - 0.001, low_null[idxr[0] - 1], grev, low_null[idxr[0]]))

    # 断言 5：偏倚收紧时区间变宽，且下界永不高于上界
    up_mid, low_mid, _, _ = bounds_pvalues(d_sig, 2.0)
    assert low_mid <= up_mid, '任一 Γ 下下界 p 不得高于上界 p'
    assert up_mid > up and low_mid < low, 'Γ=2 的界应当比 Γ=1 更宽'

    print('Γ=2 区间 = [%.6f, %.6f]；Γ=1 区间 = [%.6f, %.6f]' % (low_mid, up_mid, low, up))
    print('[✓] Skill-Sensitivity-Analysis-Causal 测试通过')


main()
```

## ④ 技能关联

**前置技能**（需先掌握）：
- [[Skill-Propensity-Score-Matching-QuasiExp]]：本卡的输入就是匹配对设计——先会用可观测变量做出「配对内尽量可比」的样本，敏感性分析才有对象可谈。
- [[Skill-DML-Cohort-Causal-Effect]]：在可忽略性成立时给出点估计，本卡则检验「这条可忽略性到底能坏到什么程度」，二者是同一前提的两面。

**延伸 / 可组合技能**：
- [[Skill-Partial-Identification-Bounds]]：同为「承认不可验证假设、只给区间」的路线。部分识别量化的是识别不确定性（界宽由假设决定），本卡量化的是隐藏偏倚（界宽由 Γ 决定），两者叠加才覆盖「假设 + 偏倚」两层不确定性。
- [[Skill-DiD-Difference-in-Differences]]：差中差靠平行趋势假设消掉时不变混淆，本卡可以在平行趋势可疑时，用 Γ 量化「需要多强的组间趋势差异才能推翻结论」，为 DiD 的稳健性加一道量化保险。

## ⑤ 商业价值评估

- **口径**：本卡交付的是**临界偏倚 `Γ*`（显著分支）或 `Γ_rev`（不显著分支）**与随 Γ 变化的 p 值区间，不是效应大小或显著性的证明。ROI 按「避免了在未测量混淆下按点估计误放量/误停投」的机会成本估算。
- **算式**：年化避免损失 = 争议决策数 N × 平均单次投放金额 M × 误判超额损失比例 r。取 N=20 次/年、M=12 万元、r=0.12 → 20 × 12万 × 0.12 ≈ **28.8 万元/年**。
- **未验证项**：N / M / r 均为口径示例，**未用企业真实数据核验**；本卡只在合成匹配对上演示界的行为，`Γ*=2.078`、`Γ_rev=1.985` 依赖样本量与秩结构，**不可照搬到真实业务**；Γ 在具体场景的「可辩护上限」需逐场景由业务判断，本卡不预设其数值。
- **实施难度**：⭐⭐⭐☆☆（只需 20 对组间差与一次精确卷积，无新增依赖；难点在匹配对设计与 Γ 的业务可辩护区间判断）。
- **优先级**：⭐⭐⭐⭐☆（把不可验证的可忽略性换成一个可计算的临界值，直接防「拿匹配对结果当随机实验」）。
- **依据**：Rosenbaum 敏感性分析与 Wilcoxon 符号秩界为方法口径（不引用具体文献号）；③ 实测（正效应分支 T_obs=182、Γ=1 上界 p=0.001356 与 scipy 精确符号秩逐位相同、`Γ*=2.078`；无效应分支 Γ=1 上界 p=0.378083、`Γ_rev=1.985`、下界从 0.050015 跌到 0.049916；Γ=2 区间 [0.000007, 0.043495]）托着上述全部结论。
