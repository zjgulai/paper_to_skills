---
title: AI 视频素材 A/B 测试 — 置信度不是停止条件，样本门槛与多重检验校正才是
doc_type: knowledge
module: 20-AI视频生成
topic: ai-video-ab-test-creative
status: stable
created: 2026-07-17
updated: 2026-10-04
owner: self
source: human+ai
roadmap_phase: phase3
expert_seats:
  - AGT-030
expert_seats_source: "biz_map.role_fallback_agt（Round 39 派生：role_basis=confirmed 且 role_node 非 UNMAPPED；显式 expert_seats 优先，本批不覆盖）"
---

# Skill Card: Skill-AI-Video-AB-Test-Creative — 素材早停判定器

> **依据**：批量生成多版本视频素材（钩子/文案/BGM/时长）+ 用「样本门槛 → 校正后显著性」两步判定器替换人工看板，把素材选优从 7 天压到 1 天；判定口径取自两比例检验与贝叶斯后验，不取自单次后验概率。
> **桥梁**: 20-AI视频生成 ↔ AD-03 内容表达 ↔ AD-07 效果评估 | **类型**: 业务规则型（非论文萃取）
> **反直觉来源**：行业话术把「置信度到 90% 就停」当成早停条件，但**后验 90% 在小样本上是可以借先验借来的**：
> Beta(5,95) 先验的 100 个伪计数在 25 次曝光时占后验权重 **80%**，
> 于是**每臂仅 25 次曝光、点击 6/0/0** 就能给出 **0.9042** 的后验胜出概率——
> 而按两比例检验，检测 3%→4% 的 +1pp 提升需要**每臂 5301 次曝光**。
> ③ 实测：同一份合成 CTR 上，**第 1 天冠军是素材6（CTR 6.00%），跑满 60 天的最优却是素材5（3.44%）**，
> 两者不是同一条；同时比较 3 条素材时**不校正的假阳性率 0.080 > 名义 5%**，Bonferroni 后降到 **0.025**。

## ① 算法原理

AI 视频素材 A/B 测试自动化做三件事：**批量生成候选素材**（同一卖点派生钩子/文案/BGM/时长差异的多版本）、**把候选投进真实流量**（按平台规范做格式与时长适配）、**用一个能早停的判定器挑出最优并回灌生产**。把传统人工 A/B 周期从 7 天压到 1 天的关键不是「算得更快」，而是把「何时可以停」从人拍板换成一条**带成本门槛**的判定规则：先看样本够不够，再看显著性在**校正之后**是否还成立，两条都过才停。

**陷阱一：早期波动会挑错素材。** 每条素材在 150 次曝光下，CTR 的标准误本身就在 1.4pp 量级，而候选之间的真实差异只有 0.2–0.7pp——**噪声比信号大一个量级**。③ 实测：150 次曝光/条时第 1 天冠军是素材6（CTR **6.00%**），但跑满 60 天（每素材 9000 次曝光）后真实最优是素材5（**3.44%**，即后表 0.0344），素材6 回落到 0.0291（2.91%）。**第 1 天冠军与最终最优不是同一条**；若在第 1 天就全量推，押注的是一条偶然领先的素材。

**陷阱二：小样本的 90% 置信是先验的影子。** 贝叶斯判定若直接看后验 P(最优)≥0.90 就停，会在极小样本上给出假确定：③ 实测每臂 **25 次曝光**、点击 **6/0/0** 时，后验胜出概率已达 **0.9042**，但此时先验 Beta(5,95) 的 100 个伪计数占后验权重 **80%**——这个 90% 是借来的，不是挣来的。真正的成本门槛由目标提升量倒推：检测 3%→4% 的 **+1pp** 需要**每臂 5301 次曝光**。所以判定器必须**先查样本门槛，没到就判 UNDERPOWERED**，而不是让它以 0.9042 直接胜出（③ 实测该情形判定 = UNDERPOWERED）。

**陷阱三：多版本同比较要做多重检验校正。** 同时比 3 条素材就是 3 组两两比较，家族假阳性率天然高于单次名义 5%。③ 实测：真实 CTR 全相等（0.05）的 **400 次零差异实验**里，「任意一对 p<0.05」的假阳性率 **0.080**；加 Bonferroni（p<0.05/3=0.0167）后降到 **0.025**。**素材越多越要校正**，否则总能从随机波动里挑出一对「显著」的素材。

结论：置信度不是停止条件；**样本门槛 + 校正后的显著性**才是。校准期仍要保留一条不变量——跑满版的结论用于回验早停版的结论。

## ② 母婴出海应用案例

**场景 A：婴儿背带 TikTok 冷启素材选优（一次 6 条候选）**

- **业务问题**：一条卖点（「解放双手」）派生 6 条素材——3 种钩子（痛点提问 / 前后对比 / 达人现身）× 2 种时长（15s / 30s）。若按「第 1 天哪条 CTR 高就全量推」，会把预算押在噪声上（见 ① 陷阱一）。
- **数据要求**：素材文件、平台的曝光/点击事件回传（至少能按素材维度聚合）、投放账户的并行素材额度。
- **执行方案**：6 条素材等权并行；判定器逐日跑「样本门槛 → 校正后显著性」；未达门槛只回 UNDERPOWERED / CONTINUE，不切换预算；确认胜出后才把预算倾斜到胜出素材与其派生版本。
- **量化产出**：结论从「7 天人工看板」压到「1 天判定 + 2 天确认」；避免了把预算压在一条 150 次曝光里偶然领先的素材上。
- **业务价值**：素材迭代轮次从月 2 轮提到月 4 轮，判读人力从每轮约 3.5 人日降到 0.5 人日（口径见 ⑤）。

**场景 B：跨市场素材复用前的合规与差异复核**

- **业务问题**：同一批素材要投 US 与 DE 两个市场。US 判「胜出」的素材在 DE 可能因文案绝对化表述或 BGM 授权而不可复用——**胜出判定不可跨市场直接搬运**。
- **数据要求**：各市场的合规词表、音乐授权清单、分市场的曝光/点击回传。
- **执行方案**：胜出判定按市场分别跑（各自的门槛与校正）；跨市场复用前先过合规复核，再回到本市场的流量上重新累计样本。
- **量化产出**：避免「在 US 已验证」被当成「在 DE 也可直接放量」的假确定性。
- **业务价值**：把一次「跨市场误放量」的返工成本（素材重制 + 流量损失）挡在判定阶段。

## ③ 代码模板

```python
# -*- coding: utf-8 -*-
"""AI 视频素材 A/B 测试：早期波动 / 早停成本 / 多重检验三条陷阱实测。"""
import numpy as np
import pandas as pd
from scipy import stats

RNG = np.random.default_rng(42)
TRUE_CTR = np.array([0.030, 0.032, 0.028, 0.031, 0.035, 0.029])  # 真实最优 = 索引 4
VARIANTS = [f"素材{i + 1}" for i in range(len(TRUE_CTR))]
PRIOR_A, PRIOR_B = 5.0, 95.0        # Beta(5,95)：均值 5%，行业先验（100 个伪计数）


def ctr_table(clicks, imps):
    return pd.DataFrame({"素材": VARIANTS, "曝光": imps.astype(int), "点击": clicks,
                         "CTR": (clicks / imps).round(4)})


# ---------- 陷阱一：先看哪个好就全量推 ----------
def simulate(true_ctr, n_per_arm_per_day, n_days, rng):
    clicks, imps, daily_leaders = np.zeros(len(true_ctr)), np.zeros(len(true_ctr)), []
    for _ in range(n_days):
        day_click = rng.binomial(n_per_arm_per_day, true_ctr)
        clicks += day_click
        imps += n_per_arm_per_day
        daily_leaders.append(int(np.argmax(day_click / n_per_arm_per_day)))
    return clicks.astype(int), imps.astype(int), daily_leaders


day1_clicks, day1_imps, leaders = simulate(TRUE_CTR, 150, 1, RNG)
day1_leader = int(ctr_table(day1_clicks, day1_imps)["CTR"].idxmax())
full_clicks, full_imps, _ = simulate(TRUE_CTR, 150, 60, RNG)
full_table = ctr_table(full_clicks, full_imps)
final_best = int(full_table["CTR"].idxmax())

print("=== 陷阱一：第 1 天冠军 vs 跑满 60 天的最优 ===")
print(ctr_table(day1_clicks, day1_imps).to_string(index=False))
print(f"第 1 天冠军 = {VARIANTS[day1_leader]}（150 次曝光）")
print(full_table.to_string(index=False))
print(f"跑满后最优 = {VARIANTS[final_best]}（真实 CTR {TRUE_CTR[final_best]:.3f}）")
print(f"两者是否同一素材: {day1_leader == final_best}")
assert day1_leader != final_best, "本应复现『第 1 天冠军 ≠ 最终最优』"
assert final_best == int(np.argmax(TRUE_CTR)), "跑满后应识别出真实最优素材"
print("→ 早一天看就全量推，会把预算押在 150 次曝光里偶然领先的素材上。")


# ---------- 陷阱二：早停的成本意识（小样本 90% 是先验的影子） ----------
def required_n_per_arm(p1, p2, alpha=0.05, power=0.80):
    """两比例检验的最小每臂样本量（正态近似）。"""
    z_a = stats.norm.ppf(1 - alpha / 2)
    z_b = stats.norm.ppf(power)
    p_bar = (p1 + p2) / 2
    return ((z_a * np.sqrt(2 * p_bar * (1 - p_bar)) +
             z_b * np.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2 / (p2 - p1) ** 2)


N_MIN_PER_ARM = int(np.ceil(required_n_per_arm(0.03, 0.04)))   # 只关心 +1pp 也要这么多


def posterior_p_best(clicks, imps, rng, n_draw=50000):
    draws = np.column_stack([rng.beta(PRIOR_A + c, PRIOR_B + (im - c), size=n_draw)
                             for c, im in zip(clicks, imps)])
    return np.bincount(draws.argmax(axis=1), minlength=len(clicks)) / n_draw


def decide(clicks, imps, rng, conf=0.90):
    p_best = posterior_p_best(clicks, imps, rng)
    top = int(p_best.argmax())
    if imps[top] < N_MIN_PER_ARM:
        return "UNDERPOWERED", top, p_best[top]
    return ("WINNER" if p_best[top] >= conf else "CONTINUE"), top, p_best[top]


tiny_imps = np.array([25, 25, 25])
tiny_clicks = np.array([6, 0, 0])
verdict, top, conf = decide(tiny_clicks, tiny_imps, RNG)
prior_weight = (PRIOR_A + PRIOR_B) / (PRIOR_A + PRIOR_B + tiny_imps[0])
print("\n=== 陷阱二：小样本里的『贝叶斯 90% 置信』 ===")
print(f"每素材仅 {tiny_imps[0]} 次曝光，点击 {[int(x) for x in tiny_clicks]}")
print(f"后验胜出者 = {VARIANTS[top]}，后验概率 = {conf:.4f}")
print(f"先验伪计数占后验权重 {prior_weight:.1%}（Beta(5,95) 的 100 个伪计数 vs 25 次真实曝光）")
print(f"检测 +1pp（3%→4%）所需每臂曝光 = {N_MIN_PER_ARM}")
print(f"判定 = {verdict}")
assert conf >= 0.90, "小样本下后验应确实高过 90%（先验撑起来的假确定）"
assert verdict == "UNDERPOWERED", "曝光量没到门槛时不得宣布胜出"
print("→ 90% 是借先验借来的，不是挣来的；门槛没到就判 UNDERPOWERED 而不是 WINNER。")


# ---------- 陷阱三：多版本同比较的多重检验校正 ----------
N_EXPERIMENTS, N_ARM_MT, N_IMP_MT, NULL_CTR = 400, 3, 800, 0.05
n_pairs = N_ARM_MT * (N_ARM_MT - 1) // 2
raw_hits = bonf_hits = 0
for _ in range(N_EXPERIMENTS):
    c = RNG.binomial(N_IMP_MT, NULL_CTR, size=N_ARM_MT)
    best, worst = int(c.argmax()), int(c.argmin())
    _, p_val = stats.fisher_exact([[c[best], N_IMP_MT - c[best]],
                                   [c[worst], N_IMP_MT - c[worst]]])
    raw_hits += p_val < 0.05
    bonf_hits += p_val < 0.05 / n_pairs
raw_fpr, bonf_fpr = raw_hits / N_EXPERIMENTS, bonf_hits / N_EXPERIMENTS

print("\n=== 陷阱三：同时比较 3 个素材的假阳性率 ===")
print(f"真实 CTR 全相等（{NULL_CTR}），任何『显著』都是假阳性")
print(f"{N_EXPERIMENTS} 次零差异实验中：")
print(f"  不校正（任意一对 p<0.05）        : {raw_fpr:.3f}")
print(f"  Bonferroni（p<0.05/{n_pairs} = {0.05 / n_pairs:.4f}）: {bonf_fpr:.3f}")
assert raw_fpr > 0.05, "不校正的假阳性率应高于名义 5%"
assert raw_fpr > bonf_fpr, "校正后假阳性率应低于不校正"
print("→ 素材越多越要校正，否则总能挑出一对『显著』的素材。")

print("\n[✓] Skill-AI-Video-AB-Test-Creative 测试通过")
```

## ④ 技能关联

- **前置**：[[Skill-Multi-Armed-Bandit]]（多臂老虎机的分配与探索退火）、[[Skill-Bayesian-AB-Testing]]（后验与先验口径）
- **延伸**：[[Skill-Ad-Creative-Personalization-Bandit]]（素材个性化分发的上下文老虎机）
- **可组合**：[[Skill-TikTok-Hook-Optimizer]]（钩子候选生成）+ 本卡判定器（跨平台素材复用见 [[Skill-Cross-Platform-Video-Repurposing]]）

## ⑤ 商业价值评估

- **ROI 算式**（口径：每轮 6 条候选素材，每周一轮，人日成本 800 元）
  - 判读人力节省 =（人工看板 + 汇总 + 决策会 3.5 人日 − 自动化 0.5 人日）= **3.0 人日/轮**
  - 年化节省 = 3.0 人日/轮 × 52 轮 × 800 元/人日 ≈ **12.48 万元**
  - 迭代轮次收益：素材结论从 7 天压到 1 天，月轮次 2 → 4，属于**节奏提升**，不直接折算成金额
- **未验证项**：① ③ 的 CTR 是合成数据，真实素材间的效应量未测（本卡只给出「+1pp 需每臂 5301 次曝光」的门槛）；② 平台对同一账户并行素材的流量分配规则未验证，等权并行在平台上未必成立；③ 曝光/点击事件回传的延迟与归因窗口未验证，会直接改变「1 天出结论」能否成立；④ 12.48 万元按 52 轮排满计，实际轮次受素材产能约束，应视作上界。
- **实施难度**：⭐⭐⭐（素材生成、事件回传、实验分流三件缺一不可；判定逻辑本身可用标准库 + numpy/pandas/scipy 实现）
- **优先级**：⭐⭐⭐⭐（直接决定预算压在素材还是噪声上；与 [[Skill-Multi-Armed-Bandit]] 的分配策略同批落地收益最大）
- **依据**：卡内 ③ 实测——第 1 天冠军 ≠ 最终最优、小样本后验 0.9042 判 UNDERPOWERED、不校正假阳性率 0.080 > Bonferroni 的 0.025
