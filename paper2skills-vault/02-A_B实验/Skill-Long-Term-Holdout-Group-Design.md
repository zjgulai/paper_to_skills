---
title: 长期保留组设计 — 瞬态效应检出、对照机会成本与污染截断
doc_type: knowledge
module: 02-A_B实验
topic: long-term-holdout-group-design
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

# Skill-Long-Term-Holdout-Group-Design

> **依据**: 长期保留组 / 新奇效应 / 学习效应属实验设计口径，本卡不引用具体文献号（业务规则型，非论文萃取）；全部数值由 ③ 在合成周序列上实跑得到（合成周序列与水平序列的噪声、种子都在 ③ 顶部写成常量，逐环节独立播种） ／ **桥梁**: 02-A_B实验 ↔ OL-08 会员、触达与下一最佳服务（辅 AD-07 效果评估，链 J-08）——把「这条要跑几个月的策略到底值不值」拆成六道能失败的检验；`role_node` UNMAPPED，因它是基础设计件，不硬套岗位 ／ **类型**: 业务规则型（非论文萃取） ／ **反直觉来源**: 14 天读数把 **+2.01%** 的稳态读成 **+8.17%**（**4.07 倍**）；推荐算法那条序列 14 天读数是 **-1.07%**，短期实验会直接判负砍掉，而稳态真值 **+4.97%**（**6.05pp 的结论翻向**）；长期对照不是免费的——保留 5%×52 周的机会成本 **42.43 万元**，且 ③ 断言「对照保费 / 被保护收益 = **0.0500**」恰等于保留比例本身；被两个并行实验命中后，52 周窗口只剩第 8 周之前的 **15.4%** 可归因，稳态读数被稀释到 **1.1447%** ／ **③ 实测**: NOVELTY_SUSPECTED 4.07x（+8.17% vs +2.01%）／LEARNING_SUSPECTED 6.05pp（-1.07% vs +4.97%）／STABLE（drift -0.15pp，p 0.4589，判据不报警）／判据标定 200 条纯稳态序列：只按显著性报警 **11.5%**、双门实际报警 **0.0%**／机会成本 42.43 万元（稳态 2%）与 106.08 万元（稳态 5%），误砍则放弃 848.6 万元与 2121.6 万元／MDE 抬高 2.60%，恢复需多 5.26% 样本或周期／污染：并集命中 3317 人（55.28%）、被 ≥2 个实验同时命中 591 人、截断到第 8 周、低估 0.855pp → CONTAMINATED；反向夹具 52/52 周 → HOLDOUT_INTACT／大盘同期：读数 A **+4.98%**（2.49x，其中大盘占 2.94pp）、读数 B **+2.46%**（漂移项 0.51pp）、读数 C **+2.03%**（差 0.03pp），趋势核对 t -7.27、p 0.0000、实测漂移 -0.92pp → NEEDS_CONCURRENT_CONTROL；无漂移夹具 t -1.26、p 0.2119、漂移 -0.19pp → TREND_PARALLEL。

## ① 算法原理

标准 AB 实验通常运行 14 周，但许多策略（推荐算法、会员体系、定价模型）的真实效果需要数月才能稳定——初始效果可能是「学习期效应」而非真实增益。长期保留组（Long-Term Holdout Group）设计通过维持一个永久对照组，跨越多次迭代估计策略的长期因果效应。

本卡交付的不是这个定义，而是**把「长期」变成一套可执行的判定与账单**。③ 把短读数窗口设在 **14 天（前 2 周）**——窗口越短，瞬态成分在读数里的占比越高，所以先用它把「短窗口把结论带偏多远」量出来，再谈要不要开长期对照。六道检验逐条实跑，每条都能失败：

**第一道门：新奇效应会把稳态放大成 4 倍。** 合成周序列设「前 2 周 uplift +8%、稳态 +2%」，③ 实测 14 天读数 **+8.17%**、稳态真值 **+2.01%**、**虚高 4.07 倍**（drift **+6.16pp**，Welch t 检验 p **0.0000**）→ 输出 `NOVELTY_SUSPECTED`，并打印「仅看 14 天会得出 `SHIP_AS_WON`」。会员体系、积分改版、新客首单券这类「第一次见」的策略，早期读数几乎都含这一层。

**第二道门：学习效应会把结论翻向，不只是把数字读小。** 另一条序列设「前 2 周 -1%、稳态 +5%」，③ 实测 14 天读数 **-1.07%**、稳态 **+4.97%**（drift **-6.05pp**，p **0.0000**）→ 输出 `LEARNING_SUSPECTED`。这里错的不是量级而是**符号**：短期实验会打印「仅看 14 天会得出 `KILL_OR_NEGATIVE`」，也就是把一条真有 **+4.97%** 稳态收益的推荐算法迭代判成负向砍掉，错判量级 **6.05pp**。新奇效应让项目超额投入，学习效应让项目砍掉对的东西，两者是同一条曲线的两侧。

**第三道门：判据必须能不报警，否则它只是万能报警器。** 稳态判据是**双门**——Welch t 检验显著（p < 0.05）**且** |早期均值 − 后段均值| ≥ 业务量级下限 **1.0pp**，两门同时成立才报警。第三条序列（定价模型：全程 +2%）实测 14 天读数 **+1.87%**、稳态 **+2.02%**、drift **-0.15pp**、ratio **0.925**、p **0.4589**，两门都不过 → `STABLE`。③ 进一步对 **200 条纯稳态序列**做标定：只按显著性门报警的假警报率 **11.5%**，双门一起用则 **0.0%**。这 **11.5%** 就是「只看 p 值」在这类短早期窗口（n=2 vs n=50）上的代价，也是量级门存在的理由。

**第四道门：长期对照的代价是一笔能算出来的负项，不是「方法论的好处」。** 机会成本 = 参与人数 × 保留比例 × 稳态增益 × 人均周贡献 × 周数。按 12 万会员、保留 **5%**（**6000 人**）、人均周贡献 68 元计：稳态 **2%** 时周损失 **8160 元**、52 周 **424320 元（42.43 万元）**；稳态 **5%** 时周损失 **20400 元**、52 周 **1060800 元（106.08 万元）**。③ 对「线性」这条做了两个可失败的断言：cost(4%, 20 周)/cost(1%, 4 周) = **20.000000** = (4/1)×(20/4)，cost(3%, 9 周)/cost(1%, 3 周) = **9.000000** = 3×3，即它对保留比例与周数**都是一次齐次**。代价网格还给出一个可直接用于谈判的事实：**10% × 26 周与 5% × 52 周同为 42.43 万元**（2% × 52 周为 16.97 万、5% × 12 周 9.79 万、5% × 26 周 21.22 万、10% × 52 周 84.86 万）——比例与周数可以互换购买。同时 ③ 断言 **对照保费 / 被保护收益 = 0.0500**：稳态 2% 时误砍损失 **848.6 万元**、稳态 5% 时 **2121.6 万元**，而保费比恒等于保留比例、与稳态增益无关，于是「要不要留 5%」变成一个可比阈值——**只要误砍概率高于 5%，这份保险就划算**。另一笔隐性代价是挤出：保留组那 6000 人在对照期内**不可再被其他实验当测试集**，可用样本从 120000 降到 **114000**，其他实验的 MDE 因此抬高 **2.60%**，要恢复原 MDE 需多 **5.26%** 的样本或周期。

**第五道门：保留组一旦被并行实验命中，可归因窗口会被硬截断。** ③ 合成三张并行实验的重叠表：exp-A 第 **9** 周命中保留组 **2274** 人、exp-B 第 **21** 周命中 **1634** 人、exp-C 命中 **0** 人；并集命中 **3317** 人（**55.28%**），被 ≥2 个实验同时命中 **591** 人（按实验侧计数的重叠次数合计 **1182**）。由于第 9 周起保留组自己也拿到了策略，**可归因周数被截断到第 8 周**，52 周窗口只剩 **15.4%** 可用；按周逐格重算后，整窗读到的稳态效应从 2.0000% 稀释到 **1.1447%**（稀释 **-42.77%**，低估 **0.855pp**）→ 输出 `CONTAMINATED`。反向夹具（两个并行实验都不碰保留组）命中 0 人、可归因窗口 **52/52** 周 → `HOLDOUT_INTACT`，说明这条检测同样能不报警。业务后果是：**长期对照的价值不在样本量，而在隔离登记**——一旦保留组被写进别的实验受众，前面攒的周数并不会留在账上。

**第六道门：保留组自己也在漂，必须与大盘同期变化联合判读。** 夹具设定「大盘在实验窗口内 +3.00%、策略稳态 +2.00%、保留组组成漂移 -1.00%」。只读处理组自身前后差得到 **+4.98%**，是真值的 **2.49 倍**，其中 **2.94pp** 来自大盘增长（③ 用无噪声结构值断言这条分解，容差 0.005）。就算用了同期保留组，读两组水平差也只有 **+2.46%**（高估 **0.46pp**，其中漂移项 **0.51pp**）——因为对照自己就在漂。判据是在实验窗口内比对保留组与大盘指数的周对数斜率（手写最小二乘）：③ 实测斜率 0.000381 vs 0.000559，差 **-0.000178**（se 0.000024），t **-7.27**、p **0.0000**，折算 52 周漂移 **-0.92pp**（设定 -1.00pp，本夹具可检出下限 **±0.25pp**，量级门取待估效应的 25% 即 **0.50pp**）→ 输出 `NEEDS_CONCURRENT_CONTROL`。改用「处理组与大盘指数联合判读」后读回 **+2.03%**（与真值差 **0.03pp**）。反向夹具（保留组无组成漂移）t **-1.26**、p **0.2119**、漂移 **-0.19pp** → `TREND_PARALLEL`。

**交付物长什么样。** 一条规则加它的数据、账单和边界：1) 保留组名单与保留比例（③ 取 5%，6000 人）；2) 周级 uplift 序列和三条判定码之一（`NOVELTY_SUSPECTED` / `LEARNING_SUSPECTED` / `STABLE`）；3) 可归因窗口（未污染时为 52 周，污染时截断到第 8 周）；4) 机会成本账单与挤出代价（42.43 万 / 106.08 万元，MDE +2.60%）；5) 与大盘指数的联合读数（+2.03%）而不是单臂前后差（+4.98%）。**只给「长期看更好」这句话不算交付**；判定码、窗口截断和成本必须由数据算出来。

## ② 母婴出海应用案例

### 场景 A：美国站会员积分改版（新奇效应 + 污染，主归属 OL-08）

**痛点**：会员积分改版按 14 天读数立项，周级 uplift 读到 **+8.17%**，而长期稳态只有 **+2.01%**——③ 判 `NOVELTY_SUSPECTED`，虚高 **4.07 倍**（drift **+6.16pp**，p **0.0000**）。按这个数排全年积分预算，等于把 **+2.01%** 的稳态当成 **+8.17%** 来花。更糟的是这条长期对照本身已被并行实验吃掉：③ 的实测重叠表里 exp-A（新客首单券）第 **9** 周命中保留组 **2274** 人、exp-B（会员积分改版）第 **21** 周命中 **1634** 人，并集 **3317** 人 = 保留组的 **55.28%**，被两个实验同时命中 **591** 人，判 `CONTAMINATED`，可归因周数被硬截断到**第 8 周**（**8/52 = 15.4%** 可用），整窗稳态读数被稀释到 **1.1447%**（真值 2.0000%，低估 **0.855pp**、相对差 **-42.77%**）——一条真有 2% 增益的策略会被读成「勉强有点」。

**数据要求**：会员周贡献（本卡口径 68 元/人/周，未经企业数据核验）、按周对齐的处理/保留 uplift 序列（前 2 周单独成段，不许与后续合并汇报）、以及**保留组的实验占用登记**（每个并行实验受众必须与保留组做交集核对；③ 的反向夹具证明：命中 0 人时判定是 `HOLDOUT_INTACT`、窗口 52/52 周，所以这条报警不是常态而是可修复的管理缺陷）。

**量化产出**：一份「判定码 + 可归因窗口 + 成本」三件套。判定 `NOVELTY_SUSPECTED` 时禁止用 14 天读数定预算，稳态按 **+2.01%** 记账；保留 5%×52 周的机会成本 **42.43 万元**（周损失 **8160.00 元**，③ 打印）；对照保费/被保护收益 **0.0500**，而误砍的代价是 **848.6 万元**；挤出代价 MDE **+2.60%**、恢复需多投 **5.26%** 样本或周期。触达执行侧（OL-08）拿到的就是这个账单，不是一个百分比。

### 场景 B：首页推荐算法迭代（学习效应会把对的策略判负）

**痛点**：推荐重排模型上线后前 14 天指标为负，短期实验结论是「读数为负、建议回滚」。③ 用「前 2 周 -1%、稳态 +5%」的夹具复现了这个错判：14 天读数 **-1.07%**、稳态真值 **+4.97%**，判定 `LEARNING_SUSPECTED`，错判量级 **6.05pp**，且短期侧会打印 `KILL_OR_NEGATIVE`——错的不是数值大小而是**方向**。模型对新品与长尾 SKU 的学习需要样本积累，短期读数正好落在冷启动段。

**数据要求**：按周切开的 uplift 序列（不许只给「实验期平均」，那会把 -1.07% 与 +4.97% 平均掉）；模型版本号与训练数据窗口的周对齐记录（用于区分「学习期」与「版本回退」）；保留组占比与稳态增益两个参数写进立项书，因为成本按它们线性增长。

**量化产出**：稳态 **+4.97%** 的策略若按 14 天读数砍掉，全量放弃收益 **21216000.00 元（2121.6 万元）**（③ 公式 `120000 × 稳态增益 5% × 68 × 52`）；而**保留 5% 人群**观察 52 周的机会成本是 **1060800.00 元（106.08 万元）**（同一式子再乘保留比例），周损失 **20400.00 元**。③ 断言保费比恒为 **0.0500**，即**稳态增益翻倍不会让保险更贵**（分子分母同步翻倍）；若管理层认为「砍错一次」的概率高于 5%，这个对照就该留。同时给出可互换的档位：10% × 26 周与 5% × 52 周同为 **42.43 万元**（稳态 2% 口径），推荐算法用 5% × 52 周对应 **106.08 万元**。

### 场景 C：定价模型换算法（先证明判据不误报，再谈长期对照）

**痛点**：定价模型从弹性表切换为强化学习出价，团队担心长期漂移，想直接开 5% 永久保留组。但 ③ 的第三条序列（全程稳态 +2%）判的是 `STABLE`：14 天读数 **+1.87%**、稳态 **+2.02%**、drift **-0.15pp**、ratio **0.925**、p **0.4589**，两门都不过。也就是说**瞬态判据不是万能报警器**，定价这类「效果与用户认知无关」的策略，多数不需要为新奇效应开长期对照。

**数据要求**：200 条以上纯稳态历史序列用于标定判据（③ 实测：只按显著性门的假警报率 **11.5%**，加 **1.0pp** 量级门后 **0.0%**）；大盘指数序列与保留组、处理组同周对齐（定价读数极易被大盘吃掉）；量级门下限按业务写死（③ 取 1.0pp，趋势判据取待估效应的 25% 即 **0.50pp**），不允许事后调低。

**量化产出**：判 `STABLE` 时的结论是「不为新奇效应开长期对照」，于是省下 5% × 52 周档位的 **42.43 万元/年**（稳态 2% 口径）；若治理上只需 2% 保留 × 52 周，档位是 **16.97 万元**；但必须同时给出与大盘的联合读数：③ 夹具（大盘窗口内 **+3.00%**）下只看处理组自身前后差会读成 **+4.98%**（真值的 **2.49 倍**，其中 **2.94pp** 来自大盘），用保留组做同期水平差仍读到 **+2.46%**（漂移项 **0.51pp**），而联合判读为 **+2.03%**（差 **0.03pp**）。保留组周斜率与大盘差 **-0.000178**（t **-7.27**、p **0.0000**、折算 **-0.92pp**）时判 `NEEDS_CONCURRENT_CONTROL`；无漂移夹具 t **-1.26**、p **0.2119**、**-0.19pp** 时判 `TREND_PARALLEL`。**定价模型的长期结论必须挂在大盘指数上，不能挂在保留组的绝对水平上。**

## ③ 代码模板

```python
"""Skill-Long-Term-Holdout-Group-Design -- 长期保留组: 瞬态效应检出 / 对照代价 / 污染 / 大盘同期判读.

依赖: numpy + pandas + scipy, 不 pip install; 回归用 np.linalg.lstsq 手写最小二乘.
确定性: 每个环节用独立的 np.random.default_rng(SEED + offset), 不使用内置哈希函数(其字符串哈希逐进程加盐), 结果与遍历顺序无关.
"""

import numpy as np
import pandas as pd
from scipy import stats

SEED = 20260717

ACTIVE_MEMBERS = 120_000        # 参与长期对照的活跃会员数(口径见 ⑤)
BASE_WEEKLY_GMV = 68.0          # 元/人/周, 会员周均贡献
HOLDOUT_FRAC = 0.05             # 保留组比例
OBS_WEEKS = 52                  # 长期对照观察周数
EARLY_WEEKS = 2                 # 短期实验读数窗口 = 14 天
ALPHA = 0.05
DRIFT_FLOOR = 0.01              # 业务显著下限 1.0pp: 早期与稳态差小于它不报瞬态
UPFLOW_NOISE = 0.0015           # 周 uplift 噪声 0.15pp

NOVELTY_CODE = "NOVELTY_SUSPECTED"
LEARNING_CODE = "LEARNING_SUSPECTED"
STABLE_CODE = "STABLE"
CONTAM_CODE = "CONTAMINATED"
CLEAN_CODE = "HOLDOUT_INTACT"
TREND_CODE = "NEEDS_CONCURRENT_CONTROL"
TREND_OK_CODE = "TREND_PARALLEL"


# ====================================================================
# 1-3. 瞬态效应判据: 前 k 周均值 vs 后段均值, 显著性 AND 业务量级双门
# ====================================================================

def weekly_uplift(early_uplift, steady_uplift, seed, weeks=OBS_WEEKS, noise=UPFLOW_NOISE):
    """生成一条周级 uplift 序列(处理组相对保留组的百分比差), 前 EARLY_WEEKS 周为瞬态段."""
    r = np.random.default_rng(seed)
    profile = np.full(weeks, float(steady_uplift))
    profile[:EARLY_WEEKS] = float(early_uplift)
    return profile + r.normal(0.0, noise, weeks)


def judge_transient(uplift, k=EARLY_WEEKS, floor=DRIFT_FLOOR, alpha=ALPHA):
    """瞬态效应判据: 双门 -- Welch t 检验显著 且 |早期均值 - 后段均值| >= 业务量级下限.

    只过显著门会把大样本下的 0.2pp 抖动报成瞬态; 只过量级门会把噪声当趋势.
    两门同时成立才报警, 所以它对真正的稳态序列是可以不报警的.
    """
    early = np.asarray(uplift[:k], dtype=float)
    late = np.asarray(uplift[k:], dtype=float)
    early_mean = float(early.mean())
    late_mean = float(late.mean())
    drift = early_mean - late_mean
    ratio = early_mean / late_mean if abs(late_mean) > 1e-12 else float("nan")
    tstat, pval = stats.ttest_ind(early, late, equal_var=False)
    pval = float(pval)
    sig = bool(pval < alpha)
    material = bool(abs(drift) >= floor)
    if sig and material:
        verdict = NOVELTY_CODE if drift > 0 else LEARNING_CODE
    else:
        verdict = STABLE_CODE
    return {
        "early_mean": early_mean, "late_mean": late_mean, "drift": drift, "ratio": ratio,
        "tstat": float(tstat), "pval": pval, "significant": sig, "material": material,
        "verdict": verdict,
    }


CASES = [
    ("会员体系", 0.08, 0.02, SEED + 1),
    ("推荐算法迭代", -0.01, 0.05, SEED + 2),
    ("定价模型", 0.02, 0.02, SEED + 3),
]

print("=" * 78)
print("[1-3] 瞬态效应检出: 14 天读数 vs 长期稳态 (判据 = Welch t 检验 p<%.2f 且 |drift|>=%.1fpp)" % (
    ALPHA, DRIFT_FLOOR * 100))
print("=" * 78)

verdicts = {}
for label, early, steady, seed in CASES:
    series = weekly_uplift(early, steady, seed)
    j = judge_transient(series)
    verdicts[label] = j
    short_decision = "KILL_OR_NEGATIVE" if j["early_mean"] < 0 else "SHIP_AS_WON"
    print("  %-8s 14天读数 %+6.2f%% | 稳态真值 %+6.2f%% | drift %+5.2fpp | ratio %6.3f | p %.4f" % (
        label, j["early_mean"] * 100, j["late_mean"] * 100, j["drift"] * 100, j["ratio"], j["pval"]))
    print("           显著性门 %s / 量级门 %s -> 判定 %s (仅看 14 天会得出 %s)" % (
        "过" if j["significant"] else "不过",
        "过" if j["material"] else "不过",
        j["verdict"], short_decision))
    if j["verdict"] == NOVELTY_CODE:
        print("           虚高倍数 %.2fx (把 %+.2f%% 的稳态读成 %+.2f%%)" % (
            j["ratio"], j["late_mean"] * 100, j["early_mean"] * 100))
    if j["verdict"] == LEARNING_CODE:
        print("           结论翻向: 短期判 %+.2f%% (负) -> 长期真值 %+.2f%% (正), 错判量级 %.2fpp" % (
            j["early_mean"] * 100, j["late_mean"] * 100, (j["late_mean"] - j["early_mean"]) * 100))
    if j["verdict"] == STABLE_CODE:
        print("           判据不报警 -> 它不是万能报警器 (drift %.2fpp < 量级门 %.1fpp)" % (
            j["drift"] * 100, DRIFT_FLOOR * 100))

novelty_j = verdicts["会员体系"]
learning_j = verdicts["推荐算法迭代"]
stable_j = verdicts["定价模型"]

# 判据自身的假警报率: 200 条纯稳态序列(无瞬态), 只过量级门 vs 双门
r_calib = np.random.default_rng(SEED + 4)
sig_only_hits = 0
gated_hits = 0
for i in range(200):
    flat = weekly_uplift(0.02, 0.02, SEED + 1000 + i)
    jj = judge_transient(flat)
    if jj["pval"] < ALPHA:
        sig_only_hits += 1
    if jj["verdict"] != STABLE_CODE:
        gated_hits += 1
sig_only_rate = sig_only_hits / 200.0
gated_rate = gated_hits / 200.0
print("  判据标定(200 条纯稳态序列): 只按显著性报警 %.1f%% | 双门实际报警 %.1f%%" % (
    sig_only_rate * 100, gated_rate * 100))


# ====================================================================
# 4. 长期对照的代价: 保留 5% x N 周 = 这批人少拿到的增益(机会成本)
# ====================================================================

print()
print("=" * 78)
print("[4] 长期对照的代价(负项): 机会成本 = 人数 x 保留比例 x 稳态增益 x 人均周贡献 x 周数")
print("=" * 78)
print("  公式输入: 参与人数 %d | 人均周贡献 %.2f 元 | 保留比例 %.2f%% | 观察周数 %d" % (
    ACTIVE_MEMBERS, BASE_WEEKLY_GMV, HOLDOUT_FRAC * 100, OBS_WEEKS))


def holdout_opportunity_cost(frac, weeks, steady, pop=ACTIVE_MEMBERS, base=BASE_WEEKLY_GMV):
    return pop * frac * steady * base * weeks


def forgone_gain_if_killed(steady, pop=ACTIVE_MEMBERS, base=BASE_WEEKLY_GMV, weeks=OBS_WEEKS):
    """短期读数误判为负 -> 砍掉整条策略 -> 全量人群放弃的稳态增益."""
    return pop * steady * base * weeks


for steady_case, case_label in ((0.02, "定价模型/会员体系 稳态 2%"), (0.05, "推荐算法迭代 稳态 5%")):
    weekly_loss = ACTIVE_MEMBERS * HOLDOUT_FRAC * steady_case * BASE_WEEKLY_GMV
    total_loss = holdout_opportunity_cost(HOLDOUT_FRAC, OBS_WEEKS, steady_case)
    forgone = forgone_gain_if_killed(steady_case)
    print("  %s:" % case_label)
    print("    保留组 %.0f 人 | 周损失 %.2f 元 | 52 周机会成本 %.2f 元 (%.2f 万元)" % (
        ACTIVE_MEMBERS * HOLDOUT_FRAC, weekly_loss, total_loss, total_loss / 10000))
    print("    同稳态下若被 14 天读数误砍, 全量放弃收益 %.2f 元 (%.1f 万元)" % (forgone, forgone / 10000))
    print("    对照保费 / 被保护收益 = %.4f (等于保留比例本身, 与稳态增益无关)" % (total_loss / forgone))

grid = pd.DataFrame([
    {"frac": f, "weeks": w, "cost_yuan": holdout_opportunity_cost(f, w, 0.02)}
    for f in (0.02, 0.05, 0.10) for w in (12, 26, 52)
]).sort_values(["frac", "weeks"]).reset_index(drop=True)
grid["frac_pct"] = grid["frac"].map(lambda v: "%.0f%%" % (v * 100))
grid["cost_wan"] = grid["cost_yuan"].map(lambda v: "%.2f" % (v / 10000))
print("  保留比例 x 周数 的代价网格(稳态 2%, 单位 元 / 万元):")
GRID_COLS = ["frac_pct", "weeks", "cost_yuan", "cost_wan"]
print(grid[GRID_COLS].to_string(index=False))

base_cost = holdout_opportunity_cost(0.01, 4, 0.02)
quad_cost = holdout_opportunity_cost(0.04, 20, 0.02)
ratio_lin = quad_cost / base_cost
homogeneity = holdout_opportunity_cost(0.03, 9, 0.02) / holdout_opportunity_cost(0.01, 3, 0.02)
print("  线性检验: cost(4%%,20周)/cost(1%%,4周) = %.6f, 而 (4/1)x(20/4) = %.6f" % (ratio_lin, 4.0 * 5.0))
print("  齐次检验: cost(3%%,9周)/cost(1%%,3周) = %.6f = 3x3 = %.6f" % (homogeneity, 9.0))

available = ACTIVE_MEMBERS * (1 - HOLDOUT_FRAC)
mde_inflation = float(np.sqrt(ACTIVE_MEMBERS / available))
extra_sample_needed = ACTIVE_MEMBERS / available - 1
print("  挤出效应: 保留组 %.0f 人在对照期内不可再被其他实验当测试集 -> 可用样本 %.0f" % (
    ACTIVE_MEMBERS * HOLDOUT_FRAC, available))
print("  其他实验的 MDE 因此抬高 %.2f%%, 要恢复原 MDE 需要多 %.2f%% 的样本或实验周期" % (
    (mde_inflation - 1) * 100, extra_sample_needed * 100))


# ====================================================================
# 5. 污染检测: 并行实验命中保留组 -> 长期对照失效, 可归因窗口被截断
# ====================================================================

print()
print("=" * 78)
print("[5] 污染检测: 保留组被并行实验命中 -> 可归因周数截断")
print("=" * 78)

HOLDOUT_N = int(ACTIVE_MEMBERS * HOLDOUT_FRAC)


def contamination_scan(specs, steady, weeks=OBS_WEEKS, seed=SEED + 5):
    """specs: (实验名, 首次命中保留组的周序号 1-indexed, 命中保留组的人数比例).

    第 t 周的 uplift 读数 = steady x (1 - 到第 t 周为止已泄漏进保留组的并集人数占比).
    可归因窗口 = 并集占比首次 >0 之前的周数.
    """
    r = np.random.default_rng(seed)
    ids = sorted(e for e, _, _ in specs)
    masks = {}
    for exp_id in ids:
        share = dict((e, s) for e, _, s in specs)[exp_id]
        masks[exp_id] = r.random(HOLDOUT_N) < share

    rows = []
    for exp_id, first_week, share in sorted(specs, key=lambda s: s[0]):
        touched = masks[exp_id]
        others = np.zeros(HOLDOUT_N, dtype=bool)
        for other_id in ids:
            if other_id != exp_id:
                others = others | masks[other_id]
        rows.append({
            "exp": exp_id,
            "first_touch_week": first_week,
            "touch_share": share,
            "touched_holdout": int(touched.sum()),
            "overlap_counted_by_side": int((touched & others).sum()),
        })
    table = pd.DataFrame(rows)

    hit_count = np.zeros(HOLDOUT_N, dtype=int)
    for exp_id in ids:
        hit_count = hit_count + masks[exp_id].astype(int)
    union_leak = hit_count >= 1
    multi_leak = hit_count >= 2

    union_by_week = np.zeros(weeks + 1, dtype=int)
    running = np.zeros(HOLDOUT_N, dtype=bool)
    for t in range(1, weeks + 1):
        for exp_id, first_week, _ in specs:
            if first_week == t:
                running = running | masks[exp_id]
        union_by_week[t] = int(running.sum())

    contaminated = bool(union_leak.any())
    if contaminated:
        first_bad_week = int(np.argmax(union_by_week[1:] > 0)) + 1
    else:
        first_bad_week = weeks + 1
    clean_weeks = first_bad_week - 1
    measured = np.array([steady * (1 - union_by_week[t] / HOLDOUT_N) for t in range(1, weeks + 1)])
    return {
        "table": table,
        "touched_total": int(union_leak.sum()),
        "touched_share": float(union_leak.mean()),
        "multi_touched": int(multi_leak.sum()),
        "overlap_by_side": int(table["overlap_counted_by_side"].sum()),
        "first_bad_week": first_bad_week,
        "clean_weeks": clean_weeks,
        "measured_mean": float(measured.mean()),
        "dilution": float(measured.mean() / steady - 1),
        "verdict": CONTAM_CODE if contaminated else CLEAN_CODE,
    }


SPECS = [
    ("exp-A-新客首单券", 9, 0.38),
    ("exp-B-会员积分改版", 21, 0.27),
    ("exp-C-推荐重排分流", 14, 0.0),
]
scan = contamination_scan(SPECS, 0.02)
print("  重叠表:")
print(scan["table"].to_string(index=False))
print("  命中保留组人数 %.0f (%.2f%%) | 被 >=2 个实验同时命中 %.0f 人 | 按实验侧计数的重叠次数合计 %.0f" % (
    scan["touched_total"], scan["touched_share"] * 100, scan["multi_touched"], scan["overlap_by_side"]))
print("  首次污染发生在第 %d 周 -> 可归因周数被截断到第 %d 周 (仅 %d/%d = %.1f%% 的窗口可用)" % (
    scan["first_bad_week"], scan["clean_weeks"], scan["clean_weeks"], OBS_WEEKS,
    scan["clean_weeks"] / OBS_WEEKS * 100))
print("  整窗 52 周读到的稳态效应 = %.4f%% (真值 2.0000%%), 稀释 %.2f%%, 低估 %.3fpp -> 判定 %s" % (
    scan["measured_mean"] * 100, scan["dilution"] * 100,
    (0.02 - scan["measured_mean"]) * 100, scan["verdict"]))

scan_clean = contamination_scan(
    [("exp-D-仅处理组分流", 6, 0.0), ("exp-E-仅处理组分流", 30, 0.0)], 0.02, seed=SEED + 6)
print("  反向对照(两个并行实验均未命中保留组): 命中 0 人, 可归因窗口 %d/%d 周 -> 判定 %s" % (
    scan_clean["clean_weeks"], OBS_WEEKS, scan_clean["verdict"]))


# ====================================================================
# 6. 必须与大盘同期变化联合判读
# ====================================================================

print()
print("=" * 78)
print("[6] 大盘同期判读: 大盘在实验窗口内 +3.00% 增长, 策略稳态 +2.00%, 保留组自身组成漂移 -1.00%")
print("=" * 78)

PRE_WEEKS = 24
EXP_WEEKS = OBS_WEEKS
MARKET_GROWTH = 0.03
STRATEGY_STEADY = 0.02
HOLDOUT_DRIFT = -0.01
LOG_NOISE = 0.002
TREND_DRIFT_RATIO = 0.25       # 漂移达到待估效应的 25% 就视为不可忽略
TREND_FLOOR = TREND_DRIFT_RATIO * STRATEGY_STEADY


def make_levels(with_drift, seed):
    """周级水平序列: 前期为平稳基线, 实验窗口内大盘 +3%, 处理组另加稳态 +2%, 保留组另漂 -1%."""
    r = np.random.default_rng(seed)
    total = PRE_WEEKS + EXP_WEEKS
    idx = np.arange(total, dtype=float)
    k = np.clip(idx - PRE_WEEKS + 1, 0, EXP_WEEKS)
    market_factor = (1 + MARKET_GROWTH) ** (k / EXP_WEEKS)
    drift_factor = (1 + HOLDOUT_DRIFT) ** (k / EXP_WEEKS) if with_drift else np.ones(total)
    uplift_factor = np.where(idx >= PRE_WEEKS, 1 + STRATEGY_STEADY, 1.0)
    market = 100.0 * market_factor * r.normal(1.0, LOG_NOISE, total)
    holdout = 100.0 * market_factor * drift_factor * r.normal(1.0, LOG_NOISE, total)
    treatment = 100.0 * market_factor * uplift_factor * r.normal(1.0, LOG_NOISE, total)
    return idx, k, market_factor, drift_factor, uplift_factor, market, holdout, treatment


def ols_slope(t, y):
    A = np.column_stack([np.ones_like(t, dtype=float), t.astype(float)])
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    resid = y - A @ beta
    dof = len(y) - 2
    s2 = float(resid @ resid) / dof
    cov = s2 * np.linalg.inv(A.T @ A)
    return float(beta[1]), float(np.sqrt(cov[1, 1])), dof


def slope_diff_test(t, y1, y2):
    b1, se1, dof1 = ols_slope(t, y1)
    b2, se2, _ = ols_slope(t, y2)
    diff = b1 - b2
    se = float(np.sqrt(se1 ** 2 + se2 ** 2))
    dof = 2 * dof1
    tstat = diff / se
    pval = float(2 * stats.t.sf(abs(tstat), dof))
    mde_drift = float(np.expm1(1.96 * se * EXP_WEEKS))
    return b1, b2, diff, se, tstat, pval, mde_drift


def trend_readout(with_drift, seed):
    idx, k, market_factor, drift_factor, uplift_factor, market, holdout, treatment = make_levels(with_drift, seed)
    pre = slice(0, PRE_WEEKS)
    post = slice(PRE_WEEKS, PRE_WEEKS + EXP_WEEKS)
    tail3 = slice(-3, None)
    base3 = slice(PRE_WEEKS - 3, PRE_WEEKS)
    own_read = float(np.mean(treatment[tail3]) / np.mean(treatment[base3]) - 1)
    own_struct = float(np.mean(uplift_factor[tail3] * market_factor[tail3]) / np.mean(market_factor[base3]) - 1)
    market_part = float(np.mean(market_factor[tail3]) / np.mean(market_factor[base3]) - 1)
    level_gap = float(np.mean(treatment[post] / holdout[post] - 1))
    level_gap_struct = float(np.mean(uplift_factor[post] / drift_factor[post] - 1))
    drift_part = float(np.mean(1.0 / drift_factor[post]) - 1)
    b_h, b_m, d_slope, se_slope, t_slope, p_slope, mde_drift = slope_diff_test(
        k[post], np.log(holdout[post]), np.log(market[post]))
    gap_post = float(np.mean(np.log(treatment[post]) - np.log(market[post])))
    gap_pre = float(np.mean(np.log(treatment[pre]) - np.log(market[pre])))
    market_adj = float(np.expm1(gap_post - gap_pre))
    measured_drift = float(np.expm1(d_slope * EXP_WEEKS))
    fired = bool(p_slope < ALPHA and abs(d_slope) * EXP_WEEKS >= TREND_FLOOR)
    verdict = TREND_CODE if fired else TREND_OK_CODE
    return {
        "own_read": own_read, "own_struct": own_struct, "market_part": market_part,
        "level_gap_read": level_gap, "level_gap_struct": level_gap_struct, "drift_part": drift_part,
        "market_adj_read": market_adj, "slope_holdout": b_h, "slope_market": b_m,
        "slope_diff": d_slope, "slope_se": se_slope, "slope_t": t_slope, "slope_p": p_slope,
        "measured_drift": measured_drift, "mde_drift": mde_drift, "fired": fired, "verdict": verdict,
    }


tr = trend_readout(True, SEED + 7)
tr_null = trend_readout(False, SEED + 8)
print("  真实设定: 大盘窗口内 %+.2f%% / 策略稳态 %+.2f%% / 保留组组成漂移 %+.2f%%" % (
    MARKET_GROWTH * 100, STRATEGY_STEADY * 100, HOLDOUT_DRIFT * 100))
print("  读数 A 只看处理组自身前后差      : %+.2f%% -> 高估 %.2fpp, 是真值的 %.2fx (其中大盘占 %.2fpp)" % (
    tr["own_read"] * 100, (tr["own_read"] - STRATEGY_STEADY) * 100,
    tr["own_read"] / STRATEGY_STEADY, tr["market_part"] * 100))
print("  读数 B 处理组 vs 保留组同期水平差: %+.2f%% -> 高估 %.2fpp (对照自己就在漂, 漂移项占 %.2fpp)" % (
    tr["level_gap_read"] * 100, (tr["level_gap_read"] - STRATEGY_STEADY) * 100, tr["drift_part"] * 100))
print("  实验窗口内趋势核对: 保留组周斜率 %.6f vs 大盘 %.6f, 差 %.6f (se %.6f), t %.2f, p %.4f" % (
    tr["slope_holdout"], tr["slope_market"], tr["slope_diff"], tr["slope_se"],
    tr["slope_t"], tr["slope_p"]))
print("  判据: p<%.2f 且 |漂移| >= %.0f%% x 待估效应 = %.2fpp; 实测漂移 %.2fpp, 可检出下限 ±%.2fpp" % (
    ALPHA, TREND_DRIFT_RATIO * 100, TREND_FLOOR * 100, tr["measured_drift"] * 100, abs(tr["mde_drift"]) * 100))
print("  -> 判定 %s (显著性门 %s / 量级门 %s)" % (
    tr["verdict"], "过" if tr["slope_p"] < ALPHA else "不过",
    "过" if abs(tr["slope_diff"]) * EXP_WEEKS >= TREND_FLOOR else "不过"))
print("  读数 C 处理组与大盘指数联合判读  : %+.2f%% (真值 %+.2f%%, 差 %.2fpp)" % (
    tr["market_adj_read"] * 100, STRATEGY_STEADY * 100,
    (tr["market_adj_read"] - STRATEGY_STEADY) * 100))
print("  反向对照(保留组无组成漂移): 斜率差 t %.2f, p %.4f, 实测漂移 %.2fpp -> 判定 %s" % (
    tr_null["slope_t"], tr_null["slope_p"], tr_null["measured_drift"] * 100, tr_null["verdict"]))


# ====================================================================
# 断言: 每条都对应上面一个被宣称的机制, 任一条不成立即退出码非 0
# ====================================================================

assert verdicts["会员体系"]["verdict"] == NOVELTY_CODE, novelty_j["verdict"]
assert 3.5 <= novelty_j["ratio"] <= 4.5, "新奇效应虚高倍数应约 4 倍, 实测 %.3f" % novelty_j["ratio"]
assert novelty_j["significant"] and novelty_j["material"]
assert verdicts["推荐算法迭代"]["verdict"] == LEARNING_CODE, learning_j["verdict"]
assert learning_j["early_mean"] < 0 < learning_j["late_mean"], "学习效应必须短期判负长期判正"
assert (learning_j["late_mean"] - learning_j["early_mean"]) >= 0.05
assert learning_j["significant"] and learning_j["material"]
assert verdicts["定价模型"]["verdict"] == STABLE_CODE, "稳态序列必须判 STABLE, 实测 %s" % stable_j["verdict"]
assert not (stable_j["significant"] and stable_j["material"]), "稳态序列不得同时过两门"
assert abs(stable_j["drift"]) < DRIFT_FLOOR, "稳态序列的 drift 必须落在量级门之下"
assert gated_rate <= sig_only_rate, "量级门只会减少报警: %.3f > %.3f" % (gated_rate, sig_only_rate)
assert sig_only_rate <= 0.15 and gated_rate <= 0.02
assert abs(ratio_lin - 20.0) < 1e-9, "机会成本必须随保留比例与周数线性增长"
assert abs(homogeneity - 9.0) < 1e-9, "cost(f,w) 必须是 f 与 w 的一次齐次函数"
assert abs(holdout_opportunity_cost(0.05, 52, 0.02) / forgone_gain_if_killed(0.02) - 0.05) < 1e-12, \
    "对照保费必须恰等于保留比例"
assert abs(mde_inflation - 1 / np.sqrt(1 - HOLDOUT_FRAC)) < 1e-12 and mde_inflation > 1.0
assert scan["verdict"] == CONTAM_CODE and scan["touched_total"] > 0
assert scan["overlap_by_side"] > 0 and scan["multi_touched"] > 0, "重叠必须真的存在"
assert scan["clean_weeks"] == 8, "可归因窗口应被截断到第 8 周, 实测 %d" % scan["clean_weeks"]
assert scan["measured_mean"] < 0.02 and abs(scan["measured_mean"] - 0.02 * (1 - scan["touched_share"])) < 0.004
assert scan_clean["verdict"] == CLEAN_CODE and scan_clean["clean_weeks"] == OBS_WEEKS
assert tr["verdict"] == TREND_CODE, tr["verdict"]
assert tr["fired"] is True and tr_null["fired"] is False, "趋势判据必须能报也能不报"
assert tr["own_read"] > tr["level_gap_read"] > STRATEGY_STEADY
assert abs(tr["own_read"] - tr["own_struct"]) < 0.005, "读数 A 应与无噪声结构值一致, 实测差 %.4f" % (
    tr["own_read"] - tr["own_struct"])
assert abs(tr["level_gap_read"] - tr["level_gap_struct"]) < 0.005
assert abs(tr["measured_drift"] - HOLDOUT_DRIFT) < 0.004, "趋势核对应把 -1%% 漂移读回来, 实测 %.4f" % tr["measured_drift"]
assert abs(tr["market_adj_read"] - STRATEGY_STEADY) < 0.004, "联合判读应回到稳态真值 2%%, 实测 %.4f" % tr["market_adj_read"]
assert tr_null["market_adj_read"] > STRATEGY_STEADY * 0.5
assert abs(tr_null["measured_drift"]) < TREND_FLOOR, "无漂移夹具的实测漂移必须落在量级门内"


print()
print("[汇总判定码] " + ", ".join([
    "%s=%s" % (label, verdicts[label]["verdict"]) for label, _, _, _ in CASES
] + ["holdout=%s" % scan["verdict"], "trend=%s" % tr["verdict"], "trend_null=%s" % tr_null["verdict"]]))
print("[✓] Skill-Long-Term-Holdout-Group-Design 测试通过")
```

## ④ 技能关联

- **前置（prerequisite）**：[[Skill-Experiment-Data-Quality-Guard]]（周级 uplift 序列缺周、口径漂移或分流不均时，drift 与 p 值都无从计算，瞬态判据会稳定给出错误判定）、[[Skill-Bayesian-AB-Testing]]（长期窗口上的「先别下结论」需要序贯判定框架来支撑，而不是把固定 14 天读数硬拉到 52 周）
- **延伸（extends）**：[[Skill-Network-Effect-Experiments]]（保留组成员通过网络外溢间接受益，是 ③ 重叠表之外更难查的第二类污染）、[[Skill-Agentic-AB-Testing]]（保留组实验占用登记与污染巡检可由 Agent 周期执行，③ 的 `CONTAMINATED` 判定就是可自动化的规则）
- **可组合（combinable）**：[[Skill-CUPED-Variance-Reduction]]（用保留组的历史周贡献做协变量缩短稳态判定所需周数，直接压低 ③ 打印的 42.43 万元机会成本）、[[Skill-Geo-Incrementality-DML]]（个体级长期对照与地理级增量测量互为交叉验证：前者判瞬态，后者判大盘漂移，对应 ③ 的 `NEEDS_CONCURRENT_CONTROL`）、[[Skill-Switchback-Experiment-Design]]（无法长期保留个体对照时——如仓配与定价这类共享资源场景——用时间片切换替代永久保留组，代价按 ③ 的成本公式换算）

## ⑤ 商业价值评估

- **收益（可避免的错判，③ 打印）**：稳态 2% 的策略被 14 天读数误砍 → 放弃 `120000 × 0.02 × 68 × 52 = 8486400.00 元（848.6 万元）/年`；稳态 5%（③ 实测 +4.97%）的推荐算法迭代被误砍 → 放弃 `120000 × 0.05 × 68 × 52 = 21216000.00 元（2121.6 万元）/年`。新奇效应侧的收益是避免按 **+8.17%** 而非 **+2.01%** 排预算，即 **4.07 倍**的虚高不再进全年计划。
- **成本（负项，必须与收益同表陈述）**：
  - 机会成本 = `参与人数 × 保留比例 × 稳态增益 × 人均周贡献(68 元) × 周数`；5% × 52 周 → 稳态 2% 为 `424320.00 元（42.43 万元）`，稳态 5% 为 `1060800.00 元（106.08 万元）`。③ 断言该式对保留比例与周数**一次齐次**（比值 20.000000 / 9.000000），所以这笔钱不能用「反正不多」搪塞——它随档位线性放大。
  - 挤出成本 = 保留组 6000 人在对照期内不可再被其他实验当测试集，可用样本 120000 → 114000，其他实验 MDE **+2.60%**，恢复需多 **5.26%** 样本或周期。
  - 污染后的沉没成本 = 并行实验一旦在**第 9 周**命中保留组，可归因窗口只剩 **8/52（15.4%）**，此前积累周数在长期估计里作废，且稳态读数被稀释 **-42.77%**（1.1447% vs 2.0000%）。
  - **只报收益不报上列三项属选择性陈述**；本卡的判据本身也是这条纪律的产物（`STABLE` 与 `TREND_PARALLEL` 两个反向夹具就是用来防止把长期对照当成万能好处）。
- **净口径与决策阈值（③ 断言）**：`对照保费 / 被保护收益 = 0.0500`，恒等于保留比例、与稳态增益无关 ⇒ **当「按短期读数误砍策略」的概率 > 保留比例（5%）时，长期对照净值为正**。这是一条可检验的判据，不是口号。
- **未验证项**：1) 12 万活跃会员、68 元/人/周均为口径示例，未经企业真实数据核验；2) 新奇（设定 +8% → 稳态 +2%）与学习（设定 -1% → 稳态 +5%）的幅度、38% 与 27% 的并行实验命中占比、+3.00% 的大盘增长与 -1.00% 的保留组组成漂移，全部是合成夹具参数——③ 报的是「判据在这些参数下能否正确分辨并能不报警」，不是业务实测量级；3) 长期保留组的**合规与公平性**（同一批会员整整一年少拿权益、且被其他实验挤出测试池）本卡未量化，需另行评估；4) 大盘指数的可得性未验证，而 ③ 的读数 C（+2.03%）完全依赖它。
- **实施难度**：⭐⭐⭐⭐☆（③ 的判定逻辑共 431 行、只用 numpy/pandas/scipy；难在**治理**——保留组的实验占用登记、跨实验互斥审批、以及长期不动名单的组织意愿。5%×52 周意味着 6000 名会员整整一年少拿权益。）
- **优先级**：⭐⭐⭐⭐☆（02-A_B实验 域里唯一直接处理「时间维度上的因果效度」的卡；OL-08 会员体系与推荐迭代两条主链（J-08）的立项预算都靠它把 14 天读数换成稳态口径。缺口在**基础设施**而非方法：需先有周级 uplift 数据与保留组登记，故 `role_node` 记 UNMAPPED 作基础设计件。）
