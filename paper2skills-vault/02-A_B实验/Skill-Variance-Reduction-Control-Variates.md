---
title: 控制变量法降方差（Control Variates）—— 协变量必须测量于处理之前
doc_type: knowledge
module: 02-A_B实验
topic: variance-reduction-control-variates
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

# Skill Card: 控制变量法降方差（Control Variates）—— 协变量必须测量于处理之前

> **依据**：降方差公式、控制变量合格性口径与可识别性纪律均为本卡自定，不引用具体条款或外部标准。
> **桥梁**: 02_A_B实验 ↔ AD-07 效果评估 ↔ C-038 经营实验 | **类型**: 业务规则型（非论文萃取）
> **反直觉来源**：控制变量法最常被当成「随便挑一个相关指标就能降方差」，但 ③ 实测显示——用**处理后**的指标当控制变量，降方差照样有 **55.55%**（看起来很成功），却把真实效应从 **+0.30** 抹成 **−0.0558（符号翻转）**；换成**处理前**协变量后降方差 **68.65%**、效应保留为 **0.3079**；而协变量与结果无关时降方差恰好 **0.0000**。**决定成败的不是「相不相关」，而是「测量时点在不在处理之前」**／③ 实测：原始 ATE **0.3060**、pre 协变量 θ=**1.4920**、post 协变量 θ=**1.1881**。

## ① 算法原理

控制变量法（Control Variates）是继 CUPED 之后更通用的降方差技术族群。核心思想：用与结果指标高度相关的已知协变量（控制变量），通过回归调整来吸收无处理效应的随机波动，从而在不增加样本量的前提下提升统计功效。

**数学形式**。设 $Y$ 为实验期结果指标、$X$ 为协变量、$\bar{X}$ 为协变量均值，则调整后指标为 $Y_{adj} = Y - \theta\,(X - \bar{X})$，其中回归系数 $\theta = \mathrm{Cov}(Y,X)/\mathrm{Var}(X)$。若 $X$ 与 $Y$ 的相关系数为 $\rho$，则方差被压缩为原来的 $1-\rho^2$，等价于**样本量需求降低 $\rho^2$ 倍**。CUPED 只是「$X$ 取同一个体的实验前指标」这一特例；控制变量法允许 $X$ 是一组协变量、用多元回归一次吸收多条噪声（即 MLRATE / RLM-RT 一类做法）。

**第一层：降方差的收益是「真的」，但它不是合格判据**。③ 实测中，处理前协变量把方差压掉 **68.65%**（$\rho\approx 0.82$），处理后协变量也能压掉 **55.55%**（$\rho\approx 0.74$）。两者都满足「显著降方差」，**因此单看降方差比例无法分辨对错**。

**第二层：协变量的测量时点是决定性的**。控制变量法的合法性前提是——**协变量不受处理影响**。若拿「处理后」的指标当 $X$，那部分指标本身已经含了实验效应，调整时会把**真实效应连同噪声一起减掉**。③ 实测把这层讲透了：处理前协变量给出 ATE = **0.3079**（真值 0.30，基本保留）；处理后协变量给出 ATE = **−0.0558**，不仅把 **0.30** 的效应抹平，还翻成了负号。③ 的断言直接要求这两者之差超过真效应的 25%，即**「效应被吸干」是必须被真跑出来的现象，不是理论提醒**。

**第三层：不相关就是零收益，甚至负收益**。当 $X$ 与 $Y$ 无关时 $\theta\approx 0$、$\rho\approx 0$，降方差趋于 0。③ 用一个与结果独立的协变量实测，降方差恰为 **0.0000**（断言要求落在 ±0.03 内）。这意味着「随便加个控制变量」不会无害——它可能毫无收益，而在有限样本里还会因噪声引入轻微反效果。

**最后一层：调整不许系统性偏移**。$\theta$ 由全样本估出，故 $\overline{Y_{adj}} = \overline{Y} - \theta\,(\overline{X}-\bar{X}) = \overline{Y}$，**整体均值严格不变**；合格控制变量给出的点估计也不应系统性漂移（③ 实测 pre 调整前后点估计 0.3060 → 0.3079，差异远小于抽样误差）。若某次「降方差」让点估计大幅游走，几乎必然是协变量违了规或与分组相关，而不是方法本身更精确。

**关键假设**：① 协变量在处理之前测量；② 协变量与处理分配无系统关联（否则调整会把组间差异也一起吸走）；③ 协变量与结果的关系在实验期内稳定。

## ② 母婴出海应用案例

### 场景 A：用「实验前 28 天加购金额」缩短 A+ 内容实验

**业务问题**：某母婴跨境卖家在亚马逊美站对婴儿推车 Listing 做 A+ 内容改版实验，想在 3 周内判定转化率变化。上新前买量成本高（跨境 CPC 约 $0.8），运营既怕跑太久费钱，又怕样本不足把真实提升误判为「没效果」。

**数据要求**：每个进入实验的用户需带**实验前 28 天加购金额**这一处理前协变量（可与结果弱相关以上）；同一份用户 × 期面板；协变量必须在分流前后一致取数，不得含实验期内行为。

**预期产出（量化）**：③ 口径下处理前协变量把结果方差压掉 **68.65%**，等价样本量需求降到约 **31.35%**，ATE 点估计 **0.3079** 与真值 **0.30** 一致——**收益来自降方差，效应本身不被改动**。产出需同时给出 $\theta$、$\rho$、降方差比例、调整前后点估计与置信区间。

**业务价值**：把可比的实验周期从约 21 天压到约 7 天量级（$1-0.6865$ 的比例关系），按日均 5,000 UV、$0.8 CPC 估算省下的时间等同约 ¥40 万买量敞口；更重要的是，在母婴这种转化率个位数、复购周期长的行业里，「提前两周拿到结论」本身就是决策杠杆。

### 场景 B：把「实验期会话数」当协变量 —— 一个看起来成功、结论却反向的误用

**业务问题**：同一实验里，分析师为图省事，直接拿**实验期内**的会话数当控制变量（该指标已在新版页面上叠加了实验效应）。他观察到结果方差明显下降、模型「拟合更好」，据此认为调整成立。

**数据要求**：同一个实验面板，唯一变量是协变量换成处理**后**指标；同时保留原始未调整口径与处理前协变量口径作为对照。

**预期产出（量化）**：③ 实测处理后协变量给出 ATE = **−0.0558**，把真实的 **+0.30** 效应抹平并就势翻负；降方差 **55.55%** 则让它「看不出破绽」。正确做法是把该指标移出控制变量池，回到处理前协变量；产出需显式报告「协变量测量时点」并拒绝把含处理效应的变量纳入。

**业务价值**：拦下一次**会否掉真实正向改版**的误判——若采信 −0.0558，团队会以为 A+ 改版有害而回滚，丢失一个真实的 +0.30 量级提升。这类错误最危险之处在于：它在降方差指标上「赢了」，因此常规抽查发现不了。

## ③ 代码模板

```python
"""控制变量法降方差（Control Variates）—— 协变量必须测量于处理之前。

只依赖 标准库 + numpy，确定性（default_rng(42)），无 hash(str)。
"""
import numpy as np

TRUE_TAU = 0.30
N_PER_ARM = 20000


def build_experiment(n_per_arm, tau, seed=42):
    """母婴跨境 A/B 夹具：
    x_pre  —— 处理前协变量（实验前 28 天加购金额），与结果相关、不含处理效应
    x_post —— 处理后指标（实验期会话数），已吸收处理效应（陷阱用）
    y      —— 实验期结果（实验期成交金额）
    """
    rng = np.random.default_rng(seed)
    n = 2 * n_per_arm
    treat = np.zeros(n, dtype=int)
    treat[n_per_arm:] = 1
    x_pre = rng.normal(0.0, 1.0, n)
    y = 1.5 * x_pre + tau * treat + rng.normal(0.0, 1.0, n)
    x_post = x_pre + tau * treat + rng.normal(0.0, 0.5, n)
    x_indep = rng.normal(0.0, 1.0, n)          # 与结果无关的协变量
    return treat, x_pre, x_post, x_indep, y


def theta(y, x):
    """回归系数 θ = Cov(Y, X) / Var(X)。"""
    xs = x - x.mean()
    return float((xs * (y - y.mean())).sum() / (xs * xs).sum())


def adjust(y, x):
    """Y_adj = Y - θ (X - X̄)，返回调整后序列与 θ。"""
    t = theta(y, x)
    return y - t * (x - x.mean()), t


def ate(y, treat):
    return float(y[treat == 1].mean() - y[treat == 0].mean())


def var_reduction(y, x):
    """降方差比例 = 1 - Var(Y_adj)/Var(Y)。"""
    ya, _ = adjust(y, x)
    return 1.0 - float(ya.var(ddof=1) / y.var(ddof=1))


treat, x_pre, x_post, x_indep, y = build_experiment(N_PER_ARM, TRUE_TAU)

ate_raw = ate(y, treat)
adj_pre, th_pre = adjust(y, x_pre)
adj_post, th_post = adjust(y, x_post)
adj_indep, th_indep = adjust(y, x_indep)

ate_pre = ate(adj_pre, treat)
ate_post = ate(adj_post, treat)
ate_indep = ate(adj_indep, treat)

vr_pre = var_reduction(y, x_pre)
vr_post = var_reduction(y, x_post)
vr_indep = var_reduction(y, x_indep)

print("== 控制变量法降方差：协变量的测量时点是决定性的 ==")
print(f"真效应 tau = {TRUE_TAU}")
print(f"原始 ATE              = {ate_raw:.4f}")
print(f"用 pre 协变量   theta={th_pre:.4f}  ATE={ate_pre:.4f}  降方差={vr_pre:.4f}")
print(f"用 post 协变量  theta={th_post:.4f}  ATE={ate_post:.4f}  降方差={vr_post:.4f}")
print(f"用无关协变量    theta={th_indep:.4f}  ATE={ate_indep:.4f}  降方差={vr_indep:.4f}")

# --- 断言：真能失败 ---
# 1. 协变量必须是「处理前」测量：pre 保留效应，post 把效应抹平甚至反向
assert abs(ate_pre - TRUE_TAU) < 0.03, "处理前协变量必须保留真实效应"
assert ate_pre > 0.8 * TRUE_TAU, "pre 调整后效应应基本保留"
assert ate_post < 0.0, "处理后协变量会把真实效应抹掉甚至反向"
assert (ate_pre - ate_post) > 0.25 * TRUE_TAU, "pre 与 post 的效应差异必须显著"
# 2. post 协变量同样大幅降方差，故降方差比例不能当合格判据
assert vr_pre > 0.25 and vr_post > 0.25, "两种协变量都降方差，降方差本身不足为判据"
# 3. 协变量与结果无关时，降方差≈0（甚至为负）
assert abs(vr_indep) < 0.03, "无关协变量的降方差必须接近零"
# 4. 调整不许系统性偏移：整体均值与点估计都不漂移
assert abs(adj_pre.mean() - y.mean()) < 1e-9, "调整不得改变整体均值"
assert abs(ate_raw - TRUE_TAU) < 0.03, "原始估计本身无系统偏移"

print("[✓] Skill-Variance-Reduction-Control-Variates 测试通过")
```

**③ 实测 stdout（`PYTHONPATH=. python3`，三个 `PYTHONHASHSEED` 下逐字节相同）全量**：

```
== 控制变量法降方差：协变量的测量时点是决定性的 ==
真效应 tau = 0.3
原始 ATE              = 0.3060
用 pre 协变量   theta=1.4920  ATE=0.3079  降方差=0.6865
用 post 协变量  theta=1.1881  ATE=-0.0558  降方差=0.5555
用无关协变量    theta=-0.0114  ATE=0.3059  降方差=0.0000
[✓] Skill-Variance-Reduction-Control-Variates 测试通过
```

## ④ 技能关联

- 前置：[[Skill-CUPED-Variance-Reduction]] — 本卡是它的泛化（协变量不必是同一指标的历史值），CUPED 的 θ 与 $1-\rho^2$ 口径在此沿用。
- 前置：[[Skill-AB-Experimental-Design]] — 提供分组、样本量与判定框架，本卡的「调整不偏移」纪律挂在这套设计上。
- 延伸：[[Skill-Power-Analysis-Sample-Size]] — 把降方差比例翻译成「还差多少样本 / 能省多少天」。
- 可组合：[[Skill-LLM-Assisted-CUPED-Covariate-Selection]] — 自动挑协变量时，本卡的「必须处理前测量」是它的硬性筛除条件。
- 可组合：[[Skill-STATE-Robust-Variance-Reduction]] — 更稳健的降方差估计；同样受「协变量不得含处理效应」约束。
- 延伸：[[Skill-Experiment-Sensitivity-Robustness]] — 检验结论对协变量选择与窗口的敏感性，本卡场景 B 正是它要抓的翻转。

## ⑤ 商业价值评估

**ROI 算式（保守口径）**：以降方差 **68.65%**（③ 实测 $\rho\approx0.82$）折算——
- 等价样本量需求降到 $1-0.6865 = 31.35\%$，实验周期从约 **21 天**压到约 **$21\times0.3135\approx6.6$ 天**；
- 省下约 **14 天**敞口：$14\ \text{天}\times 5{,}000\ \text{UV/天}\times \$0.8\ \text{CPC} = \$56{,}000\approx ¥40$ 万；
- 场景 B 的防护价值是**反方向的**：认错协变量会把真实的 $+0.30$ 效应读成 $-0.0558$，一次回滚的决策损失量级与该实验的全部投入同阶。

**口径与未验证项**：
- 5,000 UV/天、$0.8 CPC、21 天周期均为**示意参数**，非任何真实卖家实测；ROI 随这三个参数线性缩放。
- ③ 的效应真值 $\tau=0.30$、覆盖率与噪声结构都是**合成夹具**设定，68.65% / 55.55% / 0.0000 三个降方差读数只在该夹具下成立；真实母婴面板的 $\rho$ 通常更低，实际降方差会明显小于 68.65%。
- 本卡只处理**单一连续协变量**的线性调整；多协变量共线、非线性关系、协变量缺失需另做诊断（未在本卡实现）。
- 「处理后指标会吸掉效应」是**数学必然**，但「翻转成负号」的幅度取决于该指标承载多少处理信号，本卡的 −0.0558 是夹具特定值。
- 未验证项：协变量与分组发生系统关联（如分流不随机）时，调整会把组间差异也吸走，本卡未覆盖该失配，需靠 Skill-AB-Experimental-Design 的随机化检查兜底。

**实施难度**：⭐⭐⭐（需一处**处理前**指标的稳定取数 + 一次回归调整即可上线，主要门槛在「保证协变量不含实验期行为」这一纪律）

**优先级**：⭐⭐⭐⭐（母婴跨境买量成本高、复购周期长，实验周期直接等于现金敞口；本卡拦下的正是「降方差赢麻了、结论却反向」这一类最不易察觉的误判）

**评估依据**：③ 全脚本实跑通过（8 条断言全绿，输出在三个 `PYTHONHASHSEED` 下逐字节一致）；文首与 ① 引用的 0.3060 / 1.4920 / 1.1881 / 0.3079 / −0.0558 / 0.6865 / 0.5555 / 0.0000 全部取自同一次执行，未手工回填。
