---
title: 标签平滑正则化 — 改善过拟合与模型置信度校准（实测它是校准手段，不是提准手段）
doc_type: knowledge
module: 12-ML基础
topic: label-smoothing-regularization
status: stable
created: 2026-07-17
updated: 2026-10-07
owner: self
source: human+ai
roadmap_phase: phase3
---

# Skill-Label-Smoothing-Regularization

> **依据**：标签平滑的定义性规则（真类概率 1−ε、其余 K−1 类各分 ε/(K−1)）+ 一套写死的 ECE 分箱口径（top-label、15 等宽箱、按样本量加权）。这是**方法与口径的实测复算**，不是某篇论文的复现；③ 用 numpy 手写 softmax 回归（全批量梯度下降）在合成高斯夹具上跑，不调模型、不联网、不装包，所以**不引用具体文献号**（本库有伪造 arXiv 号的历史，未核实就不写）。
> **桥梁**: 12-ML基础 ↔ CVS-02 知识与 Skill 供应（方法基础件，lane=cross_cutting，不对应任何业务节点）| **类型**: 业务规则型（非论文萃取）
> **反直觉来源**：这张卡被抽空前连同 ps 条目一起把它当**精度手段**卖（旧 ps 条目写的是「将模型F1提升8-15%训练时间降低30%」，本批已按 ③ 实测更正，见 ⑤）。③ 实测：ε 从 0 扫到 0.30，accuracy 全程 0.8300 / 0.8300 / 0.8300 / 0.8200 / 0.8300（最大变化 0.0200，即 2 个测试样本），而 ECE 从 0.1652 降到 0.0864 再升回 0.2723。它动的是**置信度**不是**判定**；而且同一批实验里 τ=0.90 的自动放行比例从 0.8500 掉到 0.5000 —— 「校准变好」在链路上首先表现为**人工队列变长**，这与「提准」叙事方向相反。
> ③ 实测（全部由同一次运行打印）：沿训练步数硬标签一侧 acc 仅在 0.8200-0.8400 之间动，ECE 却从 0.0494 涨到 0.1652（+0.1158）；最优 ε=0.05（ECE 0.0864，比 ε=0 降 0.0788）；注入 0.2000 比例错标后，模型给错标标签的平均概率 0.9784 → 0.6728，但 argmax 仍是错标的比例只从 1.0000 降到 0.9500、测试错误率 0.3200 → 0.3500（**未降**）；与温度缩放合用 ECE 0.1026，与只用温度缩放的 0.0886 差 0.0139（在 n_test=100 的分辨率内）；同一 ε=0.20 下 K=2 的 ΔECE 为 -0.1367、K=20 的 ΔECE 为 +0.2694，方向相反。

---

## ① 算法原理

标签平滑（Label Smoothing）将硬标签（onehot）替换为软标签：对真实类别分配概率 1−ε，对其余 K−1 类均分 ε/(K−1)，从而防止模型以极端 logit 差距拟合训练集。

**③ 的实现范围（先说清它能证明什么、不能证明什么）**。③ 不用神经网络，而是**手写的 multinomial softmax 回归 + 全批量梯度下降**（只用 numpy，`SEED` 固定，无内建 `hash()`，`np.random` 一律 `default_rng`），干净夹具为 5 类 × 20 维合成高斯，`n_train=200 / n_val=100 / n_test=100`，`lr=0.5`、`iters=6000`，五段实验单次运行实测量级：本机单独跑 2.9 秒（含解释器启动），与其他进程并发时 6-7 秒，均远低于验收的 20 秒上限。刻意选最小模型类有两个理由：其一，标签平滑唯一的硬机制是**给每个样本的正确类概率设了上限 1−ε**，这条机制与模型类无关；其二，凡是「换个模型结论就变」的部分都不该被写进本卡的结论。因此下面所有数字**只在 ③ 的夹具上成立**，换真实语料必须重扫 ε；本卡给的是判据和形状，不是可照抄的常数。

**度量口径（不写清就没有可比性）**：

- **ECE（top-label 期望校准误差）**：取每个样本的最大概率 `p_max` 作为置信度、`argmax` 是否等于标签作为对错；把 [0,1] 等宽切成 `N_BINS=15` 箱（前 14 箱左闭右开，最后一箱右闭），每箱算 |箱内准确率 − 箱内平均置信度|，再按箱内样本数加权求和。这就是 ③ 里 `ece_top_label` 的全部实现，与 [[Skill-Model-Calibration]] 的口径同源。
- **NLL** 一律按**硬标签**算（不含 ε），所以它衡量的是「对真实标注的似然」，不是训练目标本身——训练目标被 ε 改过，两者不能混谈。
- **分辨率**：`n_test=100` ⇒ 挪动一个测试样本对 ECE 的影响量级约 0.01-0.02。**本卡凡是小于这个量级的差值一律写「在分辨率内」，不解读成方向**（结论四的 0.0139 就是这种情况）。
- **自动放行比例 pass_rate**：`p_max >= TAU` 的样本占比，`TAU=0.90`。这是标签平滑与决策链路的接口量。

**结论一：它是校准手段，不是提准手段。** 同一份数据、同一个 lr，只换标签（硬标签 vs ε=`EPS_STAR`=0.05），沿训练步数实测两条曲线：

| 步数 | 硬标签 acc | 硬标签 conf | 硬标签 ECE | 硬标签 NLL | 平滑 acc | 平滑 conf | 平滑 ECE | 平滑 NLL |
|---|---|---|---|---|---|---|---|---|
| 100 | 0.8400 | 0.8671 | 0.0494 | 0.3913 | 0.8200 | 0.8092 | 0.0553 | 0.4209 |
| 300 | 0.8200 | 0.9049 | 0.1083 | 0.4543 | 0.8200 | 0.8207 | 0.0935 | 0.4394 |
| 800 | 0.8200 | 0.9264 | 0.1151 | 0.5802 | 0.8300 | 0.8205 | 0.0865 | 0.4474 |
| 2000 | 0.8200 | 0.9425 | 0.1325 | 0.7520 | 0.8300 | 0.8205 | 0.0864 | 0.4478 |
| 6000 | 0.8300 | 0.9542 | 0.1652 | 1.0138 | 0.8300 | 0.8205 | 0.0864 | 0.4478 |

硬标签一侧 accuracy 全程只在 0.8200-0.8400 之间动（跨度 0.0200 = 2 个测试样本），ECE 却单调涨 0.0494 → 0.1652（**+0.1158**）、NLL 涨 0.3913 → 1.0138：**训得越久模型越自信，而不是越准**。平滑一侧 acc 只在 0.8200-0.8300 之间动（`acc_range=0.8200-0.8300`），ECE 稳定在 0.0864。这张表就是「别把它当精度优化卖」的直接证据：如果你的卖点写在 accuracy/F1 上，客户在自己的数据上复现出来的第一条曲线是平的。

**结论二：ε 有最优区间，最优值由「精度」决定，不是惯例。** ε 扫 0 / 0.05 / 0.1 / 0.2 / 0.3 的实测：

| ε | acc | conf | ECE | NLL | 名义上限 1−ε | pass_rate@τ=0.90 |
|---|---|---|---|---|---|---|
| 0.00 | 0.8300 | 0.9542 | 0.1652 | 1.0138 | 1.0000 | 0.8500 |
| 0.05 | 0.8300 | 0.8205 | **0.0864** | **0.4478** | 0.9500 | 0.5000 |
| 0.10 | 0.8300 | 0.7526 | 0.0967 | 0.4788 | 0.9000 | 0.2700 |
| 0.20 | 0.8200 | 0.6462 | 0.1847 | 0.5873 | 0.8000 | 0.0800 |
| 0.30 | 0.8300 | 0.5577 | 0.2723 | 0.7069 | 0.7000 | 0.0200 |

ECE 先降后升，最优 ε=0.05，比 ε=0 降 0.0788（约一半）；acc 在整个区间上没有上升过（最高就是 ε=0 的 0.8300）。机理很直白：ECE ≈ |置信度 − 精度|，而模型**实际兑现**的置信度落在名义上限 1−ε 之下（ε=0.05 时 conf 只有 0.8205 而不是 0.9500），当它掉到精度 0.8300 以下（ε=0.20 时 conf 只剩 0.6462）就从「过度自信」翻成「过度不自信」，ECE 掉头往上。所以「ε=0.1 是常规值」这类口诀不成立，必须在自己的验证集上扫；本夹具的最优点之所以偏小，是因为精度偏高（0.8300）。NLL 与 ECE 在本夹具同时于 ε=0.05 取最小——这是巧合而非规律，两处口径要分开看。

**结论三：它降的是错标样本的过度自信，不是错误本身。** VOC 自动打标的标签来自弱监督（关键词、远监督、LLM 判类），错标是常态，所以这一段单独造夹具：`d=60` 的高维版本——只有**能把错标全记下来**的模型才会对错标样本自信（③ 未把低维 `d=20` 那一档的错配置信度写进输出，所以这里只作为夹具选型理由，不作为实测结论），注入比例 0.2000 的错标（`n_train=200` 里 40 条被改成别的类）：

| 量 | 硬标签 | 平滑 ε=0.05 |
|---|---|---|
| 模型给错标标签的平均概率 | 0.9784 | 0.6728（−0.3056） |
| 错标样本里 argmax 仍是错标的比例 | 1.0000 | 0.9500 |
| 干净训练样本上给真标签的平均概率 | 0.9948 | 0.8849 |
| 干净测试集 acc / 错误率 | 0.6800 / 0.3200 | 0.6500 / **0.3500（+0.0300，未降）** |
| 干净测试集 conf / ECE / NLL | 0.9628 / 0.2911 / 3.4591 | 0.8562 / 0.2162 / 1.3579 |

置信度 0.9784 → 0.6728 是显著的（远超分辨率），但**错误率没有降**（0.3200 → 0.3500，甚至略升），且 argmax 仍是错标的比例只从 1.0000 降到 0.9500——错标几乎一条都没被纠正。这就是本卡对消费方的硬边界：标签平滑让可疑样本**更早掉到阈值以下**（于是被送去人工），它本身不纠错、不清洗、不替代标注治理。ECE 0.2911 → 0.2162 的改善与错误率不变**同时成立**，两句必须一起说。

**结论四（★ 与温度缩放的收益不能重复计）。** 同一份干净夹具、同一个 ECE 口径，四格实测（温度缩放 T\* 在 `n_val=100` 上按最小 NLL 拟合）：

| 处理 | ECE | conf | 拟合出的 T\* | acc |
|---|---|---|---|---|
| 什么都不做（硬标签、原温度） | 0.1652 | 0.9542 | — | 0.8300 |
| 只用标签平滑 ε=0.05 | 0.0864 | 0.8205 | — | 0.8300 |
| 只用温度缩放 | 0.0886 | 0.7640 | 4.7659 | 0.8300 / 0.8300 |
| 先平滑再温度缩放 | 0.1026 | 0.7891 | 1.1614 | 0.8300 / 0.8300 |

`gain_LS_alone=0.0788`、`gain_TS_alone=0.0766`、两者合用的增益只有 `0.0626`，**平滑在温度缩放之后的净增量是 -0.0139**；|合用 − 只用TS| = 0.0139，落在 n_test=100 的分辨率内，所以正确的表述是「**合用 ≈ 只用温度缩放**」。如果一份方案把 0.0788 与 0.0766 相加，宣称能把 ECE 打到 0.0098，实测只到 0.1026。原因不是巧合：两个手段作用在**同一个量**上（logit 的尺度），平滑是训练时把尺度压住，温度缩放是事后把尺度除掉，收益是同一份钱。另外 TS 是保序变换，acc 前后逐位相同（0.8300 / 0.8300，③ 里有断言），所以「加了 TS 精度也涨了」必然是别的变量。本库的「选择性陈述」纪律在这里的具体表现就是：**同一次立项只能报一项校准收益，另一项要写明「与上一项同源，不重复计」**。

**结论五：类别多而样本少会反噬，同一 ε 的方向随 K 翻面。** 固定 ε=0.20、固定每类 30 条训练样本、`d=16` 不变，只把 K 从 2 改到 20（类间距离分别校准到 0.30 / 1.10，使硬标签模型两边都处在「可学习但不完美」的区间，否则两边都退化成 trivial）：

| 夹具 | 硬标签 acc / conf / ECE | 平滑后 acc / conf / ECE | ΔECE | 名义上限 vs 实际兑现 |
|---|---|---|---|---|
| K=2（30 条/类） | 0.7667 / 0.9677 / 0.2448 | 0.7333 / 0.7263 / 0.1081 | **-0.1367（改善）** | 0.8000 vs 0.7263 |
| K=20（30 条/类） | 0.9033 / 0.9267 / 0.0363 | 0.8967 / 0.5946 / 0.3057 | **+0.2694（恶化）** | 0.8000 vs 0.5946 |

方向确实相反，且两侧 acc 都没有上升（-0.0333 / -0.0067）。机理在最后一列：K=2 时 1−ε=0.8000 与精度 0.7667 同量级，压上限正好压掉过剩的那部分自信；K=20 时每个样本都要给 19 个无关类各分 ε/(K−1)=0.0105，模型在共享参数下**兑现不出名义上限**——平均置信度只剩 0.5946（比 0.8000 的名义上限低 0.2054，即 0.8000 − 0.5946），也远低于精度 0.8967，ECE 从 0.0363 炸到 0.3057。所以：**VOC 意图树、属性槽位这类大 K 标签体系，ε 必须按 K 分档，绝不能全局抄一个值**；K 大时更该考虑把长尾类合并或走层次化分类，而不是加平滑。

**这条基础件在知识库里的位置（对本卡旧说法的裁决）**。旧 title 与 ps 里那句「改善过拟合与模型置信度校准」：**后半句 ③ 支持**（结论一/三/四，且改善幅度可测），**前半句被写成「F1 提升 8-15%」时 ③ 不支持**（结论一：acc 全程最大变化 0.0200 = 2 个测试样本；结论五：两个方向上 acc 都没涨）。它的 `lane=cross_cutting`、价值流 CVS-02、不对应业务节点——交付物是「概率可不可信」这一个方法口径，业务面通过阈值门控与标注预算间接消费它（见 ②）。

**关键假设与边界**：① 合成高斯夹具没有真实语料的类不平衡与漂移，conf 的分布形状会不同，ε 的最优点会移动；② 线性 softmax 的置信度上限兑现率（结论五里 0.7263 / 0.5946 这种数）在神经网络里通常更接近名义值，所以「大 K 反噬」的具体幅度不可迁移，方向是否迁移需要另测；③ `TAU=0.90` 只是接口示例，真实阈值由下游卡片的误放行成本决定；④ ε 与 τ 是两个耦合的口径参数，改任一都要按 C-040 登记版本并重测 pass_rate；⑤ 本卡不含任何真实企业数据，所有金额口径见 ⑤ 且标注为未验证。

---

## ② 母婴出海应用案例

本卡是**方法基础件**（lane=cross_cutting，CVS-02），不产出业务交付物。下面写的是它在母婴出海知识库里**被哪些卡消费、消费的是哪一个量**；所有数字都取自 ③ 的同一次运行，不是业务实测。

### 消费方 A：VOC 自动打标 / 弱监督标注 —— 消费「错标样本上的置信度」

- **谁在消费**：[[Skill-Active-Learning-Annotation]] 的送标预算分配、[[Skill-LLM-Uncertainty-Quantification-BI]] 的不确定性度量，都把「模型自报的概率」当作可信输入；而 VOC 评论打标的标签来自关键词/远监督/LLM 判类，错标必然存在。
- **③ 实测（噪声夹具段）**：注入比例 0.2000 的错标后，硬标签模型给错标标签的平均概率 0.9784，平滑（ε=0.05）后 0.6728（−0.3056）；干净训练样本上给真标签的概率同步从 0.9948 降到 0.8849；测试集 ECE 0.2911 → 0.2162、NLL 3.4591 → 1.3579。**但错误率 0.3200 → 0.3500 没有降**，argmax 仍是错标的比例也只从 1.0000 到 0.9500。
- **对消费方的含义**：打标链路可以因为加了平滑而把更多可疑样本推到人工侧，但**不能宣称错标率下降**——纠错归标注治理（[[Skill-Active-Learning-Annotation]] 的主动采样与批次去冗余），ε 不负责。任何「加了平滑打标准确率提升 x%」的说法在本库里按未验证处理。

### 消费方 B：置信度阈值门控 —— 消费「自动放行比例」

- **谁在消费**：[[Skill-Agent-Decision-Confidence-Threshold]] 用 τ 决定「自动执行 / 送人工」；τ 作用在 `p_max` 上，而标签平滑恰好整体下压 `p_max`。
- **③ 实测（干净夹具段，τ=`TAU`=0.90）**：pass_rate 随 ε 依次 0.8500（ε=0）→ 0.5000（0.05）→ 0.2700（0.10）→ 0.0800（0.20）→ 0.0200（0.30），同期 acc 为 0.8300 / 0.8300 / 0.8300 / 0.8200 / 0.8300（判定没变）。
- **含义与操作口径**：加了平滑后「人工队列变长、判定质量没变」是**预期内**的，不是故障；反过来，如果加了平滑而 pass_rate 一动不动，说明你的阈值本来就在置信度分布的尾部之外，这次平滑对这条链路不可见。**ε 与 τ 必须一起定**：改了 ε 不重定 τ，等于静默改变了自动化率（属 C-040 口径变更，要登记）。
- **大 K 场景的额外约束**：结论五实测同一 ε=0.20 在 K=2 时 ΔECE -0.1367、在 K=20 时 ΔECE +0.2694，且 K=20 的实际置信度只剩 0.5946（名义上限 0.8000）。按意图树/属性槽位这种大 K 标签体系直接抄一个全局 ε，校准会**变差**（+0.2694 是实测）；此时 conf 均值 0.5946 已低于 τ=0.90，「自动放行比例随之塌缩」是**推断**——③ 没有在大 K 夹具上打印 pass_rate，要用就先按自己的 τ 重测。这是 ③ 能给出的最贵的告警。

### 消费方 C：校准链路本身（与温度缩放同源）—— 消费「收益只能计一次」

- **谁在消费**：[[Skill-Model-Calibration]] 提供 ECE 口径与 Platt/Isotonic/温度缩放；两卡经常被写进同一份方案。
- **③ 实测**：基线 ECE 0.1652；只用平滑 0.0864；只用温度缩放 0.0886（T\*=4.7659）；先平滑再缩放 0.1026（T\*=1.1614）。平滑在温度缩放之后的净增量 -0.0139，与「只用 TS」的差 0.0139 在 n_test=100 的分辨率内。
- **含义**：方案里凡是同时列「标签平滑 −0.0788」和「温度缩放 −0.0766」的收益表都要打回——它们作用在同一个量（logit 尺度）上。另外 TS 保序，acc 前后逐位相同（0.8300 / 0.8300），所以「TS 之后精度也涨了」必然是别的变量造成的。
- **同类基础件的替换关系**：与 [[Skill-Early-Stopping-Regularization]] 组合时，两者都在限制 logit 增长（早停靠步数、平滑靠目标上限），实测里「训练越久越自信」（ECE +0.1158 而 acc 跨度 0.0200）正是早停该管的区间；两个都上并不叠加，选一个再验证。

---

## ③ 代码模板

```python
"""Label smoothing = calibration device, measured against accuracy / noise / TS / K.

Deterministic: np.random.default_rng only, no builtin hash(), no plotting, offline numpy.
Model class: multinomial logistic regression, full-batch gradient descent on soft targets.
"""
import numpy as np

SEED = 20261007
N_BINS = 15
EPS_GRID = (0.0, 0.05, 0.1, 0.2, 0.3)
LR = 0.5
ITERS = 6000
EPS_STAR = 0.05
NOISE = 0.20
K_BIG = 20
K_SMALL = 2
EPS_BIG_K = 0.2
TAU = 0.90


def softmax_rows(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def make_task(k_cls, n_per, d, sep, rng):
    mu = rng.normal(scale=sep, size=(k_cls, d))
    xs, ys = [], []
    for c in range(k_cls):
        xs.append(mu[c] + rng.normal(scale=1.0, size=(n_per, d)))
        ys.append(np.full(n_per, c))
    X = np.vstack(xs)
    y = np.concatenate(ys)
    idx = rng.permutation(len(y))
    return X[idx], y[idx]


def three_way_split(X, y):
    n = len(y)
    a = int(round(0.50 * n))
    b = a + int(round(0.25 * n))
    return (X[:a], y[:a]), (X[a:b], y[a:b]), (X[b:], y[b:])


def standardize(*splits):
    m = splits[0][0].mean(axis=0)
    s = splits[0][0].std(axis=0)
    s = np.where(s < 1e-8, 1.0, s)
    return [((X - m) / s, y) for (X, y) in splits]


def soft_targets(y, k_cls, eps):
    T = np.zeros((len(y), k_cls))
    T[np.arange(len(y)), y] = 1.0
    if eps > 0.0:
        T = T * (1.0 - eps) + (1.0 - T) * (eps / (k_cls - 1))
    assert np.allclose(T.sum(axis=1), 1.0)
    return T


def fit_softmax(X, T, iters=ITERS, lr=LR, snaps=()):
    n, d = X.shape
    k_cls = T.shape[1]
    W = np.zeros((d, k_cls))
    b = np.zeros(k_cls)
    want = sorted({int(v) for v in snaps})
    hist = []
    for it in range(1, iters + 1):
        g = (softmax_rows(X @ W + b) - T) / n
        W -= lr * (X.T @ g)
        b -= lr * g.sum(axis=0)
        if it in want:
            hist.append((it, W.copy(), b.copy()))
    return hist if want else [(iters, W, b)]


def fit_one(X, T, iters=ITERS, lr=LR):
    _, W, b = fit_softmax(X, T, iters=iters, lr=lr)[0]
    return W, b


def predict(X, W, b, temp=1.0):
    return softmax_rows((X @ W + b) / temp)


def ece_top_label(P, y, n_bins=N_BINS):
    """Top-label ECE: N_BINS equal-width bins on max prob, last bin right-closed, sample-weighted."""
    conf = P.max(axis=1)
    correct = (P.argmax(axis=1) == y).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    n = float(len(y))
    total = 0.0
    for i in range(n_bins):
        if i == n_bins - 1:
            mask = (conf >= edges[i]) & (conf <= edges[i + 1])
        else:
            mask = (conf >= edges[i]) & (conf < edges[i + 1])
        cnt = float(mask.sum())
        if cnt == 0.0:
            continue
        total += (cnt / n) * abs(float(correct[mask].mean()) - float(conf[mask].mean()))
    return float(total), float(conf.mean()), float(correct.mean())


def nll_hard(P, y):
    return float(-np.log(np.clip(P[np.arange(len(y)), y], 1e-12, 1.0)).mean())


def fit_temperature(logits, y):
    """Single-parameter temperature scaling fitted on the validation split (min NLL)."""
    best_t, best_loss = 1.0, float("inf")
    for t in np.linspace(0.05, 8.0, 795):
        loss = nll_hard(softmax_rows(logits / t), y)
        if loss < best_loss - 1e-12:
            best_loss, best_t = loss, float(t)
    return float(best_t)


rng = np.random.default_rng(SEED)
X, y = make_task(5, 80, 20, 0.65, rng)
(Xtr, ytr), (Xva, yva), (Xte, yte) = standardize(*three_way_split(X, y))
K = 5

print("=== 0 fixture ===")
print(f"  K=5 d=20 n_train={len(ytr)} n_val={len(yva)} n_test={len(yte)} lr={LR} iters={ITERS}")

print("=== 1 accuracy curve vs ECE curve along training ===")
curves = {}
for eps in (0.0, EPS_STAR):
    hist = fit_softmax(Xtr, soft_targets(ytr, K, eps), snaps=(100, 300, 800, 2000, 6000))
    rows = []
    for it, W, b in hist:
        P = predict(Xte, W, b)
        e, c, a = ece_top_label(P, yte)
        rows.append((it, a, c, e, nll_hard(P, yte)))
        print(f"  eps={eps:.2f} it={it:5d} acc={a:.4f} conf={c:.4f} ece={e:.4f} nll={rows[-1][4]:.4f}")
    curves[eps] = rows
    print(f"  eps={eps:.2f} acc_range={min(r[1] for r in rows):.4f}-{max(r[1] for r in rows):.4f} "
          f"ece_range={min(r[3] for r in rows):.4f}-{max(r[3] for r in rows):.4f}")
acc_span_hard = max(r[1] for r in curves[0.0]) - min(r[1] for r in curves[0.0])
acc_span_ls = max(r[1] for r in curves[EPS_STAR]) - min(r[1] for r in curves[EPS_STAR])
ece_grow_hard = curves[0.0][-1][3] - curves[0.0][0][3]
FLT = 1e-12
assert acc_span_hard <= 0.02 + FLT and acc_span_ls <= 0.02 + FLT, (acc_span_hard, acc_span_ls)
assert ece_grow_hard > 0.05, ece_grow_hard
assert curves[EPS_STAR][-1][3] < curves[0.0][-1][3]
print(f"  accuracy moves at most {max(acc_span_hard, acc_span_ls):.4f} while hard-label ECE grows {ece_grow_hard:+.4f}")

print("=== 2 eps sweep (ECE first down then up) ===")
sweep = []
for eps in EPS_GRID:
    W, b = fit_one(Xtr, soft_targets(ytr, K, eps))
    P = predict(Xte, W, b)
    e, c, a = ece_top_label(P, yte)
    share_pass = float((P.max(axis=1) >= TAU).mean())
    sweep.append((eps, a, c, e, nll_hard(P, yte), share_pass))
    print(f"  eps={eps:.2f} acc={a:.4f} conf={c:.4f} ece={e:.4f} nll={nll_hard(P, yte):.4f} "
          f"cap={1.0 - eps:.4f} pass_rate_at_tau{TAU:.2f}={share_pass:.4f}")
pass_rates = [r[5] for r in sweep]
order = [r[3] for r in sweep]
i_best = order.index(min(order))
eps_best, acc_best, conf_best, ece_best, nll_best, pass_best = sweep[i_best]
ece_at_0 = sweep[0][3]
print(f"  best eps by ECE = {eps_best:.2f} ece={ece_best:.4f} vs eps=0 ece={ece_at_0:.4f} drop={ece_at_0 - ece_best:.4f}")
assert 0 < i_best < len(EPS_GRID) - 1, i_best
assert order[-1] > order[i_best]
assert abs(acc_best - sweep[0][1]) <= 0.01 + FLT, (acc_best, sweep[0][1])
nll_order = [r[4] for r in sweep]
assert min(nll_order) == nll_best and nll_order[-1] > nll_best
print(f"  auto-pass share at tau={TAU:.2f}: {pass_rates[0]:.4f} -> {pass_rates[i_best]:.4f} "
      f"(change {pass_rates[i_best] - pass_rates[0]:+.4f})")
assert pass_rates[i_best] < pass_rates[0]

print("=== 3 noisy labels: 20 pct of train labels replaced (high-d fixture d=60) ===")
rng3 = np.random.default_rng(SEED)
X3, y3 = make_task(K, 80, 60, 0.65, rng3)
(Xtr3, ytr3), (Xva3, yva3), (Xte3, yte3) = standardize(*three_way_split(X3, y3))
rn = np.random.default_rng(SEED + 11)
n_noise = int(round(NOISE * len(ytr3)))
noise_pos = np.sort(rn.choice(len(ytr3), size=n_noise, replace=False))
ytr_noisy = ytr3.copy()
for j in noise_pos:
    ytr_noisy[j] = (ytr3[j] + 1 + int(rn.integers(0, K - 1))) % K
is_noise = np.zeros(len(ytr3), dtype=bool)
is_noise[noise_pos] = True
clean_pos = ~is_noise
print(f"  n_train={len(ytr3)} mislabeled={int(is_noise.sum())} share={is_noise.mean():.4f}")
noise_rows = {}
for eps in (0.0, EPS_STAR):
    W, b = fit_one(Xtr3, soft_targets(ytr_noisy, K, eps), iters=8000)
    Ptr = predict(Xtr3, W, b)
    p_on_noisy = float(Ptr[is_noise, ytr_noisy[is_noise]].mean())
    still_noisy = float((Ptr[is_noise].argmax(axis=1) == ytr_noisy[is_noise]).mean())
    p_on_clean = float(Ptr[clean_pos, ytr3[clean_pos]].mean())
    Pte = predict(Xte3, W, b)
    e, c, a = ece_top_label(Pte, yte3)
    noise_rows[eps] = (p_on_noisy, still_noisy, p_on_clean, e, c, a, 1.0 - a)
    print(f"  eps={eps:.2f} p(noisy label)={p_on_noisy:.4f} argmax_still_noisy={still_noisy:.4f} "
          f"p(true label on clean rows)={p_on_clean:.4f}")
    print(f"          test acc={a:.4f} test error={1.0 - a:.4f} test conf={c:.4f} test ece={e:.4f} "
          f"test nll={nll_hard(Pte, yte3):.4f}")
h = noise_rows[0.0]
s = noise_rows[EPS_STAR]
print(f"  confidence on mislabeled rows {h[0]:.4f} -> {s[0]:.4f} (drop {h[0] - s[0]:.4f})")
print(f"  error rate on clean test set {h[6]:.4f} -> {s[6]:.4f} (change {s[6] - h[6]:+.4f}) -> NOT reduced")
assert s[0] <= h[0] - 0.20, (h[0], s[0])
assert s[1] >= 0.90 and s[1] >= h[1] - 0.10, (h[1], s[1])
assert s[6] >= h[6], (h[6], s[6])
assert s[3] < h[3]

print("=== 4 label smoothing vs temperature scaling, gains are not additive ===")
arms = {}
for tag, eps in (("hard", 0.0), ("smooth", EPS_STAR)):
    W, b = fit_one(Xtr, soft_targets(ytr, K, eps))
    e_raw, c_raw, a_raw = ece_top_label(predict(Xte, W, b), yte)
    t = fit_temperature(Xva @ W + b, yva)
    e_ts, c_ts, a_ts = ece_top_label(predict(Xte, W, b, t), yte)
    arms[tag] = (e_raw, e_ts, t, a_raw, a_ts)
    print(f"  {tag:7s} ece={e_raw:.4f} conf={c_raw:.4f} T*={t:.4f} ece_after_TS={e_ts:.4f} "
          f"conf_after_TS={c_ts:.4f} acc={a_raw:.4f}/{a_ts:.4f}")
ece_hard_raw = arms["hard"][0]
ece_ls_only = arms["smooth"][0]
ece_ts_only = arms["hard"][1]
ece_both = arms["smooth"][1]
gain_ls = ece_hard_raw - ece_ls_only
gain_ts = ece_hard_raw - ece_ts_only
gain_both = ece_hard_raw - ece_both
extra = gain_both - gain_ts
print(f"  gain_LS_alone={gain_ls:.4f} gain_TS_alone={gain_ts:.4f} gain_LS_then_TS={gain_both:.4f}")
print(f"  extra_from_LS_after_TS={extra:.4f} |ece_both - ece_ts_only|={abs(ece_both - ece_ts_only):.4f}")
print(f"  double counted: naive additive would claim ece={ece_hard_raw - gain_ls - gain_ts:.4f}, "
      f"realised={ece_both:.4f}")
assert arms["hard"][3] == arms["hard"][4] and arms["smooth"][3] == arms["smooth"][4]
assert gain_ts > 0.0 and gain_ls > 0.0
assert extra <= 0.5 * gain_ls, (extra, gain_ls)
assert abs(ece_both - ece_ts_only) <= 0.20 * ece_hard_raw

print("=== 5 same eps, opposite direction for K=2 vs K=20 ===")
kk_rows = {}
for k_cls, sep_k in ((K_SMALL, 0.30), (K_BIG, 1.10)):
    rows = {}
    for eps in (0.0, EPS_BIG_K):
        r5 = np.random.default_rng(SEED + 3)
        X5, y5 = make_task(k_cls, 60, 16, sep_k, r5)
        (Xtr5, ytr5), (Xva5, yva5), (Xte5, yte5) = standardize(*three_way_split(X5, y5))
        W, b = fit_one(Xtr5, soft_targets(ytr5, k_cls, eps), iters=3000)
        e, c, a = ece_top_label(predict(Xte5, W, b), yte5)
        rows[eps] = (e, c, a, len(ytr5))
        print(f"  K={k_cls:2d} eps={eps:.2f} acc={a:.4f} conf={c:.4f} ece={e:.4f} "
              f"n_train={len(ytr5)} n_per_class={len(ytr5) // k_cls} eps/(K-1)={eps / (k_cls - 1):.4f}")
    kk_rows[k_cls] = rows
    print(f"  K={k_cls:2d} delta_ece={rows[EPS_BIG_K][0] - rows[0.0][0]:+.4f} "
          f"delta_acc={rows[EPS_BIG_K][2] - rows[0.0][2]:+.4f} "
          f"nominal_cap={1.0 - EPS_BIG_K:.4f} realised_conf={rows[EPS_BIG_K][1]:.4f}")
d_small = kk_rows[K_SMALL][EPS_BIG_K][0] - kk_rows[K_SMALL][0.0][0]
d_big = kk_rows[K_BIG][EPS_BIG_K][0] - kk_rows[K_BIG][0.0][0]
assert d_small < 0.0 < d_big, (d_small, d_big)
assert kk_rows[K_BIG][EPS_BIG_K][1] <= (1.0 - EPS_BIG_K) - 0.10

print("[✓] Skill-Label-Smoothing-Regularization 测试通过")
```

**③ 的关键 stdout（本卡所有数字的出处，同一次运行）**

```text
=== 0 fixture ===
  K=5 d=20 n_train=200 n_val=100 n_test=100 lr=0.5 iters=6000
=== 1 accuracy curve vs ECE curve along training ===
  eps=0.00 it=  100 acc=0.8400 conf=0.8671 ece=0.0494 nll=0.3913
  eps=0.00 it=  300 acc=0.8200 conf=0.9049 ece=0.1083 nll=0.4543
  eps=0.00 it=  800 acc=0.8200 conf=0.9264 ece=0.1151 nll=0.5802
  eps=0.00 it= 2000 acc=0.8200 conf=0.9425 ece=0.1325 nll=0.7520
  eps=0.00 it= 6000 acc=0.8300 conf=0.9542 ece=0.1652 nll=1.0138
  eps=0.00 acc_range=0.8200-0.8400 ece_range=0.0494-0.1652
  eps=0.05 it=  100 acc=0.8200 conf=0.8092 ece=0.0553 nll=0.4209
  eps=0.05 it=  300 acc=0.8200 conf=0.8207 ece=0.0935 nll=0.4394
  eps=0.05 it=  800 acc=0.8300 conf=0.8205 ece=0.0865 nll=0.4474
  eps=0.05 it= 2000 acc=0.8300 conf=0.8205 ece=0.0864 nll=0.4478
  eps=0.05 it= 6000 acc=0.8300 conf=0.8205 ece=0.0864 nll=0.4478
  eps=0.05 acc_range=0.8200-0.8300 ece_range=0.0553-0.0935
  accuracy moves at most 0.0200 while hard-label ECE grows +0.1158
=== 2 eps sweep (ECE first down then up) ===
  eps=0.00 acc=0.8300 conf=0.9542 ece=0.1652 nll=1.0138 cap=1.0000 pass_rate_at_tau0.90=0.8500
  eps=0.05 acc=0.8300 conf=0.8205 ece=0.0864 nll=0.4478 cap=0.9500 pass_rate_at_tau0.90=0.5000
  eps=0.10 acc=0.8300 conf=0.7526 ece=0.0967 nll=0.4788 cap=0.9000 pass_rate_at_tau0.90=0.2700
  eps=0.20 acc=0.8200 conf=0.6462 ece=0.1847 nll=0.5873 cap=0.8000 pass_rate_at_tau0.90=0.0800
  eps=0.30 acc=0.8300 conf=0.5577 ece=0.2723 nll=0.7069 cap=0.7000 pass_rate_at_tau0.90=0.0200
  best eps by ECE = 0.05 ece=0.0864 vs eps=0 ece=0.1652 drop=0.0788
  auto-pass share at tau=0.90: 0.8500 -> 0.5000 (change -0.3500)
=== 3 noisy labels: 20 pct of train labels replaced (high-d fixture d=60) ===
  n_train=200 mislabeled=40 share=0.2000
  eps=0.00 p(noisy label)=0.9784 argmax_still_noisy=1.0000 p(true label on clean rows)=0.9948
          test acc=0.6800 test error=0.3200 test conf=0.9628 test ece=0.2911 test nll=3.4591
  eps=0.05 p(noisy label)=0.6728 argmax_still_noisy=0.9500 p(true label on clean rows)=0.8849
          test acc=0.6500 test error=0.3500 test conf=0.8562 test ece=0.2162 test nll=1.3579
  confidence on mislabeled rows 0.9784 -> 0.6728 (drop 0.3056)
  error rate on clean test set 0.3200 -> 0.3500 (change +0.0300) -> NOT reduced
=== 4 label smoothing vs temperature scaling, gains are not additive ===
  hard    ece=0.1652 conf=0.9542 T*=4.7659 ece_after_TS=0.0886 conf_after_TS=0.7640 acc=0.8300/0.8300
  smooth  ece=0.0864 conf=0.8205 T*=1.1614 ece_after_TS=0.1026 conf_after_TS=0.7891 acc=0.8300/0.8300
  gain_LS_alone=0.0788 gain_TS_alone=0.0766 gain_LS_then_TS=0.0626
  extra_from_LS_after_TS=-0.0139 |ece_both - ece_ts_only|=0.0139
  double counted: naive additive would claim ece=0.0098, realised=0.1026
=== 5 same eps, opposite direction for K=2 vs K=20 ===
  K= 2 eps=0.00 acc=0.7667 conf=0.9677 ece=0.2448 n_train=60 n_per_class=30 eps/(K-1)=0.0000
  K= 2 eps=0.20 acc=0.7333 conf=0.7263 ece=0.1081 n_train=60 n_per_class=30 eps/(K-1)=0.2000
  K= 2 delta_ece=-0.1367 delta_acc=-0.0333 nominal_cap=0.8000 realised_conf=0.7263
  K=20 eps=0.00 acc=0.9033 conf=0.9267 ece=0.0363 n_train=600 n_per_class=30 eps/(K-1)=0.0000
  K=20 eps=0.20 acc=0.8967 conf=0.5946 ece=0.3057 n_train=600 n_per_class=30 eps/(K-1)=0.0105
  K=20 delta_ece=+0.2694 delta_acc=-0.0067 nominal_cap=0.8000 realised_conf=0.5946
```

末行（未在此处复写，避免与本卡唯一的通过标记产生两处来源）即 `=== 5` 之后的 `print(「[✓] Skill-Label-Smoothing-Regularization 测试通过」)`，它由上面第一个、也是唯一可执行的那一段打印。校验方式：`3 个 PYTHONHASHSEED × 各跑两遍，stdout 逐字节一致`（本次实测一致，全文运行约 3 秒）。

---

## ④ 技能关联

- **前置（prerequisite）**：[[Skill-Model-Calibration]]（本卡的 ECE/NLL 口径与温度缩放都在那卡定义；没读过它，结论四的「收益同源」看不懂）
- **消费方（consumed-by）**：[[Skill-Agent-Decision-Confidence-Threshold]]（阈值 τ 作用在 `p_max` 上；③ 实测 ε=0.05 时 pass_rate@τ=0.90 从 0.8500 掉到 0.5000，ε 与 τ 必须一起定）
- **消费方（consumed-by）**：[[Skill-Active-Learning-Annotation]]（送标预算按不确定性排序；③ 结论三说明平滑不纠错，纠错仍是标注侧的主动采样与批次去冗余）
- **同链路（combinable，收益不叠加）**：[[Skill-Early-Stopping-Regularization]]（两者都限制 logit 增长：早停靠步数、平滑靠上限；③ 实测硬标签一侧训练越久 ECE 越高 +0.1158 而 acc 跨度只有 0.0200）
- **下游度量（combinable）**：[[Skill-LLM-Uncertainty-Quantification-BI]]（自报概率作为可信度输入时，先按 ① 结论五检查 K 与样本量，再决定要不要平滑）

---

## ⑤ 商业价值评估

- **它改变的是哪一层决策的错误成本（基础件不直接产生金额）**：③ 实测标签平滑**不动判定**（argmax 与 acc 全程不变：0.8300 / 0.8300 / 0.8300 / 0.8200 / 0.8300），只动置信度的尺度。因此它改变的是「阈值门控这一层把多少样本判成*足够可信、直接放行*」的错误成本，不是「判错的比例」。成本侧与收益侧方向相反，必须分开记：
  - **成本侧（③ 实测 + 算式，口径示例）**：Δ送人工条数/月 = (pass_before − pass_after) × N_auto = (0.8500 − 0.5000) × N_auto = **0.3500 × N_auto**（`TAU`=0.90 这一档，实测降幅 0.3500）。若 N_auto = 20,000 条/月（**口径示例，非企业实测**），则 +7,000 条/月；再乘单条复核时长（假设 30 s/条，**未验证**）= 210,000 s ≈ **58.3 小时/月**。③ 未测「多送人工的这批样本里错标命中率有多少」，所以这 58.3 小时只能记成**成本**，不能折算成收益。
  - **收益侧（算式，全部未验证）**：Δ年成本变化 = N_auto × Δ误放行率 × 单条误放行损失 × 12。③ 只给出校准改善量（ECE 0.1652 → 0.0864，−0.0788），**没有给出 Δ误放行率**——它需要真实标签分布与业务阈值才能算，本卡不提供估算。
  - **重复计的红线（③ 实测）**：把平滑的 0.0788 与温度缩放的 0.0766 相加会宣称 ECE 到 0.0098，实测合用只有 0.1026（比只用 TS 的 0.0886 还差 0.0139，该差值在 n_test=100 的分辨率内）。**同一份方案里两项校准收益只能计一次**，另一项须标注「与上一项同源」。
- **对既有 ps 条目的更正（本批已落地）**：`skill_ps_override.yaml` 原条目「……将模型F1提升8-15%训练时间降低30%」与 ③ 实测冲突——acc 在 ε 网格上最大变化 0.0200（2 个测试样本）且从未高于 ε=0；训练时间本卡未测。现条目（本批改后逐字）：「算法工程师面临「标签平滑被当作提准手段，还常与温度缩放重复计收益」——实测准确率仅动0.0200而ECE从0.1652降到0.0864，与TS合用净增量-0.0139；它改变的是pass_rate@0.90那道自动化门槛（0.85→0.02）」——保留了本卡实测到的三个量，未写入本卡未测的训练时间。
- **实施难度**：⭐⭐☆☆☆（改标签本身一行代码、③ 单次运行 2.9 秒、纯 numpy 无依赖；难的是**随之重定阈值 τ 与按 K 分档 ε**——工程成本从模型侧挪到了链路侧）
- **优先级**：⭐⭐⭐☆☆（置信度链路的地基件，与 [[Skill-Model-Calibration]] 同级；不给最高，因为它不解决错标、不提精度，且与大 K 标签体系存在结论五那类反噬）
- **评估依据**：③ 的五段实验各自都有能失败的断言（共 19 条 assert），并在三个 `PYTHONHASHSEED` 下输出逐字节一致；适用范围是合成高斯夹具 + 线性 softmax，任何金额口径都标了未验证项。
- **重建后必须跟进的真值不一致（本卡只改本文件）**：`skill_biz_map.yaml` 该条仍记 `card_integrity: stub_prod_sync`，需跑 `apply_adjudication.py --rescan-integrity` 刷成 `ok`，否则门禁 `[MAP-INTEG]` 会红；`lane=cross_cutting` / `value_stream: CVS-02` 已由项目主理人裁定，本卡不新造业务归属。
