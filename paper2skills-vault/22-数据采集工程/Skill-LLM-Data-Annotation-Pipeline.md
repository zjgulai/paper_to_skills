---
title: LLM-based Data Annotation Pipeline — LLM 辅助数据标注流水线
doc_type: knowledge
module: 22-数据采集工程
topic: llm-data-annotation-pipeline
status: stable
created: 2026-07-17
updated: 2026-10-04
owner: self
source: human+ai
roadmap_phase: phase3
---

# Skill Card: LLM 辅助数据标注流水线

> **依据**：LLM-as-annotator（廉价但有噪声）+ 弱监督标签聚合 + 主动学习复核 + 置信度校准的工程实践；判据由本卡 ③ 的确定性模拟实测标定（不调用任何真实 LLM）／**桥梁**: 22-数据采集工程 ↔ CVS-02 知识与Skill供应（能力供给件）／**类型**: 业务规则型（非论文萃取）

> **反直觉来源**：把「多找几个标注器投票」当万能药——但两个高相关的标注器等价于一个；而且「自评 100% 准确」很可能只是把噪声标签背了下来。／**③ 实测**：单源 A **0.6933** → 加一个与 A 一致率 **0.9817** 的高相关源只到 **0.6967**（增益 **+0.0033**），换成独立源到 **0.7650**（增益 **+0.0717**）；用噪声标签自评 **1.0000**、对真值只有 **0.6408**（虚高 **0.3592**）；无留出真值时校准被直接拒绝（True）。

## ① 算法原理

LLM 辅助标注流水线把大语言模型用作「廉价但有噪声」的标注器，结合弱监督（Weak Supervision）和主动学习（Active Learning）降低标注成本，同时维持标注质量。它先用模型给未标注数据打一版弱标签，再用弱监督把多个来源的标签聚合（投票或加权），最后用主动学习挑出最值得人工复核的样本，并用一小撮人工核验过的真值对置信度做校准。它的价值不在「让 LLM 替人标」，而在「把人的时间只花在刀刃上」；而这一切的前提是承认 LLM 标签是噪声、不是真值。本卡把这条流水线的三个判据写成可执行规则，全部由 ③ 的确定性模拟实测标定（固定噪声率、不调真实 LLM）。

**陷阱一 · 弱监督投票不是简单多数：两个高相关的标注器等价于一个。** 常见做法是「多接几个标注源然后投票」，但如果新源与已有源高度相关，它并不带来新信息。实测（600 样本、3 类标签）：单源 A 准确率 **0.6933**；三个源里把 B 换成与 A 高度相关的源（B 与 A 的一致率 **0.9817**，即 B 复用了 A 的 96% 错误），池子只到 **0.6967**，增益 **+0.0033**；同样三个源、换成与 A 独立的源（一致率 0.5867），则到 **0.7650**，增益 **+0.0717**。独立源的边际增益比高相关源大一个数量级——把「同一个人换个说法」当成第二个来源，约等于没加。

**陷阱二 · 用噪声标签自评会让评估指标虚高。** 把 LLM 的噪声标签（对真值做 20% 翻转）直接当真值去训练一个决策树，然后在训练集上拿这批噪声标签自评，准确率是 **1.0000**（模型把噪声背了下来）；而同一个模型对真值留出集的准确率只有 **0.6408**，虚高 **0.3592**。所以「自评 100%」既可能只是过拟合噪声、也可能什么都没说明；对外报告标注质量，必须用留出的、人工核验过的真值，而不是回看自己的标签。

**陷阱三 · 校准必须留出真值样本，否则拒绝产出。** 置信度校准要回答「模型说 0.9 置信时，真实准确率到底是多少」，做法是按置信度分位数分箱、逐箱统计经验准确率。缺少留出真值时，本卡实现显式抛错拒绝（实测拒绝标志 True）；若图省事拿训练集自己的噪声标签当「真值」来校准，得到经验准确率均值 **1.0000**，而用留出真值校准只有 **0.6408**——前者是被噪声与自己标签互相印证出来的假高。三条判据合起来的结论是：**噪声源只有配上独立真值，才谈得上质量；否则整套指标都在自我循环。**

## ② 母婴出海应用案例

**场景 A：Amazon 母婴品类 VOC 评论多标签标注**

- **业务问题**：每月约 3 万条评论要做「情感 + 意图」（退货原因 / 质量抱怨 / 好评晒单）标注，纯人工每条约 45 秒，成本高且排队，退货根因分析总是滞后。
- **数据要求**：未标注评论文本；一份人工核验过的小真值集（建议 ≥300 条、分层抽样）；标注源清单（LLM 初标 / 关键词规则 / 历史模型）。
- **预期产出（量化，按口径假设）**：LLM 出初标覆盖 100%，弱监督聚合多源，只把分歧样本送人工复检；按「分歧率约 15%」估算，人工标注量从 100% 降到约 15%，其余由模型承担并标明置信区间。
- **业务价值**：VOC 打标加速，退款根因与质量抱怨更快进入行动队列；**未验证**——节省比例强依赖真实分歧率，本卡只证明规则可执行，不证明该 15% 成立。

**场景 B：新品商品属性抽取与补齐（Product Attribute Completion）**

- **业务问题**：新品上架要补 30+ 个属性字段（材质 / 适用月龄 / 认证），人工逐条填写慢、口径不一，缺属性又直接影响搜索与推荐曝光。
- **数据要求**：商品文本（标题 / 详情 / 图片 OCR）+ 少量真值核验样本 + 属性 schema（每个字段的取值域）。
- **预期产出（量化，按口径假设）**：LLM 抽属性 + 多源投票聚合 + 置信度校准，低置信字段才送人工；按「自动填约 70%、人工只处理低置信项」估算，单 SKU 资料整理从约 20 分钟压到约 6 分钟。
- **业务价值**：属性齐全率提升，减少因字段缺失导致的曝光与转化损失；**未验证**——70% 自动化率与 6 分钟为示例口径，需在真实商品库上量。

## ③ 代码模板

```python
"""LLM 辅助标注流水线 —— 噪声标注 / 弱监督投票 / 置信度校准 的可执行判定。
依赖：numpy + scikit-learn；随机源固定（np.random.default_rng(42)），输出跨进程确定。
"""
from __future__ import annotations

import numpy as np
from sklearn.tree import DecisionTreeClassifier

RNG = np.random.default_rng(42)
N = 600
K = 3  # 标签类别数（例如 VOC 情感：负面 / 中性 / 正面）


# --------------------------------------------------------------------------
# 一 · 带噪声标注器（确定性模拟，不调真实 LLM）
# --------------------------------------------------------------------------
def noisy_channel(y_true, acc, rng, error_mask=None, wrong_offset=1):
    """给定真值表 + 固定噪声率，产出噪声标签。error_mask 可复用以制造相关性。"""
    n = len(y_true)
    if error_mask is None:
        error_mask = rng.random(n) > acc
    y_hat = y_true.copy()
    idx = np.nonzero(error_mask)[0]
    y_hat[idx] = (y_true[idx] + wrong_offset) % K  # 确定性翻转方向
    return y_hat, error_mask


def majority(label_matrix):
    """逐样本多数投票；平票取类别编号最小者（确定性）。"""
    n = label_matrix.shape[1]
    out = np.empty(n, dtype=int)
    for i in range(n):
        out[i] = int(np.argmax(np.bincount(label_matrix[:, i], minlength=K)))
    return out


def accuracy(pred, truth):
    return float(np.mean(pred == truth))


y_true = RNG.integers(0, K, N)

# A：基线标注器，准确率 0.70
y_a, mask_a = noisy_channel(y_true, acc=0.70, rng=RNG)

# B：与 A 高度相关。复用 A 的 96% 错误 + 在 A 判对的样本上再错 1%
mask_b = np.zeros(N, dtype=bool)
wrong_idx = np.nonzero(mask_a)[0]
keep = RNG.random(len(wrong_idx)) < 0.96
mask_b[wrong_idx[keep]] = True
correct_idx = np.nonzero(~mask_a)[0]
mask_b[correct_idx[RNG.random(len(correct_idx)) < 0.01]] = True
y_b, _ = noisy_channel(y_true, acc=None, rng=RNG, error_mask=mask_b)

# C0/C1：与 A 独立的标注器，同一噪声率 0.70
y_c0, _ = noisy_channel(y_true, acc=0.70, rng=RNG)
y_c1, _ = noisy_channel(y_true, acc=0.70, rng=RNG)

# 三个标注器池，只差一个成员：B 与 A 高度相关，C0/C1 与 A 独立。
pool_corr = majority(np.vstack([y_a, y_b, y_c1]))
pool_indep = majority(np.vstack([y_a, y_c0, y_c1]))

acc_a = accuracy(y_a, y_true)
acc_corr = accuracy(pool_corr, y_true)
acc_indep = accuracy(pool_indep, y_true)

agree_ab = float(np.mean(y_a == y_b))
agree_ac = float(np.mean(y_a == y_c0))
gain_corr = acc_corr - acc_a
gain_indep = acc_indep - acc_a

print("=== 弱监督投票：不是简单多数 ===")
print(f"[A]     单源 A                = {acc_a:.4f}")
print(f"[A+B+C] 含高相关源 B          = {acc_corr:.4f}  (增益 {gain_corr:+.4f})  B与A一致率 {agree_ab:.4f}")
print(f"[A+C+C] 全独立源             = {acc_indep:.4f}  (增益 {gain_indep:+.4f})  C与A一致率 {agree_ac:.4f}")

assert agree_ab > agree_ac, "构造前提：B 应与 A 更相关"
assert gain_indep > gain_corr, "独立源的增益必须大于高相关源"
assert gain_indep - gain_corr > 0.05, "两者差距应明显"
assert gain_corr < 0.03, "高相关源几乎不带来增益（两个相关源约等于一个）"


# --------------------------------------------------------------------------
# 二 · 用噪声标签自评会让指标虚高
# --------------------------------------------------------------------------
N2 = 2400
X = RNG.normal(size=(N2, 4))
w = np.array([1.5, -1.0, 0.7, -0.4])
score = X @ w + RNG.normal(scale=0.3, size=N2)
y_task = np.digitize(score, np.quantile(score, [0.33, 0.66]))  # 真值（可由 X 学出来）

# LLM 噪声标签：对真值做 20% 随机翻转
flip = RNG.random(N2) < 0.20
y_llm = y_task.copy()
flip_idx = np.nonzero(flip)[0]
y_llm[flip_idx] = (y_task[flip_idx] + 1) % 3

split = N2 // 2
Xtr, Xho = X[:split], X[split:]
ltr = y_llm[:split]
tho = y_task[split:]

clf = DecisionTreeClassifier(max_depth=None, random_state=42)
clf.fit(Xtr, ltr)  # 直接把噪声标签当真值训练

self_eval = accuracy(clf.predict(Xtr), ltr)      # 拿噪声标签自评（「看起来很好」）
true_eval = accuracy(clf.predict(Xho), tho)      # 对真值留出集评估（真相）

print("\n=== 用噪声标签自评 = 指标虚高 ===")
print(f"自评(对噪声标签) 准确率 = {self_eval:.4f}")
print(f"对真值留出集   准确率 = {true_eval:.4f}")
print(f"虚高幅度 = {self_eval - true_eval:+.4f}")

assert self_eval > true_eval + 0.10, "自评必须明显高于对真值的评估"
assert self_eval - true_eval > 0.10


# --------------------------------------------------------------------------
# 三 · 校准必须有留出真值，否则拒绝
# --------------------------------------------------------------------------
class UncalibratedError(RuntimeError):
    """缺少留出真值时，拒绝产出校准参数。"""


def fit_calibrator(conf, pred_class, holdout_truth, n_bins=5):
    """按分位数分箱：每箱报告平均置信度 vs 该箱预测的经验准确率。无真值直接拒绝。"""
    if holdout_truth is None or len(holdout_truth) == 0:
        raise UncalibratedError("缺少留出真值样本，校准参数不可信，拒绝产出")
    conf = np.asarray(conf, dtype=float)
    pred_class = np.asarray(pred_class)
    holdout_truth = np.asarray(holdout_truth)
    edges = np.quantile(conf, np.linspace(0, 1, n_bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    bins = np.clip(np.digitize(conf, edges[1:-1]), 0, n_bins - 1)
    table = []
    for b in range(n_bins):
        m = bins == b
        if not m.any():
            table.append((b, 0, float("nan"), float("nan")))
            continue
        mean_conf = float(np.mean(conf[m]))
        emp_acc = float(np.mean(pred_class[m] == holdout_truth[m]))
        table.append((b, int(m.sum()), round(mean_conf, 4), round(emp_acc, 4)))
    return table


# 原始置信度 = 分类器在样本上的最大类概率
conf_tr = clf.predict_proba(Xtr).max(axis=1)
pred_tr = clf.predict(Xtr)
proba_ho = clf.predict_proba(Xho)
conf_ho = proba_ho.max(axis=1)
pred_ho = proba_ho.argmax(axis=1)

# 没有留出真值 → 必须被拒
raised = False
try:
    fit_calibrator(conf_ho, pred_ho, None)
except UncalibratedError:
    raised = True
assert raised, "缺真值时校准必须抛错拒绝"

# 拿训练集自己的噪声标签当「真值」校准（无独立留出）→ 经验准确率虚高
cal_in_sample = fit_calibrator(conf_tr, pred_tr, ltr)
# 拿留出的真值校准 → 才是可信的数字
cal_holdout = fit_calibrator(conf_ho, pred_ho, tho)

mean_in_sample = float(np.nanmean([r[3] for r in cal_in_sample]))
mean_holdout = float(np.nanmean([r[3] for r in cal_holdout]))
print("\n=== 校准必须留出真值 ===")
print(f"拒绝无真值校准 = {raised}")
print(f"按训练集噪声标签校准的经验准确率均值 = {mean_in_sample:.4f}")
print(f"按留出真值校准的经验准确率均值     = {mean_holdout:.4f}")

assert mean_in_sample > mean_holdout + 0.10, "无独立留出时的校准经验准确率应明显虚高"
assert mean_in_sample - mean_holdout > 0.10

print("\n[✓] Skill-LLM-Data-Annotation-Pipeline 测试通过")
```

## ④ 技能关联

- **前置（prerequisite）**：[[Skill-Weak-Supervision-Data-Labeling]] —— 弱监督标签聚合（投票 / 加权 / 概率模型）是这条流水线把多个噪声源合成一版标签的地基。
- **延伸（extends）**：[[Skill-Product-Attribute-Completion]] —— 把本流水线的「LLM 初标 + 多源聚合 + 低置信送人工」直接用到商品属性抽取，是标注能力最直接的下游落地。
- **可组合（combinable）**：[[Skill-Data-Quality-Monitor-Alert]] —— 标注完成后用质量监控盯住分布漂移与缺失，兑现校准里那些「经验准确率」的持续有效性。
- **可组合（combinable）**：[[Skill-Review-Dedup-Quality-Filter]] —— 评论去重与质量过滤可作为 VOC 标注前置清洗，避免同一噪声样本被重复标注抬高分歧率。

## ⑤ 商业价值评估

**ROI 算式与口径（按口径假设，未验证）**：年化节省 ≈ 年标注量 × 单条人工成本 × 被自动化的比例 −（LLM 初标 + 人工复检 + 真值样本制作）成本。示例：年 36 万条评论 × 单条约 45 秒人工 ≈ 4500 人时 ÷ 3600 ≈ 1.25 万元/人时口径下的人工成本约 2.88 万元（按 80 元/人时折算），若自动化 85% → 节省约 2.45 万元/年，扣除复检与真值样本制作（约 5 人日 ≈ 0.3 万元）→ 年化约 **2.1 万元**。

**未验证项**：① 分歧率约 15%、自动化率约 85% 均为示例假设，**未在任何真实标注队列上量**；② 真值样本制作成本随类别数与分层粒度上升，示例只按「≥300 条」估；③ 未计入 LLM 调用费用与数据合规审阅成本；④ 本卡只证明三条判据可执行，不证明该 ROI 成立。

**实施难度**：⭐⭐☆（标准库 + numpy + sklearn 即可落地；真正的工作量在标注源清单登记、真值集分层抽样与分歧率度量，不在代码）
**优先级评分**：⭐⭐⭐（是 VOC、属性抽取、评论治理等一批下游标注任务的前置约定，且直接决定标注成本与质量口径）
**评估依据**：本卡 ③ 实测——高相关源几乎不增增益（**+0.0033**）、噪声标签自评虚高（**1.0000** vs 真值 **0.6408**）、无留出真值校准被拒（True），说明「多接源 + 自评」会把噪声包装成质量；把独立真值与校准前置，才能让标注预算花在刀刃上。
