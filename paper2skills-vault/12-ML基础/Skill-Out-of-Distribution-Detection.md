---
title: 分布外（OOD）检测 — 高置信度错误、边际与联合两把尺子、按目标误报率标定阈值
doc_type: knowledge
module: 12-ML基础
topic: out-of-distribution-detection
status: stable
created: 2026-07-17
updated: 2026-10-04
owner: self
source: human+ai
roadmap_phase: phase1
---

# Skill Card: 分布外（OOD）检测 — 高置信度错误、边际与联合两把尺子、按目标误报率标定阈值

> **依据**：本卡是工程规则型（非论文萃取）。全文结论来自 ③ 模板在本仓库根目录实跑得到的输出，判据是「跑两遍逐字节一致 + 断言真的会失败」，不是文献转述。
> **桥梁**: 12-ML基础 ↔ CVS-04 Release与运行保障（方法基础件）| **类型**: 业务规则型（非论文萃取）
> **反直觉来源**：模型遇到分布外样本时不是「变怯」，而是**更自信**——外推会让决策裕度变大，softmax 概率随之逼近 1。／③ 实测：ID 正确样本平均置信度 0.8446，而 OOD 样本平均置信度 0.9959、判错率 1.000，即最该被拦下的样本恰是模型最笃定的样本。
> **③ 实测**：边际范围法对新市场样本命中 1.000、对「低价高口碑」稀有组合命中 0.000（全漏）；联合马氏距离按误报率上限 5% 标定阈值 2.446，校准集实测误报率 0.0500，OOD 召回 0.9583，稀有组合得分区间 [11.533, 12.273] 全部落入 OOD 侧。

## ① 算法原理

核心问题：ML 模型在训练分布内表现良好，但遇到训练集未覆盖的样本（新品类、新市场、极端事件）时会给出高置信度的错误预测，而不是「不知道」。OOD 检测的目标是识别这类样本并触发人工审核或保守策略。

本卡 ③ 用母婴跨境电商「商品转化预测」做夹具：两个特征——`price_index`（价格指数）与 `review_sentiment`（评价情感均分），历史样本里二者正相关（高价商品口碑也偏高），转化标签分低/高两类，簇心沿正相关方向分开。模型用逻辑回归训练，校准集准确率 **0.855**，在分布内够用。问题出在分布外。

**第一层反直觉：OOD 的置信度比 ID 还高。** ③ 实测：ID 正确样本的平均最高类概率是 **0.8446**，而三类 OOD（新市场整体外移、新品类反向外移、稀有组合）的平均置信度是 **0.9959**，判错比例 **1.000**。原因是模型对外移样本做的是「沿着训练规律的线性外推」——特征离决策边界越远，logit 差的绝对值越大，softmax 越接近 1。于是「不检测就静默出错」的机制被量出来了：错误样本的置信度（0.9959）反而高于正确样本（0.8446），任何「只看置信度高低」的兜底策略都会先放过最危险的样本。

**第二层反直觉：只看边际取值范围会漏，且漏得干净。** ③ 的训练集特征范围是 `price_index` [-4.29, 3.77]、`review_sentiment` [-3.96, 3.43]。用「任一特征越界即判 OOD」的边际法，对新市场样本命中 **1.000**（整体外移确实越界），但对「低价却高口碑」这一稀有组合命中 **0.000**——因为这个组合的每个特征单独看都落在范围内，只是**组合方式**与训练数据的正相关结构相悖。这正是新品类/极端事件的典型形态：单变量监控全绿，联合分布早已越界。结论是单看边际不够，必须带上特征间的协方差结构。

**第三层：阈值不能拍脑袋，要按目标误报率标定。** ③ 用马氏距离（`sqrt((x-mu)^T S^-1 (x-mu))`，其中 `mu`、`S` 由训练集估计）作为联合异常分数，取 ID 校准分数分布的 (1 - 目标误报率) 分位作阈值。实测：目标误报率上限设 5% 时，阈值 **2.446**，校准集实测误报率 **0.0500**（正好压在线上），OOD 召回 **0.9583**；稀有组合得分区间 **[11.533, 12.273]** 远在阈值之上。阈值扫描给出可交付的取舍曲线：阈值取 2.0 时误报率 0.1025（超出预算）、取 3.0 时误报率降到 0.0150 但漏报升到 0.1500——即「阈值存在且可由误报预算反推」，但松紧之间必然拿漏报换误报，没有免费的午餐。

**关键假设**：① 训练集的历史在售样本能代表正常分布（作为 `mu`/`S` 与分位标定的基准）；② 特征维度不高且协方差可逆（高维需退化为对角/低秩或改用重建误差类方法）；③ 校准集与线上正常流量同分布，否则分位标定会偏移。

## ② 母婴出海应用案例

**场景 A：转化预测模型上线后，给「模型没见过的样本」加一道闸门**

业务痛点：北美/欧洲站训练出的商品转化模型，遇到新进入的站点（新市场）、新上架的品类（如从喂养类扩到出行类）、或历史从未出现过的特征组合（价格很低却口碑很高）时，不会说「样本没见过」，而是照常输出一个高置信度的转化判断。运营据此决定是否加投、是否优先补货，一旦方向错，损失是「静默发生」的——表层指标（整体 AUC）看不出异常，因为这类样本占比小。

数据要求：训练时的特征分布基准（`mu`/`S` 或分位基线，需随模型版本一并落盘）、一个独立的校准/验证集（用于定阈值）、以及每条线上样本的异常分数与判定结果（不落盘就无法事后诊断为何拦截或放过）。

产出口径：每个预测附一个 OOD 标记 + 分数，超阈值的样本走「人工审核或保守策略」，同时输出当前阈值与它对应的实测误报率。本卡 ③ 给出可直接引用的两端：阈值 2.446 ↔ 误报 0.0500 / 召回 0.9583；以及稀有组合得分 [11.533, 12.273] 对照新市场/新品类的形态差异。落地建议是「阈值随目标误报率反推、每次模型重训后重标定」，而不是沿用上一版的常数。

量化产出（本夹具，非生产数据）：边际法对稀有组合的命中从 0.000 提升到联合方法的 1.000；在误报率压在 5% 的前提下，OOD 召回 0.9583。

**场景 B：把阈值当作运营旋钮——误报与漏报之间按业务后果定价**

业务痛点：拦截阈值定多松？拦太狠，正常样本被反复送人工审核（误报成本 = 审核人力）；拦太松，OOD 的高置信度错误直接进入决策（漏报成本 = 错误加投/错误补货）。这两笔成本不对称，必须按业务后果定价，而不是取个「看起来合理」的经验值。

用法：把本卡 ③ 的阈值扫描表按自家校准集重跑一遍，得到「阈值 × 误报率 × 漏报率」三列，再给误报和漏报各估一个单位成本，选总成本最低的那一档。本卡实测的形态是：阈值 2.0 → 误报 0.1025 / 漏报 0.0139；阈值 3.0 → 误报 0.0150 / 漏报 0.1500；即从 2.0 挪到 3.0，误报降了 0.0875、漏报涨了 0.1361，二者不同步。

数据要求：校准集（与线上同分布）、以及误报/漏报的单位成本估计（人工审核单次成本、错误决策的单次损失）。风险与边界：本卡用的是**合成夹具**，误报率 0.0500 是「按分位标定」这一动作的必然结果，不是某组真实业务数据上的精度；换数据集、换特征、换模型，阈值必须重标定。另需注意马氏距离假设单峰、近似椭圆的正态结构，多模态分布（如多个市场各自成簇）会让单一 `mu`/`S` 失真，此时应按分群分别标定或改用局部密度/重建误差法。

## ③ 代码模板

```python
"""
Skill-Out-of-Distribution-Detection
分布外（OOD）样本检测：高置信度错误 / 边际+联合两把尺子 / 按目标误报率标定阈值

依赖：numpy + scikit-learn（其余为标准库）。确定性：np.random.default_rng(42)，不用字符串哈希做随机源。
场景口径：母婴跨境电商「商品转化预测」模型上线后，遇到训练集未覆盖的新品类、新市场、
极端组合（如「低价 + 高口碑」）时，模型不会说「不知道」，而是给出一个高置信度的错误判断。
"""
import numpy as np
from sklearn.linear_model import LogisticRegression

FEATURES = ["price_index", "review_sentiment"]
TARGET_FPR = 0.05          # 目标误报率上限：允许把 5% 的正常样本误判为 OOD


# ── 数据生成：ID（历史在售样本）与 OOD（新品类 / 新市场 / 稀有组合）────────
def gen_cluster(rng, n, center, corr=0.85, scale=1.0):
    """生成一个簇：两特征正相关（高价商品口碑也偏高），协方差各簇相同。"""
    cov = np.array([[1.0, corr], [corr, 1.0]]) * scale ** 2
    return rng.multivariate_normal(center, cov, size=n)


rng = np.random.default_rng(42)

# ID：两类历史样本（转化低 / 转化高），簇心沿正相关方向分开
X_low = gen_cluster(rng, 600, np.array([-1.00, -0.85]))
X_high = gen_cluster(rng, 600, np.array([1.00, 0.85]))
X_id = np.vstack([X_low, X_high])
y_id = np.concatenate([np.zeros(600), np.ones(600)]).astype(int)

perm = rng.permutation(len(X_id))
X_tr, y_tr = X_id[perm[:800]], y_id[perm[:800]]     # 训练集
X_cb, y_cb = X_id[perm[800:]], y_id[perm[800:]]     # 校准 / 验证集（ID）

# OOD 三类。全部按「这是一个不同 regime」定义真值：低转化 = 0
X_ood_market = gen_cluster(rng, 150, np.array([6.0, 5.5]))     # 新市场：整体外移
X_ood_cat = gen_cluster(rng, 150, np.array([-4.5, -4.0]))       # 新品类：反向外移
# 稀有组合：f0 取到接近训练上界、f1 取到接近训练下界 —— 每个特征都在范围内，
# 但二者的组合与训练数据的正相关结构完全相悖（低价却高口碑）
rare_hi = X_tr[:, 0].max()
rare_lo = X_tr[:, 1].min()
center_rare = np.array([0.85 * rare_hi, 0.85 * rare_lo])
X_ood_rare = gen_cluster(rng, 60, center_rare, corr=0.0, scale=0.06)

# ── 1. 训练一个「聪明但不知道自己不知道」的模型 ───────────────────────────
clf = LogisticRegression(max_iter=1000)
clf.fit(X_tr, y_tr)
print(f"训练集 {X_tr.shape[0]} 条 / {len(FEATURES)} 特征；"
      f"校准集 {X_cb.shape[0]} 条；模型校准集准确率 = {(clf.predict(X_cb) == y_cb).mean():.3f}")

conf_id = clf.predict_proba(X_cb).max(axis=1)          # ID 置信度
correct = clf.predict(X_cb) == y_cb

X_ood = np.vstack([X_ood_market, X_ood_cat, X_ood_rare])
conf_ood = clf.predict_proba(X_ood).max(axis=1)         # OOD 置信度

print(f"OOD 样本数 = {len(X_ood)}（新市场 {len(X_ood_market)} / 新品类 "
      f"{len(X_ood_cat)} / 稀有组合 {len(X_ood_rare)}）")

# ── 2. 陷阱一：模型对 OOD 的置信度比 ID 正确样本还高 ─────────────────────
id_correct_conf = conf_id[correct].mean()
print(f"[置信度陷阱] ID 正确样本平均置信度 = {id_correct_conf:.4f}；"
      f"OOD 平均置信度 = {conf_ood.mean():.4f}")

# OOD 真值（业务事实）：新市场与稀有组合实为低转化(0)，新品类实为高转化(1)。
# 模型对新市场/新品类都是「沿训练规律外推」，方向相反但同样自信。
y_ood = np.concatenate([np.zeros(150), np.ones(150), np.zeros(60)]).astype(int)
pred_ood = clf.predict(X_ood)
wrong = pred_ood != y_ood
wrong_ood_rate = float(wrong.mean())
ood_wrong_conf = conf_ood[wrong].mean()
print(f"             OOD 判错比例 = {wrong_ood_rate:.3f}；"
      f"其中错样本平均置信度 = {ood_wrong_conf:.4f}（高于 ID 正确样本 {id_correct_conf:.4f}）")

# ── 3. 陷阱二：只按「边际取值范围」判会漏掉稀有组合 ──────────────────────
lo, hi = X_tr.min(axis=0), X_tr.max(axis=0)
print(f"[边际范围] 训练集各特征取值范围：{FEATURES[0]} [{lo[0]:.2f}, {hi[0]:.2f}] / "
      f"{FEATURES[1]} [{lo[1]:.2f}, {hi[1]:.2f}]")

def margin_ood_flag(Xq):
    """任一特征越出训练 [min, max] 即判 OOD。"""
    return ~np.all((Xq >= lo) & (Xq <= hi), axis=1)

print(f"           边际法在新市场样本上的 OOD 命中率 = "
      f"{margin_ood_flag(X_ood_market).mean():.3f}")
print(f"           边际法在稀有组合样本上的 OOD 命中率 = "
      f"{margin_ood_flag(X_ood_rare).mean():.3f}  ← 应为 0，单看范围抓不到")

# ── 4. 联合方法：马氏距离（含特征间协方差结构）────────────────────────────
mu = X_tr.mean(axis=0)
S = np.cov(X_tr.T)
S_inv = np.linalg.inv(S)

def mahalanobis(Xq):
    d = Xq - mu
    return np.sqrt(np.einsum("ij,jk,ik->i", d, S_inv, d))

score_id = mahalanobis(X_cb)
score_ood = mahalanobis(X_ood)
score_rare = mahalanobis(X_ood_rare)

# 按目标误报率标定阈值：取 ID 分数分布的上分位数
thr = float(np.quantile(score_id, 1.0 - TARGET_FPR))
fpr = float((score_id > thr).mean())
tpr = float((score_ood > thr).mean())
print(f"[马氏距离] 阈值（按 ID 分数 {1 - TARGET_FPR:.2f} 分位标定）= {thr:.3f} → "
      f"校准集实测误报率 = {fpr:.4f}，OOD 召回 = {tpr:.4f}")
print(f"           稀有组合得分区间 [{score_rare.min():.3f}, {score_rare.max():.3f}]"
      f"（阈值 {thr:.3f} → 全部被抓）")

# ── 5. 阈值扫描：误报 / 漏报曲线，验证「按 FPR 上限可标定」───────────────
print("\n[阈值扫描] 阈值 | 误报率FPR | 漏报率FNR")
grid = np.linspace(2.0, 12.0, 11)
best_thr = None
for t in grid:
    f = float((score_id > t).mean())
    fn = float((score_ood <= t).mean())
    if f <= TARGET_FPR and best_thr is None:
        best_thr = t
    print(f"           {t:5.1f} |  {f:.4f}   |  {fn:.4f}")

# ── 断言（每条都真能失败）────────────────────────────────────────────────
assert conf_ood.mean() > id_correct_conf, \
    f"OOD 置信度未高于 ID 正确样本：{conf_ood.mean():.4f} vs {id_correct_conf:.4f}"
assert wrong_ood_rate > 0.5, f"OOD 未出现高比例高置信度错误：{wrong_ood_rate:.3f}"
assert ood_wrong_conf > id_correct_conf, \
    f"错误 OOD 的置信度未高于 ID 正确样本：{ood_wrong_conf:.4f} vs {id_correct_conf:.4f}"

assert margin_ood_flag(X_ood_rare).mean() == 0.0, \
    "稀有组合样本被判为越出边际范围，夹具前提不成立"
assert margin_ood_flag(X_ood_market).mean() > 0.9, "边际法应能抓到整体外移的新市场样本"
assert score_rare.min() > thr, \
    f"联合方法未抓到稀有组合：最小得分 {score_rare.min():.3f} <= 阈值 {thr:.3f}"

assert fpr <= TARGET_FPR + 1e-9, f"按分位标定后误报率仍超上限：{fpr:.4f}"
assert tpr >= 0.90, f"OOD 召回不足：{tpr:.4f}"
assert best_thr is not None, "扫描区间内不存在满足 FPR 上限的阈值"

print(f"\n[结论] 单看边际范围：稀有组合命中 0.000（全漏）；"
      f"联合马氏距离在 FPR<={TARGET_FPR:.0%} 下标定阈值 {thr:.3f}，OOD 召回 {tpr:.4f}")
print("[✓] Skill-Out-of-Distribution-Detection 测试通过")
```

## ④ 技能关联

- **前置（prerequisite）**：[[Skill-Model-Calibration]]（理解「置信度高」不等于「判断对」是看穿本卡陷阱的前提；概率标定与 OOD 是同一问题的两面）、[[Skill-Cross-Validation-Strategies]]（独立校准集的划分决定了阈值标定是否可信）
- **延伸（extends）**：[[Skill-Conformal-Prediction-Framework]]（把「是不是 OOD」升级为「给预测附上有覆盖保证的区间」，本卡给标记、保形给区间，二者互补）、[[Skill-Concept-Drift-Detection]]（漂移检测处理「同一模型随时间偏移」，本卡处理「样本落在训练分布之外」，一个看时间轴一个看空间）
- **可组合（combinable）**：[[Skill-Data-Drift-Detection]]（分布漂移往往是 OOD 比例上升的前兆，漂移告警可触发 OOD 阈值重标定）、[[Skill-Model-Performance-Monitor]]（把 OOD 比例与拦截率纳入模型监控大盘，作为上线后的常驻指标）

## ⑤ 商业价值评估

- **ROI 算式（口径必须随算式一起写）**：
  - 错误决策拦截：设线上每日进入转化决策的样本数为 `N`、其中 OOD 占比 `p`、模型在此类样本上的判错率 `e`、单次错误决策的期望损失为 `c`。检测闸门按召回 `r` 拦截、按误报率 `f` 放行正常样本后，年化避免损失 ≈ `365 × N × p × e × r × c`，同时增加的人工审核成本 ≈ `365 × N × (p × r + (1-p) × f) × 单次审核成本`。**口径说明**：`p`、`e`、`c` 三个数本卡**没有**实测（夹具只给出 `e = 1.000`、`r = 0.9583`、`f = 0.0500`），落地时必须用自家日志代入，不能直接引用。
  - 召回率提升：本卡实测边际法对稀有组合命中 **0.000** → 联合马氏距离 **1.000**。这条可直接引用的方向性结论是「单变量范围监控会系统性漏掉组合型 OOD」，不需要金额佐证。
  - 静默失效规避：把「OOD 比例 + 拦截率 + 当前阈值对应误报率」做成上线常驻监控。这项**不计入金额**，只作为必做动作——OOD 的代价不是掉点，而是「错误样本因为最自信而被优先放行」，回滚成本远高于日常巡检成本。
- **实施难度**：⭐⭐☆☆☆（2/5，纯 numpy + scikit-learn，无 GPU；主要工作量在「落盘训练分布基准 + 每次重训重标定阈值 + 把拦截结果接回业务流」的工程侧，数学本身只是一次矩阵求逆与一次分位数）
- **优先级**：⭐⭐⭐⭐☆（4/5，任何「模型输出直接驱动资金/库存/投放动作」的上线场景都应先装这道闸门；本卡最便宜也最有效的一条是「模型重训后重标定阈值」，因为阈值是分布的函数，模型一换就失效）
- **评估依据（实测 vs 未验证，分开列）**：
  - **实测（本卡 ③，可复现）**：模型校准集准确率 0.855；ID 正确样本平均置信度 0.8446，OOD 平均置信度 0.9959，OOD 判错率 1.000；训练特征范围 price_index [-4.29, 3.77] / review_sentiment [-3.96, 3.43]；边际法新市场命中 1.000、稀有组合命中 0.000；马氏距离按 ID 分数 0.95 分位标定阈值 2.446，校准集误报率 0.0500，OOD 召回 0.9583，稀有组合得分 [11.533, 12.273]；阈值扫描 2.0→(0.1025, 0.0139)、3.0→(0.0150, 0.1500)；三个 `PYTHONHASHSEED`（0/1/7）下 stdout 逐字节一致。
  - **未验证**：① 全部数字来自合成夹具（2 维、两类、近似椭圆分布），真实母婴特征维度更高、分布可能多模态，单一 `mu`/`S` 会失真，阈值须在自家校准集上重标定；② 场景 B 的「误报/漏报单位成本」与场景 A 的 `p`、`e`、`c` 本卡**均无实测数据**，ROI 算式只给结构、不给金额；③ 马氏距离假设单峰正态，多市场各自成簇时需分群标定或改用局部密度/重建误差法，本卡未覆盖该变体；④ 校准集与线上是否同分布没有在本卡验证，若线上流量本身已漂移，分位标定的误报率承诺不成立。
  - **与相邻卡的分工**：本卡管「已知模型会自信地判错时，怎么在推理端识别并拦下分布外样本」；[[Skill-Conformal-Prediction-Framework]] 管「在可交换前提下给预测附统计区间」；[[Skill-Data-Drift-Detection]] 管「同分布假设下分布随时间偏移的监控」。三张卡不重复。
