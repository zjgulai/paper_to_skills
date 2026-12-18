---
title: ClusterSC - 聚类合成控制法
doc_type: knowledge
module: 01-因果推断
topic: clustersc-synthetic-control
status: stable
created: 2026-05-19
updated: 2026-05-19
owner: self
source: human+ai
paper: arXiv:2503.21629
roadmap_phase: phase1
expert_seats:
  - AGT-035
expert_seats_source: "biz_map.role_fallback_agt（Round 39 派生：role_basis=confirmed 且 role_node 非 UNMAPPED；显式 expert_seats 优先，本批不覆盖）"
---

# Skill: ClusterSC — 聚类合成控制法

> 论文：**ClusterSC: Advancing Synthetic Control with Donor Clustering** (2025-03) · arXiv:2503.21629
>
> 方法论扩展：**Synthetic Control Method** (Abadie & Gardeazabal 2003)

---

## ① 算法原理

### 核心思想

合成控制法（Synthetic Control, SC）通过为目标单元"合成"一个反事实来估计因果效应，是评估地区级/城市级无法做 A/B 的大型干预（如区域广告投放、城市政策）的黄金标准。

传统 SC 的致命弱点：当供体池从几十个州扩展到数千个县/门店时，维度灾难（Curse of Dimensionality）导致权重过度拟合，合成反事实严重失真。

**ClusterSC** 在 SC 前插入一个聚类层，三步完成：
1. **供体聚类**：K-Means 对所有 donor 历史时序特征聚类，把数千供体降至 K 个簇代表。
2. **目标匹配**：找到与目标单元历史行为最相似的单一簇，提取其成员作为缩减供体池。
3. **合成权重**：在缩减池内用约束最小二乘（NNLS）求权重，预测反事实并计算处理效应。

### 数学直觉

**经典 SC 权重问题**：

$$\hat{W}^* = \arg\min_{W \geq 0,\ \mathbf{1}^T W=1} \|Y_{\text{pre}}^{\text{treated}} - W^T Y_{\text{pre}}^{\text{donors}}\|_2^2$$

当供体数 $N \gg T_{\text{pre}}$ 时，上式欠定，权重过度拟合。

**ClusterSC 解法**：令 $C_k$ 为最近簇的 donor 集合（$|C_k| \ll N$），将上式限定在 $C_k$ 内求解，使问题从 $N$ 维降至 $|C_k|$ 维，**理论上可证明预测误差上界更紧（tighter upper bound）**。

**误差上界改善**（论文定理）：

$$\text{MSE}_{\text{ClusterSC}} \leq \text{MSE}_{\text{SC-full}} \cdot f(\sigma^2_{\text{noise}},\ |C_k|,\ N)$$

当噪声方差 $\sigma^2$ 不可忽略时，$f < 1$，聚类减少了噪声引入量。

### 关键假设

1. **平行趋势**（干预前）：目标单元与某个供体簇共享相同的潜在趋势驱动因子。
2. **稳定单元干预值**（SUTVA）：干预单元的处理不影响供体单元的结果。
3. **供体充分**：至少存在一个簇，其历史时序与目标单元高度相关。
4. **干预后无泄漏**：目标单元干预效应不扩散到供体池（无溢出效应）。

### ③ demo 实测锚点

夹具：500 供体县 × 前 12 期 / 后 3 期，注入真实效应 20 件/月，seed=42：

- 缩减供体池 **50 / 500**（聚类真的把维度降下来了，这是 ClusterSC 唯一的机制性承诺）；
- 干预前 **RMSPE 1.4638**（② 的质量线是 < 5）；
- 平均 **ATT 24.43**，落在夹具真值 20 的 ±30% 内（断言据此设阈）；
- 权重非负且和为 1；对照的不聚类全量 SC：RMSPE 5.0424、ATT 27.19，
  且 **500 个供体里只有 6 个权重非零**（① 说的「N ≫ T_pre 时上式欠定」在这里是可见的）。
  注意：聚类是否每次都优于全量 SC **并非普适**——另测 5 个种子里有 1 个
  的 RMSPE、1 个的 ATT 反被全量 SC 胜出，故 ③ 只报对照、不断言顺序。
- ③ 算出的广告 ROI 仅 **0.029x**，这是夹具量纲产物（20 件/月 vs 50 万元投入），
  不能与 ⑤ 的「ROI ≈ 50-250 倍」互相印证。

---

## ② 母婴出海应用案例

### 场景一：TikTok 品牌大促在北美单一区域的增量归因

- **业务问题**：母婴品牌在黑五期间，仅对美国加州投放 50 万美元 TikTok 联动广告。加州销量上涨，但无法区分黑五自然增长和广告带来的增量。若直接拿 49 个州合成"伪加州"，因各州差异悬殊极易产生噪声权重。

- **数据要求**：
  - 面板格式：行=地理单元（县级，约 3000 个），列=月度销量（干预前≥12 个月）
  - 干预标记：`is_treated=1` 对加州，`is_treated=0` 对其余所有县
  - 建议特征：月度销量、月度访客数、历史季节性指数

- **ClusterSC 落地**：
  1. K-Means 对 2999 个供体县聚类（K=20），缩减至与加州行为同频的 30-80 个县
  2. NNLS 在缩减供体池内拟合合成加州的反事实销量曲线
  3. ATT = 干预后加州实际销量 - 合成反事实，即为 TikTok 广告纯增量

- **预期产出**：
  - 每月 TikTok 广告带来的增量销量（单位：件）
  - 增量 GMV（增量销量 × 客单价）
  - 50 万美元投放产生的 ROI = 增量 GMV / 50 万

- **业务价值**：为动辄百万美金的"不可分割型"品牌广告（OOH、TikTok TopView）提供高精度因果 ROI 核算，指导下季度媒介预算分配。按中型母婴品牌估算：发现无效渠道后优化媒介组合，年化节省 200-500 万元广告浪费。

- **三轨验证**：
  - **成本**：数据采集约 5 万元（购买县级面板数据），计算资源约 2000 元（单次建模），人力成本约 8 万元（数据科学家 2 人月），总计约 13.2 万元。
  - **合规**：TikTok 广告数据需通过官方 API 获取，不涉及用户隐私泄露；县级销量数据聚合后无个人身份信息，符合 GDPR 匿名化要求；不触碰 Amazon 政策红线。
  - **风险**：若竞品同步投放加州，ATT 可能被稀释；高 ROI 结果可能引发平台审查（TikTok 质疑归因方法）；品牌需避免公开披露竞品敏感区域数据。

---

### 场景二：独立站新市场开拓的地理实验归因

- **业务问题**：品牌在德国率先上线本地化独立站（含德语客服、本地支付），其他欧洲国家维持原版英文站。3 个月后德国销量大幅提升，但欧洲整体消费也在上涨，需要剥离本地化改版的纯增量效应。

- **数据要求**：
  - 面板：行=欧洲各国，列=周度 GMV（干预前≥26 周）
  - 目标单元：德国；供体池：其余 20-30 个欧洲国家
  - 注：此场景供体数量少（20-30），无需聚类，但验证了 ClusterSC 对小规模供体的兼容性（K=min(K,n_donors)）

- **ClusterSC 落地**：K-Means K=5（数据少时自动退化到 SC 模式），NNLS 拟合周度反事实 GMV；若改版前 RMSPE < 5%，可信度高。

- **预期产出**：本地化改版对德国 GMV 的周度纯增量，换算独立站本地化建设（工程+运营约 50 万元）的 3 年 ROI。

- **业务价值**：估算值为 300-800% ROI（参考行业本地化收益均值），支撑向法国/意大利复制的扩张决策，年化潜在增量 GMV 500-1500 万元。

- **三轨验证**：
  - **成本**：数据采集约 2 万元（欧洲各国公开电商数据），计算资源约 500 元，人力成本约 4 万元（数据科学家 1 人月），总计约 6.5 万元。
  - **合规**：使用国家层面聚合数据，不涉及 GDPR 个人数据；独立站改版属于正常商业运营，无广告法违规风险；符合 Amazon 平台公平竞争政策。
  - **风险**：德国本地化成功可能引发法国/意大利竞品提前布局，削弱先发优势；若改版效果被高估，盲目复制可能导致 500 万元以上沉没成本；品牌需避免过度依赖单一归因方法决策。

---

## ③ 代码模板

```python
"""ClusterSC 母婴品牌地区级广告增量归因（自洽实现，无项目内模块依赖）。

依赖：numpy, pandas, scipy, scikit-learn（均为公开包）
论文：arXiv:2503.21629 ClusterSC: Advancing Synthetic Control with Donor Clustering
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import nnls
from sklearn.cluster import KMeans


def simulate_geo_data(
    n_donors: int = 200,
    n_treated: int = 1,
    n_pre: int = 24,
    n_post: int = 6,
    treatment_effect: float = 15.0,
    seed: int = 42,
):
    """生成宽表面板：行=地理单元，列=时间期；仅 treated 单元在干预后受真实效应。"""
    rng = np.random.default_rng(seed)  # 固定种子：ATT 与 RMSPE 必须可复现

    pre_cols = [f"T0_{t}" for t in range(n_pre)]
    post_cols = [f"T1_{t}" for t in range(n_post)]
    all_cols = pre_cols + post_cols

    n_total = n_donors + n_treated
    base_trend = np.linspace(100, 130, n_pre + n_post)
    noise = rng.normal(0, 3, (n_total, n_pre + n_post))
    individual_level = rng.normal(0, 5, n_total)[:, None]

    data = base_trend[None, :] + individual_level + noise
    data[-n_treated:, n_pre:] += treatment_effect

    unit_ids = [f"donor_{i:03d}" for i in range(n_donors)] + [
        f"treated_{i:03d}" for i in range(n_treated)
    ]
    df = pd.DataFrame(data, index=unit_ids, columns=all_cols)
    donors = [f"donor_{i:03d}" for i in range(n_donors)]
    treated = [f"treated_{i:03d}" for i in range(n_treated)]
    return df, donors, treated, pre_cols, post_cols


class ClusterSC:
    """ClusterSC：聚类缩减供体池 -> 池内 NNLS 合成权重 -> 反事实 -> ATT。"""

    def __init__(self, n_clusters: int = 10, random_state: int = 42) -> None:
        self.n_clusters = n_clusters
        self.random_state = random_state
        self._kmeans: KMeans | None = None
        self._weights: dict[str, np.ndarray] = {}
        self._donor_ids_per_unit: dict[str, list[str]] = {}

    def _cluster_donors(self, donor_pre: pd.DataFrame) -> None:
        k = min(self.n_clusters, len(donor_pre))  # 供体少时自动退化（②场景2 的兼容性）
        self._kmeans = KMeans(n_clusters=k, random_state=self.random_state, n_init=10)
        self._kmeans.fit(donor_pre.values)

    def _match_cluster(self, treated_pre: pd.Series, donor_pre: pd.DataFrame) -> list[str]:
        assert self._kmeans is not None
        labels = self._kmeans.labels_
        centers = self._kmeans.cluster_centers_
        dists = np.linalg.norm(centers - treated_pre.values[None, :], axis=1)
        best = int(np.argmin(dists))
        ids = donor_pre.index[labels == best].tolist()
        return ids or donor_pre.index.tolist()

    def _fit_nnls(self, treated_pre: pd.Series, donor_subset: pd.DataFrame) -> np.ndarray:
        X = donor_subset.values.T          # (n_pre, n_subset)
        y = treated_pre.values             # (n_pre,)
        w, _ = nnls(X, y)                  # 非负约束最小二乘
        total = w.sum()
        return w / total if total > 1e-10 else np.ones(len(w)) / len(w)

    def fit(self, df, donors, treated, pre_cols) -> "ClusterSC":
        donor_pre = df.loc[donors, pre_cols]
        self._cluster_donors(donor_pre)
        for unit in treated:
            treated_pre = df.loc[unit, pre_cols]
            sub = self._match_cluster(treated_pre, donor_pre)
            self._donor_ids_per_unit[unit] = sub
            self._weights[unit] = self._fit_nnls(treated_pre, donor_pre.loc[sub])
        return self

    def predict_counterfactual(self, df, treated, post_cols) -> pd.DataFrame:
        out = {}
        for unit in treated:
            sub = self._donor_ids_per_unit[unit]
            out[unit] = self._weights[unit] @ df.loc[sub, post_cols].values
        return pd.DataFrame(out, index=post_cols).T

    def estimate_att(self, df, treated, post_cols) -> pd.DataFrame:
        cf = self.predict_counterfactual(df, treated, post_cols)
        rows = []
        for unit in treated:
            for period in post_cols:
                actual = df.loc[unit, period]
                counterfactual = cf.loc[unit, period]
                rows.append({
                    "unit": unit,
                    "period": period,
                    "actual": actual,
                    "counterfactual": counterfactual,
                    "att": actual - counterfactual,
                })
        return pd.DataFrame(rows)

    def pre_treatment_fit(self, df, treated, pre_cols) -> pd.DataFrame:
        rows = []
        for unit in treated:
            sub = self._donor_ids_per_unit[unit]
            y_pred = self._weights[unit] @ df.loc[sub, pre_cols].values
            y_true = df.loc[unit, pre_cols].values
            rows.append({"unit": unit,
                         "rmspe": float(np.sqrt(np.mean((y_pred - y_true) ** 2)))})
        return pd.DataFrame(rows)

    def donor_pool_size(self, unit: str) -> int:
        return len(self._donor_ids_per_unit[unit])


# ── 1. 准备面板数据（夹具：真实效应 20 件/月，供体 500 县，前 12 期 / 后 3 期）──
TRUE_EFFECT = 20.0
df, donors, treated, pre_cols, post_cols = simulate_geo_data(
    n_donors=500, n_treated=1, n_pre=12, n_post=3,
    treatment_effect=TRUE_EFFECT, seed=42,
)

# ── 2. 拟合 ClusterSC ────────────────────────────────────────────────────
model = ClusterSC(n_clusters=15, random_state=42)
model.fit(df, donors, treated, pre_cols)

# ── 3. 干预前拟合质量 ─────────────────────────────────────────────────────
pre_fit = model.pre_treatment_fit(df, treated, pre_cols)
rmspe = float(pre_fit["rmspe"].iloc[0])
print(f"干预前 RMSPE: {rmspe:.4f}")

# ── 4. ATT 估计 ──────────────────────────────────────────────────────────
att_df = model.estimate_att(df, treated, post_cols)
print(att_df[["period", "actual", "counterfactual", "att"]].round(3).to_string(index=False))
avg_att = float(att_df["att"].mean())
print(f"平均月度增量: {avg_att:.2f} 件（夹具真值 {TRUE_EFFECT:.0f}）")

# ── 5. 不聚类的经典 SC 对照（仅作报告，不作顺序断言）─────────────────────
y_pre = df.loc[treated[0], pre_cols].values
X_full = df.loc[donors, pre_cols].values.T
w_full, _ = nnls(X_full, y_pre)
w_full = w_full / w_full.sum()
rmspe_full = float(np.sqrt(np.mean((w_full @ df.loc[donors, pre_cols].values - y_pre) ** 2)))
att_full = float(np.mean(df.loc[treated[0], post_cols].values
                         - w_full @ df.loc[donors, post_cols].values))
n_active = int((w_full > 1e-9).sum())
print(f"对照（全量供体 SC）: RMSPE {rmspe_full:.4f} | ATT {att_full:.2f} | "
      f"500 供体中仅 {n_active} 个权重非零")

# ── 6. 业务口径换算 ───────────────────────────────────────────────────────
unit_price = 200      # 客单价（元）
ad_spend = 500_000    # 广告投入（元）
incremental_gmv = avg_att * len(post_cols) * unit_price
roi = incremental_gmv / ad_spend
print(f"{len(post_cols)} 个月增量 GMV: {incremental_gmv:,.0f} 元 | 广告 ROI: {roi:.3f}x")
# ⚠ 该 ROI 是夹具量纲产物（模拟效应 20 件/月 vs 投入 50 万元），
#   不能与 ⑤ 的商业 ROI 区间互相印证；换成真实县级面板后需重算。

# ── 7. 断言 ──────────────────────────────────────────────────────────────
w = model._weights[treated[0]]
# 7.1 合成权重落在单纯形上（NNLS 非负 + 归一是方法定义的一部分）
assert abs(float(w.sum()) - 1.0) < 1e-9, f"权重和应=1，实际 {float(w.sum()):.8f}"
assert bool((w >= 0).all()), "权重必须非负"
# 7.2 聚类确实缩减了供体池——这是 ClusterSC 唯一的机制性承诺
sub_size = model.donor_pool_size(treated[0])
assert 0 < sub_size < len(donors), f"缩减池 {sub_size} 未小于全量 {len(donors)}"
# 7.3 干预前拟合达到 ② 声明的质量线（RMSPE < 5）
assert rmspe < 5.0, f"干预前 RMSPE {rmspe:.4f} 超过 5，反事实不可信"
# 7.4 ATT 在夹具真值的 ±30% 内（噪声 sd=3 + 个体水平 sd=5、仅 12 个前期末端的
#     合理带宽；比该模块自带自测的 ±60% 更严）
assert abs(avg_att - TRUE_EFFECT) <= TRUE_EFFECT * 0.30, (
    f"ATT {avg_att:.2f} 偏离夹具真值 {TRUE_EFFECT} 超过 30%")
# 7.5 符号与显著性：增量必须明显大于零，否则归因不成立
assert avg_att > 5.0, f"ATT {avg_att:.2f} 太小，无法支撑增量结论"
# 7.6 业务换算必须与 ATT 自洽（防止口径漂移）
assert abs(incremental_gmv - avg_att * len(post_cols) * unit_price) < 1e-6
assert abs(roi - incremental_gmv / ad_spend) < 1e-12

print("[✓] ClusterSC Synthetic Contr 测试通过")
```

**输入输出定义**：

| 参数 | 类型 | 说明 |
|------|------|------|
| `df` | `pd.DataFrame` | 宽表，行=单元，列=时间期 |
| `donors` | `list[str]` | 供体单元 id 列表 |
| `treated` | `list[str]` | 目标单元 id 列表 |
| `pre_cols` | `list[str]` | 干预前时间列名（至少 8 期） |
| `post_cols` | `list[str]` | 干预后时间列名 |

| 输出 | 类型 | 说明 |
|------|------|------|
| `att_df` | `pd.DataFrame` | 列：unit, period, actual, counterfactual, att |
| `pre_fit` | `pd.DataFrame` | 列：unit, rmspe（干预前拟合质量） |

---

## ④ 技能关联

### 前置技能
- [Skill-DiD-Difference-in-Differences](./[[Skill-DiD-Difference-in-Differences]].md) — DiD 是 SC 的特殊情形（双向固定效应），是方法学前置
- [Skill-Intelligent-Attribution-Causal-Forest](./[[Skill-Intelligent-Attribution-Causal-Forest]].md) — 地区级归因场景的替代方法，可对比使用

### 延伸技能
- [Skill-DML-Cohort-Causal-Effect](./[[Skill-DML-Cohort-Causal-Effect]].md) — DML 处理个体级异质性，ClusterSC 处理地理级宏观归因，互补覆盖
- [Skill-Causal-Discovery-PC-Algorithm](./[[Skill-Causal-Discovery-PC-Algorithm]].md) — 在供体特征选择阶段，PC 算法可用于识别真正的混杂变量

### 可组合
- [Skill-DiD-Difference-in-Differences](./[[Skill-DiD-Difference-in-Differences]].md) — 安慰剂检验（Placebo Test）可与 DiD 共用，交叉验证 SC 结论
- [Skill-MMM-Marketing-Mix-Modeling](../15-营销投放分析/[[Skill-Marketing-Mix-Modeling]].md) — MMM 给出宏观媒介分配建议；ClusterSC 提供地理级因果验证，两者形成闭环

---

## ⑤ 商业价值评估

### ROI 预估

**场景一（区域广告归因）**：
- 识别无效区域广告后，优化 50 万元投放方向
- 假设媒介效率提升 20%，年化节省 = 50 万 × 12 个月 × 20% = **120 万元/年**（保守）
- 若指导全年 500 万预算：**年化节省 100-500 万元；ROI ≈ 50-250 倍**（建模成本约 2 人月）

**场景二（本地化扩张决策）**：
- 验证德国本地化改版 300-800% ROI 后，推进法/意复制
- 增量拓展带来年化 GMV 500-1500 万元，**建模成本约 5-10 万元，ROI ≈ 50-150 倍**

### 实施难度：⭐⭐⭐☆☆ (3/5)

- **易**：依赖 sklearn + scipy 标准库，无需 econml 等额外安装；代码结构清晰，2 周可上线
- **中**：面板数据清洗（对齐时间序列、处理缺失）是主要工程成本
- **难**：供体池同质性验证（需要业务 domain knowledge 排除不可比供体）；SUTVA 假设的业务确认

### 优先级评分：⭐⭐⭐⭐☆ (4/5)

**评估依据**：
1. **填补关键方法空白**：现有 Skill 库缺少地理级/宏观级因果归因工具，ClusterSC 直接填补 01-因果推断领域中大规模供体池场景缺口
2. **有理论保证**：论文提供误差上界数学证明，非经验做法，可信度高
3. **业务场景直接匹配**：母婴品牌区域广告投放归因是高频痛点，ROI 核算需求刚性
4. **工程门槛适中**：不依赖商业软件或 GPU，2-3 名数据科学家 2-4 周可完成生产部署
5. **减 1 星原因**：供体池同质性验证需要较强业务 domain knowledge，自动化程度相对较低
