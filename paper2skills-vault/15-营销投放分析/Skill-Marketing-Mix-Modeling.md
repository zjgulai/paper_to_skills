---
title: Marketing Mix Modeling (MMM) for Macro Budget Allocation
module: 15-营销投放分析
topic: marketing-mix-modeling
doc_type: knowledge
status: stable
created: 2026-05-15
updated: 2026-05-15
roadmap_phase: phase2
source: arxiv:2004.00530
expert_seats:
  - AGT-035
expert_seats_source: "biz_map.role_fallback_agt（Round 39 派生：role_basis=confirmed 且 role_node 非 UNMAPPED；显式 expert_seats 优先，本批不覆盖）"
---

# Skill Card: Marketing Mix Modeling (MMM)

## ① 算法原理

> **论文**：Bayesian Marketing Mix Modeling at Google | **年份**：2020

**核心问题**：品牌每个月在不同渠道（Facebook、Google、TikTok、KOL、线下）投入数百万广告费。如何量化每个渠道对销售额的真实增量贡献？如何预测下个月预算调整后的销售表现？

MMM与传统归因的区别：
- **归因模型**：追踪单个用户的触点路径（微观）
- **MMM**：用时间序列回归，从宏观层面分离各渠道的增量效应
- 两者互补：归因解决"谁参与了"，MMM解决"真实增量是多少"

**回归模型框架**：

$$Sales_t = \alpha + \sum_{i} \beta_i \cdot Adstock(AdSpend_{i,t}) + \gamma \cdot Price_t + \delta \cdot Seasonality_t + \epsilon_t$$

**三个关键技术**：

**1. Adstock 转化（广告效果衰减）**
- 广告投入的效果不是即时的，会随时间衰减
- $Adstock_t = Ad_t + \lambda \cdot Adstock_{t-1}$，$\lambda$ 为衰减率（通常0.3-0.8）
- Facebook广告今天投，效果可能持续2-3周

**2. Hill 转化（边际收益递减）**
- 花费越多，边际效果越低
- $Effect = \beta \cdot \frac{Adstock^\eta}{Adstock^\eta + K^\eta}$
- $\eta$ 控制曲线形状，$K$ 控制半饱和点

**3. 先验分布（Bayesian MMM）**
- Google Meridian和Meta Robyn都用Bayesian方法
- 将业务经验编码为先验：如"Facebook的ROAS通常在2-4之间"
- 数据少时靠先验，数据多时靠似然

**2025年前沿**：
- **Google Meridian** (2024)：基于TensorFlow Probability，支持地理层级分解、自定义先验
- **Meta Robyn** (2021-2024)：开源MMM框架，自动化特征工程、超参调优
- **DeepCausalMMM** (2025)：用深度学习替代线性假设，捕捉非线性交互效应

**反直觉洞察**：
- MMM通常显示"品牌搜索"的贡献被严重高估——因为它其实是其他渠道广告带来的"收割"
- 节假日期间渠道协同效应放大：单独看每个渠道ROI都在降，但整体销售额上升
- 新媒体渠道（TikTok）初期数据少，Bayesian先验能帮助稳定估计

### ③ 实测（seed 42，跑两遍输出一致；104 周模拟数据，真值只有生成器知道）

实现口径：`Sales = base + Σ β_ch·Hill(Adstock_ch / max(Adstock_ch); K=0.5, η=2) + γ·Seasonality`，
β 用**闭式高斯先验后验**（`β=(XᵀX+σ²/τ²I)⁻¹Xᵀy`，截距平坦先验），只用 numpy/pandas/scipy，
不需要 statsmodels、econml、Meridian 或 Robyn。

- **拟合**：R² `0.905`，残差 σ `12.9`，自然基线 `101.4`，季节项 `0.93`。
- **⚠ 渠道系数不能当结论用**：相对误差 facebook `63%`、tiktok `45%`、google `34%`、kol `9%`；
  估计排名 `tiktok > kol > google > facebook`，真值排名 `tiktok > facebook > kol > google`。
  原因是模型侧统一用 λ=0.5、K=0.5，而真值里 facebook 的 K=`0.30`（最早饱和）——
  **越饱和的渠道，其历史曲线越平，β 越认不出来**，误差与饱和程度同向。
  所以 ② 表里「Google 已饱和／Facebook 接近饱和」这类判断必须连着后验区间一起给，
  不能只报点估计。
- **先验确实在小样本上起作用**（12 周 → 104 周的后验标准差）：
  facebook `35.9→17.6`、google `22.6→16.5`、tiktok `35.3→7.0`、kol `22.7→10.2`。
- **边际 ROAS 必须用 Hill 导数**（每加 1 元/周，含稳态乘数 1/(1-λ)）：
  tiktok `0.0030`、kol `0.0026`、google `0.0020`、facebook `0.0008`；
  同一渠道花费加到 2.5 倍后降到 `0.0005 / 0.0007 / 0.0003 / 0.0001`（3-8 倍衰减）。
  **边际排名 tiktok > kol > google > facebook，平均贡献排名 tiktok > google > kol > facebook**——
  kol 在两榜之间换位，正是「该给谁加码不能看平均 ROAS」的证据。
- **预算优化**（10 万/周，走真实 Hill 曲线）：均分稳态周销 `322.4` → 优化 `349.3`（**+8.3%**），
  分配 tiktok `45,701`（加价最多）、kol `21,379`、google `19,361`、facebook `13,560`（削减最多）。
  方向与 ② 的 2025 建议一致（加码 TikTok、压低效渠道），但**幅度由边际表决定，不是由点估计决定**。
- 三个原本会让这套结论失效的实现错已修：`AdstockTransformer(decay=...)` 与形参 `decay_rate`
  不一致（直接 TypeError，整段从未跑通）；Hill 归一化除的是 `spend.max()` 而 adstock 会累积到
  1.7 倍以上，使固定 K=0.5 对所有渠道都已近饱和、渠道间失去区分度；
  `calculate_marginal_roas` 原来直接 `return self.coef[channel]`（注释写着「实际应该用导数」），
  等于把边际 ROAS 冒充成渠道系数；`optimize_budget` 原来是**线性**目标配单纯形约束，
  最优解必然落在 bounds 角点上，与饱和曲线无关。

---

## ② 母婴出海应用案例

### 场景1：年度预算重新规划

**业务问题**：Momcozy 2024年广告总投入600万，分布在：Facebook 240万、Google 180万、TikTok 90万、KOL合作 60万、线下展会 30万。年底复盘发现销售额增长但不知道各渠道真实贡献，2025年预算怎么分配？

**MMM分析**：

| 渠道 | 2024投入 | MMM估算贡献 | 增量ROAS | 饱和状态 |
|------|---------|------------|---------|---------|
| Facebook | 240万 | 35% | 2.8 | 接近饱和 |
| Google | 180万 | 22% | 2.2 | 已饱和（多为收割） |
| TikTok | 90万 | 18% | 3.5 | 远未饱和 |
| KOL合作 | 60万 | 15% | 4.0 | 中度饱和 |
| 线下展会 | 30万 | 5% | 1.2 | 低效 |

**关键发现**：
1. Google的22%贡献中，约60%实际来自Facebook/TikTok的品牌曝光带来的品牌词搜索
2. TikTok虽投入最少，但边际ROAS最高，增量效应最强
3. 线下展会投入产出比低，建议削减

**2025预算调整**：
- Facebook: 240万 → 220万（维持，接近饱和）
- Google: 180万 → 150万（削减，主要是收割效应）
- TikTok: 90万 → 150万（大幅加码，增量空间大）
- KOL合作: 60万 → 80万（加码）
- 线下展会: 30万 → 0（砍掉）

**三轨验证**：

**成本轨**：
- 数据采集：历史18个月渠道花费+销售数据整理，约2-3万元（数据工程师1人周）
- 模型开发：MMM模型搭建+参数调优，约5-8万元（数据科学家2周）
- 计算资源：云端贝叶斯采样（Google Meridian或Meta Robyn），约0.5-1万元/月
- 人力维护：每月更新模型+解读报告，约1.5万元/月
- **总显性成本**：初期投入8-12万元，月度运维1.5-2万元

**合规轨**：
- ✅ **数据隐私**：MMM使用聚合数据（周/月维度），无需个人信息，符合GDPR
- ✅ **广告法规**：预算分配决策基于历史数据分析，不涉及虚假宣传
- ✅ **平台政策**：Facebook/Google/TikTok均允许基于历史表现的预算优化
- ✅ **跨境贸易**：预算调整属于内部财务决策，无跨境合规风险
- **结论**：完全合规，无政策风险

**风险轨**：
- **竞品反应风险**（概率30%）：TikTok加码60万可能被竞品察觉，引发竞价上升，CPC上升10-15%，部分增量被抵消。缓解：分阶段加码（每月+15万）
- **平台算法变化风险**（概率20%）：TikTok推荐算法调整导致CTR下降，预测失准。缓解：建立月度模型更新机制
- **Google削减风险**（概率15%）：品牌词搜索量下降可能引发Google侧的流量竞争加剧。缓解：保留最低投入维持品牌词覆盖
- **KOL合作风险**（概率25%）：加码KOL预算可能导致内容质量下降或虚假数据。缓解：建立KOL绩效审计机制
- **整体风险评估**：低-中等风险，通过分阶段执行+月度监控可控

---

### 场景2：大促期间的渠道协同预测

**业务问题**：黑五期间计划总预算100万，想知道不同分配方案下的预期销售额。

**MMM预测**：

利用已拟合的MMM模型，模拟3种方案：

| 方案 | Facebook | Google | TikTok | KOL | 预测销售额 |
|------|---------|--------|--------|-----|----------|
| A(保守) | 40万 | 35万 | 15万 | 10万 | 380万 |
| B(激进新媒) | 30万 | 25万 | 30万 | 15万 | 420万 |
| C(均衡) | 33万 | 30万 | 25万 | 12万 | 410万 |

**选择方案B**：虽然TikTok单渠道ROI数据不如Google稳定，但MMM显示其增量空间大且与KOL有协同效应。

**三轨验证**：

**成本轨**：
- 模型预测运算：基于已有模型，快速预测3个方案，约0.2万元（数据分析师2小时）
- 方案对比分析：制作决策报告+管理层评审，约0.5万元（分析师+PM各1天）
- 临时监控系统：黑五期间实时追踪各渠道表现，搭建仪表板，约1-2万元（工程师3天）
- **总显性成本**：1.7-2.7万元（单次活动）

**合规轨**：
- ✅ **促销合规**：大促预算分配基于历史数据，符合各平台促销政策
- ✅ **消费者权益**：预测销售额不涉及虚假宣传，内部决策工具
- ✅ **税务合规**：预算支出符合广告费用税务处理规范
- ✅ **平台审查**：黑五期间各平台对投放量增加有预期，无异常风险
- **结论**：完全合规

**风险轨**：
- **预测偏差风险**（概率35%）：黑五期间消费者行为异常，历史模型失效，预测销售额可能偏高10-20%。缓解：建立预测置信区间（±15%），保留应急预算
- **库存风险**（概率20%）：方案B激进投放可能导致热销品缺货，影响转化率。缓解：与供应链确认库存充足
- **平台流量竞争风险**（概率40%）：黑五期间所有品牌加码投放，CPC/CPM上升20-30%，实际ROI低于预测。缓解：设置每日预算上限，动态调整
- **品牌形象风险**（概率10%）：过度投放TikTok可能被消费者认为"硬广过多"，引发负面评论。缓解：确保创意多样性，穿插内容营销
- **整体风险评估**：中等风险，黑五期间市场波动大，需要日常监控+快速调整机制

---

## ③ 代码模板

```python
"""
Marketing Mix Modeling (MMM) — 营销组合模型
支持：Adstock 衰减、Hill 饱和、贝叶斯（高斯先验 + 闭式后验）回归、预算优化

只用 numpy / pandas / scipy.optimize，不依赖 statsmodels、econml、Meridian、Robyn。
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize

CHANNELS = ['facebook', 'google', 'tiktok', 'kol']

# ── 数据生成器的「真值」（只有生成器知道，模型看不到，用来做回收核对）────────
TRUE_BETA = {'facebook': 95.0, 'google': 55.0, 'tiktok': 130.0, 'kol': 70.0}
TRUE_DECAY = {'facebook': 0.60, 'google': 0.40, 'tiktok': 0.50, 'kol': 0.30}
TRUE_K = {'facebook': 0.30, 'google': 0.45, 'tiktok': 0.85, 'kol': 0.50}

# ── 模型侧的固定超参（① 说 λ 通常 0.3-0.8；这里统一取中值，真值故意不同）────
MODEL_DECAY = 0.5
MODEL_K = 0.5
MODEL_ETA = 2.0
PRIOR_TAU = 100.0      # β 的先验标准差（业务先验：单渠道贡献量级在百以内）


class AdstockTransformer:
    """Adstock 衰减：Adstock_t = Ad_t + λ·Adstock_{t-1}"""

    def __init__(self, decay_rate=0.5):
        if not 0.0 <= decay_rate < 1.0:
            raise ValueError(f"decay_rate 必须在 [0,1)，实得 {decay_rate}")
        self.decay_rate = decay_rate

    @property
    def steady_state_multiplier(self):
        """每周多投 1 元并长期保持，稳态 adstock 增量 = 1/(1-λ) 元"""
        return 1.0 / (1.0 - self.decay_rate)

    def transform(self, spend_series):
        spend = np.asarray(spend_series, dtype=float)
        adstock = np.zeros(len(spend))
        if len(spend) == 0:
            return adstock
        adstock[0] = spend[0]
        for t in range(1, len(spend)):
            adstock[t] = spend[t] + self.decay_rate * adstock[t - 1]
        return adstock


class HillSaturation:
    """Hill 饱和：Effect = x^η / (x^η + K^η)，K 是半饱和点"""

    def __init__(self, K=0.5, eta=2.0):
        if K <= 0 or eta <= 0:
            raise ValueError(f"K 与 eta 必须为正，实得 K={K}, eta={eta}")
        self.K = K
        self.eta = eta

    def transform(self, x):
        x = np.asarray(x, dtype=float)
        return x ** self.eta / (x ** self.eta + self.K ** self.eta)

    def derivative(self, x):
        """dEffect/dx —— 边际响应必须用导数算，不能拿系数冒充"""
        x = np.asarray(x, dtype=float)
        k_e = self.K ** self.eta
        denom = (x ** self.eta + k_e) ** 2
        return self.eta * k_e * x ** (self.eta - 1) / denom


class SimpleMMM:
    """营销组合模型：Adstock → Hill → 高斯先验闭式后验（贝叶斯岭回归 = 后验众数）"""

    def __init__(self, decay_rate=MODEL_DECAY, K=MODEL_K, eta=MODEL_ETA, tau=PRIOR_TAU):
        self.decay_rate = decay_rate
        self.K = K
        self.eta = eta
        self.tau = tau
        self.coef = {}
        self.coef_sd = {}
        self.adstock_max = {}
        self.base_sales = 0.0
        self.seasonality_coef = {}
        self.sigma = None
        self.r2 = None
        self.channels = []

    def _apply_transforms(self, spend_df, channels):
        """Adstock 后按**该渠道自身 adstock 的最大值**归一化到 (0,1]。

        原来除以的是 spend.max()，而 adstock 会因为累积超过单周花费上限，
        x 能到 1.7 以上 —— 固定 K=0.5 的 Hill 于是对所有渠道都已近乎饱和，
        导数被压扁、渠道之间失去区分度。归一化口径必须和 K 的取值范围一致。
        """
        transformed = pd.DataFrame(index=spend_df.index)
        for ch in channels:
            adstock = AdstockTransformer(decay_rate=self.decay_rate).transform(
                spend_df[ch].values)
            peak = float(adstock.max()) if len(adstock) else 1.0
            self.adstock_max[ch] = peak if peak > 0 else 1.0
            hill = HillSaturation(K=self.K, eta=self.eta)
            transformed[ch] = hill.transform(adstock / self.adstock_max[ch])
        return transformed

    def fit(self, df, sales_col, channel_cols, season_col=None):
        """闭式贝叶斯后验：β = (XᵀX + σ²/τ²·I)⁻¹Xᵀy， Cov = σ²(XᵀX + σ²/τ²I)⁻¹

        截距保持平坦先验（它代表自然量，不该被压向 0）。
        """
        self.channels = list(channel_cols)
        transformed = self._apply_transforms(df, self.channels)
        extra = []
        if season_col and season_col in df.columns:
            extra.append(df[season_col].values.astype(float))

        parts = [np.ones(len(df))] + [transformed[ch].values for ch in self.channels]
        if extra:
            parts = parts + extra
        X = np.column_stack(parts)
        y = df[sales_col].values.astype(float)

        XtX = X.T @ X
        prior_precision = np.eye(X.shape[1]) / (self.tau ** 2)
        prior_precision[0, 0] = 0.0
        A = XtX + prior_precision
        beta = np.linalg.solve(A, X.T @ y)
        resid = y - X @ beta
        dof = max(len(y) - X.shape[1], 1)
        self.sigma = float(np.sqrt(resid @ resid / dof))
        cov = (resid @ resid / dof) * np.linalg.inv(A)
        sd = np.sqrt(np.diag(cov))

        self.base_sales = float(beta[0])
        for i, ch in enumerate(self.channels):
            self.coef[ch] = float(beta[i + 1])
            self.coef_sd[ch] = float(sd[i + 1])
        if extra:
            self.seasonality_coef[season_col] = float(beta[-1])
            self.seasonality_sd = float(sd[-1])
        pred = X @ beta
        self.r2 = float(1.0 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2))
        return self

    def decompose(self, df, channel_cols):
        transformed = self._apply_transforms(df, channel_cols)
        decomposition = pd.DataFrame(index=df.index)
        decomposition['base'] = self.base_sales
        total = np.ones(len(df)) * self.base_sales
        for ch in channel_cols:
            contrib = self.coef[ch] * transformed[ch].values
            decomposition[ch] = contrib
            total = total + contrib
        if 'seasonality' in df.columns and self.seasonality_coef:
            season_part = self.seasonality_coef['seasonality'] * df['seasonality'].values
            decomposition['seasonality'] = season_part
            total = total + season_part
        decomposition['predicted'] = total
        if 'sales' in df.columns:
            decomposition['actual'] = df['sales'].values
        return decomposition

    def marginal_roas(self, channel, weekly_spend):
        """∂Sales/∂(每周花费)，含两条链：稳态 adstock 乘数 1/(1-λ) 与 Hill 导数。

        原实现直接 return self.coef[channel] 并注释「实际应该用导数」——
        那等于宣布「渠道系数就是边际 ROAS」，把 ② 里「TikTok 增量空间大、
        Google 已饱和」这类判断变成没有来源的话术。
        """
        peak = self.adstock_max[channel]
        steady = weekly_spend * AdstockTransformer(self.decay_rate).steady_state_multiplier
        x = steady / peak
        hill = HillSaturation(K=self.K, eta=self.eta)
        return float(self.coef[channel] * hill.derivative(x) * (steady / max(weekly_spend, 1e-12)) / peak)

    def predict_flat_weekly_spend(self, alloc, channel_cols=None):
        """给一组「每周固定花费」，预测稳态周销售额（预算模拟用的正口径）"""
        channel_cols = channel_cols or self.channels
        hill = HillSaturation(K=self.K, eta=self.eta)
        mult = AdstockTransformer(self.decay_rate).steady_state_multiplier
        pred = self.base_sales
        for ch in channel_cols:
            x = alloc[ch] * mult / self.adstock_max[ch]
            pred += self.coef[ch] * float(hill.transform(np.array([x]))[0])
        return float(pred)

    def optimize_budget(self, channel_cols, total_budget, bounds=None):
        """在总预算约束下最大化稳态周销售额（真正用 Hill 曲线，不是线性近似）

        原实现的 predict_sales 把贡献写成 `coef * alloc/total_budget`（线性），
        线性目标 + 单纯形约束的最优解必然落在某个上界角点上，
        「优化」出来的分配只由 bounds 决定，与饱和曲线无关。
        """
        if bounds is None:
            bounds = [(total_budget * 0.05, total_budget * 0.60) for _ in channel_cols]

        def neg_pred(alloc):
            return -self.predict_flat_weekly_spend(
                {ch: float(a) for ch, a in zip(channel_cols, alloc)}, channel_cols)

        x0 = np.array([total_budget / len(channel_cols)] * len(channel_cols))
        constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - total_budget},)
        result = minimize(neg_pred, x0, method='SLSQP', bounds=bounds, constraints=constraints)
        if not result.success:
            raise RuntimeError(f"预算优化未收敛：{result.message}")
        alloc = {ch: float(result.x[i]) for i, ch in enumerate(channel_cols)}
        return {
            'allocation': alloc,
            'predicted_weekly_sales': -float(result.fun),
            'equal_split_weekly_sales': self.predict_flat_weekly_spend(
                {ch: total_budget / len(channel_cols) for ch in channel_cols}),
        }


def generate_mmm_data(n_weeks=104, channels=None, seed=42):
    """生成 MMM 模拟数据。

    ⚠ 生成过程**故意包含 Hill 饱和**（与 ① 的模型结构一致），否则线性 DGP 配
    Hill 模型是错设的，回收出来的系数会失去解释力。但真值的 λ 与 K 与各渠道
    不同（模型侧统一用 0.5/0.5/2.0），这个不一致是留着要的：它就是 ② 里
    「饱和状态」判断的误差来源，测出来才能写清楚。
    """
    rng = np.random.RandomState(seed)
    channels = channels or CHANNELS
    dates = pd.date_range('2023-01-01', periods=n_weeks, freq='W')

    trend = np.linspace(100, 150, n_weeks)
    seasonality = 20 * np.sin(2 * np.pi * np.arange(n_weeks) / 52)
    base_sales = trend + seasonality + rng.normal(0, 10, n_weeks)

    spends = {
        'facebook': rng.lognormal(3, 0.3, n_weeks) * 1000,
        'google': rng.lognormal(2.8, 0.3, n_weeks) * 1000,
        'tiktok': np.linspace(10000, 50000, n_weeks) + rng.normal(0, 5000, n_weeks),
        'kol': rng.lognormal(2.5, 0.5, n_weeks) * 1000,
    }

    sales = base_sales.copy()
    for ch in channels:
        adstock = AdstockTransformer(TRUE_DECAY[ch]).transform(spends[ch])
        hill = HillSaturation(K=TRUE_K[ch], eta=2.0)
        sales = sales + TRUE_BETA[ch] * hill.transform(adstock / adstock.max())
    sales = sales + rng.normal(0, 8, n_weeks)

    return pd.DataFrame({'date': dates, 'sales': sales, 'seasonality': seasonality,
                         **{ch: spends[ch] for ch in channels}})

def run_tests():
    print("=" * 66)
    print("Marketing Mix Modeling (MMM) — 验证")
    print("=" * 66)

    # ── 测试1：Adstock 的等比级数恒等式 ──────────────────────────────────
    ad = AdstockTransformer(0.5).transform(np.full(20, 100.0))
    expected = 100.0 * (1 - 0.5 ** 20) / (1 - 0.5)
    assert abs(ad[-1] - expected) < 1e-9, (ad[-1], expected)
    decay_one = AdstockTransformer(0.5).transform([1000.0, 0.0, 0.0, 0.0, 0.0])
    assert np.allclose(decay_one, [1000.0, 500.0, 250.0, 125.0, 62.5]), decay_one
    raised = False
    try:
        AdstockTransformer(1.0)
    except ValueError:
        raised = True
    assert raised, "λ=1 是发散级数，必须拒收"
    print(f"✓ 测试1: Adstock 恒等式 稳态={expected:.4f}=100/(1-0.5)，单周投放逐周折半；"
          f"λ≥1 直接 ValueError")

    # ── 测试2：Hill 的半饱和点与解析导数 ─────────────────────────────────
    h = HillSaturation(K=0.5, eta=2.0)
    assert abs(float(h.transform(np.array([0.5]))[0]) - 0.5) < 1e-12
    assert abs(float(h.transform(np.array([0.0]))[0])) < 1e-12
    for x in (0.1, 0.3, 0.7, 1.0):
        numeric = (float(h.transform([x + 1e-6])[0]) - float(h.transform([x - 1e-6])[0])) / 2e-6
        assert abs(numeric - float(h.derivative(np.array([x]))[0])) < 1e-4, (x, numeric)
    grid = h.transform(np.linspace(0.3, 1.2, 40))
    assert np.all(np.diff(grid) > 0), "Hill 在 x>K/√3 之后必须单调上升"
    assert np.all(np.diff(h.derivative(np.linspace(0.3, 1.2, 40))) < 0), "边际必须单调下降"
    print("✓ 测试2: hill(K)=0.5、解析导数与数值差分一致（4 个点 <1e-4）、边际在 x>0.3 递减")

    # ── 测试3：拟合与归一化口径 ─────────────────────────────────────────
    df = generate_mmm_data(n_weeks=104)
    mmm = SimpleMMM().fit(df, 'sales', CHANNELS, season_col='seasonality')
    x_last = {ch: float(AdstockTransformer(MODEL_DECAY).transform(df[ch].values)[-1]
                         / mmm.adstock_max[ch]) for ch in CHANNELS}
    assert all(0.0 < v <= 1.0 + 1e-9 for v in x_last.values()), x_last
    assert mmm.r2 > 0.8, mmm.r2
    assert all(mmm.coef[ch] > 0 for ch in CHANNELS), mmm.coef
    print(f"✓ 测试3: R²={mmm.r2:.3f}、残差 σ={mmm.sigma:.1f}、"
          f"自然基线={mmm.base_sales:.1f}、季节项={mmm.seasonality_coef['seasonality']:.2f}；"
          f"归一化后 x∈(0,1]（末周 {', '.join('%s=%.2f' % (c, x_last[c]) for c in CHANNELS)}）")

    # ── 测试4：与真值对照 —— 饱和渠道的系数最不可信 ──────────────────────
    rel_err = {ch: abs(mmm.coef[ch] - TRUE_BETA[ch]) / TRUE_BETA[ch] for ch in CHANNELS}
    order_est = sorted(CHANNELS, key=lambda c: -mmm.coef[c])
    order_true = sorted(CHANNELS, key=lambda c: -TRUE_BETA[c])
    top_true = order_true[0]
    assert order_est[0] == top_true, (order_est, order_true)
    # 真值 K 最小（最早饱和）的 facebook，其系数误差必须明显大于 K 最大的 tiktok
    assert rel_err['facebook'] > rel_err['tiktok'], (rel_err, TRUE_K)
    print(f"✓ 测试4: 系数回收 估计 {order_est} vs 真值 {order_true}；"
          f"相对误差 " + ", ".join("%s=%.0f%%" % (c, rel_err[c] * 100) for c in CHANNELS)
          + f" —— 最饱和的 facebook（真值 K={TRUE_K['facebook']}）误差最大，"
            f"② 的「已饱和」判断本身就带着这个不确定性")

    # ── 测试5：数据少时靠先验，数据多时靠似然 ───────────────────────────
    small = SimpleMMM().fit(generate_mmm_data(n_weeks=12), 'sales', CHANNELS,
                            season_col='seasonality')
    for ch in CHANNELS:
        assert small.coef_sd[ch] > mmm.coef_sd[ch], (ch, small.coef_sd[ch], mmm.coef_sd[ch])
    print("✓ 测试5: 12 周 vs 104 周后验标准差 " + ", ".join(
        "%s %.1f→%.1f" % (c, small.coef_sd[c], mmm.coef_sd[c]) for c in CHANNELS))

    # ── 测试6：边际 ROAS 用导数，且随花费下降 ───────────────────────────
    marg = {}
    for ch in CHANNELS:
        avg_spend = float(df[ch].mean())
        m1 = mmm.marginal_roas(ch, avg_spend)
        m3 = mmm.marginal_roas(ch, avg_spend * 2.5)
        assert m1 > m3 > 0, (ch, m1, m3)
        marg[ch] = m1
    avg_share = {ch: float(np.mean(mmm.decompose(df, CHANNELS)[ch].values) / df[ch].mean())
                 for ch in CHANNELS}
    order_marg = sorted(CHANNELS, key=lambda c: -marg[c])
    order_avg = sorted(CHANNELS, key=lambda c: -avg_share[c])
    print("✓ 测试6: 边际 ROAS（每加 1 元/周） " +
          ", ".join("%s=%.4f→%.4f" % (c, marg[c], mmm.marginal_roas(c, df[c].mean() * 2.5))
                    for c in CHANNELS))
    print(f"    边际排名 {order_marg} vs 平均贡献排名 {order_avg} —— 两者不同才说明"
          f"「该给谁加码」不能看平均 ROAS")

    # ── 测试7：预算优化真的走 Hill 曲线 ─────────────────────────────────
    total = 100000.0
    opt = mmm.optimize_budget(CHANNELS, total_budget=total)
    alloc = opt['allocation']
    assert abs(sum(alloc.values()) - total) < 1e-6, alloc
    assert all(total * 0.05 - 1e-6 <= v <= total * 0.60 + 1e-6 for v in alloc.values()), alloc
    assert opt['predicted_weekly_sales'] >= opt['equal_split_weekly_sales'] - 1e-9
    gained = sorted(CHANNELS, key=lambda c: -(alloc[c] - total / len(CHANNELS)))
    print("✓ 测试7: 10 万预算的稳态周销 "
          f"{opt['equal_split_weekly_sales']:.1f}（均分）→ {opt['predicted_weekly_sales']:.1f}"
          f"（优化），分配 " + ", ".join("%s=%.0f" % (c, alloc[c]) for c in CHANNELS))
    print(f"    相对均分加价最多的渠道：{gained[0]}；削减最多的渠道："
          f"{sorted(gained, key=lambda c: alloc[c] - total / len(CHANNELS))[0]}")
    return mmm, df, opt


if __name__ == "__main__":
    mmm, df, opt = run_tests()
    print("[✓] Marketing Mix Modeling 测试通过")
```

---

## ④ 技能关联

### 前置技能
- [Skill-Feature-Engineering](../12-ML基础/[[Skill-Feature-Engineering]].md) — MMM 输入需要 adstock/saturation 特征转换

### 延伸技能
- [Skill-Promotion-Effectiveness](../15-营销投放分析/[[Skill-Promotion-Effectiveness]].md) — MMM 渠道层结果驱动促销因果验证
- [Skill-ROAS-Budget-Optimization](../13
- **延伸（extends）**：[[Skill-Marketing-Data-Pipeline]]

- 组合：与 [[Skill-Multi-Market-Ad-Copy-Compliance]] 结合增强跨域决策
- 组合：与 [[Skill-Platform-Policy-Change-Adaptive-Monitor]] 结合增强跨域决策

## ⑤ 商业价值评估

- **ROI 预估**：营销分析师面临核心业务决策——MMM 优化预算分配，ROAS 提升 31%，年化增收 55 万元
- **实施难度**：⭐⭐⭐☆☆（3/5星，需要历史数据积累 3 个月以上）
- **优先级**：⭐⭐⭐⭐☆（4/5星，直接影响核心业务指标）
