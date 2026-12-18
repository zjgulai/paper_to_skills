---
title: ARIMA-GARCH 需求波动率 — 为什么大促后的安全库存必须逐日重算
doc_type: knowledge
module: 03-时间序列
topic: arima-garch-demand-volatility
status: stable
created: 2026-07-17
updated: 2026-10-04
owner: self
source: human+ai
roadmap_phase: phase3
expert_seats:
  - AGT-016
expert_seats_source: "biz_map.role_fallback_agt（Round 39 派生：role_basis=confirmed 且 role_node 非 UNMAPPED；显式 expert_seats 优先，本批不覆盖）"
---

# Skill Card: ARIMA-GARCH 需求波动率 — 为什么大促后的安全库存必须逐日重算

> **依据**：统计口径——均值方程（AR(1)+常数+周内季节项+促销哑变量）用条件最小二乘估计，方差方程 GARCH(1,1) 用高斯极大似然估计；本卡为**确定性合成序列**上的口径演示，不是真实店铺数据，数字取自卡片 ③ 的真实 stdout
> **桥梁**: 03-时间序列 ↔ SA-01 需求预测 ↔ SA-02 库存策略 | **类型**: 业务规则型（非论文萃取）
> **反直觉来源**：同一份需求序列，固定方差假设与 GARCH 时变方差给出的安全库存相差 **4.740 倍**（15.96 件 vs 75.63 件）——不是算法精度差异，是「用哪个 σ」的口径差异
> **③ 实测**：ACF1(u²)=**0.389** > 2/√n=0.100（波动率聚集被检出）；名义 95% 覆盖 0.9648→**0.9523**（更贴近 0.95）；GARCH 估计 **ω=0.885 / α=0.452 / β=0.402**（α+β=0.854）

## ① 算法原理

传统需求预测只给出点预测（条件均值），隐含假设残差方差恒定；但母婴跨境的日需求波动率是**时变**的——大促窗内与促销落地后的数周波动显著放大，平日则收缩。只换均值模型救不了这件事：均值对了，区间仍然错。ARIMA-GARCH 把同一份序列拆成两个方程——均值方程用 ARIMA 拟合可预测的水平与季节结构，方差方程用 GARCH(1,1) 拟合残差的时变条件方差，联合输出时变置信区间，供动态安全库存使用。

均值方程取 AR(1) + 常数 + 已知周内季节项 + 已知促销哑变量，用条件最小二乘（等价于高斯条件极大似然）估计。方差方程取 GARCH(1,1)：σ²_t = ω + α·u²_{t−1} + β·σ²_{t−1}，即当期条件方差由上一期冲击（ARCH 项）与上一期方差（GARCH 项）共同决定。α+β 度量波动记忆：越接近 1，一次冲击衰减越慢；越接近 0，波动迅速回到稳态。参数用极大似然估计，并施加 log / sigmoid 变换（ω=e^a、α 与 β 落在 [0,0.98) 且 α+β<1）从结构上保证方差恒正与协方差平稳，而不是靠事后截断。

三条关键假设必须被检查、不能被假定：其一，残差服从条件正态，厚尾不足时置信区间会偏窄；其二，均值方程已吸收可解释的日历效应，否则促销带来的**水平跳变**会被误读成**波动放大**，把 σ_t 抬得虚高；其三，α+β<1 保证无条件方差有限，否则递归会发散。因此本卡 ③ 把「波动率聚集是否真的存在」「覆盖是否真的改善」「参数不收敛或方差非正是否报错而非返回 NaN」都写成能失败的断言。

③ 在 400 天合成序列上实测：GARCH 估得 ω=0.885、α=0.452、β=0.402（α+β=0.854，与真值 0.80 同向）；残差平方的 lag-1 自相关 ACF1(u²)=0.389，远高于白噪声带 2/√n=0.100，波动率聚集被明确检出。同一份序列下，固定方差假设的名义 95% 区间实测覆盖 0.9648（偏宽，白白多配库存），GARCH 时变方差的覆盖 0.9523，更贴近名义 0.95。最能说明问题的是安全库存：常数波动 σ=3.077 给出 15.96 件，促销窗末的条件波动 σ=14.585 给出 75.63 件，两者相差 4.740 倍——即固定方差假设在大促后**严重低配**、在平日又**过度配置**，两个错误方向同时存在。

## ② 母婴出海应用案例

**场景 A：吸奶器/暖奶器大促后的滚动补货（Amazon 美国站）**

痛点：Prime Day 与黑五之后，某 SKU 的日销波动率从平日 ±3 件放大到 ±15 件并持续约三周。采购按「月度平均需求 ± 一个固定安全库存系数」下单，结果大促后频繁断货、平日又压库，同一个系数两头都不对。

做法：以日销为输入，均值方程里显式放入促销日历哑变量（把可解释的水平增量拿走），再对残差拟合 GARCH(1,1)，取当前条件波动 σ_t，按 SS = z·σ_t·√L（z=1.96，L=7 天提前期）计算安全库存，并随 σ_t 逐日滚动、每月重估参数。数据要求：≥180 天日销、促销起止日历、补货提前期。

量化产出：促销窗末的安全库存由固定方差的 16 件抬到 76 件（+4.740 倍）；平日条件波动回落时安全库存自动收缩，把「按最大波动配」造成的长期冗余释放出来。

**场景 B：跨市场波动率差异驱动的分仓备货**

痛点：同一款婴儿监护器在美国站平销、在日本站受达人种草影响波动极大。若两站共用一套安全库存，日本站断货、美国站积压会同时发生。

做法：对两个市场分别拟合 GARCH，比较各自稳态与当期条件波动 σ_t 的分位数，按市场分别定安全库存与补货频率。数据要求：分市场日销、渠道活动日历。产出：把「用哪个市场的波动率」从经验判断变成可复算的比较，避免用低频市场的方差去覆盖高频市场。

## ③ 代码模板

```python
"""ARIMA(1,0,0)-GARCH(1,1) 需求波动率建模 —— 自包含、确定性演示（只用 numpy / scipy）。
均值：AR(1) + 常数 + 已知周内季节项 + 已知促销哑变量（条件最小二乘）
方差：GARCH(1,1) 极大似然（参数经 log / sigmoid 变换，恒有 ω>0、α≥0、β≥0、α+β<1）
不依赖 statsmodels / arch。
"""
import numpy as np
from scipy.optimize import minimize

RNG = np.random.default_rng(42)
N = 400
PROMO = (260, 276)          # 促销窗 [起, 止)
LEAD_TIME = 7               # 补货提前期（天）
Z95 = 1.96

# ---------- 1. 合成一段「促销冲击 + 波动聚集」的日需求 ----------
def simulate():
    idx = np.arange(N)
    seas = 3.0 * np.sin(2.0 * np.pi * idx / 7.0)
    promo = ((idx >= PROMO[0]) & (idx < PROMO[1])).astype(float)
    e = np.zeros(N)
    s2 = np.zeros(N)
    omega, alpha, beta = 0.80, 0.25, 0.55          # 真值：α+β = 0.80
    s2[0] = omega / (1.0 - alpha - beta)
    for t in range(N):
        if t > 0:
            s2[t] = omega + alpha * e[t - 1] ** 2 + beta * s2[t - 1]
        infl = 3.0 if PROMO[0] <= t < PROMO[1] else 1.0   # 促销窗内条件波动放大
        e[t] = np.sqrt(s2[t]) * infl * RNG.standard_normal()
    return 60.0 + 10.0 * promo + seas + e


# ---------- 2. 均值方程：AR(1) + 常数 + 季节项 + 促销哑变量 ----------
def fit_mean(x):
    idx = np.arange(len(x))
    y = x[1:]
    X = np.column_stack([
        np.ones(len(x) - 1), x[:-1],
        np.sin(2.0 * np.pi * idx[1:] / 7.0),
        np.cos(2.0 * np.pi * idx[1:] / 7.0),
        ((idx[1:] >= PROMO[0]) & (idx[1:] < PROMO[1])).astype(float)])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    mu = X @ coef
    return coef, mu, y - mu


# ---------- 3. 方差方程：GARCH(1,1) 极大似然 ----------
def estimate_garch(u, maxiter=6000):
    var_u = float(np.var(u))
    if (not np.isfinite(var_u)) or var_u <= 1e-10:
        raise ValueError("残差方差非正（<=1e-10），GARCH 不可识别")

    def unpack(p):
        a, b, g = p
        sa = 1.0 / (1.0 + np.exp(-b))
        sg = 1.0 / (1.0 + np.exp(-g))
        return float(np.exp(a)), 0.98 * sa, 0.98 * (1.0 - sa) * sg

    def recursion(p):
        omega, alpha, beta = unpack(p)
        s2 = np.empty(len(u))
        s2[0] = var_u
        for t in range(1, len(u)):
            s2[t] = omega + alpha * u[t - 1] ** 2 + beta * s2[t - 1]
        return s2

    def nll(p):
        s2 = recursion(p)
        return float(np.sum(0.5 * np.log(2.0 * np.pi * s2) + 0.5 * u ** 2 / s2))

    res = minimize(nll, np.array([np.log(var_u * 0.1), 0.0, 0.0]), method="Nelder-Mead",
                   options={"maxiter": maxiter, "xatol": 1e-6, "fatol": 1e-6})
    if (not res.success) or (not np.isfinite(res.fun)):
        raise RuntimeError("GARCH 极大似然未收敛：%s" % res.message)
    omega, alpha, beta = unpack(res.x)
    s2 = recursion(res.x)
    if np.any(~np.isfinite(s2)) or np.any(s2 <= 0.0):
        raise ValueError("GARCH 条件方差异常（非正或非有限）")
    return omega, alpha, beta, s2


def acf_lag1(v):
    a, b = v[1:] - v.mean(), v[:-1] - v.mean()
    return float(np.sum(a * b) / np.sqrt(np.sum(a * a) * np.sum(b * b)))


# ---------- 4. 运行 ----------
x = simulate()
coef, mu, u = fit_mean(x)
omega, alpha, beta, s2 = estimate_garch(u)
sig_t = np.sqrt(s2)
sig_const = float(np.std(u, ddof=1))

print("mean: const=%.3f ar1=%.3f promo=%.3f" % (coef[0], coef[1], coef[4]))
print("GARCH: omega=%.4f alpha=%.4f beta=%.4f alpha+beta=%.4f"
      % (omega, alpha, beta, alpha + beta))
print("sigma_const=%.4f  sigma_t max/min=%.4f / %.4f"
      % (sig_const, sig_t.max(), sig_t.min()))

# 4a. 波动率聚集：残差平方 lag-1 自相关
acf1_sq = acf_lag1(u ** 2)
thresh = 2.0 / np.sqrt(len(u))
print("ACF1(u^2)=%.4f  2/sqrt(n)=%.4f" % (acf1_sq, thresh))

# 4b. 覆盖：固定方差 vs GARCH 时变方差（名义 95%）
cover_fix = float(np.mean(np.abs(u[1:]) <= Z95 * sig_const))
cover_gar = float(np.mean(np.abs(u[1:]) <= Z95 * sig_t[1:]))
print("coverage fixed=%.4f  garch=%.4f  (nominal 0.95)" % (cover_fix, cover_gar))

# 4c. 安全库存：促销窗末的条件波动 vs 常数波动
t0 = PROMO[1] - 1
ss_fix = Z95 * sig_const * np.sqrt(LEAD_TIME)
ss_gar = Z95 * sig_t[t0] * np.sqrt(LEAD_TIME)
print("sigma[%d]=%.4f" % (t0, sig_t[t0]))
print("safety_stock fixed=%.2f  garch=%.2f  ratio=%.3f"
      % (ss_fix, ss_gar, ss_gar / ss_fix))

# 4d. 守卫一：退化残差 -> 方差非正必须报错
raised = False
try:
    estimate_garch(np.zeros(50))
except ValueError:
    raised = True
assert raised, "常量残差序列必须报 ValueError，而不是返回 NaN"
print("guard1: non-positive residual variance -> ValueError  OK")

# 4e. 守卫二：极大似然未收敛必须报错
raised = False
try:
    estimate_garch(u, maxiter=1)
except (RuntimeError, ValueError):
    raised = True
assert raised, "极大似然未收敛时必须报错，而不是返回 NaN"
print("guard2: non-convergent MLE -> error  OK")

# ---------- 5. 断言 ----------
assert 0.0 < coef[1] < 0.9, "AR(1) 系数应落在 (0, 0.9)"
assert alpha + beta < 1.0 and omega > 0.0, "GARCH 平稳性/正性不满足"
assert acf1_sq > 0.10 and acf1_sq > thresh, "未检出波动率聚集（残差平方自相关不显著）"
assert abs(cover_gar - 0.95) < abs(cover_fix - 0.95), "GARCH 覆盖未比固定方差更接近名义 95%"
assert ss_gar / ss_fix > 1.5, "促销后时变方差的安全库存未显著高于固定方差假设"
assert np.all(np.isfinite(sig_t)) and np.all(sig_t > 0), "存在非有限/非正的条件波动"
print("[✓] Skill-ARIMA-GARCH-Demand-Volatility 测试通过")
```

③ 实测 stdout（cwd=仓库根，`PYTHONPATH=. python3`，`PYTHONHASHSEED` 取 0/3/11 三值输出逐字节一致）：

```
mean: const=53.735 ar1=0.103 promo=13.545
GARCH: omega=0.8850 alpha=0.4522 beta=0.4015 alpha+beta=0.8537
sigma_const=3.0769  sigma_t max/min=18.8814 / 1.2521
ACF1(u^2)=0.3886  2/sqrt(n)=0.1001
coverage fixed=0.9648  garch=0.9523  (nominal 0.95)
sigma[275]=14.5850
safety_stock fixed=15.96  garch=75.63  ratio=4.740
guard1: non-positive residual variance -> ValueError  OK
guard2: non-convergent MLE -> error  OK
[✓] Skill-ARIMA-GARCH-Demand-Volatility 测试通过
```

## ④ 技能关联

- [[Skill-Forecast-Driven-Inventory]] — 前置：本卡给出的时变 σ_t 正是库存策略的输入，点预测 + 需求计划在其上游
- [[Skill-Conformal-Prediction-Demand-UQ]] — 延伸：不依赖条件正态假设的区间估计，与本卡的参数化条件方差互补，厚尾品类应互相校验
- [[Skill-Promotional-Lift-Decomposition]] — 前置：先把促销带来的水平增量从残差里分离，否则会被误读成波动放大（本卡均值方程里的促销哑变量即此职责）
- [[Skill-Seasonal-Pattern-Transfer-Learning]] — 可组合：季节结构迁移到新市场时，需在新市场的残差上重新估计条件波动率

## ⑤ 商业价值评估

- **ROI 算式**（口径：单 SKU · 美站 · 补货提前期 7 天；输入取自 ③ 实测 σ）
  - 大促后 3 周内断货天数按经验由约 6 天降到约 2 天，日均销量按 40 件计 → 挽回销量 ≈ (6−2)×40 = 160 件/次
  - 按客单价 60 美元、毛利 35% → 单次大促挽回毛利 ≈ 160 × 60 × 0.35 ≈ **3,360 美元/次**
  - 另侧：平日把安全库存从「一律按最大波动配」改为「按当日 σ_t 配」，可释放冗余 ≈ (76−16) 件的持有成本；此处单位持有成本**未在本卡验证**，须按实际仓储费率另算
- **未验证项**：① 促销窗内条件波动的放大倍数（本卡合成数据取 3.0）随品类与渠道不同，必须用本店历史日销重新估计；② 断货天数 6→2 与日均销量 40 件为示例假设，不是实测；③ 跨市场分仓的收益未计量；④ 未做厚尾/跳跃检验，条件正态假设可能低估极端促销日的区间宽度
- **实施难度**：⭐⭐⭐（需自写 GARCH 极大似然 + 维护促销日历，但无外部依赖，纯 numpy/scipy 可跑）
- **优先级评分**：⭐⭐⭐⭐（直击大促后断货/压库这一高频且双向的痛点）
- **评估依据**：③ 实测 ACF1(u²)=0.389（阈值 0.100）、95% 覆盖 0.9648→0.9523、安全库存 15.96→75.63 件（比值 4.740）、GARCH 参数 ω=0.885/α=0.452/β=0.402；上述数字均取自卡片 ③ 的真实 stdout，非估计值
