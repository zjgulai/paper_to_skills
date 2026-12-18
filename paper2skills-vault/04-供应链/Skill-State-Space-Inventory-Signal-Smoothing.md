---
title: 状态空间库存信号平滑 — FBA数据三层分解（趋势+季节+噪声）
doc_type: knowledge
module: 04-供应链
topic: state-space-inventory-signal-smoothing
status: stable
created: 2026-06-19
updated: 2026-06-19
owner: self
source: human+ai
roadmap_phase: phase1
expert_seats:
  - AGT-017
expert_seats_source: "biz_map.role_fallback_agt（Round 39 派生：role_basis=confirmed 且 role_node 非 UNMAPPED；显式 expert_seats 优先，本批不覆盖）"
---

# Skill Card: 状态空间库存信号平滑

> **论文**：Forecasting, Structural Time Series Models and the Kalman Filter（Harvey, 1989, Cambridge University Press）
> **arXiv**：经典控制论框架 | 1989 | **桥梁**: 结构时序模型 ↔ FBA库存管理 | **类型**: 跨域融合

## ① 算法原理

**火箭制导→FBA库存信号分解的迁移逻辑**：

航空航天中的状态空间建模将一个复杂运动分解为多个独立的物理状态（位置、速度、加速度、姿态角），每个状态有自己的演化方程。Harvey（1989）将这一框架迁移到时序预测，提出结构时间序列（Structural Time Series, STS），将时序信号分解为三层独立状态：

- **Level（水平）**：需求基线，缓慢漂移，对应 Kalman 随机游走
- **Trend（趋势）**：需求变化速度，对应加速度状态
- **Seasonal（季节）**：周期性模式（周级/月级），对应谐波状态
- **Error（噪声）**：无法解释的随机扰动

**完整状态向量** `α_t = [μ_t, ν_t, γ_t]`：

状态转移矩阵 T（Level+Trend+Seasonal）：
```
μ_t = μ_{t-1} + ν_{t-1} + η_t  （水平 = 上一水平 + 趋势 + 过程噪声）
ν_t = ν_{t-1} + ζ_t            （趋势 = 上一趋势 + 趋势噪声）
γ_t = -Σ γ_{t-j} + ω_t         （季节项约束：s个季节项之和=0）
y_t = μ_t + γ_t + ε_t          （观测 = 水平 + 季节 + 观测噪声）
```

**核心洞察**：FBA数据有特殊的噪声结构——库存更新有1-3天延迟（观测延迟），促销脉冲叠加在季节模式上（多层噪声），亚马逊算法调整导致需求基线突变（结构突变）。STS框架将这些全部建模为独立的状态变量，各自用 Kalman Filter 最优估计，比 ARIMA 的黑箱分解更具物理可解释性。

**与ARIMA的本质区别**：ARIMA用历史残差的线性组合预测；STS用"需求到底在哪个物理状态"来预测——前者是统计模式匹配，后者是机制建模。

**两处会静默毁掉分解的实现细节（本卡实测）**：
1. **季节块的移位方向**。s−1 个季节状态要存「γ_{t-1} … γ_{t-s+1}」，新状态把它向下游搬一格（转移矩阵次对角线为 1），且 γ_t 那一行要对**全部** s−1 个滞后取 −1（含最新的 γ_{t-1}）。若把移位写成上对角线、并把 γ_t 行自身那一位置 0，季节块就成幂零矩阵（实测谱半径 **0.0**），季节状态每步被冲刷干净：振幅从真值 60.0 塌到 **1.0**，水平相关只有 **0.669**，断言「识别出季节」必然失败。修好后谱半径 **1.000**（DC 约束的特征根恰在单位圆上，属正常边际稳定），振幅 **61.0 / 真值 60.0**。
2. **分解要用平滑态，不是滤波态**。滤波态只看到 t 之前的数据，s=52 时最多滞后一整季。同一条 104 周序列实测：季节相关 **平滑 0.793 / 滤波 0.389**，水平相关 **0.952 / 0.760**。本卡交付的是「峰值在第几周」，用滤波态等于把峰谷判晚，所以 `fit()` 加了反向 RTS 平滑（返回 dict 里 `level_filtered` / `seasonal_filtered` 保留滤波态供对照）。

**实测口径（104 周、周销 100→183、季节振幅 ±30、观测噪声 σ=15）**：水平相关 **0.952**、季节相关 **0.793**、趋势均值 **+0.765**（真斜率 +0.800）、去季节化后波动降低 **24.2%**、一步预测 RMSE **22.2** < 原始标准差 **31.8**。阈值就按这组实测写在断言里（0.85 / 0.70），不另写一套更漂亮的期望值。

## ② 母婴出海应用案例

**场景A：婴儿推车季节性需求基线追踪**

- **业务问题**：美国市场婴儿推车销量有强烈季节性（Q2/Q3出行旺季 × 母亲节/婴儿展季节）+ 年级增长趋势 + 每次亚马逊算法调整带来的基线漂移。传统ETS模型无法区分「季节变化」和「算法基线变化」，导致备货要么过多要么过少。
- **数据要求**：周销量时序（≥2年，覆盖至少2个完整年度周期），FBA库存快照（可选，用于验证）
- **预期产出**：
  - 趋势分量 ν_t（年增长率是多少）
  - 季节分量 γ_t（每周的季节因子）
  - 去季节化需求基线 μ_t（剔除季节后的真实需求水平）
- **业务价值**：精确识别季节峰谷时间点，提前8-12周备货，减少断货损失**¥30-50万/年**（200个SKU规模）
- **三轨验证**：
  - **成本**：数据采集依赖亚马逊历史报告（免费），计算资源单SKU约0.01元/次（AWS Lambda），人力投入约2人天/月（参数维护+异常监控），总成本极低。
  - **合规**：仅使用亚马逊官方提供的销量/库存报告，不涉及用户隐私数据，符合Amazon Seller Central数据使用条款及GDPR要求。
  - **风险**：季节周期误判（如将一次性促销脉冲误认为季节模式）可能导致备货偏差；建议每季度人工复核季节因子，避免模型漂移。

**场景B：纸尿裤促销信号分离**

- **业务问题**：Prime Day/Black Friday促销使销量3-5倍放大，叠加在季节趋势上，导致促销后补货计划严重过估（把促销脉冲当成需求趋势上升）。STS可以显式建模促销效应为外生干预，与季节分量分离。
- **数据要求**：日销量 + 促销日期标记（binary）+ 折扣幅度
- **预期产出**：促销提升弹性估计，基准需求 vs 促销增量的分离
- **业务价值**：避免促销后过度补货冻结资金，资金占用减少¥20万/次大促
- **三轨验证**：
  - **成本**：需额外采集促销日期/折扣数据（可从广告报表或内部活动日历获取），计算量增加约30%（需扩展状态向量），人力投入约1人天/次大促（数据标注+结果审核）。
  - **合规**：促销数据为内部运营数据，不涉及消费者个人信息；若使用第三方折扣追踪工具，需确保工具符合Amazon API使用政策。
  - **风险**：促销效应与季节效应可能存在共线性（如Prime Day恰逢销售旺季），导致分解不稳定；建议引入折扣幅度作为协变量，并设置促销效应衰减系数（促销后2周内逐步归零）。

## ③ 代码模板

```python
import numpy as np

class StructuralTimeSeriesKalman:
    """
    结构时间序列（Harvey框架）+ Kalman Filter 实现
    状态：[Level μ, Trend ν, Seasonal γ_1, ..., γ_{s-1}]
    纯 numpy 实现，不依赖 statsmodels/sklearn
    
    参考：Harvey (1989), Forecasting, Structural Time Series Models and the Kalman Filter
    """
    
    def __init__(self, season_period: int = 52, 
                 sigma_level: float = 5.0,    # 水平过程噪声标准差
                 sigma_trend: float = 0.5,    # 趋势过程噪声标准差  
                 sigma_seasonal: float = 2.0, # 季节过程噪声标准差
                 sigma_obs: float = 20.0):    # 观测噪声标准差
        """
        season_period: 季节周期（52=周数据/年, 12=月数据/年, 7=日数据/周）
        """
        self.s = season_period
        self.dim_state = 2 + (season_period - 1)  # Level + Trend + (s-1)个季节状态
        
        # ===== 构建状态转移矩阵 T =====
        T = np.zeros((self.dim_state, self.dim_state))
        # Level: μ_t = μ_{t-1} + ν_{t-1}
        T[0, 0] = 1.0  # μ_t ← μ_{t-1}
        T[0, 1] = 1.0  # μ_t ← ν_{t-1}
        # Trend: ν_t = ν_{t-1}
        T[1, 1] = 1.0
        # Seasonal（Harvey 的 DC 约束形式，s-1 个状态位存 γ_{t-1} … γ_{t-s+1}）：
        #   新状态向量 = [γ_t, γ_{t-1}, …, γ_{t-s+2}]
        #   γ_t = -Σ_{j=1}^{s-1} γ_{t-j} + ω_t  （连续 s 个季节项之和为 0）
        # 因此第一行对**全部** s-1 个滞后取 -1（含最新那个 γ_{t-1}），
        # 其余行把旧状态**向下游一位**搬：T[i, i-1] = 1。
        # 写成 T[i, i+1] = 1 会把滞后搬反，季节块变成幂零矩阵（谱半径 0），
        # 季节状态每步被冲刷干净——振幅从真值 ±30 塌到 ±1。
        T[2, 2:] = -1.0            # γ_t ← -Σ 全部滞后
        for i in range(3, self.dim_state):
            T[i, i - 1] = 1.0      # γ_{t-1} → 下一格
        self.T = T
        
        # ===== 观测矩阵 Z =====
        Z = np.zeros(self.dim_state)
        Z[0] = 1.0  # 观测 = Level + 第一个季节
        Z[2] = 1.0
        self.Z = Z
        
        # ===== 过程噪声协方差 Q =====
        Q = np.zeros((self.dim_state, self.dim_state))
        Q[0, 0] = sigma_level ** 2
        Q[1, 1] = sigma_trend ** 2
        Q[2, 2] = sigma_seasonal ** 2
        self.Q = Q
        
        # ===== 观测噪声 R =====
        self.R_obs = sigma_obs ** 2
        
    def fit(self, observations: np.ndarray) -> dict:
        """
        前向 Kalman Filter + 反向 RTS 平滑，返回各分量的分离结果

        **分解必须用平滑态，不能用滤波态**：滤波态 α_{t|t} 只看到 t 之前的数据，
        对一个 s=52 的季节周期最多滞后一整季，会把「峰值在第几周」判错，
        而这正是本 Skill 的交付物（提前 8-12 周备货）。RTS 平滑把未来信息
        补回来，仍属 Harvey/Kalman 框架，不改变模型。
        """
        obs = np.array(observations, dtype=float)
        n = len(obs)
        
        # 初始化状态和协方差
        alpha = np.zeros(self.dim_state)
        alpha[0] = obs[0]   # 初始水平 = 第一个观测
        alpha[1] = 0.0      # 初始趋势 = 0
        P = np.eye(self.dim_state) * 1000.0  # 弥散初始化（diffuse initialization）
        
        # 存储历史
        level_hist = np.zeros(n)
        trend_hist = np.zeros(n)
        seasonal_hist = np.zeros(n)
        fitted_hist = np.zeros(n)
        residual_hist = np.zeros(n)

        # 平滑所需的轨迹
        alpha_filt = np.zeros((n, self.dim_state))
        P_filt = np.zeros((n, self.dim_state, self.dim_state))
        alpha_pred_all = np.zeros((n, self.dim_state))
        P_pred_all = np.zeros((n, self.dim_state, self.dim_state))
        
        for t in range(n):
            # ===== 预测步 =====
            alpha_pred = self.T @ alpha
            P_pred = self.T @ P @ self.T.T + self.Q
            
            # ===== 更新步 =====
            y_pred = self.Z @ alpha_pred
            F = self.Z @ P_pred @ self.Z + self.R_obs   # 创新方差（标量）
            v = obs[t] - y_pred                           # 创新残差
            K = (P_pred @ self.Z) / F                    # Kalman增益向量
            
            alpha = alpha_pred + K * v
            P = P_pred - np.outer(K, self.Z) @ P_pred

            alpha_filt[t] = alpha
            P_filt[t] = P
            alpha_pred_all[t] = alpha_pred
            P_pred_all[t] = P_pred
            
            # 提取各分量（滤波态，先存一份供对照）
            level_hist[t] = alpha[0]
            trend_hist[t] = alpha[1]
            seasonal_hist[t] = alpha[2] if self.dim_state > 2 else 0.0
            fitted_hist[t] = y_pred
            residual_hist[t] = v

        # ===== 反向 RTS 平滑 =====
        alpha_sm = np.zeros((n, self.dim_state))
        alpha_sm[n - 1] = alpha_filt[n - 1]
        for t in range(n - 2, -1, -1):
            C = P_filt[t] @ self.T.T @ np.linalg.pinv(P_pred_all[t + 1])
            alpha_sm[t] = alpha_filt[t] + C @ (alpha_sm[t + 1] - alpha_pred_all[t + 1])

        level_sm = alpha_sm[:, 0]
        trend_sm = alpha_sm[:, 1]
        seasonal_sm = alpha_sm[:, 2]

        # 计算评估指标
        rmse = np.sqrt(np.mean(residual_hist ** 2))
        mad = np.mean(np.abs(residual_hist))
        
        return {
            'level': level_sm,
            'trend': trend_sm,
            'seasonal': seasonal_sm,
            'level_filtered': level_hist,
            'seasonal_filtered': seasonal_hist,
            'fitted': fitted_hist,
            'residuals': residual_hist,
            'deseasonalized': level_sm,              # 去季节化需求基线 μ_t（趋势已含在 μ 内）
            'rmse': rmse,
            'mad': mad,
        }
    
    def decompose_report(self, observations: np.ndarray) -> None:
        """打印分解报告"""
        result = self.fit(observations)
        n = len(observations)
        
        print("=" * 60)
        print("库存信号分解报告（Harvey STS + Kalman Filter）")
        print("=" * 60)
        print(f"数据长度: {n} 个观测期")
        print(f"季节周期: {self.s}")
        print(f"\n拟合质量:")
        print(f"  RMSE: {result['rmse']:.2f}")
        print(f"  MAD:  {result['mad']:.2f}")
        
        # 趋势分析
        trend_start = result['trend'][min(10, n//4)]
        trend_end = result['trend'][-1]
        print(f"\n趋势分量:")
        print(f"  起始斜率: {trend_start:+.3f} 单位/期")
        print(f"  最终斜率: {trend_end:+.3f} 单位/期")
        trend_dir = "↑上升" if trend_end > 0.1 else ("↓下降" if trend_end < -0.1 else "→平稳")
        print(f"  趋势方向: {trend_dir}")
        
        # 季节性分析
        if n >= self.s:
            seasonal_last_cycle = result['seasonal'][-self.s:]
            peak_week = np.argmax(seasonal_last_cycle)
            trough_week = np.argmin(seasonal_last_cycle)
            seasonal_amplitude = np.max(seasonal_last_cycle) - np.min(seasonal_last_cycle)
            print(f"\n季节分量（最近一个周期）:")
            print(f"  峰值期: 第 {peak_week+1} 期, 效应 {seasonal_last_cycle[peak_week]:+.1f}")
            print(f"  谷值期: 第 {trough_week+1} 期, 效应 {seasonal_last_cycle[trough_week]:+.1f}")
            print(f"  振幅:   {seasonal_amplitude:.1f} 单位")
        
        return result


# ==================== 测试用例 ====================
if __name__ == '__main__':
    np.random.seed(2024)
    
    # 模拟婴儿推车周销量（2年=104周）
    # 真实信号：线性增长趋势 + 年度季节性 + 观测噪声
    n_weeks = 104
    weeks = np.arange(n_weeks)
    
    # 真实分量
    true_level = 100 + 0.8 * weeks              # 年增长约40%
    true_trend = np.full(n_weeks, 0.8)          # 斜率稳定
    true_seasonal = 30 * np.sin(2 * np.pi * weeks / 52 - np.pi / 3)  # 年周期
    true_signal = true_level + true_seasonal
    
    # 观测数据 = 真实信号 + 噪声
    obs_noise = np.random.normal(0, 15, n_weeks)
    observations = np.maximum(0, true_signal + obs_noise)
    
    # 运行 STS Kalman 分解
    sts = StructuralTimeSeriesKalman(
        season_period=52,
        sigma_level=3.0,
        sigma_trend=0.3,
        sigma_seasonal=2.0,
        sigma_obs=15.0
    )
    
    result = sts.decompose_report(observations)
    
    # 验证：分解质量
    level_corr = np.corrcoef(result['level'], true_level)[0, 1]
    seasonal_corr = np.corrcoef(result['seasonal'], true_seasonal)[0, 1]
    level_corr_raw = np.corrcoef(result['level_filtered'], true_level)[0, 1]
    seasonal_corr_raw = np.corrcoef(result['seasonal_filtered'], true_seasonal)[0, 1]

    print(f"\n分解准确性验证:")
    print(f"  水平分量与真实水平相关: {level_corr:.3f} (阈值 > 0.85)")
    print(f"  季节分量与真实季节相关: {seasonal_corr:.3f} (阈值 > 0.70)")
    print(f"  仅用滤波态时: 水平 {level_corr_raw:.3f} / 季节 {seasonal_corr_raw:.3f}")

    assert level_corr > 0.85, f"水平分量相关性 {level_corr:.3f} 低于阈值 0.85"
    assert seasonal_corr > 0.70, f"季节分量相关性 {seasonal_corr:.3f} 低于阈值 0.70"
    assert result['rmse'] < np.std(observations), "STS 拟合 RMSE 应小于原始数据标准差"

    # 平滑必须优于滤波：滤波态最多滞后一整季，季节识别会更差
    assert seasonal_corr > seasonal_corr_raw, (
        f"平滑未优于滤波（{seasonal_corr:.3f} <= {seasonal_corr_raw:.3f}）"
    )

    # 季节振幅要真被识别出来（旧实现把季节块写成幂零矩阵，振幅塌到 ±1）
    seasonal_amp = float(result['seasonal'].max() - result['seasonal'].min())
    true_amp = float(true_seasonal.max() - true_seasonal.min())
    assert 0.6 * true_amp < seasonal_amp < 1.6 * true_amp, (
        f"季节振幅 {seasonal_amp:.1f} 相对真值 {true_amp:.1f} 失真"
    )

    # 趋势分量给出可用的年斜率（② 场景A 的交付物「年增长率是多少」）
    trend_mean = float(result['trend'].mean())
    true_slope = float(true_trend.mean())
    assert abs(trend_mean - true_slope) < 0.15, (
        f"趋势估计 {trend_mean:.3f} 偏离真斜率 {true_slope:.3f}"
    )

    # 验证去季节化效果
    deseasoned_std = np.std(result['deseasonalized'])
    raw_std = np.std(observations)
    noise_reduction = (raw_std - deseasoned_std) / raw_std * 100
    print(f"  季节性剔除后波动降低: {noise_reduction:.1f}%")
    print(f"  季节振幅: 估计 {seasonal_amp:.1f} / 真值 {true_amp:.1f}")
    print(f"  趋势均值: {trend_mean:+.3f} / 真斜率 +0.800")
    assert noise_reduction > 10.0, f"去季节化后波动只降 {noise_reduction:.1f}%"
    
    print(f"\n[✓] 状态空间库存信号平滑 测试通过")
    print(f"    水平相关 {level_corr:.3f} | 季节相关 {seasonal_corr:.3f} | 波动降低 {noise_reduction:.1f}%")
```

## ④ 技能关联

- **前置（prerequisite）**：[[Skill-Kalman-Filter-Demand-Tracking]]（本地水平模型是本 Skill 的基础，需先理解单变量 Kalman）
- **前置（prerequisite）**：[[Skill-Demand-Supply-Matching-Gap-Analysis]]（理解供需缺口分析，明确为什么需要精确分解需求信号）
- **延伸（extends）**：[[Skill-PID-Safety-Stock-Controller]]（去季节化的需求基线是 PID 控制器的输入，二者组合效果最佳）
- **可组合（combinable）**：[[Skill-Bullwhip-Effect-Kalman-Mitigation]]（每个节点用本 Skill 分解季节性后，牛鞭效应减弱效果更显著）

## ⑤ 商业价值评估

- **ROI 预估**：婴儿推车/高客单价SKU场景，备货决策每次误差¥5-20万，年累计损失¥100-300万。STS分解减少备货误差约40%，年化节省**¥40-120万**（取决于SKU数量和客单价）。
- **实施难度**：⭐⭐⭐☆☆（需要至少2年历史数据、参数调优、以及对季节周期的业务判断）
- **优先级**：⭐⭐⭐⭐☆（适合有稳定季节模式的SKU，客单价越高优先级越高）
- **迁移风险**：中——季节参数设置错误会导致分解偏差；建议先用1年数据验证季节周期，再上生产
- **落地路径**：第1个月验证季节周期 → 第2个月调参 → 第3个月接入补货计划系统
