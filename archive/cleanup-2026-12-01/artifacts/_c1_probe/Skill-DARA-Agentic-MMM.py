"""
DARA Agentic MMM
整合 DARA 双阶段架构 + Agentic Bayesian 参数优化 + 自动洞察生成
论文：DARA (arXiv:2601.14711) + MMM 4.0 (Applied Marketing Analytics 2025)
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from scipy.optimize import minimize
from scipy.stats import norm


# ── 1. MMM 核心变换 ──────────────────────────────────────────────────────────

def geometric_adstock(spend: np.ndarray, decay: float, max_lag: int = 8) -> np.ndarray:
    """
    Geometric Adstock 变换：x_t_star = x_t + λ * x_{t-1}_star
    decay: 衰减系数 λ ∈ [0, 1]
    """
    result = np.zeros_like(spend, dtype=float)
    for t in range(len(spend)):
        result[t] = spend[t]
        for lag in range(1, min(t + 1, max_lag + 1)):
            result[t] += (decay ** lag) * spend[t - lag]
    return result


def hill_saturation(x: np.ndarray, alpha: float, K: float) -> np.ndarray:
    """
    Hill 函数饱和变换：f(x) = x^alpha / (x^alpha + K^alpha)
    alpha: 曲线斜率（越大S形越明显）
    K: 半饱和点（达到最大效果50%时的投入量）
    """
    x_safe = np.maximum(x, 1e-10)
    return (x_safe ** alpha) / (x_safe ** alpha + K ** alpha)


@dataclass
class ChannelParams:
    """单渠道 MMM 参数"""
    name: str
    decay: float = 0.5      # adstock 衰减系数
    alpha: float = 2.0      # Hill 饱和斜率
    K: float = 5000.0       # 半饱和点（预算单位）
    coef: float = 1.0       # 渠道系数（待估计）


class MMMModel:
    """
    核心 MMM 模型
    Sales = baseline + Σ channel_coef * saturation(adstock(spend)) + ε
    """

    def __init__(self, channel_params: List[ChannelParams]):
        self.channel_params = {p.name: p for p in channel_params}

    def transform_channel(self, spend: np.ndarray, params: ChannelParams) -> np.ndarray:
        """adstock → saturation 双重变换"""
        adstocked = geometric_adstock(spend, params.decay)
        saturated = hill_saturation(adstocked, params.alpha, params.K)
        return saturated

    def predict(
        self,
        spend_by_channel: Dict[str, np.ndarray],
        baseline: float = 100.0,
    ) -> np.ndarray:
        """预测销售额"""
        n_weeks = len(next(iter(spend_by_channel.values())))
        prediction = np.full(n_weeks, baseline)
        for ch_name, spend in spend_by_channel.items():
            params = self.channel_params[ch_name]
            contribution = params.coef * self.transform_channel(spend, params)
            prediction += contribution
        return prediction

    def fit_coefs(
        self,
        spend_by_channel: Dict[str, np.ndarray],
        revenue: np.ndarray,
        baseline: float = 100.0,
    ) -> Dict[str, float]:
        """最小二乘估计渠道系数"""
        transformed = {}
        for ch_name, spend in spend_by_channel.items():
            params = self.channel_params[ch_name]
            transformed[ch_name] = self.transform_channel(spend, params)

        X = np.column_stack(list(transformed.values()))
        y = revenue - baseline

        # 非负最小二乘（渠道系数应为正）
        from numpy.linalg import lstsq
        coefs, _, _, _ = lstsq(X, y, rcond=None)
        coefs = np.maximum(coefs, 0)

        for i, ch_name in enumerate(transformed.keys()):
            self.channel_params[ch_name].coef = coefs[i]

        pred = self.predict(spend_by_channel, baseline)
        residuals = revenue - pred
        mape = np.mean(np.abs(residuals / np.maximum(revenue, 1))) * 100
        return {"mape": mape, "coefs": dict(zip(transformed.keys(), coefs))}

    def compute_roas(
        self,
        spend_by_channel: Dict[str, np.ndarray],
        revenue: np.ndarray,
        baseline: float = 100.0,
    ) -> Dict[str, float]:
        """计算各渠道 ROAS"""
        total_revenue = revenue.sum() - baseline * len(revenue)
        roas = {}
        for ch_name, spend in spend_by_channel.items():
            params = self.channel_params[ch_name]
            contribution = (
                params.coef * self.transform_channel(spend, params)
            ).sum()
            total_spend = spend.sum()
            roas[ch_name] = contribution / max(total_spend, 1e-6)
        return roas


# ── 2. Agentic Bayesian 参数优化 ─────────────────────────────────────────────

class BayesianOptimizer:
    """
    轻量级 Bayesian Optimization（高斯过程代理模型）
    用于自动搜索 adstock/saturation 最优参数
    """

    def __init__(self, param_bounds: Dict[str, Tuple[float, float]], xi: float = 0.01):
        self.param_bounds = param_bounds
        self.xi = xi  # exploration-exploitation 平衡参数
        self.X_obs: List[np.ndarray] = []   # 观测参数点
        self.y_obs: List[float] = []         # 对应目标值（ROAS）

    def _rbf_kernel(self, X1: np.ndarray, X2: np.ndarray, l: float = 1.0) -> np.ndarray:
        """径向基核函数"""
        diff = X1[:, None, :] - X2[None, :, :]
        return np.exp(-0.5 * np.sum(diff ** 2, axis=-1) / l ** 2)

    def _gp_predict(self, X_new: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """高斯过程后验预测 (均值, 标准差)"""
        if not self.X_obs:
            return np.zeros(len(X_new)), np.ones(len(X_new))

        X_train = np.array(self.X_obs)
        y_train = np.array(self.y_obs)
        noise = 1e-6

        K = self._rbf_kernel(X_train, X_train) + noise * np.eye(len(X_train))
        K_star = self._rbf_kernel(X_new, X_train)
        K_star_star_diag = np.ones(len(X_new))

        try:
            K_inv = np.linalg.inv(K)
            mu = K_star @ K_inv @ y_train
            var = K_star_star_diag - np.sum(K_star @ K_inv * K_star, axis=1)
            sigma = np.sqrt(np.maximum(var, 1e-10))
        except np.linalg.LinAlgError:
            mu = np.zeros(len(X_new))
            sigma = np.ones(len(X_new))

        return mu, sigma

    def expected_improvement(self, X_candidates: np.ndarray) -> np.ndarray:
        """EI 采集函数：期望改善"""
        mu, sigma = self._gp_predict(X_candidates)
        best_so_far = max(self.y_obs) if self.y_obs else 0.0
        Z = (mu - best_so_far - self.xi) / (sigma + 1e-9)
        ei = (mu - best_so_far - self.xi) * norm.cdf(Z) + sigma * norm.pdf(Z)
        return ei

    def suggest_next(self, n_candidates: int = 200) -> np.ndarray:
        """根据 EI 推荐下一组参数"""
        bounds = list(self.param_bounds.values())
        candidates = np.array([
            [np.random.uniform(lo, hi) for lo, hi in bounds]
            for _ in range(n_candidates)
        ])
        ei = self.expected_improvement(candidates)
        return candidates[np.argmax(ei)]

    def update(self, params: np.ndarray, score: float):
        """更新观测数据"""
        self.X_obs.append(params)
        self.y_obs.append(score)

    def best_params(self) -> Tuple[np.ndarray, float]:
        """返回历史最优参数"""
        if not self.y_obs:
            raise ValueError("尚未有观测数据")
        best_idx = np.argmax(self.y_obs)
        return self.X_obs[best_idx], self.y_obs[best_idx]


class AgenticMMMOptimizer:
    """
    Agentic MMM 参数优化器
    自动迭代搜索每个渠道的最优 adstock + saturation 参数
    """

    def __init__(
        self,
        channel_names: List[str],
        n_iter: int = 15,
        convergence_tol: float = 0.005,
    ):
        self.channel_names = channel_names
        self.n_iter = n_iter
        self.convergence_tol = convergence_tol

        # 每个渠道独立 Bayesian 优化器
        self.optimizers: Dict[str, BayesianOptimizer] = {}
        for ch in channel_names:
            self.optimizers[ch] = BayesianOptimizer(
                param_bounds={
                    "decay": (0.1, 0.95),
                    "alpha": (0.5, 5.0),
                    "K": (500.0, 50000.0),
                }
            )
        self.optimization_log: List[Dict] = []

    def optimize(
        self,
        spend_by_channel: Dict[str, np.ndarray],
        revenue: np.ndarray,
        baseline: float = 100.0,
    ) -> Dict[str, ChannelParams]:
        """
        运行 Agentic 参数搜索
        Returns: 每个渠道的最优 ChannelParams
        """
        best_params: Dict[str, ChannelParams] = {
            ch: ChannelParams(ch) for ch in self.channel_names
        }
        prev_mape = float("inf")

        for iteration in range(self.n_iter):
            iter_params = []
            for ch in self.channel_names:
                # Agent 推荐下一组参数
                suggested = self.optimizers[ch].suggest_next()
                decay, alpha, K = suggested
                iter_params.append(ChannelParams(
                    name=ch,
                    decay=float(decay),
                    alpha=float(alpha),
                    K=float(K),
                ))

            # 构建并评估模型
            model = MMMModel(iter_params)
            fit_result = model.fit_coefs(spend_by_channel, revenue, baseline)
            mape = fit_result["mape"]
            roas_dict = model.compute_roas(spend_by_channel, revenue, baseline)

            # 用整体 MAPE 倒数作为优化目标（MAPE 越低越好）
            score = 1.0 / (mape + 1e-6)

            # 更新各渠道优化器
            for i, ch in enumerate(self.channel_names):
                p = iter_params[i]
                param_vec = np.array([p.decay, p.alpha, p.K])
                self.optimizers[ch].update(param_vec, score)

            self.optimization_log.append({
                "iteration": iteration + 1,
                "mape": mape,
                "score": score,
                "roas": roas_dict,
                "params": {p.name: {"decay": p.decay, "alpha": p.alpha, "K": p.K}
                           for p in iter_params},
            })

            # 收敛检测
            if abs(prev_mape - mape) < self.convergence_tol and iteration > 5:
                print(f"[AgentOptimizer] 第 {iteration+1} 轮收敛 (MAPE={mape:.3f}%)")
                best_params = {p.name: p for p in iter_params}
                break
            if mape < prev_mape:
                best_params = {p.name: p for p in iter_params}
                prev_mape = mape

        return best_params

    def generate_insight(self, best_params: Dict[str, ChannelParams]) -> str:
        """Agent 自动生成自然语言洞察（模拟 LLM 输出）"""
        insights = ["=== Agent MMM 参数洞察报告 ===\n"]
        for ch, p in best_params.items():
            if p.decay > 0.7:
                decay_desc = f"高滞留效应（λ={p.decay:.2f}），广告影响可持续 {int(1/(1-p.decay))} 周以上"
            elif p.decay > 0.4:
                decay_desc = f"中等滞留（λ={p.decay:.2f}），效果约 {int(1/(1-p.decay))} 周衰减"
            else:
                decay_desc = f"快速衰减（λ={p.decay:.2f}），需持续投放维持曝光"

            if p.alpha > 3.0:
                sat_desc = f"强 S 形饱和（α={p.alpha:.2f}），超出 ${p.K:.0f} 后边际效益锐减"
            else:
                sat_desc = f"温和饱和（α={p.alpha:.2f}），预算至 ${p.K:.0f} 前仍有线性增量"

            insights.append(f"【{ch}】{decay_desc}；{sat_desc}")
        return "\n".join(insights)


# ── 3. DARA 双阶段预算分配 ───────────────────────────────────────────────────

@dataclass
class AllocationEpisode:
    """单次分配轨迹"""
    budget_fractions: Dict[str, float]   # 各渠道预算比例
    marginal_roi: Dict[str, float]       # 各渠道边际 ROI
    total_value: float                    # 本轮累计价值


class FewShotReasoner:
    """
    DARA 阶段一：Few-shot 策略推断
    基于历史轨迹生成初始预算分配
    """

    def __init__(self, channel_names: List[str]):
        self.channel_names = channel_names
        self.history: List[AllocationEpisode] = []

    def add_history(self, episode: AllocationEpisode):
        self.history.append(episode)

    def reason(self, current_context: Dict) -> Dict[str, float]:
        """
        基于 K-shot 历史推断初始分配
        简化实现：取历史 top-K 轨迹的加权平均
        """
        if not self.history:
            # 无历史时均匀分配
            n = len(self.channel_names)
            return {ch: 1.0 / n for ch in self.channel_names}

        # 按总价值排序，取前 3 条历史
        sorted_history = sorted(self.history, key=lambda e: e.total_value, reverse=True)
        top_k = sorted_history[:3]

        # 价值加权平均分配比例
        weights = np.array([e.total_value for e in top_k])
        weights = weights / weights.sum()

        allocation = {ch: 0.0 for ch in self.channel_names}
        for w, episode in zip(weights, top_k):
            for ch in self.channel_names:
                allocation[ch] += w * episode.budget_fractions.get(ch, 1.0 / len(self.channel_names))

        # 归一化
        total = sum(allocation.values())
        return {ch: v / total for ch, v in allocation.items()}


class FineGrainedOptimizer:
    """
    DARA 阶段二：精细化预算优化
    基于边际 ROI 反馈动态调整分配
    """

    def __init__(
        self,
        channel_names: List[str],
        step_size: float = 0.05,
        risk_threshold: float = 0.3,
        window_size: int = 3,
    ):
        self.channel_names = channel_names
        self.step_size = step_size
        self.risk_threshold = risk_threshold
        self.window_size = window_size
        self.feedback_history: List[Dict[str, float]] = []

    def score_channel(self, ch: str, marginal_roi: Dict[str, float]) -> float:
        """计算渠道综合评分（边际 ROI + 历史稳定性）"""
        base_score = marginal_roi.get(ch, 0.0)
        # 历史方差惩罚（不稳定渠道降低评分）
        recent = [ep.get(ch, 0.0) for ep in self.feedback_history[-self.window_size:]]
        if len(recent) > 1:
            variance_penalty = np.std(recent) / (np.mean(np.abs(recent)) + 1e-6)
            base_score *= (1 - 0.3 * variance_penalty)
        return base_score

    def optimize(
        self,
        initial_allocation: Dict[str, float],
        marginal_roi: Dict[str, float],
    ) -> Dict[str, float]:
        """
        基于边际 ROI 精细调整预算分配
        仅对 Score > risk_threshold 的渠道执行调整
        """
        self.feedback_history.append(marginal_roi)

        scores = {ch: self.score_channel(ch, marginal_roi) for ch in self.channel_names}
        allocation = dict(initial_allocation)

        # 识别高分渠道（值得增加预算）和低分渠道（需减少预算）
        high_channels = [ch for ch, s in scores.items() if s > self.risk_threshold]
        low_channels = [ch for ch, s in scores.items() if s <= self.risk_threshold]

        if high_channels and low_channels:
            # 从低分渠道转移预算到高分渠道
            transfer_per_low = self.step_size / max(len(low_channels), 1)
            gain_per_high = self.step_size / max(len(high_channels), 1)

            for ch in low_channels:
                allocation[ch] = max(0.05, allocation[ch] - transfer_per_low)
            for ch in high_channels:
                allocation[ch] = min(0.70, allocation[ch] + gain_per_high)

        # 归一化
        total = sum(allocation.values())
        return {ch: v / total for ch, v in allocation.items()}


class DARABudgetAllocator:
    """
    DARA 完整双阶段预算分配系统
    """

    def __init__(self, channel_names: List[str], total_budget: float):
        self.channel_names = channel_names
        self.total_budget = total_budget
        self.few_shot_reasoner = FewShotReasoner(channel_names)
        self.fine_grained_optimizer = FineGrainedOptimizer(channel_names)

    def allocate(
        self,
        context: Dict,
        marginal_roi: Dict[str, float],
        is_first_episode: bool = False,
    ) -> Dict[str, float]:
        """
        完整两阶段分配
        Returns: {channel: budget_amount}
        """
        # 阶段一：Few-shot 初始分配
        initial_fractions = self.few_shot_reasoner.reason(context)

        if is_first_episode:
            fractions = initial_fractions
        else:
            # 阶段二：精细优化
            fractions = self.fine_grained_optimizer.optimize(initial_fractions, marginal_roi)

        return {ch: frac * self.total_budget for ch, frac in fractions.items()}

    def record_episode(self, fractions: Dict[str, float], marginal_roi: Dict[str, float], total_value: float):
        """记录本轮分配结果供历史学习"""
        self.few_shot_reasoner.add_history(AllocationEpisode(
            budget_fractions=fractions,
            marginal_roi=marginal_roi,
            total_value=total_value,
        ))


# ── 4. 端到端演示 ────────────────────────────────────────────────────────────

def generate_mock_data(n_weeks: int = 52, seed: int = 42) -> Tuple[Dict, np.ndarray]:
    """
    生成母婴品牌 mock 营销数据
    三个渠道：Amazon Ads、Meta、TikTok
    """
    np.random.seed(seed)
    weeks = np.arange(n_weeks)
    seasonality = 1 + 0.3 * np.sin(2 * np.pi * weeks / 52)  # 年度季节性

    spend = {
        "Amazon": np.random.uniform(3000, 8000, n_weeks) * seasonality,
        "Meta":   np.random.uniform(2000, 5000, n_weeks) * seasonality,
        "TikTok": np.random.uniform(1000, 4000, n_weeks) * (1 + 0.2 * np.sin(2 * np.pi * weeks / 13)),
    }

    # 真实参数（Agent需要发现这些）
    true_params = [
        ChannelParams("Amazon", decay=0.38, alpha=2.1, K=4800, coef=0.8),
        ChannelParams("Meta",   decay=0.52, alpha=1.6, K=9200, coef=0.6),
        ChannelParams("TikTok", decay=0.71, alpha=3.1, K=2800, coef=1.2),
    ]
    true_model = MMMModel(true_params)
    revenue = true_model.predict(spend, baseline=150.0) + np.random.normal(0, 5, n_weeks)

    return spend, revenue


def run_full_demo():
    """完整端到端演示"""
    print("=" * 60)
    print("DARA Agentic MMM — 母婴辅食品牌演示")
    print("=" * 60)

    # 1. 生成数据
    spend, revenue = generate_mock_data(n_weeks=52)
    channels = list(spend.keys())
    print(f"\n数据：{len(revenue)} 周，渠道：{channels}")
    print(f"总广告预算：${sum(s.sum() for s in spend.values()):,.0f}")
    print(f"总营收：${revenue.sum():,.0f}")

    # 2. Agentic 参数优化
    print("\n[Step 1] Agentic Bayesian 参数优化...")
    optimizer = AgenticMMMOptimizer(channels, n_iter=12)
    best_params = optimizer.optimize(spend, revenue, baseline=150.0)

    print(f"优化完成，共 {len(optimizer.optimization_log)} 轮迭代")
    final_log = optimizer.optimization_log[-1]
    print(f"最终 MAPE：{final_log['mape']:.2f}%")

    for ch, p in best_params.items():
        print(f"  {ch}: decay={p.decay:.3f}, alpha={p.alpha:.3f}, K={p.K:.0f}")

    # 3. 自动生成洞察
    print("\n[Step 2] Agent 自动洞察...")
    insight = optimizer.generate_insight(best_params)
    print(insight)

    # 4. 计算 ROAS
    final_model = MMMModel(list(best_params.values()))
    final_model.fit_coefs(spend, revenue, baseline=150.0)
    roas = final_model.compute_roas(spend, revenue, baseline=150.0)
    print("\n[Step 3] 渠道 ROAS 估算:")
    for ch, r in roas.items():
        print(f"  {ch}: {r:.2f}x")

    # 5. DARA 预算分配（模拟大促场景）
    print("\n[Step 4] DARA 大促预算分配模拟（Prime Day 72h）...")
    allocator = DARABudgetAllocator(channels, total_budget=15000)

    for episode in range(4):
        is_first = (episode == 0)
        marginal_roi = {
            "Amazon": roas.get("Amazon", 1.0) * (0.7 if episode > 0 else 1.0),  # 竞价上涨后ROI下降
            "Meta":   roas.get("Meta", 1.0),
            "TikTok": roas.get("TikTok", 1.0) * (1.3 if episode < 2 else 0.9),  # 先升后降
        }

        budget = allocator.allocate({}, marginal_roi, is_first_episode=is_first)
        total_value = sum(budget[ch] * marginal_roi[ch] for ch in channels)
        fractions = {ch: budget[ch] / 15000 for ch in channels}
        allocator.record_episode(fractions, marginal_roi, total_value)

        print(f"\n  Episode {episode+1}:")
        for ch, b in budget.items():
            print(f"    {ch}: ${b:,.0f} ({b/15000*100:.1f}%) | 边际ROI={marginal_roi[ch]:.2f}x")

    # 6. 结果汇总
    print("\n" + "=" * 60)
    print("结果汇总")
    print(f"  参数优化 MAPE: {final_log['mape']:.2f}%（传统手动调参基线约 15-25%）")
    print(f"  优化轮数: {len(optimizer.optimization_log)}（vs 人工数周迭代）")
    max_roas_ch = max(roas, key=roas.get)
    print(f"  最高 ROAS 渠道: {max_roas_ch} ({roas[max_roas_ch]:.2f}x)")
    print("=" * 60)

    return {
        "best_params": best_params,
        "roas": roas,
        "final_mape": final_log["mape"],
        "optimization_rounds": len(optimizer.optimization_log),
    }


# ── 测试用例 ─────────────────────────────────────────────────────────────────

def test_adstock():
    """测试 adstock 变换的衰减特性"""
    spend = np.array([1000.0, 0, 0, 0, 0])
    result = geometric_adstock(spend, decay=0.5)
    assert result[0] == 1000.0, "第0期应等于原始投入"
    assert result[1] == 500.0, "第1期应为 0.5 * 1000"
    assert result[2] == 250.0, "第2期应为 0.5^2 * 1000"
    print("✓ adstock 测试通过")


def test_saturation():
    """测试 Hill 饱和函数的单调性和边界"""
    x = np.array([0.0, 1000.0, 5000.0, 50000.0])
    result = hill_saturation(x, alpha=2.0, K=5000.0)
    assert result[0] < result[1] < result[2] < result[3], "应单调递增"
    assert abs(result[2] - 0.5) < 0.01, "K=5000 时应达到 50% 饱和"
    assert result[3] < 1.0, "饱和函数不应超过 1.0"
    print("✓ saturation 测试通过")


def test_mmm_model():
    """测试 MMM 整体预测流程"""
    params = [
        ChannelParams("A", decay=0.4, alpha=2.0, K=3000, coef=1.0),
        ChannelParams("B", decay=0.6, alpha=1.5, K=5000, coef=0.8),
    ]
    model = MMMModel(params)
    spend = {"A": np.array([2000.0, 3000.0, 1500.0]), "B": np.array([4000.0, 5000.0, 3000.0])}
    pred = model.predict(spend, baseline=100.0)
    assert len(pred) == 3, "预测长度应与输入一致"
    assert all(pred > 100.0), "预测值应高于 baseline"
    print("✓ MMM 模型测试通过")


def test_dara_allocator():
    """测试 DARA 分配器的两阶段逻辑"""
    channels = ["Amazon", "Meta", "TikTok"]
    allocator = DARABudgetAllocator(channels, total_budget=10000)

    # 第一轮：无历史，应均匀分配
    budget1 = allocator.allocate({}, {ch: 1.0 for ch in channels}, is_first_episode=True)
    assert abs(sum(budget1.values()) - 10000) < 1.0, "总预算应为 10000"
    for ch in channels:
        assert abs(budget1[ch] - 10000/3) < 100, "首轮应近似均匀分配"

    # 记录历史并测试第二轮
    allocator.record_episode(
        {ch: 1/3 for ch in channels},
        {"Amazon": 0.5, "Meta": 2.0, "TikTok": 1.5},
        total_value=5000,
    )
    budget2 = allocator.allocate(
        {},
        {"Amazon": 0.3, "Meta": 2.5, "TikTok": 1.8},
        is_first_episode=False,
    )
    assert abs(sum(budget2.values()) - 10000) < 1.0, "总预算应保持 10000"
    print("✓ DARA 分配器测试通过")


if __name__ == "__main__":
    # 运行测试
    test_adstock()
    test_saturation()
    test_mmm_model()
    test_dara_allocator()
    print()

    # 运行完整演示
    np.random.seed(42)
    result = run_full_demo()
