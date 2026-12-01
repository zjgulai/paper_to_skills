"""面板实验的 design-based 置信序列（独立实现，不是论文复现）。

方法来源：Ham, Lindon, Tingley & Bojinov, "Design-Based Confidence Sequences: A
General Approach to Risk Mitigation in Panel Experiments", Management Science,
DOI 10.1287/mnsc.2024.08235（本实现依据 arXiv:2210.08639v4，2026-08-20）。

问题：实验在跑，运营每天看，看到不好就停。按固定时点反复做检验会把第一类错误
抬高；论文把它变成「随时可看」的推断——输出一条随时间演化的置信序列 V_t，
渐近满足 Pr(∀t, τ̄_t ∈ V_t) ≥ 1−α，因此任何数据依赖的停时都合法。
注意是**渐近**保证，不是有限样本精确保证：小 n、重尾、p 贴边时早期覆盖可能低于
名义值（论文 §6.1 自己报告 exponential 噪声下 t=1 的 uniform type-1 error 为 0.053）。

三个可用的估计目标（Hierarchy）：

* 单序列（Theorem 4.1）：一个单元跨期重复观测，估计 CTE 的 running mean；
* 标准 A/B（Lemma 4.2）：n 个互不干扰的单元，估计 ATE；
* 面板（Theorem 4.3）：n 个单元 × t 期，估计平均 CTE 的 running mean。

三者的区间形式相同：`估计值 ± 半宽`，
`半宽 = sqrt( ((S·η²+1)/η²) · log((S·η²+1)/α²) ) / (t·n)`，
其中 `S` 是全部 (单元, 期) 单元格的方差上界之和。注意 S 随 n 增长，因此净收缩
约 `1/sqrt(n·t)`——**不是 1/(t·n)**；照 1/(t·n) 实现会把区间做窄约 √n 倍，
直接造成假停。

本实现覆盖与不覆盖：

* 实现 Theorem 2.1 的 IPW 估计量与方差上界、Theorem 4.1 / Lemma 4.2 /
  Theorem 4.3 的序列、Appendix F 的 η 选择（Lambert W₋₁ Newton 迭代）；
* **未实现** Theorem 3.2 的 exact 置信序列（需要 Kummer 合流超几何并对 τ 反演，
  纯标准库数值不稳）；
* **未实现** Theorem 5.1/5.2 的协变量降方差（需要预训练预测值）；
* 所有结论都是本实现的行为，不是论文数值的复现。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

_EPS = 1e-12


class ConfidenceSequenceError(ValueError):
    """参数或数据不满足契约时抛出，避免静默给出错误的停时建议。"""


def lambert_w_minus_one(z: float) -> float:
    """Lambert W 的下分支 W₋₁(z)，定义域 [-1/e, 0)。Newton 迭代。

    只用于 Appendix F 的 η 选择，参数范围窄（z = -α²/e，α∈(0,1)），
    用对数初值即可稳定收敛。
    """
    if not -1.0 / math.e - 1e-12 <= z < 0.0:
        raise ConfidenceSequenceError("lambert_w_minus_one requires -1/e <= z < 0")
    log_neg = math.log(-z)
    w = log_neg - math.log(-log_neg)  # 小 |z| 时的渐近初值
    for _ in range(100):
        ew = math.exp(w)
        residual = w * ew - z
        derivative = ew * (w + 1.0)
        if abs(derivative) <= 1e-18 + 1e-14 * abs(w * ew):
            break
        step = residual / derivative
        w -= step
        if abs(step) <= 1e-14 * max(1.0, abs(w)):
            return w
    raise ConfidenceSequenceError("lambert_w_minus_one did not converge")


def eta_squared_for(alpha: float, t_star: int = 10) -> float:
    """Appendix F：在「单序列、每期单位方差、S=t*」归一化下让区间最窄的 η²。

    对半宽关于 η² 求一阶条件，得 `S·η² + 1 = -W₋₁(-α²/e)`（S 为该时刻的方差
    和）。论文按每期单位方差归一，取 S = t*，于是 `η² = (-W₋₁(-α²/e) - 1)/t*`。

    注意参数是 `-α²/e` 而不是 `-α²·e`：论文附录 F 印刷的就是 `exp(1)`，与同页
    求导得到的结果不一致；按求导结果应为 `exp(-1)`。用错会让 α≥1/e 时无解，且 η² 偏小。

    这个值是**单序列、每期单位方差归一化下的最优点**，不是面板数据上的最优点：
    面板有 n 个单元时 S ≈ n·t*·σ²，最优 η² 约小 n·σ² 倍。取默认值只会让区间
    偏保守（更宽），不破坏有效性——任何 η>0 的序列都合法。要在面板上取最窄，
    把 t_star 传成 n·t_star（或直接传按 c/(n·t*·σ²) 算出的 eta_squared）。
    """
    if not 0.0 < alpha < 1.0:
        raise ConfidenceSequenceError("alpha must be in (0, 1)")
    if type(t_star) is not int or t_star <= 0:
        raise ConfidenceSequenceError("t_star must be a positive integer")
    value = -lambert_w_minus_one(-(alpha ** 2) / math.e) - 1.0
    if value <= 0.0:
        raise ConfidenceSequenceError("eta^2 is not positive for this alpha/t_star")
    return value / t_star


def ipw_estimate(treatment: int, outcome: float, propensity: float) -> float:
    """单个 (单元, 期) 的逆概率加权增量估计。"""
    _check_cell(treatment, outcome, propensity)
    if treatment:
        return outcome / propensity
    return -outcome / (1.0 - propensity)


def variance_bound(treatment: int, outcome: float, propensity: float) -> float:
    """Theorem 2.1 的方差上界估计。

    用 a²+b² ≥ 2ab 把不可同时观测的 Y(1)Y(0) 换成上界：
    σ̂² = 1{W=1}·Y²/p(1)² + 1{W=0}·Y²/p(0)²。
    """
    _check_cell(treatment, outcome, propensity)
    if treatment:
        return outcome * outcome / (propensity * propensity)
    return outcome * outcome / ((1.0 - propensity) ** 2)


MIN_PROPENSITY = 1e-6


def _check_cell(treatment: int, outcome: float, propensity: float) -> None:
    if type(treatment) is not int or treatment not in (0, 1):
        raise ConfidenceSequenceError("treatment must be 0 or 1")
    if not math.isfinite(outcome):
        raise ConfidenceSequenceError("outcome must be finite")
    if not math.isfinite(propensity):
        raise ConfidenceSequenceError("propensity must be finite")
    # Assumption 2.1 要求倾向分远离 0 和 1。只检查 0<p<1 不够：p=1e-300 能过
    # 检查，但 Y²/p² 会溢出成 inf 或直接 ZeroDivisionError。
    if not MIN_PROPENSITY <= propensity <= 1.0 - MIN_PROPENSITY:
        raise ConfidenceSequenceError(
            f"propensity must stay within [{MIN_PROPENSITY}, {1 - MIN_PROPENSITY}]"
        )


@dataclass(frozen=True)
class Interval:
    """某一时刻的置信序列区间。"""

    estimate: float
    lower: float
    upper: float
    periods: int
    cells: int

    @property
    def half_width(self) -> float:
        return self.upper - self.estimate


class ConfidenceSequence:
    """累积 running mean 的 (1−α) 置信序列。

    用法：每个时间点把该期所有单元格的 `ipw_estimate` / `variance_bound`
    累加进去，调用 `update`；`update` 返回当前区间。区间对**整条路径**同时成立，
    所以任何停时都合法，不需要预先规定看几次。
    """

    def __init__(
        self,
        *,
        alpha: float = 0.05,
        eta_squared: float | None = None,
        t_star: int = 10,
    ) -> None:
        if not 0.0 < alpha < 1.0:
            raise ConfidenceSequenceError("alpha must be in (0, 1)")
        self.alpha = alpha
        self.eta_squared = (
            eta_squared_for(alpha, t_star) if eta_squared is None else float(eta_squared)
        )
        if not math.isfinite(self.eta_squared) or not self.eta_squared > 0.0:
            raise ConfidenceSequenceError("eta_squared must be a positive finite number")
        self._estimate_sum = 0.0
        self._variance_sum = 0.0
        self._periods = 0
        self._cells = 0
        self._cells_per_period: int | None = None

    def update(self, estimates: list[float], variances: list[float]) -> Interval:
        """累加**一期**的单元格，返回更新后的区间。

        每次调用计为一期；把多期数据塞进一次调用会让 `decide` 的 `t_min`
        闸门少算期数。
        """
        if len(estimates) != len(variances):
            raise ConfidenceSequenceError("estimates and variances must align")
        if not estimates:
            raise ConfidenceSequenceError("a period must contain at least one cell")
        for value in estimates + variances:
            if not math.isfinite(value):
                raise ConfidenceSequenceError("estimates and variances must be finite")
        if any(value < 0.0 for value in variances):
            raise ConfidenceSequenceError("variance bounds must be non-negative")
        # Theorem 4.3 的 1/(t·n) 假定每期单元数相同；单元进出（staggered
        # adoption）在论文里有专门处理，本实现不支持，遇到就报错而不是悄悄算错。
        if self._cells_per_period is None:
            self._cells_per_period = len(estimates)
        elif len(estimates) != self._cells_per_period:
            raise ConfidenceSequenceError(
                "every period must contain the same number of units; "
                "staggered adoption is not implemented"
            )

        if self.eta_squared < 1e-12:
            raise ConfidenceSequenceError("eta_squared is too small and will overflow")
        self._estimate_sum += math.fsum(estimates)
        self._variance_sum += math.fsum(variances)
        self._periods += 1
        self._cells += len(estimates)
        return self.interval()

    def interval(self) -> Interval:
        if self._periods == 0 or self._cells == 0:
            raise ConfidenceSequenceError("no data yet")
        estimate = self._estimate_sum / self._cells
        scaled = self._variance_sum * self.eta_squared + 1.0
        half = math.sqrt(scaled / self.eta_squared * math.log(scaled / self.alpha ** 2))
        # 每期 n 个单元、共 t 期时 1/(t·n) 等于 1/单元格总数。
        half /= self._cells
        return Interval(estimate, estimate - half, estimate + half, self._periods, self._cells)


def decide(
    interval: Interval,
    *,
    delta_harm: float,
    delta_gain: float,
    t_min: int = 5,
) -> str:
    """把区间翻译成运营动作。

    返回 `continue` / `stop_rollback` / `stop_scale` / `stop_futile`。

    边界口径：
    * `upper < -delta_harm` → 整个区间都在可接受损失之下，停并回滚；
    * `lower > delta_gain` → 达到最小可感知增益，停并放量；
    * 区间整体落在无差异带 `(-delta_harm, delta_gain)` 内 → 停；注意这不是
      「没有损失」，而是「损失在容忍范围内、也没有达到最小可感知增益」；
    * 其余继续观察。

    `stop_scale` 只适用于重复性处理（CTE 即每期效应）。一次性活动不能用它做
    「永久放量」决策，因为 CTE 不是累计效应。
    """
    if not math.isfinite(delta_harm) or not math.isfinite(delta_gain):
        raise ConfidenceSequenceError("delta_harm and delta_gain must be finite")
    if delta_harm <= 0.0 or delta_gain <= 0.0:
        raise ConfidenceSequenceError("delta_harm and delta_gain must be positive")
    if not all(math.isfinite(v) for v in (interval.estimate, interval.lower, interval.upper)):
        raise ConfidenceSequenceError("interval bounds must be finite")
    if not interval.lower <= interval.estimate <= interval.upper:
        raise ConfidenceSequenceError("interval must satisfy lower <= estimate <= upper")
    if type(t_min) is not int or t_min < 0:
        raise ConfidenceSequenceError("t_min must be a non-negative integer")
    if interval.periods < t_min:
        return "continue"
    # 要确认「损害超过 δ_harm」，必须整个区间都在 −δ_harm 以下。
    # 只看「显著为负」+「最坏端点超阈值」会把 [-1.8pp, -0.2pp] 误判为回滚，
    # 而真实效应可能只有 −0.2pp，仍在可接受范围内。
    if interval.upper < -delta_harm:
        return "stop_rollback"
    if interval.lower > delta_gain:
        return "stop_scale"
    if interval.lower > -delta_harm and interval.upper < delta_gain:
        return "stop_futile"
    return "continue"
