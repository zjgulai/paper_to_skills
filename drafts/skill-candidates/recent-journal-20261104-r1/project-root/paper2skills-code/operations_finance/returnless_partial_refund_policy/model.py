"""免退货部分退款政策的收益评估（独立实现，不是论文复现）。

方法来源：Fang, Wu, Yuan & Zhang (2026), "Returnless Partial Refunds: A
Large-Scale Field Experiment in E-Commerce", Marketing Science,
DOI 10.1287/mksc.2025.0618。

本模块只实现冻结主文中可核对的部分：净交易价值分解、客户级 ITT、分阶段
处理效应、以阶段为工具变量的退款比例响应、以及把响应函数代入收益函数的
退款比例校准。平台微观数据与在线附录 A–D 未取得，因此：

* 不宣称复现论文的任何数值结果；
* 校准只使用观测到的退款比例区间，超出区间不外推；
* 净交易价值（NTV）扣除退款与处理成本，不等于会计利润。

只依赖标准库，运行结果由随机种子决定，可跨进程复现。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Sequence

# 标准正态分布 97.5% 分位数，用于双侧 95% 区间。
Z_975 = 1.959963984540054

PHASES = ("high", "low")

# 必须转人工的退货原因。安全、召回、卫生类问题不能用退款换取"不退货"。
SAFETY_REVIEW_REASONS = frozenset(
    {
        "safety_defect",
        "recall",
        "hygiene",
        "contamination",
        "injury",
        "counterfeit_suspected",
    }
)

DEFAULT_REPEAT_CLAIM_LIMIT = 3

# 第一阶段相关系数低于此值视为弱工具：Wald 比会被微小分母放大成噪声。
MIN_FIRST_STAGE_CORRELATION = 1e-3


@dataclass(frozen=True)
class CustomerRecord:
    """一个通过随机分配进入实验的客户（或订单）级观测。

    金额单位必须一致；``order_value`` 为退货对应的交易额 V。
    ``phase`` 取 ``"high"`` / ``"low"``，无法归属阶段时用 ``None``，
    该记录不参与分阶段估计与校准。
    """

    customer_id: str
    treated: bool
    phase: str | None
    order_value: float
    refund_amount: float
    processing_cost: float
    subsequent_transaction_value: float = 0.0
    subsequent_refund_amount: float = 0.0
    subsequent_processing_cost: float = 0.0
    follow_up_days: int = 30
    reason_code: str = "unspecified"
    ambiguous_evidence: bool = False
    prior_claims_30d: int = 0
    salvage_recovery: float = 0.0
    received_offer: bool = False
    offer_refund_ratio: float | None = None

    @property
    def immediate_ntv(self) -> float:
        """当期净交易价值 = 交易额 − 退款 − 处理成本 + 残值回收。

        论文式 (1) 显式含残值 s；Table 2 的脚注把残值并入了处理成本净额。
        这里单列 ``salvage_recovery``，默认 0 即 Table 2 脚注口径。
        """
        return (
            self.order_value
            - self.refund_amount
            - self.processing_cost
            + self.salvage_recovery
        )

    @property
    def subsequent_ntv(self) -> float:
        """后续期净交易价值（Table 5 口径）。"""
        return (
            self.subsequent_transaction_value
            - self.subsequent_refund_amount
            - self.subsequent_processing_cost
        )

    @property
    def total_ntv(self) -> float:
        """当期与后续期净交易价值之和；仍不是利润。"""
        return self.immediate_ntv + self.subsequent_ntv

    @property
    def realized_refund_ratio(self) -> float | None:
        """**已实现**退款比例 = 实付退款 / 交易额；未接受 offer 时为 0 而非 None。"""
        if self.order_value <= 0:
            return None
        return self.refund_amount / self.order_value


@dataclass(frozen=True)
class Interval:
    """带稳健标准误的点估计。"""

    estimate: float
    std_error: float
    ci_low: float
    ci_high: float
    observations: int
    treated: int

    def to_dict(self) -> dict[str, float | int]:
        return {
            "estimate": round(self.estimate, 6),
            "std_error": round(self.std_error, 6),
            "ci95_low": round(self.ci_low, 6),
            "ci95_high": round(self.ci_high, 6),
            "observations": self.observations,
            "treated": self.treated,
        }


@dataclass(frozen=True)
class ResponsePoint:
    """某一退款比例下的响应：接受率、仍寄回率、后续价值相对变化。"""

    alpha: float
    acceptance_rate: float
    ship_back_rate: float
    lcv_delta: float


@dataclass(frozen=True)
class CalibrationResult:
    """退款比例校准结果。"""

    best_alpha: float
    best_payoff: float
    baseline_payoff: float
    observed_min_alpha: float
    observed_max_alpha: float
    boundary_optimum: bool
    gain_vs_baseline: float

    def to_dict(self) -> dict[str, float | bool]:
        return {
            "best_alpha": round(self.best_alpha, 6),
            "best_payoff": round(self.best_payoff, 6),
            "baseline_payoff": round(self.baseline_payoff, 6),
            "gain_vs_baseline": round(self.gain_vs_baseline, 6),
            "observed_min_alpha": round(self.observed_min_alpha, 6),
            "observed_max_alpha": round(self.observed_max_alpha, 6),
            "boundary_optimum": self.boundary_optimum,
        }


def validate_records(records: Sequence[CustomerRecord]) -> None:
    """在估计前拒绝结构性错误数据；不做静默修补。"""
    if not records:
        raise ValueError("records must not be empty")

    seen: set[str] = set()
    for record in records:
        if not record.customer_id.strip():
            raise ValueError("customer_id must not be empty")
        if record.customer_id in seen:
            raise ValueError(f"duplicate customer_id: {record.customer_id}")
        seen.add(record.customer_id)
        if not isinstance(record.treated, bool):
            raise ValueError(f"treated must be a boolean: {record.customer_id}")

        for name in (
            "order_value",
            "refund_amount",
            "processing_cost",
            "subsequent_transaction_value",
            "subsequent_refund_amount",
            "subsequent_processing_cost",
        ):
            value = getattr(record, name)
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                raise ValueError(f"{name} must be numeric")
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
            if value < 0:
                raise ValueError(f"{name} must be non-negative")

        if record.order_value <= 0:
            raise ValueError(f"order_value must be positive: {record.customer_id}")
        if record.refund_amount > record.order_value + 1e-9:
            raise ValueError(f"refund_amount exceeds order_value: {record.customer_id}")
        if record.salvage_recovery > record.order_value + 1e-9:
            raise ValueError(f"salvage_recovery exceeds order_value: {record.customer_id}")
        if record.received_offer and record.offer_refund_ratio is None:
            raise ValueError(
                f"received_offer requires offer_refund_ratio: {record.customer_id}"
            )
        if record.offer_refund_ratio is not None and not 0.0 <= record.offer_refund_ratio <= 1.0:
            raise ValueError(
                f"offer_refund_ratio must be within [0, 1]: {record.customer_id}"
            )
        if record.offer_refund_ratio is not None and not record.treated:
            raise ValueError(
                f"control records cannot carry an offer: {record.customer_id}"
            )
        if record.follow_up_days < 0:
            raise ValueError(f"follow_up_days must be non-negative: {record.customer_id}")
        if record.prior_claims_30d < 0:
            raise ValueError(f"prior_claims_30d must be non-negative: {record.customer_id}")
        if record.phase is not None and record.phase not in PHASES:
            raise ValueError(f"unknown phase: {record.phase}")


def _invert(matrix: list[list[float]]) -> list[list[float]]:
    """高斯-约当消元求逆；奇异矩阵直接报错而不是返回近似值。"""
    size = len(matrix)
    augmented = [
        list(row) + [1.0 if index == other else 0.0 for other in range(size)]
        for index, row in enumerate(matrix)
    ]
    for column in range(size):
        pivot_row = max(range(column, size), key=lambda row: abs(augmented[row][column]))
        if abs(augmented[pivot_row][column]) < 1e-12:
            raise ValueError("design matrix is singular")
        augmented[column], augmented[pivot_row] = augmented[pivot_row], augmented[column]
        pivot_value = augmented[column][column]
        augmented[column] = [value / pivot_value for value in augmented[column]]
        for row in range(size):
            if row == column:
                continue
            factor = augmented[row][column]
            if factor:
                augmented[row] = [
                    left - factor * right
                    for left, right in zip(augmented[row], augmented[column])
                ]
    return [row[size:] for row in augmented]


def ols_hc1(
    outcome: Sequence[float],
    regressors: Sequence[Sequence[float]],
) -> tuple[list[float], list[float]]:
    """含截距的最小二乘，返回 HC1 稳健标准误。

    ``regressors`` 为若干列，长度与 ``outcome`` 相同。
    """
    count = len(outcome)
    if count == 0:
        raise ValueError("outcome must not be empty")
    if any(len(column) != count for column in regressors):
        raise ValueError("regressor length mismatch")

    design = [[1.0, *(column[index] for column in regressors)] for index in range(count)]
    width = len(design[0])
    if count <= width:
        raise ValueError("not enough observations for the requested regressors")

    xtx = [[sum(row[i] * row[j] for row in design) for j in range(width)] for i in range(width)]
    xty = [sum(row[i] * value for row, value in zip(design, outcome)) for i in range(width)]
    bread = _invert(xtx)
    beta = [sum(bread[i][j] * xty[j] for j in range(width)) for i in range(width)]

    residuals = [
        value - sum(beta[i] * row[i] for i in range(width))
        for row, value in zip(design, outcome)
    ]

    meat = [[0.0] * width for _ in range(width)]
    for row, residual in zip(design, residuals):
        weight = residual * residual
        if weight == 0.0:
            continue
        for i in range(width):
            scaled = weight * row[i]
            for j in range(width):
                meat[i][j] += scaled * row[j]

    covariance = [[0.0] * width for _ in range(width)]
    for i in range(width):
        for j in range(width):
            total = 0.0
            for a in range(width):
                for b in range(width):
                    total += bread[i][a] * meat[a][b] * bread[b][j]
            covariance[i][j] = total

    scale = count / (count - width)
    standard_errors = [
        math.sqrt(max(covariance[i][i], 0.0) * scale) for i in range(width)
    ]
    return beta, standard_errors


def estimate_itt(
    records: Sequence[CustomerRecord],
    outcome: str,
) -> Interval:
    """客户级 ITT：分母是全部被分配客户，而不是收到或接受 offer 的人。"""
    validate_records(records)
    values = [_outcome_value(record, outcome) for record in records]
    treated = [1.0 if record.treated else 0.0 for record in records]
    beta, standard_errors = ols_hc1(values, [treated])
    estimate, standard_error = beta[1], standard_errors[1]
    return Interval(
        estimate=estimate,
        std_error=standard_error,
        ci_low=estimate - Z_975 * standard_error,
        ci_high=estimate + Z_975 * standard_error,
        observations=len(values),
        treated=int(sum(treated)),
    )


def _outcome_value(record: CustomerRecord, outcome: str) -> float:
    if outcome == "immediate_ntv":
        return record.immediate_ntv
    if outcome == "subsequent_ntv":
        return record.subsequent_ntv
    if outcome == "total_ntv":
        return record.total_ntv
    if outcome == "subsequent_transaction_value":
        return record.subsequent_transaction_value
    if outcome == "refund_amount":
        return record.refund_amount
    if outcome == "processing_cost":
        return record.processing_cost
    raise ValueError(f"unsupported outcome: {outcome}")


def estimate_phase_effects(
    records: Sequence[CustomerRecord],
    outcome: str,
) -> dict[str, Interval]:
    """按阶段分别估计处理效应，并控制阶段主效应（对应主文式 (5)）。"""
    validate_records(records)
    phased = [record for record in records if record.phase is not None]
    if len(phased) != len(records):
        raise ValueError("phase effects require a phase on every record")
    if {record.phase for record in phased} != set(PHASES):
        raise ValueError("phase effects require both 'high' and 'low' observations")

    values = [_outcome_value(record, outcome) for record in phased]
    high_dummy = [1.0 if record.phase == "high" else 0.0 for record in phased]
    treated_high = [
        (1.0 if record.treated else 0.0) * high
        for record, high in zip(phased, high_dummy)
    ]
    treated_low = [
        (1.0 if record.treated else 0.0) * (1.0 - high)
        for record, high in zip(phased, high_dummy)
    ]
    beta, standard_errors = ols_hc1(values, [treated_high, treated_low, high_dummy])

    results: dict[str, Interval] = {}
    for label, index in (("high", 1), ("low", 2)):
        estimate, standard_error = beta[index], standard_errors[index]
        results[label] = Interval(
            estimate=estimate,
            std_error=standard_error,
            ci_low=estimate - Z_975 * standard_error,
            ci_high=estimate + Z_975 * standard_error,
            observations=len(phased),
            treated=int(
                sum(1 for record in phased if record.treated and record.phase == label)
            ),
        )
    return results


def wald_ratio(
    outcome: Sequence[float],
    endogenous: Sequence[float],
    instrument: Sequence[float],
) -> float:
    """恰好识别的一元工具变量估计（Wald 比）。

    这里用于以实验阶段作退款比例 α 的工具变量；只有当工具与 α 相关、
    且只通过 α 影响结果时才成立。
    """
    if not (len(outcome) == len(endogenous) == len(instrument)):
        raise ValueError("series length mismatch")
    if len(outcome) < 3:
        raise ValueError("not enough observations")
    for name, series in (("outcome", outcome), ("endogenous", endogenous), ("instrument", instrument)):
        if not all(math.isfinite(value) for value in series):
            raise ValueError(f"{name} must contain only finite values")

    def covariance(left: Sequence[float], right: Sequence[float]) -> float:
        mean_left = sum(left) / len(left)
        mean_right = sum(right) / len(right)
        return sum(
            (a - mean_left) * (b - mean_right) for a, b in zip(left, right)
        ) / len(left)

    variance_endogenous = covariance(endogenous, endogenous)
    variance_instrument = covariance(instrument, instrument)
    if variance_endogenous <= 0.0 or variance_instrument <= 0.0:
        raise ValueError("instrument has no usable first-stage variation")

    denominator = covariance(endogenous, instrument)
    correlation = denominator / math.sqrt(variance_endogenous * variance_instrument)
    if abs(correlation) < MIN_FIRST_STAGE_CORRELATION:
        raise ValueError("instrument has no usable first-stage variation")
    return covariance(outcome, instrument) / denominator


def _interpolate(points: Sequence[ResponsePoint], alpha: float) -> ResponsePoint:
    """在观测到的 α 区间内做分段线性插值，不做区间外外推。"""
    ordered = sorted(points, key=lambda point: point.alpha)
    if alpha < ordered[0].alpha - 1e-12 or alpha > ordered[-1].alpha + 1e-12:
        raise ValueError("alpha outside the observed calibration range")
    if alpha <= ordered[0].alpha:
        return ordered[0]
    if alpha >= ordered[-1].alpha:
        return ordered[-1]
    for left, right in zip(ordered, ordered[1:]):
        if left.alpha <= alpha <= right.alpha:
            span = right.alpha - left.alpha
            weight = 0.0 if span == 0 else (alpha - left.alpha) / span
            return ResponsePoint(
                alpha=alpha,
                acceptance_rate=left.acceptance_rate
                + weight * (right.acceptance_rate - left.acceptance_rate),
                ship_back_rate=left.ship_back_rate
                + weight * (right.ship_back_rate - left.ship_back_rate),
                lcv_delta=left.lcv_delta + weight * (right.lcv_delta - left.lcv_delta),
            )
    raise ValueError("interpolation failed")


def payoff_at_alpha(
    points: Sequence[ResponsePoint],
    alpha: float,
    *,
    order_value: float,
    processing_cost_rate: float,
    salvage_rate: float,
    baseline_lcv: float,
    claim_handling_cost: float = 0.0,
) -> float:
    """评估观测区间内的某一退款比例；区间外直接拒绝，不外推。"""
    point = _interpolate(points, alpha)
    return policy_payoff(
        alpha,
        order_value=order_value,
        acceptance_rate=point.acceptance_rate,
        ship_back_rate=point.ship_back_rate,
        processing_cost_rate=processing_cost_rate,
        salvage_rate=salvage_rate,
        baseline_lcv=baseline_lcv,
        lcv_delta=point.lcv_delta,
        claim_handling_cost=claim_handling_cost,
    )


def policy_payoff(
    alpha: float,
    *,
    order_value: float,
    acceptance_rate: float,
    ship_back_rate: float,
    processing_cost_rate: float,
    salvage_rate: float,
    baseline_lcv: float,
    lcv_delta: float,
    claim_handling_cost: float = 0.0,
) -> float:
    """免退货部分退款下的期望收益 = NTV + LCV（主文式 (2) 的展开）。

    论文的 NTV 不含**逐单核验成本**。本地若有人工或模型核验成本，必须传入
    ``claim_handling_cost`` 显式扣除；保持默认 0 才与论文口径一致，否则会高估政策收益。
    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be within [0, 1]")
    if not 0.0 <= acceptance_rate <= 1.0 or not 0.0 <= ship_back_rate <= 1.0:
        raise ValueError("rates must be within [0, 1]")
    if acceptance_rate + ship_back_rate > 1.0 + 1e-9:
        raise ValueError("acceptance plus ship-back cannot exceed one")
    if claim_handling_cost < 0.0 or not math.isfinite(claim_handling_cost):
        raise ValueError("claim_handling_cost must be finite and non-negative")

    net_transaction_value = order_value * (
        1.0
        - acceptance_rate * alpha
        - ship_back_rate * (1.0 + processing_cost_rate - salvage_rate)
    )
    long_term_value = baseline_lcv * (1.0 + lcv_delta)
    return net_transaction_value + long_term_value - acceptance_rate * claim_handling_cost


def traditional_payoff(
    *,
    order_value: float,
    ship_back_rate: float,
    processing_cost_rate: float,
    salvage_rate: float,
    baseline_lcv: float,
) -> float:
    """传统退货全额退款下的期望收益（主文式 (1)）。"""
    if not 0.0 <= ship_back_rate <= 1.0:
        raise ValueError("ship_back_rate must be within [0, 1]")
    net_transaction_value = order_value * (
        1.0 - ship_back_rate * (1.0 + processing_cost_rate - salvage_rate)
    )
    return net_transaction_value + baseline_lcv


def calibrate_refund_ratio(
    points: Sequence[ResponsePoint],
    *,
    order_value: float,
    processing_cost_rate: float,
    salvage_rate: float,
    baseline_lcv: float,
    traditional_ship_back_rate: float,
    grid_size: int = 201,
    claim_handling_cost: float = 0.0,
) -> CalibrationResult:
    """在观测到的 α 区间内搜索收益最大的退款比例。

    只用观测区间，避免把线性插值外推到没有数据支持的高退款比例。
    """
    if grid_size < 2:
        raise ValueError("grid_size must be at least 2")
    alphas = [point.alpha for point in points]
    low, high = min(alphas), max(alphas)

    baseline = traditional_payoff(
        order_value=order_value,
        ship_back_rate=traditional_ship_back_rate,
        processing_cost_rate=processing_cost_rate,
        salvage_rate=salvage_rate,
        baseline_lcv=baseline_lcv,
    )

    best_alpha = low
    best_payoff = -math.inf
    for step in range(grid_size):
        alpha = low + (high - low) * step / (grid_size - 1)
        payoff = payoff_at_alpha(
            points,
            alpha,
            order_value=order_value,
            processing_cost_rate=processing_cost_rate,
            salvage_rate=salvage_rate,
            baseline_lcv=baseline_lcv,
            claim_handling_cost=claim_handling_cost,
        )
        if payoff > best_payoff:
            best_payoff = payoff
            best_alpha = alpha

    tolerance = (high - low) * 1e-6
    return CalibrationResult(
        best_alpha=best_alpha,
        best_payoff=best_payoff,
        baseline_payoff=baseline,
        observed_min_alpha=low,
        observed_max_alpha=high,
        boundary_optimum=(
            abs(best_alpha - low) <= tolerance or abs(best_alpha - high) <= tolerance
        ),
        gain_vs_baseline=best_payoff - baseline,
    )


def route_claim(
    *,
    reason_code: str,
    ambiguous_evidence: bool = False,
    prior_claims_30d: int = 0,
    repeat_claim_limit: int = DEFAULT_REPEAT_CLAIM_LIMIT,
) -> str:
    """决定索赔走自动政策还是转人工。

    这是本项目的业务规则，不是论文结论：安全、召回、卫生、疑似假冒，
    以及证据不清或短期高频索赔，一律转人工。
    """
    if reason_code in SAFETY_REVIEW_REASONS:
        return "human_review"
    if ambiguous_evidence:
        return "human_review"
    if prior_claims_30d >= repeat_claim_limit:
        return "human_review"
    return "policy_eligible"


def summarize(records: Sequence[CustomerRecord]) -> dict[str, object]:
    """一次性产出 ITT、净交易价值分解与阶段效应的摘要（口径固定为总 NTV）。"""
    validate_records(records)
    immediate = estimate_itt(records, "immediate_ntv")
    subsequent = estimate_itt(records, "subsequent_ntv")
    total = estimate_itt(records, "total_ntv")
    summary: dict[str, object] = {
        "customers": len(records),
        "treated": sum(1 for record in records if record.treated),
        "immediate_ntv_itt": immediate.to_dict(),
        "subsequent_ntv_itt": subsequent.to_dict(),
        "total_ntv_itt": total.to_dict(),
        "ntv_is_profit": False,
    }
    if all(record.phase is not None for record in records) and {
        record.phase for record in records
    } == set(PHASES):
        summary["phase_effects_total_ntv"] = {
            phase: interval.to_dict()
            for phase, interval in estimate_phase_effects(records, "total_ntv").items()
        }
    return summary


def iter_offer_ratios(records: Iterable[CustomerRecord]) -> list[float]:
    """辅助：列出**收到 offer** 的处理组客户的 offer 退款比例。

    工具变量要用 offer 比例（外生的阶段水平），不能用已实现退款比例——
    后者混入了接受决策，会把行为反应算进第一阶段。
    """
    ratios: list[float] = []
    for record in records:
        if record.treated and record.received_offer and record.offer_refund_ratio is not None:
            ratios.append(record.offer_refund_ratio)
    return ratios
