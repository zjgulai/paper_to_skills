"""合成数据演示：免退货部分退款政策评估。

生成器只用于验证实现是否正确（已知潜在结果 → 已知真实效应），
不是论文实验数据，也不能替代平台真实数据。

控制组按论文的传统退货定义建模：寄回则**全额退款**，并按残值s回收；
处理组按三支结果建模：接受 offer、拒收后寄回、未收到 offer。
"""

from __future__ import annotations

import random
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from model import (  # noqa: E402
    CustomerRecord,
    ResponsePoint,
    calibrate_refund_ratio,
    estimate_phase_effects,
    payoff_at_alpha,
    route_claim,
    summarize,
    wald_ratio,
)


@dataclass(frozen=True)
class SimulatedStudy:
    """合成实验：记录加上由潜在结果直接算出的真实 ITT。"""

    records: list[CustomerRecord]
    true_itt_total_ntv: float


def simulate_study(
    *,
    customers: int = 4000,
    seed: int = 20261105,
    high_refund_ratio: float = 0.50,
    low_refund_ratio: float = 0.30,
    baseline_ship_back_rate: float = 0.62,
    processing_cost_rate: float = 0.45,
    salvage_rate: float = 0.10,
    verify_cost: float = 0.80,
    offer_rate: float = 0.65,
    retention_slope: float = 18.0,
) -> SimulatedStudy:
    """按论文的三支结果生成客户级观测。

    每个客户同时生成 Y(0) 与 Y(1)，再按随机分配取观测值；
    真实 ITT 等于全部客户 Y(1) − Y(0) 的均值。
    """
    if customers <= 0:
        raise ValueError("customers must be positive")
    if not 0.0 <= offer_rate <= 1.0:
        raise ValueError("offer_rate must be within [0, 1]")

    rng = random.Random(seed)
    records: list[CustomerRecord] = []
    differences: list[float] = []

    for index in range(customers):
        order_value = rng.uniform(12.0, 55.0)
        treated = rng.random() < 0.5
        # 前一半客户处于高退款阶段，后一半处于低退款阶段；两阶段内部都随机分配。
        phase = "high" if index < customers // 2 else "low"
        alpha = high_refund_ratio if phase == "high" else low_refund_ratio

        offered = rng.random() < offer_rate
        accepted = offered and rng.random() < (0.30 + 1.0 * (alpha - 0.30))
        # 同一客户的寄回倾向在两种潜在结果下取同一次抽样，降低无关噪声。
        ships_back = rng.random() < baseline_ship_back_rate
        subsequent_base = rng.uniform(0.0, 25.0)

        # 传统退货：寄回则全额退款、支付处理成本、回收残值。
        if ships_back:
            traditional_refund = order_value
            traditional_processing = processing_cost_rate * order_value
            traditional_salvage = salvage_rate * order_value
        else:
            traditional_refund = 0.0
            traditional_processing = 0.0
            traditional_salvage = 0.0
        traditional_subsequent = subsequent_base

        if accepted:
            policy_refund = alpha * order_value
            policy_processing = verify_cost
            policy_salvage = 0.0
            policy_subsequent = subsequent_base + retention_slope * alpha
        else:
            # 拒收 offer 或根本没收到 offer：回到传统退货路径。
            policy_refund = traditional_refund
            policy_processing = traditional_processing
            policy_salvage = traditional_salvage
            policy_subsequent = subsequent_base

        outcome_control = (
            order_value - traditional_refund - traditional_processing
            + traditional_salvage + traditional_subsequent
        )
        outcome_treated = (
            order_value - policy_refund - policy_processing
            + policy_salvage + policy_subsequent
        )
        differences.append(outcome_treated - outcome_control)

        if treated:
            records.append(
                CustomerRecord(
                    customer_id=f"C{index:06d}",
                    treated=True,
                    phase=phase,
                    order_value=order_value,
                    refund_amount=policy_refund,
                    processing_cost=policy_processing,
                    salvage_recovery=policy_salvage,
                    subsequent_transaction_value=policy_subsequent,
                    follow_up_days=30,
                    reason_code="damaged_packaging",
                    received_offer=offered,
                    offer_refund_ratio=alpha if offered else None,
                )
            )
        else:
            records.append(
                CustomerRecord(
                    customer_id=f"C{index:06d}",
                    treated=False,
                    phase=phase,
                    order_value=order_value,
                    refund_amount=traditional_refund,
                    processing_cost=traditional_processing,
                    salvage_recovery=traditional_salvage,
                    subsequent_transaction_value=traditional_subsequent,
                    follow_up_days=30,
                    reason_code="damaged_packaging",
                )
            )

    return SimulatedStudy(
        records=records,
        true_itt_total_ntv=sum(differences) / len(differences),
    )


def illustrative_response_points() -> list[ResponsePoint]:
    """示意用的退款比例响应点，不是论文 Table B1 的估计值。"""
    return [
        ResponsePoint(alpha=0.30, acceptance_rate=0.30, ship_back_rate=0.585, lcv_delta=0.02),
        ResponsePoint(alpha=0.41, acceptance_rate=0.41, ship_back_rate=0.545, lcv_delta=0.05),
        ResponsePoint(alpha=0.50, acceptance_rate=0.50, ship_back_rate=0.500, lcv_delta=0.03),
    ]


def main() -> int:
    study = simulate_study()
    summary = summarize(study.records)

    print("=== 合成实验（已知真实效应）===")
    print(f"客户数            : {summary['customers']}")
    print(f"真实 ITT（总 NTV）: {study.true_itt_total_ntv:.4f}")
    estimate = summary["total_ntv_itt"]
    assert isinstance(estimate, dict)
    print(
        f"估计 ITT          : {estimate['estimate']:.4f}"
        f" ± {estimate['std_error']:.4f}"
        f"（95% CI {estimate['ci95_low']:.4f} ~ {estimate['ci95_high']:.4f}）"
    )
    print(f"NTV 是否等于利润   : {summary['ntv_is_profit']}")

    phased = estimate_phase_effects(study.records, "total_ntv")
    print("\n=== 分阶段效应（总 NTV）===")
    for phase, interval in phased.items():
        print(
            f"{phase:5s}: {interval.estimate:8.4f} ± {interval.std_error:.4f}"
            f"（n={interval.observations}）"
        )

    # 工具变量用 offer 比例（外生的阶段水平），不用已实现退款比例。
    offered = [
        record
        for record in study.records
        if record.treated and record.received_offer and record.offer_refund_ratio is not None
    ]
    outcome = [record.total_ntv for record in offered]
    offer_ratio = [record.offer_refund_ratio or 0.0 for record in offered]
    instrument = [1.0 if record.phase == "high" else 0.0 for record in offered]
    ratio_effect = wald_ratio(outcome, offer_ratio, instrument)
    print("\n=== 以阶段为工具、offer 比例为内生变量（仅收到 offer 的处理组）===")
    print(f"样本 {len(offered)} 人；offer 比例每提高 1.0 的总 NTV 变化: {ratio_effect:.4f}")

    calibration = calibrate_refund_ratio(
        illustrative_response_points(),
        order_value=28.0,
        processing_cost_rate=0.45,
        salvage_rate=0.10,
        baseline_lcv=18.0,
        traditional_ship_back_rate=0.62,
    )
    print("\n=== 退款比例校准（示意输入，与上面的模拟参数不同）===")
    print(calibration.to_dict())
    # 论文的 NTV 不含逐单核验成本；本地若有，必须显式扣除，否则高估政策收益。
    with_handling = payoff_at_alpha(
        illustrative_response_points(),
        calibration.best_alpha,
        order_value=28.0,
        processing_cost_rate=0.45,
        salvage_rate=0.10,
        baseline_lcv=18.0,
        claim_handling_cost=0.80,
    )
    print(f"若计入 0.80 元/单核验成本，同一 α 的收益: {with_handling:.4f}")

    print("\n=== 索赔路由 ===")
    for reason, ambiguous, prior in (
        ("damaged_packaging", False, 0),
        ("safety_defect", False, 0),
        ("poor_quality", True, 0),
        ("color_not_as_described", False, 4),
    ):
        decision = route_claim(
            reason_code=reason,
            ambiguous_evidence=ambiguous,
            prior_claims_30d=prior,
        )
        print(f"{reason:24s} ambiguous={ambiguous!s:5s} prior={prior} -> {decision}")

    print("\n[✓] demo ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
