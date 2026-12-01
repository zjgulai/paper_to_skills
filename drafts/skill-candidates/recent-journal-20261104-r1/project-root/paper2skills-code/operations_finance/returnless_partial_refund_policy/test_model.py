"""免退货部分退款政策实现的回归测试。

覆盖：净交易价值定义、数据校验、ITT 恢复已知效应、分母口径、
per-protocol 偏差、分阶段效应、Wald 比、退款比例校准边界、索赔路由。
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from example import illustrative_response_points, simulate_study  # noqa: E402
from dataclasses import replace  # noqa: E402

from model import (  # noqa: E402
    SAFETY_REVIEW_REASONS,
    CustomerRecord,
    ResponsePoint,
    calibrate_refund_ratio,
    estimate_itt,
    estimate_phase_effects,
    iter_offer_ratios,
    payoff_at_alpha,
    policy_payoff,
    route_claim,
    summarize,
    traditional_payoff,
    validate_records,
    wald_ratio,
)


def make_record(**overrides: object) -> CustomerRecord:
    base: dict[str, object] = {
        "customer_id": "C000001",
        "treated": False,
        "phase": "high",
        "order_value": 30.0,
        "refund_amount": 0.0,
        "processing_cost": 0.0,
        "subsequent_transaction_value": 10.0,
        "subsequent_refund_amount": 0.0,
        "subsequent_processing_cost": 0.0,
        "follow_up_days": 30,
        "reason_code": "damaged_packaging",
        "ambiguous_evidence": False,
        "prior_claims_30d": 0,
    }
    base.update(overrides)
    return CustomerRecord(**base)  # type: ignore[arg-type]


class NetTransactionValueTests(unittest.TestCase):
    def test_ntv_deducts_refund_and_processing_but_is_not_profit(self) -> None:
        record = make_record(
            treated=True,
            refund_amount=12.0,
            processing_cost=2.0,
            subsequent_transaction_value=15.0,
            subsequent_refund_amount=1.0,
            subsequent_processing_cost=0.5,
        )
        self.assertAlmostEqual(record.immediate_ntv, 30.0 - 12.0 - 2.0)
        self.assertAlmostEqual(record.subsequent_ntv, 15.0 - 1.0 - 0.5)
        self.assertAlmostEqual(record.total_ntv, 16.0 + 13.5)

    def test_refund_ratio_uses_order_value(self) -> None:
        self.assertAlmostEqual(make_record(refund_amount=9.0).realized_refund_ratio or 0.0, 0.3)

    def test_salvage_recovery_is_credited_to_ntv(self) -> None:
        record = make_record(refund_amount=30.0, processing_cost=13.5, salvage_recovery=3.0)
        self.assertAlmostEqual(record.immediate_ntv, 30.0 - 30.0 - 13.5 + 3.0)

    def test_traditional_full_refund_matches_paper_equation_one(self) -> None:
        # 论文式(1)：r_s=1 时 NTV = V[1 − (1 + c − s)] = V(s − c)。
        order_value, c, s = 40.0, 0.45, 0.10
        record = make_record(
            treated=False,
            order_value=order_value,
            refund_amount=order_value,
            processing_cost=c * order_value,
            salvage_recovery=s * order_value,
        )
        self.assertAlmostEqual(record.immediate_ntv, order_value * (s - c), places=9)

    def test_summary_itt_equals_hand_computed_difference_in_means(self) -> None:
        records = [
            make_record(customer_id=f"T{index}", treated=True, refund_amount=12.0,
                        subsequent_transaction_value=20.0)
            for index in range(30)
        ] + [
            make_record(customer_id=f"C{index}", treated=False,
                        subsequent_transaction_value=10.0)
            for index in range(50)
        ]
        summary = summarize(records)
        expected = (
            sum(record.total_ntv for record in records if record.treated) / 30
            - sum(record.total_ntv for record in records if not record.treated) / 50
        )
        estimate = summary["total_ntv_itt"]
        assert isinstance(estimate, dict)
        self.assertAlmostEqual(estimate["estimate"], expected, places=9)
        self.assertIs(summary["ntv_is_profit"], False)


class ValidationTests(unittest.TestCase):
    def test_duplicate_customer_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "duplicate customer_id"):
            validate_records([make_record(), make_record()])

    def test_negative_amount_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "non-negative"):
            validate_records([make_record(processing_cost=-1.0)])

    def test_refund_above_order_value_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "exceeds order_value"):
            validate_records([make_record(refund_amount=31.0)])

    def test_offer_without_ratio_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "received_offer requires offer_refund_ratio"):
            validate_records([make_record(treated=True, received_offer=True)])

    def test_control_cannot_carry_an_offer(self) -> None:
        with self.assertRaisesRegex(ValueError, "control records cannot carry an offer"):
            validate_records(
                [make_record(treated=False, received_offer=False, offer_refund_ratio=0.4)]
            )

    def test_non_boolean_treated_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "treated must be a boolean"):
            validate_records([make_record(treated="False")])  # type: ignore[arg-type]

    def test_unknown_phase_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "unknown phase"):
            validate_records([make_record(phase="middle")])

    def test_empty_input_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            validate_records([])


class IttEstimationTests(unittest.TestCase):
    def test_itt_recovers_simulated_potential_outcome_truth(self) -> None:
        study = simulate_study(customers=4000, seed=20261105)
        interval = estimate_itt(study.records, "total_ntv")
        self.assertLessEqual(abs(interval.estimate - study.true_itt_total_ntv), 3 * interval.std_error)
        self.assertLessEqual(interval.ci_low, study.true_itt_total_ntv)
        self.assertGreaterEqual(interval.ci_high, study.true_itt_total_ntv)
        self.assertEqual(interval.observations, len(study.records))

    def test_itt_denominator_counts_every_assigned_customer(self) -> None:
        records = [make_record(customer_id=f"T{index}", treated=True) for index in range(100)]
        records += [
            make_record(customer_id=f"C{index}", treated=False) for index in range(100)
        ]
        # 只有前 40 名处理组客户真正收到退款，ITT 分母仍应是全部 200 人。
        for index in range(40):
            records[index] = make_record(
                customer_id=f"T{index}",
                treated=True,
                refund_amount=12.0,
                subsequent_transaction_value=20.0,
            )
        interval = estimate_itt(records, "total_ntv")
        self.assertEqual(interval.observations, 200)
        self.assertEqual(interval.treated, 100)

    def test_per_protocol_comparison_overstates_the_policy_effect(self) -> None:
        # 接受 offer 的人本身后续价值更高：只比较"接受者 vs 对照"会高估政策效应。
        treated_accept = [
            make_record(
                customer_id=f"A{index}",
                treated=True,
                refund_amount=12.0,
                subsequent_transaction_value=40.0,
            )
            for index in range(50)
        ]
        treated_reject = [
            make_record(
                customer_id=f"B{index}",
                treated=True,
                refund_amount=0.0,
                subsequent_transaction_value=5.0,
            )
            for index in range(50)
        ]
        control = [
            make_record(
                customer_id=f"C{index}",
                treated=False,
                subsequent_transaction_value=10.0,
            )
            for index in range(100)
        ]

        itt = estimate_itt(treated_accept + treated_reject + control, "subsequent_ntv")
        per_protocol = estimate_itt(treated_accept + control, "subsequent_ntv")

        self.assertGreater(per_protocol.estimate, itt.estimate)
        self.assertGreater(per_protocol.estimate - itt.estimate, 10.0)

    def test_hc1_standard_error_scales_with_outcome_units(self) -> None:
        base = simulate_study(customers=400, seed=31).records
        scaled = [
            replace(
                record,
                order_value=record.order_value * 10.0,
                refund_amount=record.refund_amount * 10.0,
                processing_cost=record.processing_cost * 10.0,
                subsequent_transaction_value=record.subsequent_transaction_value * 10.0,
                subsequent_refund_amount=record.subsequent_refund_amount * 10.0,
                subsequent_processing_cost=record.subsequent_processing_cost * 10.0,
                salvage_recovery=record.salvage_recovery * 10.0,
            )
            for record in base
        ]
        small = estimate_itt(base, "total_ntv")
        large = estimate_itt(scaled, "total_ntv")
        self.assertAlmostEqual(large.estimate, small.estimate * 10.0, places=6)
        self.assertGreater(small.std_error, 0.0)
        self.assertAlmostEqual(large.std_error, small.std_error * 10.0, places=6)

    def test_unsupported_outcome_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "unsupported outcome"):
            estimate_itt([make_record()], "not_an_outcome")


class PhaseEffectTests(unittest.TestCase):
    def test_phase_effects_recover_exact_levels(self) -> None:
        records = []
        for index in range(20):
            records.append(
                make_record(
                    customer_id=f"H0{index}", phase="high", treated=False,
                    subsequent_transaction_value=10.0,
                )
            )
            records.append(
                make_record(
                    customer_id=f"H1{index}", phase="high", treated=True,
                    refund_amount=12.0, subsequent_transaction_value=10.0,
                )
            )
            records.append(
                make_record(
                    customer_id=f"L0{index}", phase="low", treated=False,
                    subsequent_transaction_value=10.0,
                )
            )
            records.append(
                make_record(
                    customer_id=f"L1{index}", phase="low", treated=True,
                    refund_amount=4.0, subsequent_transaction_value=17.0,
                )
            )

        effects = estimate_phase_effects(records, "total_ntv")
        self.assertAlmostEqual(effects["high"].estimate, -12.0, places=6)
        self.assertAlmostEqual(effects["low"].estimate, 3.0, places=6)

    def test_phase_effects_control_for_phase_main_effect(self) -> None:
        # 两阶段对照组均值不同、且处理/对照人数不平衡：
        # 若不控制阶段主效应，估计会被组间构成差异污染。
        records = []
        for index in range(10):
            records.append(make_record(customer_id=f"HC{index}", phase="high",
                                       treated=False, subsequent_transaction_value=10.0))
        for index in range(30):
            records.append(make_record(customer_id=f"HT{index}", phase="high",
                                       treated=True, refund_amount=12.0,
                                       subsequent_transaction_value=10.0))
        for index in range(40):
            records.append(make_record(customer_id=f"LC{index}", phase="low",
                                       treated=False, subsequent_transaction_value=20.0))
        for index in range(20):
            records.append(make_record(customer_id=f"LT{index}", phase="low",
                                       treated=True, refund_amount=4.0,
                                       subsequent_transaction_value=17.0))

        effects = estimate_phase_effects(records, "total_ntv")
        self.assertAlmostEqual(effects["high"].estimate, -12.0, places=6)
        self.assertAlmostEqual(effects["low"].estimate, -7.0, places=6)
        self.assertEqual(effects["high"].treated, 30)
        self.assertEqual(effects["low"].treated, 20)

    def test_phase_effects_require_phase_on_every_record(self) -> None:
        records = [make_record(customer_id="X1", phase=None)]
        with self.assertRaisesRegex(ValueError, "phase"):
            estimate_phase_effects(records, "total_ntv")

    def test_phase_effects_reject_single_phase_dataset(self) -> None:
        records = [
            make_record(customer_id=f"S{index}", phase="high", treated=index % 2 == 0)
            for index in range(10)
        ]
        with self.assertRaisesRegex(ValueError, "both 'high' and 'low'"):
            estimate_phase_effects(records, "total_ntv")


class OfferRatioTests(unittest.TestCase):
    def test_only_offered_treated_customers_contribute_offer_ratios(self) -> None:
        records = [
            make_record(customer_id="A", treated=True, received_offer=True, offer_refund_ratio=0.4),
            make_record(customer_id="B", treated=True, received_offer=False),
            make_record(customer_id="C", treated=False),
        ]
        self.assertEqual(iter_offer_ratios(records), [0.4])


class WaldRatioTests(unittest.TestCase):
    def test_wald_ratio_recovers_exact_linear_relation(self) -> None:
        instrument = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]
        endogenous = [0.30, 0.31, 0.29, 0.50, 0.49, 0.51]
        outcome = [2.0 * value for value in endogenous]
        self.assertAlmostEqual(wald_ratio(outcome, endogenous, instrument), 2.0, places=6)

    def test_constant_instrument_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "first-stage variation"):
            wald_ratio([1.0, 2.0, 3.0], [0.3, 0.4, 0.5], [1.0, 1.0, 1.0])

    def test_weak_instrument_is_rejected_when_first_stage_is_nearly_null(self) -> None:
        # 处理组与对照组的 endogenous 均值几乎相同：第一阶段相关接近 0，
        # 此时 Wald 比会被微小分母放大成噪声，必须拒绝而不是返回一个大数。
        instrument = [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0]
        endogenous = [
            100.0, 90.0, 110.0, 95.0, 105.0,
            100.000001, 90.000001, 110.000001, 95.000001, 105.000001,
        ]
        outcome = [1.0, 2.0, 1.5, 2.5, 1.2, 2.2, 1.8, 2.1, 1.4, 2.4]
        with self.assertRaisesRegex(ValueError, "first-stage variation"):
            wald_ratio(outcome, endogenous, instrument)

    def test_non_finite_input_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "finite"):
            wald_ratio([1.0, float("nan"), 3.0], [0.3, 0.4, 0.5], [0.0, 1.0, 0.0])


class CalibrationTests(unittest.TestCase):
    def test_calibration_finds_interior_optimum_inside_observed_range(self) -> None:
        # 接受率与寄回率互斥，二者之和不超过 1；δ 在中段最高，形成内点最优。
        points = [
            ResponsePoint(alpha=0.30, acceptance_rate=0.30, ship_back_rate=0.60, lcv_delta=0.00),
            ResponsePoint(alpha=0.40, acceptance_rate=0.42, ship_back_rate=0.50, lcv_delta=0.12),
            ResponsePoint(alpha=0.50, acceptance_rate=0.60, ship_back_rate=0.38, lcv_delta=0.02),
        ]
        result = calibrate_refund_ratio(
            points,
            order_value=30.0,
            processing_cost_rate=0.45,
            salvage_rate=0.10,
            baseline_lcv=15.0,
            traditional_ship_back_rate=0.62,
        )
        self.assertGreater(result.best_alpha, 0.35)
        self.assertLess(result.best_alpha, 0.46)
        self.assertFalse(result.boundary_optimum)
        self.assertGreaterEqual(result.best_alpha, result.observed_min_alpha)
        self.assertLessEqual(result.best_alpha, result.observed_max_alpha)

    def test_payoff_at_alpha_refuses_to_extrapolate(self) -> None:
        with self.assertRaisesRegex(ValueError, "outside the observed"):
            payoff_at_alpha(
                illustrative_response_points(),
                0.75,
                order_value=30.0,
                processing_cost_rate=0.45,
                salvage_rate=0.10,
                baseline_lcv=15.0,
            )

    def test_calibration_flags_boundary_when_optimum_is_at_the_edge(self) -> None:
        # 收益随 α 单调上升 → 最优落在观测上界，必须被标记为边界解而不是内点。
        points = [
            ResponsePoint(alpha=0.30, acceptance_rate=0.30, ship_back_rate=0.68, lcv_delta=0.00),
            ResponsePoint(alpha=0.50, acceptance_rate=0.40, ship_back_rate=0.58, lcv_delta=0.00),
        ]
        result = calibrate_refund_ratio(
            points,
            order_value=30.0,
            processing_cost_rate=0.45,
            salvage_rate=0.10,
            baseline_lcv=15.0,
            traditional_ship_back_rate=0.62,
        )
        self.assertTrue(result.boundary_optimum)
        self.assertAlmostEqual(result.best_alpha, 0.50, places=9)

    def test_calibration_deducts_claim_handling_cost(self) -> None:
        points = illustrative_response_points()
        kwargs = dict(
            order_value=30.0,
            processing_cost_rate=0.45,
            salvage_rate=0.10,
            baseline_lcv=15.0,
        )
        without = payoff_at_alpha(points, 0.41, **kwargs)
        with_cost = payoff_at_alpha(points, 0.41, claim_handling_cost=0.80, **kwargs)
        acceptance = 0.41
        self.assertAlmostEqual(without - with_cost, acceptance * 0.80, places=9)

    def test_payoff_rejects_inconsistent_rates(self) -> None:
        with self.assertRaisesRegex(ValueError, "cannot exceed one"):
            policy_payoff(
                0.4,
                order_value=30.0,
                acceptance_rate=0.7,
                ship_back_rate=0.5,
                processing_cost_rate=0.45,
                salvage_rate=0.10,
                baseline_lcv=15.0,
                lcv_delta=0.05,
            )

    def test_payoff_rejects_alpha_outside_unit_interval(self) -> None:
        with self.assertRaisesRegex(ValueError, r"alpha must be within"):
            policy_payoff(
                1.4,
                order_value=30.0,
                acceptance_rate=0.4,
                ship_back_rate=0.5,
                processing_cost_rate=0.45,
                salvage_rate=0.10,
                baseline_lcv=15.0,
                lcv_delta=0.05,
            )

    def test_traditional_payoff_matches_closed_form(self) -> None:
        value = traditional_payoff(
            order_value=30.0,
            ship_back_rate=0.62,
            processing_cost_rate=0.45,
            salvage_rate=0.10,
            baseline_lcv=15.0,
        )
        expected = 30.0 * (1.0 - 0.62 * (1.0 + 0.45 - 0.10)) + 15.0
        self.assertAlmostEqual(value, expected, places=9)


class ClaimRoutingTests(unittest.TestCase):
    def test_safety_reasons_always_route_to_human(self) -> None:
        for reason in sorted(SAFETY_REVIEW_REASONS):
            with self.subTest(reason=reason):
                self.assertEqual(route_claim(reason_code=reason), "human_review")

    def test_ambiguous_evidence_routes_to_human(self) -> None:
        self.assertEqual(
            route_claim(reason_code="poor_quality", ambiguous_evidence=True),
            "human_review",
        )

    def test_repeat_claims_route_to_human(self) -> None:
        self.assertEqual(
            route_claim(reason_code="color_not_as_described", prior_claims_30d=3),
            "human_review",
        )

    def test_ordinary_claim_is_policy_eligible(self) -> None:
        self.assertEqual(
            route_claim(reason_code="damaged_packaging", prior_claims_30d=1),
            "policy_eligible",
        )


class SimulationStabilityTests(unittest.TestCase):
    def test_simulator_control_arm_models_full_refund_on_ship_back(self) -> None:
        # 回归：控制组曾把 refund 设为 0（等于"不退款"），不是论文的传统退货。
        study = simulate_study(customers=400, seed=5)
        shipped = [
            record for record in study.records
            if not record.treated and record.refund_amount > 0.0
        ]
        self.assertTrue(shipped, "控制组应有寄回并全额退款的样本")
        for record in shipped:
            self.assertAlmostEqual(record.refund_amount, record.order_value, places=9)
            self.assertGreater(record.salvage_recovery, 0.0)

    def test_simulator_treated_offer_fields_are_consistent(self) -> None:
        study = simulate_study(customers=400, seed=7)
        for record in study.records:
            if not record.treated:
                self.assertFalse(record.received_offer)
                self.assertIsNone(record.offer_refund_ratio)
                continue
            if record.received_offer:
                self.assertIn(record.offer_refund_ratio, (0.30, 0.50))
            else:
                # 未收到 offer 的处理组回到传统路径：寄回则全额退款，否则不退款。
                self.assertIsNone(record.offer_refund_ratio)
                self.assertIn(
                    record.refund_amount, (0.0, record.order_value)
                )

    def test_simulation_is_deterministic_for_a_fixed_seed(self) -> None:
        first = simulate_study(customers=300, seed=11)
        second = simulate_study(customers=300, seed=11)
        self.assertEqual(first.true_itt_total_ntv, second.true_itt_total_ntv)
        self.assertEqual(
            [record.total_ntv for record in first.records],
            [record.total_ntv for record in second.records],
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)