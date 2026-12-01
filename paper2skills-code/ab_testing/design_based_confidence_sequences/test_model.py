"""置信序列的行为测试（仅标准库）。

重点不是「跑通」，而是几条会直接改变停时决策的性质：
半宽按 1/sqrt(n·t) 收缩而不是 1/(n·t)；零效应下整条路径同时覆盖；
倾向分贴边时拒绝而不是静默放大权重。
"""

from __future__ import annotations

import math
import random
import unittest

from model import (
    ConfidenceSequence,
    ConfidenceSequenceError,
    Interval,
    decide,
    eta_squared_for,
    ipw_estimate,
    lambert_w_minus_one,
    variance_bound,
)


class TestLambertW(unittest.TestCase):
    def test_inverse_property(self):
        for z in (-0.001, -0.01, -0.1, -0.3):
            w = lambert_w_minus_one(z)
            self.assertAlmostEqual(w * math.exp(w), z, places=10)
            self.assertLessEqual(w, -1.0)

    def test_rejects_positive_argument(self):
        with self.assertRaises(ConfidenceSequenceError):
            lambert_w_minus_one(0.1)

    def test_rejects_below_domain(self):
        with self.assertRaises(ConfidenceSequenceError):
            lambert_w_minus_one(-1.0)


class TestEtaSelection(unittest.TestCase):
    def test_satisfies_first_order_condition(self):
        # Appendix F 的一阶条件：S·η² + 1 = -W₋₁(-α²/e)，论文按 S=t* 归一。
        # 不用硬编码数值，直接验条件，避免把实现自身输出当论文值。
        for alpha in (0.01, 0.05, 0.10, 0.30):
            for t_star in (5, 10, 40):
                eta2 = eta_squared_for(alpha, t_star)
                self.assertAlmostEqual(
                    t_star * eta2 + 1.0,
                    -lambert_w_minus_one(-(alpha ** 2) / math.e),
                    places=9,
                )

    def test_minimises_width_at_t_star(self):
        # 数值验算：S=t* 归一后，该 η² 确实是 t* 时刻半宽的极小点。
        alpha, t_star = 0.05, 10
        eta2 = eta_squared_for(alpha, t_star)

        def width(x):
            scaled = t_star * x + 1.0
            return math.sqrt(scaled / x * math.log(scaled / alpha ** 2)) / t_star

        best = width(eta2)
        for factor in (0.5, 0.8, 1.25, 2.0):
            self.assertGreater(width(eta2 * factor), best)

    def test_works_for_large_alpha(self):
        # 参数写成 -α²·e 时 α≥1/e 会无解；-α²/e 不会。
        self.assertGreater(eta_squared_for(0.5, 10), 0.0)

    def test_smaller_alpha_needs_larger_eta(self):
        self.assertGreater(eta_squared_for(0.01, 10), eta_squared_for(0.05, 10))

    def test_larger_t_star_shrinks_eta(self):
        self.assertLess(eta_squared_for(0.05, 40), eta_squared_for(0.05, 10))

    def test_rejects_non_integer_t_star(self):
        for bad in (float("nan"), float("inf"), 2.5):
            with self.assertRaises(ConfidenceSequenceError):
                eta_squared_for(0.05, bad)

    def test_rejects_bad_alpha(self):
        with self.assertRaises(ConfidenceSequenceError):
            eta_squared_for(0.0, 10)


class TestEstimators(unittest.TestCase):
    def test_ipw_hand_computed(self):
        self.assertAlmostEqual(ipw_estimate(1, 2.0, 0.5), 4.0)
        self.assertAlmostEqual(ipw_estimate(0, 2.0, 0.5), -4.0)
        self.assertAlmostEqual(ipw_estimate(1, 3.0, 0.25), 12.0)

    def test_ipw_is_unbiased_under_randomization(self):
        # W ~ Bernoulli(p) 时 E[τ̂] = E[Y(1)] − E[Y(0)] = 0（零效应）。
        rng = random.Random(7)
        total = 0.0
        draws = 20000
        for _ in range(draws):
            w = 1 if rng.random() < 0.3 else 0
            y = 1.0 if rng.random() < 0.08 else 0.0
            total += ipw_estimate(w, y, 0.3)
        self.assertAlmostEqual(total / draws, 0.0, delta=0.01)

    def test_variance_bound_formula(self):
        self.assertAlmostEqual(variance_bound(1, 2.0, 0.5), 16.0)
        self.assertAlmostEqual(variance_bound(0, 2.0, 0.5), 16.0)
        self.assertAlmostEqual(variance_bound(1, 3.0, 0.25), 144.0)

    def test_propensity_at_boundary_rejected(self):
        # Assumption 2.1：倾向分必须远离 0 和 1。
        for p in (0.0, 1.0, -0.1, 1.2):
            with self.assertRaises(ConfidenceSequenceError):
                ipw_estimate(1, 1.0, p)
            with self.assertRaises(ConfidenceSequenceError):
                variance_bound(0, 1.0, p)

    def test_non_finite_outcome_rejected(self):
        with self.assertRaises(ConfidenceSequenceError):
            ipw_estimate(1, float("nan"), 0.5)

    def test_extreme_propensity_rejected(self):
        # 只检查 0<p<1 不够：p=1e-300 会让 Y²/p² 溢出或除零。
        for p in (1e-300, 1e-12, 1.0 - 1e-12):
            with self.assertRaises(ConfidenceSequenceError):
                ipw_estimate(1, 1.0, p)
            with self.assertRaises(ConfidenceSequenceError):
                variance_bound(1, 1.0, p)

    def test_infinite_eta_rejected(self):
        with self.assertRaises(ConfidenceSequenceError):
            ConfidenceSequence(eta_squared=float("inf"))

    def test_tiny_eta_rejected_at_update(self):
        with self.assertRaises(ConfidenceSequenceError):
            ConfidenceSequence(eta_squared=1e-320).update([0.0], [1.0])

    def test_bool_treatment_rejected(self):
        with self.assertRaises(ConfidenceSequenceError):
            ipw_estimate(True, 1.0, 0.5)

    def test_lambert_handles_tiny_alpha(self):
        # alpha 很小时根处导数极小，绝对判据会误判为不收敛。
        self.assertAlmostEqual(eta_squared_for(1e-6, 10) > 0, True)

    def test_non_finite_interval_rejected(self):
        iv = Interval(float("nan"), float("nan"), float("nan"), 10, 1000)
        with self.assertRaises(ConfidenceSequenceError):
            decide(iv, delta_harm=0.01, delta_gain=0.005)

    def test_non_finite_thresholds_rejected(self):
        iv = Interval(0.0, -0.001, 0.001, 10, 1000)
        for harm, gain in ((float("nan"), 0.005), (0.01, float("inf"))):
            with self.assertRaises(ConfidenceSequenceError):
                decide(iv, delta_harm=harm, delta_gain=gain)


class TestScaling(unittest.TestCase):
    def _half(self, cells: int, periods: int = 1) -> float:
        cs = ConfidenceSequence(alpha=0.05)
        iv = None
        for _ in range(periods):
            iv = cs.update([0.01] * (cells // periods), [1.0] * (cells // periods))
        assert iv is not None
        return iv.half_width

    def test_width_shrinks_like_inverse_sqrt(self):
        # 4 倍样本 → 半宽约减半（1/sqrt）。若错实现成 1/n，比值会是 0.25。
        ratio = self._half(400) / self._half(100)
        self.assertAlmostEqual(ratio, 0.53, delta=0.05)

    def test_sixteen_times_sample_quarters_the_width(self):
        ratio = self._half(1600) / self._half(100)
        self.assertAlmostEqual(ratio, 0.28, delta=0.05)

    def test_equal_cells_give_equal_width(self):
        # 1/(t·n) 与单元格总数一一对应：总单元格相同则半宽相同，与分成几期无关。
        self.assertAlmostEqual(self._half(1000, periods=10), self._half(1000, periods=1), places=12)

    def test_staggered_period_sizes_rejected(self):
        cs = ConfidenceSequence()
        cs.update([1.0, 1.0], [1.0, 1.0])
        with self.assertRaises(ConfidenceSequenceError):
            cs.update([1.0], [1.0])


class TestRunningMean(unittest.TestCase):
    def test_estimate_equals_cell_average(self):
        cs = ConfidenceSequence(alpha=0.05)
        cs.update([1.0, 3.0], [1.0, 1.0])
        iv = cs.update([2.0, 2.0], [1.0, 1.0])
        self.assertAlmostEqual(iv.estimate, 2.0)
        self.assertEqual(iv.periods, 2)
        self.assertEqual(iv.cells, 4)

    def test_empty_period_rejected(self):
        with self.assertRaises(ConfidenceSequenceError):
            ConfidenceSequence().update([], [])

    def test_mismatched_lengths_rejected(self):
        with self.assertRaises(ConfidenceSequenceError):
            ConfidenceSequence().update([1.0], [1.0, 2.0])

    def test_negative_variance_rejected(self):
        with self.assertRaises(ConfidenceSequenceError):
            ConfidenceSequence().update([1.0], [-1.0])

    def test_interval_before_data_rejected(self):
        with self.assertRaises(ConfidenceSequenceError):
            ConfidenceSequence().interval()


class TestCoverage(unittest.TestCase):
    """零效应下的 time-uniform 覆盖：整条路径同时覆盖，不是每个时点各自覆盖。"""

    def _simulate_path(self, rng, periods: int = 10, per_period: int = 200) -> ConfidenceSequence:
        cs = ConfidenceSequence(alpha=0.05)
        for _ in range(periods):
            estimates, variances = [], []
            for _ in range(per_period):
                w = 1 if rng.random() < 0.5 else 0
                y = 1.0 if rng.random() < 0.08 else 0.0
                estimates.append(ipw_estimate(w, y, 0.5))
                variances.append(variance_bound(w, y, 0.5))
            cs.update(estimates, variances)
        return cs

    def _path_covers_every_prefix(self, rng, periods=10, per_period=200) -> bool:
        """整条路径同时覆盖：任一前缀时点漏掉就算失败。"""
        cs = ConfidenceSequence(alpha=0.05)
        for _ in range(periods):
            estimates, variances = [], []
            for _ in range(per_period):
                w = 1 if rng.random() < 0.5 else 0
                y = 1.0 if rng.random() < 0.08 else 0.0
                estimates.append(ipw_estimate(w, y, 0.5))
                variances.append(variance_bound(w, y, 0.5))
            iv = cs.update(estimates, variances)
            if not (iv.lower <= 0.0 <= iv.upper):
                return False
        return True

    def test_zero_effect_path_coverage(self):
        # time-uniform 的含义是「所有时点同时覆盖」，不是只看末期。
        rng = random.Random(20261105)
        runs, covered = 200, 0
        for _ in range(runs):
            if self._path_covers_every_prefix(rng):
                covered += 1
        # 名义 α=0.05；保守方差界通常给更高覆盖。低于 0.95 说明序列或检验有问题。
        self.assertGreaterEqual(covered / runs, 0.95)

    def test_detects_a_real_effect(self):
        rng = random.Random(11)
        cs = ConfidenceSequence(alpha=0.05)
        stopped = None
        for period in range(1, 61):
            estimates, variances = [], []
            for _ in range(2000):
                w = 1 if rng.random() < 0.5 else 0
                prob = 0.06 if w else 0.08  # CVR 8% → 6%
                y = 1.0 if rng.random() < prob else 0.0
                estimates.append(ipw_estimate(w, y, 0.5))
                variances.append(variance_bound(w, y, 0.5))
            iv = cs.update(estimates, variances)
            if decide(iv, delta_harm=0.01, delta_gain=0.005, t_min=1) == "stop_rollback":
                stopped = period
                break
        self.assertIsNotNone(stopped, "真实负效应应在 60 期内被检出")
        self.assertLessEqual(stopped, 25)


class TestDecision(unittest.TestCase):
    def _iv(self, estimate, half, periods=10):
        return Interval(estimate, estimate - half, estimate + half, periods, 4000)

    def test_not_rollback_when_only_part_of_interval_exceeds_harm(self):
        # 区间 [−1.8pp, −0.2pp]、δ_harm=1pp：显著为负，但真实效应可能只有 −0.2pp，
        # 仍在可接受范围内，不能判回滚。
        iv = Interval(-0.010, -0.018, -0.002, 10, 4000)
        self.assertNotEqual(decide(iv, delta_harm=0.01, delta_gain=0.005), "stop_rollback")

    def test_rollback_when_clearly_harmful(self):
        self.assertEqual(
            decide(self._iv(-0.02, 0.004), delta_harm=0.01, delta_gain=0.005),
            "stop_rollback",
        )

    def test_scale_when_clearly_positive(self):
        self.assertEqual(
            decide(self._iv(0.012, 0.003), delta_harm=0.01, delta_gain=0.005),
            "stop_scale",
        )

    def test_futile_when_inside_indifference_band(self):
        self.assertEqual(
            decide(self._iv(0.0, 0.003), delta_harm=0.01, delta_gain=0.005),
            "stop_futile",
        )

    def test_continue_when_undecided(self):
        self.assertEqual(
            decide(self._iv(0.002, 0.004), delta_harm=0.01, delta_gain=0.005),
            "continue",
        )

    def test_t_min_rejects_non_integer(self):
        iv = Interval(0.0, -0.001, 0.001, 10, 1000)
        for bad in (float("nan"), -5, 2.5):
            with self.assertRaises(ConfidenceSequenceError):
                decide(iv, delta_harm=0.01, delta_gain=0.005, t_min=bad)

    def test_rejects_malformed_interval(self):
        with self.assertRaises(ConfidenceSequenceError):
            decide(Interval(0.0, 0.01, -0.01, 10, 1000), delta_harm=0.01, delta_gain=0.005)

    def test_bool_is_not_an_int(self):
        iv = Interval(0.0, -0.001, 0.001, 10, 1000)
        with self.assertRaises(ConfidenceSequenceError):
            decide(iv, delta_harm=0.01, delta_gain=0.005, t_min=True)

    def test_t_min_blocks_early_stop(self):
        self.assertEqual(
            decide(self._iv(-0.05, 0.002, periods=3), delta_harm=0.01, delta_gain=0.005, t_min=5),
            "continue",
        )

    def test_rejects_non_positive_thresholds(self):
        with self.assertRaises(ConfidenceSequenceError):
            decide(self._iv(0.0, 0.001), delta_harm=0.0, delta_gain=0.005)


if __name__ == "__main__":
    unittest.main(verbosity=2)
