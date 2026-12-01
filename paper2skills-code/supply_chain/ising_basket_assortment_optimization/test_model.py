"""Ising 组合优化的行为测试（仅标准库）。

测试的重点不是「跑通」，而是几条会直接改变业务结论的性质：
互补品让单品毛利排序失效；亏损品可能是必上架品；Gibbs 估计与精确值的偏差有界。
"""

from __future__ import annotations

import math
import unittest

from model import (
    MAX_ENUMERATION,
    MAX_EXHAUSTIVE,
    AssortmentResult,
    IsingBasketModel,
    IsingModelError,
    fit_exact_mle,
)


def independent_model(linear: list[float]) -> IsingBasketModel:
    return IsingBasketModel(linear)


class TestBasketProbabilities(unittest.TestCase):
    def test_probabilities_sum_to_one(self):
        model = IsingBasketModel([0.3, -0.2, 1.1], {(0, 1): 0.7, (1, 2): -0.4})
        probabilities = model.basket_probabilities(frozenset(range(3)))
        self.assertAlmostEqual(sum(probabilities.values()), 1.0, places=12)
        self.assertEqual(len(probabilities), 8)

    def test_empty_assortment_has_only_the_empty_basket(self):
        model = IsingBasketModel([1.0, 2.0])
        self.assertEqual(model.basket_probabilities(frozenset()), {(): 1.0})

    def test_independent_model_factorises(self):
        # θ_ij = 0 时各商品独立，篮子概率等于单品概率之积。
        linear = [0.5, -0.3]
        model = independent_model(linear)
        singles = [math.exp(a) / (1.0 + math.exp(a)) for a in linear]
        probabilities = model.basket_probabilities(frozenset({0, 1}))
        self.assertAlmostEqual(probabilities[()], (1 - singles[0]) * (1 - singles[1]), places=12)
        self.assertAlmostEqual(probabilities[(0,)], singles[0] * (1 - singles[1]), places=12)
        self.assertAlmostEqual(probabilities[(1,)], (1 - singles[0]) * singles[1], places=12)
        self.assertAlmostEqual(probabilities[(0, 1)], singles[0] * singles[1], places=12)

    def test_pair_term_carries_factor_two(self):
        # 论文写 Σ_{i≠j} x_i θ_ij x_j，等价于 2 Σ_{i<j} θ_ij x_i x_j。
        a, b, c = 0.5, -0.3, 0.8
        model = IsingBasketModel([a, b], {(0, 1): c})
        probabilities = model.basket_probabilities(frozenset({0, 1}))
        weights = {
            (): 1.0,
            (0,): math.exp(a),
            (1,): math.exp(b),
            (0, 1): math.exp(a + b + 2 * c),
        }
        total = sum(weights.values())
        for basket, weight in weights.items():
            self.assertAlmostEqual(probabilities[basket], weight / total, places=12)

    def test_pair_key_order_does_not_matter(self):
        forward = IsingBasketModel([0.1, 0.2], {(0, 1): 0.9})
        backward = IsingBasketModel([0.1, 0.2], {(1, 0): 0.9})
        self.assertEqual(
            forward.basket_probabilities(frozenset({0, 1})),
            backward.basket_probabilities(frozenset({0, 1})),
        )


class TestValidation(unittest.TestCase):
    def test_empty_linear_rejected(self):
        with self.assertRaises(IsingModelError):
            IsingBasketModel([])

    def test_non_finite_linear_rejected(self):
        with self.assertRaises(IsingModelError):
            IsingBasketModel([0.1, float("nan")])

    def test_self_pair_rejected(self):
        with self.assertRaises(IsingModelError):
            IsingBasketModel([0.1, 0.2], {(1, 1): 0.5})

    def test_out_of_range_pair_rejected(self):
        with self.assertRaises(IsingModelError):
            IsingBasketModel([0.1, 0.2], {(0, 5): 0.5})

    def test_margins_length_mismatch_rejected(self):
        with self.assertRaises(IsingModelError):
            IsingBasketModel([0.1, 0.2]).expected_profit(frozenset({0}), [1.0])

    def test_non_finite_margins_rejected(self):
        with self.assertRaises(IsingModelError):
            IsingBasketModel([0.1, 0.2]).expected_profit(
                frozenset({0}), [1.0, float("inf")]
            )

    def test_assortment_index_out_of_range_rejected(self):
        with self.assertRaises(IsingModelError):
            IsingBasketModel([0.1, 0.2]).expected_profit(frozenset({0, 7}), [1.0, 1.0])

    def test_enumeration_limit_enforced(self):
        model = IsingBasketModel([0.1] * (MAX_ENUMERATION + 1))
        with self.assertRaises(IsingModelError):
            model.expected_profit(frozenset(range(MAX_ENUMERATION + 1)), [1.0] * (MAX_ENUMERATION + 1))

    def test_exhaustive_limit_enforced(self):
        size = MAX_EXHAUSTIVE + 1
        with self.assertRaises(IsingModelError):
            IsingBasketModel([0.1] * size).best_assortment_exact([1.0] * size)


class TestExpectedProfit(unittest.TestCase):
    def test_hand_computed_independent_case(self):
        # 两个商品、θ 全为 0 → 各自以 1/2 概率被买；毛利 3 与 5。
        model = IsingBasketModel([0.0, 0.0])
        self.assertAlmostEqual(
            model.expected_profit(frozenset({0, 1}), [3.0, 5.0]), 4.0, places=12
        )

    def test_dropping_a_product_removes_its_baskets(self):
        model = IsingBasketModel([0.0, 0.0])
        # 只上架 0：顾客要么买 0（概率 1/2），要么空手；期望 1.5。
        self.assertAlmostEqual(
            model.expected_profit(frozenset({0}), [3.0, 5.0]), 1.5, places=12
        )

    def test_empty_assortment_earns_nothing(self):
        self.assertEqual(IsingBasketModel([1.0, 2.0]).expected_profit(frozenset(), [9.0, 9.0]), 0.0)

    def test_complementarity_raises_joint_profit_above_independent_sum(self):
        complementary = IsingBasketModel([0.0, 0.0], {(0, 1): 1.0})
        independent = IsingBasketModel([0.0, 0.0])
        margins = [3.0, 5.0]
        self.assertGreater(
            complementary.expected_profit(frozenset({0, 1}), margins),
            independent.expected_profit(frozenset({0, 1}), margins),
        )

    def test_substitution_lowers_joint_profit_below_independent_sum(self):
        substitutes = IsingBasketModel([0.0, 0.0], {(0, 1): -1.0})
        independent = IsingBasketModel([0.0, 0.0])
        margins = [3.0, 5.0]
        self.assertLess(
            substitutes.expected_profit(frozenset({0, 1}), margins),
            independent.expected_profit(frozenset({0, 1}), margins),
        )


class TestExhaustiveSearch(unittest.TestCase):
    def test_complementary_pair_beats_either_single(self):
        # 单品都很弱（θ=-2），但一起买很强（θ_12=+2）；毛利各 1 元。
        model = IsingBasketModel([-2.0, -2.0], {(0, 1): 2.0})
        result = model.best_assortment_exact([1.0, 1.0])
        self.assertEqual(result.assortment, frozenset({0, 1}))
        self.assertAlmostEqual(result.expected_profit, 1.0, places=6)

    def test_loss_leader_is_optimal_despite_negative_margin(self):
        # 商品 0 亏 1 元，但它把商品 1（毛利 10）带起来；单看毛利会砍掉它。
        model = IsingBasketModel([-2.0, -2.0], {(0, 1): 3.0})
        result = model.best_assortment_exact([-1.0, 10.0])
        self.assertIn(0, result.assortment)
        alone = model.expected_profit(frozenset({1}), [-1.0, 10.0])
        self.assertGreater(result.expected_profit, alone)

    def test_returns_empty_when_nothing_is_profitable(self):
        model = IsingBasketModel([-5.0, -5.0])
        result = model.best_assortment_exact([-1.0, -1.0])
        self.assertEqual(result.assortment, frozenset())
        self.assertEqual(result.expected_profit, 0.0)

    def test_evaluated_counts_every_non_empty_assortment(self):
        result = IsingBasketModel([0.1, 0.2, 0.3]).best_assortment_exact([1.0, 1.0, 1.0])
        self.assertEqual(result.evaluated, 7)


class TestRevenueOrderedBenchmark(unittest.TestCase):
    def test_prefix_family_cannot_skip_a_harmful_item(self):
        # 毛利排序是 A(9) > C(2) > B(1)。前缀只能是 {A}、{A,C}、{A,C,B}，
        # 无法表达「跳过 C 但保留 B」；扫描结果落在全上架，而最优是 {A,B}。
        model = IsingBasketModel([0.9, 0.6, 0.5], {(0, 1): 1.0, (0, 2): -1.4})
        margins = [9.0, 1.0, 2.0]
        heuristic = model.revenue_ordered_assortment(margins)
        optimal = model.best_assortment_exact(margins)
        self.assertEqual(heuristic.assortment, frozenset({0, 1, 2}))
        self.assertEqual(optimal.assortment, frozenset({0, 1}))
        self.assertGreater(optimal.expected_profit, heuristic.expected_profit)

    def test_single_product_margins_are_ordered(self):
        model = IsingBasketModel([0.0, 0.0, 0.0])
        result = model.revenue_ordered_assortment([1.0, 5.0, 3.0])
        self.assertEqual(result.assortment, frozenset({0, 1, 2}))
        self.assertEqual(result.evaluated, 3)


class TestMarginalContribution(unittest.TestCase):
    def test_complement_contributes_more_than_its_own_margin(self):
        model = IsingBasketModel([0.9, 0.6, 0.5], {(0, 1): 1.0, (0, 2): -1.4})
        margins = [9.0, 1.0, 2.0]
        alone = model.expected_profit(frozenset({0}), margins)
        with_b = model.expected_profit(frozenset({0, 1}), margins)
        self.assertGreater(with_b - alone, margins[1])

    def test_substitute_can_have_negative_marginal_contribution(self):
        model = IsingBasketModel([0.9, 0.6, 0.5], {(0, 1): 1.0, (0, 2): -1.4})
        margins = [9.0, 1.0, 2.0]
        with_b = model.expected_profit(frozenset({0, 1}), margins)
        all_in = model.expected_profit(frozenset({0, 1, 2}), margins)
        self.assertLess(all_in - with_b, 0.0)
        self.assertGreater(margins[2], 0.0)


class TestSimulatedAnnealing(unittest.TestCase):
    def test_matches_exhaustive_on_small_instances(self):
        model = IsingBasketModel(
            [0.9, 0.6, 0.5, -0.4, 0.2],
            {(0, 1): 1.0, (0, 2): -1.4, (1, 2): -0.2, (3, 4): 0.8},
        )
        margins = [9.0, 8.0, 2.0, 1.0, 4.0]
        optimal = model.best_assortment_exact(margins)
        for seed in (1, 7, 20261105):
            result = model.simulated_annealing(margins, temperatures=600, seed=seed)
            self.assertAlmostEqual(result.expected_profit, optimal.expected_profit, places=9)

    def test_same_seed_is_reproducible(self):
        model = IsingBasketModel([0.3, 0.4, 0.5], {(0, 1): 0.6})
        first = model.simulated_annealing([3.0, 2.0, 1.0], seed=42)
        second = model.simulated_annealing([3.0, 2.0, 1.0], seed=42)
        self.assertEqual(first, second)

    def test_rejects_inverted_acceptance_probabilities(self):
        with self.assertRaises(IsingModelError):
            IsingBasketModel([0.1]).simulated_annealing([1.0], p_min=0.9, p_max=0.1)

    def test_rejects_non_positive_temperatures(self):
        with self.assertRaises(IsingModelError):
            IsingBasketModel([0.1]).simulated_annealing([1.0], temperatures=0)

    def test_rejects_zero_objective_step(self):
        with self.assertRaises(IsingModelError):
            IsingBasketModel([0.1]).simulated_annealing([1.0], objective_step=0.0)

    def test_custom_start_is_respected_when_it_is_already_optimal(self):
        model = IsingBasketModel([-2.0, -2.0], {(0, 1): 2.0})
        result = model.simulated_annealing([1.0, 1.0], start={0, 1}, temperatures=50)
        self.assertEqual(result.assortment, frozenset({0, 1}))


class TestGibbsProfit(unittest.TestCase):
    def test_independent_model_is_exact_up_to_sampling_error(self):
        model = IsingBasketModel([0.0] * 4)
        exact = model.expected_profit(frozenset(range(4)), [1.0, 2.0, 3.0, 4.0])
        approximate = model.gibbs_profit(frozenset(range(4)), [1.0, 2.0, 3.0, 4.0])
        self.assertAlmostEqual(approximate, exact, delta=0.1 * abs(exact))

    def test_coupled_model_stays_within_five_percent(self):
        model = IsingBasketModel([0.5] * 6, {(i, i + 1): 0.9 for i in range(5)})
        margins = [1.0, 2.0, 0.5, 1.5, 0.8, 3.0]
        exact = model.expected_profit(frozenset(range(6)), margins)
        approximate = model.gibbs_profit(
            frozenset(range(6)), margins, sweeps=4000, burn_in=800
        )
        self.assertAlmostEqual(approximate, exact, delta=0.05 * abs(exact))

    def test_empty_assortment_returns_zero(self):
        self.assertEqual(IsingBasketModel([0.5]).gibbs_profit(frozenset(), [1.0]), 0.0)

    def test_invalid_burn_in_rejected(self):
        with self.assertRaises(IsingModelError):
            IsingBasketModel([0.5]).gibbs_profit(frozenset({0}), [1.0], sweeps=10, burn_in=10)


class TestProfitDispatch(unittest.TestCase):
    def test_small_assortment_uses_exact_value(self):
        model = IsingBasketModel([0.4, 0.2], {(0, 1): 0.7})
        margins = [3.0, 4.0]
        self.assertEqual(
            model.profit(frozenset({0, 1}), margins),
            model.expected_profit(frozenset({0, 1}), margins),
        )

    def test_large_catalogue_sampling_matches_analytic_value(self):
        # 超过枚举上限时走 Gibbs。θ 全为 0 时各商品独立、p=1/2，期望毛利可解析算出，
        # 因此这条断言同时验证了「确实派发到采样」与「采样无系统性偏差」。
        size = MAX_ENUMERATION + 2
        model = IsingBasketModel([0.0] * size)
        margins = [float(i + 1) for i in range(size)]
        expected = sum(0.5 * margin for margin in margins)
        self.assertAlmostEqual(
            model.profit(frozenset(range(size)), margins), expected, delta=0.05 * expected
        )

    def test_profit_accepts_generator_input(self):
        # 生成器只能消费一次：先 len(frozenset(...)) 再传给下一层会变成空集合。
        model = IsingBasketModel([0.0, 0.0])
        margins = [3.0, 5.0]
        self.assertEqual(
            model.profit((i for i in range(2)), margins), model.profit([0, 1], margins)
        )
        self.assertAlmostEqual(model.profit((i for i in range(2)), margins), 4.0, places=12)


class TestExactMLE(unittest.TestCase):
    def test_recovers_generating_parameters(self):
        truth = IsingBasketModel([0.8, 0.4, 0.1], {(0, 1): 1.2, (1, 2): 0.3})
        probabilities = truth.basket_probabilities(frozenset(range(3)))
        baskets = list(probabilities)
        import random

        rng = random.Random(11)
        sample = rng.choices(baskets, weights=list(probabilities.values()), k=20000)
        fitted = fit_exact_mle(sample, 3)
        for index, expected in enumerate(truth.linear):
            self.assertAlmostEqual(fitted.linear[index], expected, delta=0.2)
        self.assertAlmostEqual(fitted.pair[(0, 1)], 1.2, delta=0.25)
        self.assertAlmostEqual(fitted.pair[(1, 2)], 0.3, delta=0.25)

    def test_unobserved_pairs_are_dropped_not_driven_to_minus_infinity(self):
        # 任意两个商品都从未同时出现：似然随 θ_ij → -∞ 单调上升，没有有限解。
        # 本实现把这些对直接排除（等价于 θ_ij = 0），只拟合单品项。
        baskets = [(0,), (1,), (2,)] * 50
        fitted = fit_exact_mle(baskets, 3)
        self.assertEqual(fitted.pair, {})
        for index in range(3):
            self.assertAlmostEqual(fitted.linear[index], math.log(0.5), places=4)
        probabilities = fitted.basket_probabilities(frozenset(range(3)))
        for index in range(3):
            marginal = sum(p for basket, p in probabilities.items() if index in basket)
            self.assertAlmostEqual(marginal, 1.0 / 3.0, places=4)

    def test_rejects_zero_products(self):
        with self.assertRaises(IsingModelError):
            fit_exact_mle([(0,)], 0)

    def test_rejects_empty_baskets(self):
        with self.assertRaises(IsingModelError):
            fit_exact_mle([], 2)

    def test_rejects_out_of_range_basket_index(self):
        with self.assertRaises(IsingModelError):
            fit_exact_mle([(0, 3)], 2)

    def test_rejects_too_many_products(self):
        with self.assertRaises(IsingModelError):
            fit_exact_mle([(0,)], MAX_ENUMERATION + 1)


class TestAssortmentResult(unittest.TestCase):
    def test_to_dict_sorts_the_assortment(self):
        result = AssortmentResult(frozenset({2, 0}), 1.23456789, 5)
        self.assertEqual(result.to_dict()["assortment"], [0, 2])
        self.assertEqual(result.to_dict()["expected_profit"], 1.234568)


if __name__ == "__main__":
    unittest.main(verbosity=2)
