"""Ising 购物篮选择下的商品组合优化（独立实现，不是论文复现）。

方法来源：Vasilyev, Maier & Seifert, "Assortment Optimization Given Basket
Shopping Behavior Using the Ising Model", Production and Operations Management,
DOI 10.1177/10591478261502217（本实现依据 arXiv:2502.16260v3，2026-10-20）。

论文的两个核心对象：

    p_θ(x | S) ∝ exp( Σ_{i∈S} θ_ii x_i + Σ_{i≠j, i,j∈S} x_i θ_ij x_j )
    R(S) = Σ_{x⊆S} p_θ(x | S) · Σ_{j∈x} r_j

即「顾客买的是一篮子商品，商品之间可以互补或替代」，下架一个商品会连带
压低与它互补的商品的销量——这是 MNL 类单件选择模型看不见的部分。

范围与取舍：

* 商品数不超过 ``MAX_ENUMERATION`` 时精确枚举分区函数与期望利润，作为 oracle；
* 超过上限时用系统扫描 Gibbs 采样估利润（论文 Algorithm 3 的 estimateProfit）；
* 组合优化实现论文 Algorithm 3 的模拟退火；
* 参数估计只提供小规模精确极大似然（≤10 个商品）；**没有实现论文的
  稀疏近似 MLE 与 DC 估计**——前者需要稀疏化调参，后者的闭式公式在提取文本
  中存在转写歧义。商品更多时请用论文方法估好参数再喂给本模块的优化器；
* 所有结论都是本实现的行为，不是论文数值的复现。
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Iterable, Sequence

# 精确枚举的规模上限。2^10 个子集、每个 O(k)，单次计算在毫秒级；
# 再大就换 Gibbs 采样——800 次全扫比 2^12 次枚举更快，代价是 MCMC 误差。
MAX_ENUMERATION = 10
# 穷举全部组合是 O(4^n)，只在更小的规模上做。
MAX_EXHAUSTIVE = 8
_EPS = 1e-12


class IsingModelError(ValueError):
    """参数或输入不满足契约时抛出，避免静默给出错误结论。"""


@dataclass(frozen=True)
class AssortmentResult:
    """一次组合优化的结果。"""

    assortment: frozenset[int]
    expected_profit: float
    evaluated: int

    def to_dict(self) -> dict[str, object]:
        return {
            "assortment": sorted(self.assortment),
            "expected_profit": round(self.expected_profit, 6),
            "evaluated": self.evaluated,
        }


class IsingBasketModel:
    """二元 Ising 购物篮选择模型。

    ``linear[i]`` 对应论文的 θ_ii（单品吸引力），``pair[(i, j)]``（i<j）对应
    对称的 θ_ij（互补为正、替代为负）。成对项按论文写法乘 2：
    Σ_{i≠j} x_i θ_ij x_j = 2 Σ_{i<j} θ_ij x_i x_j。
    """

    def __init__(
        self,
        linear: Sequence[float],
        pair: dict[tuple[int, int], float] | None = None,
    ) -> None:
        values = [float(v) for v in linear]
        if not values:
            raise IsingModelError("linear must not be empty")
        if not all(math.isfinite(v) for v in values):
            raise IsingModelError("linear must be finite")
        self.n = len(values)
        self.linear = values
        self.pair: dict[tuple[int, int], float] = {}
        for key, value in (pair or {}).items():
            i, j = int(key[0]), int(key[1])
            if i == j:
                raise IsingModelError("pair keys must be distinct products")
            if not (0 <= i < self.n and 0 <= j < self.n):
                raise IsingModelError(f"pair index out of range: {key}")
            if not math.isfinite(float(value)):
                raise IsingModelError("pair values must be finite")
            self.pair[(min(i, j), max(i, j))] = float(value)

    # ---- 基本量 -------------------------------------------------------

    def _log_weights(self, assortment: frozenset[int]) -> tuple[list[tuple[int, ...]], list[float]]:
        """增量枚举子集：每加一个商品只多算一遍它与已有商品的成对项。"""
        subsets: list[tuple[int, ...]] = [()]
        weights: list[float] = [0.0]
        for item in sorted(assortment):
            added_subsets: list[tuple[int, ...]] = []
            added_weights: list[float] = []
            for subset, weight in zip(subsets, weights):
                increment = self.linear[item] + 2.0 * sum(
                    self.pair.get((min(item, j), max(item, j)), 0.0) for j in subset
                )
                added_subsets.append(subset + (item,))
                added_weights.append(weight + increment)
            subsets += added_subsets
            weights += added_weights
        return subsets, weights

    def _log_weight(self, basket: Iterable[int]) -> float:
        items = tuple(basket)
        total = sum(self.linear[i] for i in items)
        for position, i in enumerate(items):
            for j in items[position + 1:]:
                total += 2.0 * self.pair.get((min(i, j), max(i, j)), 0.0)
        return total

    def _check_margins(self, margins: Sequence[float]) -> list[float]:
        values = [float(m) for m in margins]
        if len(values) != self.n:
            raise IsingModelError("margins length must match the model")
        if not all(math.isfinite(m) for m in values):
            raise IsingModelError("margins must be finite")
        return values

    def basket_probabilities(self, assortment: Iterable[int]) -> dict[tuple[int, ...], float]:
        """给定在售组合 S，枚举所有可能篮子的概率（含空篮）。"""
        active = frozenset(int(i) for i in assortment)
        if any(not 0 <= i < self.n for i in active):
            raise IsingModelError("assortment index out of range")
        if len(active) > MAX_ENUMERATION:
            raise IsingModelError(
                f"exact enumeration is limited to {MAX_ENUMERATION} products"
            )
        subsets, log_weights = self._log_weights(active)
        peak = max(log_weights)
        weights = [math.exp(value - peak) for value in log_weights]
        total = sum(weights)
        return {basket: weight / total for basket, weight in zip(subsets, weights)}

    def expected_profit(
        self,
        assortment: Iterable[int],
        margins: Sequence[float],
    ) -> float:
        """R(S) 的精确值：枚举全部篮子。商品数超过上限时拒绝，不做近似。"""
        values = self._check_margins(margins)
        active = frozenset(int(i) for i in assortment)
        if not active:
            return 0.0
        total = 0.0
        for basket, probability in self.basket_probabilities(active).items():
            if basket:
                total += probability * sum(values[i] for i in basket)
        return total

    def gibbs_profit(
        self,
        assortment: Iterable[int],
        margins: Sequence[float],
        *,
        sweeps: int = 800,
        burn_in: int = 200,
        rng: random.Random | None = None,
    ) -> float:
        """用系统扫描 Gibbs 采样估计 R(S)（论文 Algorithm 3 的 estimateProfit）。

        给定 x_{-i} 时 x_i 的条件分布是 logistic：
        P(x_i = 1 | x_{-i}) = σ(θ_ii + 2 Σ_{j≠i} θ_ij x_j)，因此每次全扫都是精确条件抽样。
        在售集合很大、无法枚举时用它替代 ``expected_profit``。

        这是 MCMC 估计，不是精确值：强互补（θ 接近 1）的篮子上默认参数的误差
        约 1%，比较两个接近的候选组合时要调大 ``sweeps``。
        """
        values = self._check_margins(margins)
        active = sorted({int(i) for i in assortment})
        if not active:
            return 0.0
        if any(not 0 <= i < self.n for i in active):
            raise IsingModelError("assortment index out of range")
        if sweeps <= burn_in or burn_in < 0:
            raise IsingModelError("need 0 <= burn_in < sweeps")

        generator = rng or random.Random(20261105)
        state = {i: generator.random() < 0.5 for i in active}
        neighbours = {
            i: [(j, self.pair.get((min(i, j), max(i, j)), 0.0)) for j in active if j != i]
            for i in active
        }
        total = 0.0
        kept = 0
        for sweep in range(sweeps):
            for i in active:
                field = self.linear[i] + 2.0 * sum(
                    weight for j, weight in neighbours[i] if state[j]
                )
                field = max(min(field, 30.0), -30.0)
                state[i] = generator.random() < 1.0 / (1.0 + math.exp(-field))
            if sweep >= burn_in:
                total += sum(values[i] for i in active if state[i])
                kept += 1
        return total / kept

    def profit(
        self,
        assortment: Iterable[int],
        margins: Sequence[float],
        *,
        rng: random.Random | None = None,
    ) -> float:
        """按在售商品数自动选择：能枚举就精确算，否则 Gibbs 采样。"""
        # 先把可迭代对象固化一次：生成器被 len() 消费掉后，下一个分支会看到空集合。
        active = frozenset(int(i) for i in assortment)
        if len(active) <= MAX_ENUMERATION:
            return self.expected_profit(active, margins)
        return self.gibbs_profit(active, margins, rng=rng)

    # ---- 优化 ---------------------------------------------------------

    def best_assortment_exact(self, margins: Sequence[float]) -> AssortmentResult:
        """穷举全部 2^n 个组合，作为小规模 oracle 与测试基准。"""
        if self.n > MAX_EXHAUSTIVE:
            raise IsingModelError(
                f"exhaustive search is limited to {MAX_EXHAUSTIVE} products"
            )
        self._check_margins(margins)
        best = AssortmentResult(frozenset(), 0.0, 0)
        evaluated = 0
        for mask in range(1, 1 << self.n):
            assortment = frozenset(i for i in range(self.n) if mask >> i & 1)
            profit = self.expected_profit(assortment, margins)
            evaluated += 1
            if profit > best.expected_profit:
                best = AssortmentResult(assortment, profit, evaluated)
        return AssortmentResult(best.assortment, best.expected_profit, evaluated)

    def simulated_annealing(
        self,
        margins: Sequence[float],
        *,
        start: Iterable[int] | None = None,
        temperatures: int = 2000,
        objective_step: float | None = None,
        p_min: float = 0.01,
        p_max: float = 0.6,
        seed: int = 20261105,
    ) -> AssortmentResult:
        """论文 Algorithm 3：单商品增删邻域 + 线性降温的模拟退火。

        ``objective_step`` 是论文的 dobj（邻域内目标函数的典型增幅）。不给就用
        最大单品毛利的绝对值当尺度——量纲一致，且不需要额外调参。
        """
        values = self._check_margins(margins)
        if temperatures <= 0:
            raise IsingModelError("temperatures must be positive")
        if not 0.0 < p_min < p_max < 1.0:
            raise IsingModelError("need 0 < p_min < p_max < 1")

        if objective_step is None:
            scale = max(abs(m) for m in values) if values else 1.0
        else:
            scale = float(objective_step)
        if not math.isfinite(scale) or scale <= _EPS:
            raise IsingModelError("objective_step must be a positive finite number")

        rng = random.Random(seed)
        current = frozenset(int(i) for i in (start if start is not None else range(self.n)))
        current_profit = self.profit(current, values, rng=rng)
        best, best_profit = current, current_profit
        evaluated = 1
        temperature = -scale / math.log(p_max)

        for step in range(1, temperatures + 1):
            item = rng.randrange(self.n)
            candidate = current - {item} if item in current else current | {item}
            candidate_profit = self.profit(candidate, values, rng=rng)
            evaluated += 1
            if candidate_profit > current_profit:
                current, current_profit = candidate, candidate_profit
            elif temperature > _EPS:
                if rng.random() < math.exp((candidate_profit - current_profit) / temperature):
                    current, current_profit = candidate, candidate_profit
            if current_profit > best_profit:
                best, best_profit = current, current_profit
            temperature = -scale / math.log(
                p_max + (p_min - p_max) * step / temperatures
            )

        return AssortmentResult(best, best_profit, evaluated)

    def revenue_ordered_assortment(self, margins: Sequence[float]) -> AssortmentResult:
        """论文的 revenue-ordered 基准：按毛利降序，扫前缀取期望利润最高的 k。"""
        values = self._check_margins(margins)
        order = sorted(range(self.n), key=lambda i: (-values[i], i))
        rng = random.Random(20261105)  # 同一随机流比较各前缀，降低比较噪声
        best = AssortmentResult(frozenset(), 0.0, 0)
        for size in range(1, self.n + 1):
            assortment = frozenset(order[:size])
            profit = self.profit(assortment, values, rng=rng)
            if profit > best.expected_profit:
                best = AssortmentResult(assortment, profit, size)
        return best


# ---- 参数估计 ---------------------------------------------------------


def _sufficient_statistics(
    model: IsingBasketModel,
    observed: Sequence[tuple[int, ...]],
) -> tuple[float, list[float], dict[tuple[int, int], float]]:
    """一次枚举同时给出对数似然与模型矩，避免重复计算分区函数。"""
    probabilities = model.basket_probabilities(frozenset(range(model.n)))
    mean = [0.0] * model.n
    pair: dict[tuple[int, int], float] = {}
    log_likelihood = 0.0
    for basket in observed:
        probability = probabilities[basket]
        log_likelihood += math.log(max(probability, 1e-300))
    for basket, probability in probabilities.items():
        for i in basket:
            mean[i] += probability
        for position, i in enumerate(basket):
            for j in basket[position + 1:]:
                pair[(i, j)] = pair.get((i, j), 0.0) + probability
    return log_likelihood, mean, pair


def fit_exact_mle(
    baskets: Sequence[Iterable[int]],
    n_products: int,
    *,
    iterations: int = 1500,
    tolerance: float = 1e-6,
) -> IsingBasketModel:
    """精确极大似然（枚举分区函数），仅适用于小规模。

    指数族模型的 MLE 等价于让模型矩匹配经验矩。这里用带回溯线搜索的梯度上升：
    步长只在似然真的上升时被接受，否则减半。固定步长的版本在强互补参数下会振荡
    发散——这是实测结果，不是假设。

    代价：每轮迭代要枚举 2^n 个子集，n=8 在秒级，n=10 需要十几秒。

    从未同时出现过的商品对，其 θ_ij 的似然随 θ_ij → −∞ 单调上升，没有有限最优
    解。本实现把这些对**固定为 0**（等价于「不禁止共现」的先验），这是刻意的
    正则化，不是 MLE 的解。
    """
    if n_products <= 0:
        raise IsingModelError("n_products must be positive")
    if n_products > MAX_ENUMERATION:
        raise IsingModelError(f"exact MLE is limited to {MAX_ENUMERATION} products")
    observed = [tuple(sorted({int(i) for i in basket})) for basket in baskets]
    if not observed:
        raise IsingModelError("baskets must not be empty")
    for basket in observed:
        if any(not 0 <= i < n_products for i in basket):
            raise IsingModelError("basket index out of range")

    count = len(observed)
    empirical_mean = [0.0] * n_products
    empirical_pair: dict[tuple[int, int], float] = {}
    for basket in observed:
        for i in basket:
            empirical_mean[i] += 1.0 / count
        for position, i in enumerate(basket):
            for j in basket[position + 1:]:
                empirical_pair[(i, j)] = empirical_pair.get((i, j), 0.0) + 1.0 / count

    linear = [0.0] * n_products
    pair = {key: 0.0 for key in empirical_pair}
    model = IsingBasketModel(linear, pair)
    log_likelihood, model_mean, model_pair = _sufficient_statistics(model, observed)
    step = 0.5

    for _ in range(iterations):
        mean_gap = [empirical_mean[i] - model_mean[i] for i in range(n_products)]
        pair_gap = {key: empirical_pair[key] - model_pair.get(key, 0.0) for key in pair}
        largest = max(
            [abs(value) for value in mean_gap] + [abs(value) for value in pair_gap.values()]
        )
        if largest < tolerance:
            return model

        # 指数族的对数似然对 θ_ij 的梯度带因子 2（成对项在指数上是 2θ_ij x_i x_j）。
        grad_pair = {key: 2.0 * gap for key, gap in pair_gap.items()}
        while True:
            candidate = IsingBasketModel(
                [value + step * gap for value, gap in zip(linear, mean_gap)],
                {key: pair[key] + step * grad_pair[key] for key in pair},
            )
            stats = _sufficient_statistics(candidate, observed)
            # 似然是 O(1e4) 量级，改进量小到浮点分辨率以下时按相对容差接受。
            if stats[0] >= log_likelihood - 1e-12 * max(1.0, abs(log_likelihood)):
                break
            step /= 2.0
            if step < 1e-10:
                raise IsingModelError(
                    "exact MLE line search stalled; the moment system may be degenerate"
                )

        model, log_likelihood = candidate, stats[0]
        _, model_mean, model_pair = stats
        linear, pair = candidate.linear, dict(candidate.pair)
        step = min(step * 1.5, 4.0)

    raise IsingModelError(
        "exact MLE did not converge; the moment system may be degenerate"
    )
