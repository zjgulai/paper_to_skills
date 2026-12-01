"""合成数据演示：Ising 购物篮模型下的组合优化。

场景是母婴跨境的一个奶瓶小类，3 个 SKU：

* A 宽口径奶瓶，单件毛利 9 元
* B 配套奶嘴，1 元（与 A 互补）
* C 低价奶瓶，2 元（替代 A）

数据由已知参数的 Ising 模型生成。演示三件事：参数能被估回；模拟退火能命中
穷举最优；**单件毛利不等于商品对组合的边际贡献**——B 的边际贡献是自身毛利的
2.85 倍，C 的边际贡献是负的。不是论文实验数据。
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from model import IsingBasketModel, fit_exact_mle  # noqa: E402

SKUS = ["A-宽口径奶瓶", "B-配套奶嘴", "C-低价奶瓶"]
MARGINS = [9.0, 1.0, 2.0]
TRUE_LINEAR = [0.9, 0.6, 0.5]
TRUE_PAIR = {(0, 1): 1.0, (0, 2): -1.4}


def simulate_baskets(
    model: IsingBasketModel,
    *,
    customers: int = 20000,
    seed: int = 20261105,
) -> list[tuple[int, ...]]:
    """按模型分布抽购物篮。空篮也保留——不买的顾客同样携带信息。"""
    probabilities = model.basket_probabilities(frozenset(range(model.n)))
    baskets = list(probabilities)
    rng = random.Random(seed)
    return rng.choices(baskets, weights=list(probabilities.values()), k=customers)


def main() -> int:
    truth = IsingBasketModel(TRUE_LINEAR, TRUE_PAIR)
    fitted = fit_exact_mle(simulate_baskets(truth), len(SKUS))

    print("=== 参数恢复（真值 → 估计）===")
    for index, name in enumerate(SKUS):
        print(f"θ_{name[:1]}  {TRUE_LINEAR[index]:+.2f} → {fitted.linear[index]:+.2f}")
    for key, value in sorted(TRUE_PAIR.items()):
        print(f"θ_({key[0]},{key[1]}) {value:+.2f} → {fitted.pair.get(key, 0.0):+.2f}")

    alone = truth.expected_profit(frozenset({0}), MARGINS)
    with_b = truth.expected_profit(frozenset({0, 1}), MARGINS)
    all_in = truth.expected_profit(frozenset({0, 1, 2}), MARGINS)

    print("\n=== 组合与边际贡献（元/顾客）===")
    print(f"{'只上 A':22s} {alone:6.3f}")
    print(f"{'A + B':22s} {with_b:6.3f}")
    print(f"{'全部上架 A + B + C':22s} {all_in:6.3f}")
    print(f"B 的边际贡献 {with_b - alone:+.3f}（自身毛利 {MARGINS[1]:.1f}）")
    print(f"C 的边际贡献 {all_in - with_b:+.3f}（自身毛利 {MARGINS[2]:.1f}）")

    optimal = truth.best_assortment_exact(MARGINS)
    heuristic = truth.revenue_ordered_assortment(MARGINS)
    annealed = truth.simulated_annealing(MARGINS, seed=20261105)
    print("\n=== 三个方案 ===")
    print(f"{'穷举最优':10s} {sorted(optimal.assortment)} → {optimal.expected_profit:6.3f}")
    print(f"{'全上架':10s} {sorted(range(len(SKUS)))} → {all_in:6.3f}")
    print(f"{'毛利排序基准':10s} {sorted(heuristic.assortment)} → {heuristic.expected_profit:6.3f}")
    print(f"{'模拟退火':10s} {sorted(annealed.assortment)} → {annealed.expected_profit:6.3f}")

    # 决策口径：这是「每次到店决策」的期望毛利，不含流量、库存与合规成本。
    print(f"\n最优相对全上架: {optimal.expected_profit - all_in:+.3f} 元/顾客")
    print("口径: 期望毛利，非净利润；不含流量、库存与合规成本。")

    assert optimal.assortment == frozenset({0, 1})
    assert annealed.expected_profit == optimal.expected_profit
    assert with_b - alone > MARGINS[1], "互补品的边际贡献应高于自身毛利"
    assert all_in - with_b < 0, "替代品的边际贡献应为负"
    print("\n[✓] demo ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
