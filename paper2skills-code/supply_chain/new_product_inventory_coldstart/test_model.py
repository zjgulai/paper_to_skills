"""new_product_inventory_coldstart 确定性测试：相似度排序、先验与 Bass 公式边界。"""
import math
import sys
from pathlib import Path

import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import (  # noqa: E402
    AnalogSKU,
    NewProductSpec,
    bass_initial_order,
    find_analog_skus,
    residual_tree_prior,
)


def test_find_analog_skus_ranks_same_category_and_tier_first():
    new = NewProductSpec("NEW", unit_price=100, category="sterilizer", price_tier="premium", launch_month=3)
    exact = AnalogSKU("EXACT", [100, 100], 100.0, "sterilizer", 3, "premium")
    other_cat = AnalogSKU("OTHER", [200, 200], 100.0, "accessory", 3, "premium")
    ranked = find_analog_skus(new, [other_cat, exact], n_analogs=2)
    assert ranked[0][0].sku_id == "EXACT"
    # 类别+价格段+价格距离全中 = 0.5+0.2+0.3 = 1.0。
    assert ranked[0][1] == 1.0
    assert ranked[1][0].sku_id == "OTHER"


def test_find_analog_skus_respects_n_analogs_boundary():
    new = NewProductSpec("NEW", 100, "sterilizer", "premium", 3)
    catalog = [AnalogSKU(f"A{i}", [10], 100.0, "sterilizer", 3, "premium") for i in range(4)]
    assert len(find_analog_skus(new, catalog, n_analogs=2)) == 2
    assert find_analog_skus(new, [], n_analogs=3) == []


def test_residual_tree_prior_weighted_and_zero_similarity_fallback():
    a = AnalogSKU("A", [100, 100], 100.0, "x", 1, "prem")
    b = AnalogSKU("B", [200, 200], 100.0, "x", 1, "prem")
    mu, sigma = residual_tree_prior([(a, 0.5), (b, 0.5)])
    assert mu == pytest.approx(150.0)
    assert sigma == pytest.approx(0.0)
    assert residual_tree_prior([]) == (100.0, 50.0)


def test_bass_initial_order_exact_formula_and_zero_potential():
    # m=3000, p=0.018, q=0.32, LT=1.5, conservative=0.35
    peak = 3000 * (0.018 + 0.32) ** 2 / (4 * 0.32)
    result = bass_initial_order(3000, p=0.018, q=0.32, lead_time_months=1.5)
    assert result["peak_monthly_demand"] == round(peak)
    assert result["recommended_first_order"] == round(peak * 1.5 * 0.35)
    assert result["months_to_peak"] == pytest.approx(round(math.log(0.32 / 0.018) / 0.338, 1))

    zero = bass_initial_order(0)
    assert zero["peak_monthly_demand"] == 0
    assert zero["recommended_first_order"] == 0


if __name__ == "__main__":
    test_find_analog_skus_ranks_same_category_and_tier_first()
    test_find_analog_skus_respects_n_analogs_boundary()
    test_residual_tree_prior_weighted_and_zero_similarity_fallback()
    test_bass_initial_order_exact_formula_and_zero_potential()
    print("OK")
