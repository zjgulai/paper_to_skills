"""价格弹性估计的确定性单元测试。"""
import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("numpy")
pytest.importorskip("pandas")
pytest.importorskip("scipy")

_spec = importlib.util.spec_from_file_location(
    "test_model_" + Path(__file__).parent.name, Path(__file__).parent / "model.py"
)
model = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(model)
classify_elasticity = model.classify_elasticity
promotion_roi_analysis = model.promotion_roi_analysis



def test_classify_elasticity_boundaries():
    assert classify_elasticity(-0.3)[0] == "强非弹性"
    assert classify_elasticity(-0.8) == ("弱非弹性", "温和提价，品牌溢价策略", "可提价5-10%，观察BSR变化")
    assert classify_elasticity(1.2)[0] == "中等弹性"
    assert classify_elasticity(-2.0)[0] == "强弹性"
    assert classify_elasticity(0.5)[0] == "弱非弹性"  # 边界 e<1.0


def test_promotion_roi_no_discount_is_baseline():
    pd = pytest.importorskip("pandas")
    roi_df, optimal = promotion_roi_analysis(
        price_base=100, cost=60, elasticity=-2.0, demand_base=100,
        discount_rates=[0.0],
    )
    assert isinstance(roi_df, pd.DataFrame)
    assert optimal["discount_pct"] == 0
    assert optimal["price"] == 100
    assert optimal["demand"] == 100
    assert optimal["profit"] == 4000
    assert optimal["incremental_profit"] == 0


def test_promotion_roi_optimal_discount_positive_elasticity():
    _, optimal = promotion_roi_analysis(
        price_base=100, cost=60, elasticity=-2.0, demand_base=100,
        discount_rates=[0.0, 0.1, 0.2, 0.3],
    )
    # 弹性 -2：小幅折扣放量增利，30% 折扣过大反而亏
    assert 0 < optimal["discount_pct"] <= 20
    assert optimal["incremental_profit"] > 0
    assert optimal["price"] == pytest.approx(100 * (1 - optimal["discount_pct"] / 100))


def test_promotion_roi_inelastic_discount_hurts():
    _, optimal = promotion_roi_analysis(
        price_base=100, cost=60, elasticity=-0.2, demand_base=100,
        discount_rates=[0.0, 0.1, 0.2],
    )
    assert optimal["discount_pct"] == 0  # 非弹性商品不应打折


if __name__ == "__main__":
    test_classify_elasticity_boundaries()
    test_promotion_roi_no_discount_is_baseline()
    test_promotion_roi_optimal_discount_positive_elasticity()
    test_promotion_roi_inelastic_discount_hurts()
    print("OK")
