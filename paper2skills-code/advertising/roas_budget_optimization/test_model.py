"""ROAS 预算优化确定性测试。"""
import pytest

pytest.importorskip("numpy")
pytest.importorskip("pandas")
pytest.importorskip("scipy")

from .model import ROASOptimizer


def test_fit_curve_recovers_power_law_and_predictions():
    opt = ROASOptimizer()
    a, b = opt.fit_spend_revenue_curve("ch", [1, 4, 9, 16], [2, 4, 6, 8])
    assert a == pytest.approx(2.0, abs=1e-6)
    assert b == pytest.approx(0.5, abs=1e-6)
    assert opt.predict_revenue("ch", 25) == pytest.approx(10.0, abs=1e-6)
    assert opt.marginal_roas("ch", 4) == pytest.approx(0.5, abs=1e-6)


def test_unknown_channel_predictions_are_zero():
    opt = ROASOptimizer()
    assert opt.predict_revenue("missing", 100) == 0
    assert opt.marginal_roas("missing", 100) == 0


def test_compare_scenarios_computes_roas():
    opt = ROASOptimizer()
    opt.fit_spend_revenue_curve("A", [1, 4], [2, 4])
    df = opt.compare_scenarios(["A"], {"equal": {"A": 4}})
    assert list(df["scenario"]) == ["equal"]
    assert df.iloc[0]["total_spend"] == 4
    assert df.iloc[0]["roas"] == pytest.approx(1.0, abs=1e-6)


if __name__ == "__main__":
    test_fit_curve_recovers_power_law_and_predictions()
    test_unknown_channel_predictions_are_zero()
    test_compare_scenarios_computes_roas()
    print("OK")
