"""demand_forecasting_supply_chain 确定性测试：分层协调公式与预测守卫。"""
import sys
from pathlib import Path

import pytest

pytest.importorskip("numpy")
pytest.importorskip("pandas")
pytest.importorskip("sklearn")

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import SupplyChainDemandForecaster, hierarchical_reconcile  # noqa: E402


def test_hierarchical_reconcile_uses_total_and_proportions():
    preds = {"A": 30.0, "B": 70.0}
    # 总预测 100，按比例 0.4/0.6 重分配。
    result = hierarchical_reconcile(preds, {"A": 0.4, "B": 0.6})
    assert result == {"A": 40.0, "B": 60.0}
    assert sum(result.values()) == 100.0


def test_hierarchical_reconcile_missing_proportion_falls_back_to_share():
    result = hierarchical_reconcile({"A": 25.0, "B": 75.0}, {"A": 0.5})
    # B 无历史比例 → 用 pred/total = 0.75 作为比例。
    assert result["A"] == 50.0
    assert result["B"] == 75.0


def test_predict_before_fit_raises():
    forecaster = SupplyChainDemandForecaster()
    with pytest.raises(ValueError, match="not fitted"):
        forecaster.predict(None)


if __name__ == "__main__":
    test_hierarchical_reconcile_uses_total_and_proportions()
    test_hierarchical_reconcile_missing_proportion_falls_back_to_share()
    print("OK")
