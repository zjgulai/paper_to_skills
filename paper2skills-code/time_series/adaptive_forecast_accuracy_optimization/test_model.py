"""自适应预测误差修正与精度指标测试。"""
import math

import pytest

pytest.importorskip("numpy")

from model import AdaptiveForecastOptimizer


def test_update_with_zero_error_and_empty_metrics_boundary():
    opt = AdaptiveForecastOptimizer(alpha=0.15, window=3, cusum_threshold=2.0)
    result = opt.update(100.0, 100.0)
    assert result["error"] == 0.0
    assert result["rel_error_pct"] == 0.0
    assert result["drift_detected"] is False
    assert result["bias_correction"] == 0.0
    assert opt.get_accuracy_metrics([], []) == {}
    # 恰好预测的修正不改变输出。
    assert opt.correct_forecast(100.0) == 100.0


def test_update_detects_persistent_drift_and_accumulates_correction():
    opt = AdaptiveForecastOptimizer(alpha=0.2, window=5, cusum_threshold=0.5)
    corrections = []
    for _ in range(8):
        corrections.append(opt.update(150.0, 100.0))
    assert any(r["drift_detected"] for r in corrections)
    assert len(opt.drift_events) >= 1
    assert opt.bias_correction == pytest.approx(0.2 * 0.5 * len(opt.drift_events), abs=1e-6)
    assert opt.correct_forecast(100.0) > 100.0


def test_correct_forecast_floor_at_zero():
    opt = AdaptiveForecastOptimizer(alpha=1.0, window=1, cusum_threshold=0.0)
    opt.update(1.0, 100.0)  # 大幅负误差 → 负向偏差修正
    assert opt.bias_correction < 0
    assert opt.correct_forecast(100.0) >= 0


def test_accuracy_metrics_hand_computed():
    opt = AdaptiveForecastOptimizer()
    metrics = opt.get_accuracy_metrics([100.0, 200.0], [110.0, 180.0])
    assert metrics["mape"] == pytest.approx(10.0)  # (10% + 10%) / 2 * 100
    assert metrics["mae"] == pytest.approx(15.0)
    assert metrics["rmse"] == pytest.approx(math.sqrt((10**2 + 20**2) / 2), abs=0.01)


if __name__ == "__main__":
    test_update_with_zero_error_and_empty_metrics_boundary()
    test_update_detects_persistent_drift_and_accumulates_correction()
    test_correct_forecast_floor_at_zero()
    test_accuracy_metrics_hand_computed()
    print("OK")
