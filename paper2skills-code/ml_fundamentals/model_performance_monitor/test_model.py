"""模型性能监控确定性测试。"""
import pytest

pytest.importorskip("numpy")
pytest.importorskip("pandas")
pytest.importorskip("scipy")

from model import (
    DeployDecision,
    ModelHealth,
    PerformanceWindow,
    assess_window_health,
    compute_csi,
    get_baseline_excluding_promo,
    shadow_comparison,
)


def test_window_current_uses_last_seven_values():
    window = PerformanceWindow("auc", [0.5] * 10 + [0.9] * 7, baseline=0.9, window_days=17)
    assert window.current == pytest.approx(0.9)
    assert window.degradation_pct == pytest.approx(0.0)


def test_assess_window_health_thresholds_and_edge():
    assert assess_window_health(PerformanceWindow("auc", [0.94] * 7, 1.0, 7))[0] is ModelHealth.CRITICAL
    assert assess_window_health(PerformanceWindow("auc", [0.97] * 7, 1.0, 7))[0] is ModelHealth.WARNING
    assert assess_window_health(PerformanceWindow("auc", [1.0] * 7, 1.0, 7))[0] is ModelHealth.HEALTHY
    assert assess_window_health(PerformanceWindow("auc", [1.0] * 7, 0.0, 7))[0] is ModelHealth.HEALTHY


def test_baseline_excludes_promo_months_and_empty_history():
    values = [10.0, 20.0, 30.0, 40.0]
    dates = ["2026-06-01", "2026-07-01", "2026-11-01", "2026-12-01"]
    assert get_baseline_excluding_promo(values, dates) == 20.0
    assert get_baseline_excluding_promo(values, dates, promo_months=[6, 7, 11, 12]) == 25.0


def test_compute_csi_identical_distributions_is_zero():
    preds = [0.1] * 50 + [0.9] * 50
    assert compute_csi(preds, preds) == pytest.approx(0.0, abs=1e-6)


def test_shadow_comparison_unequal_sample_decision():
    np = pytest.importorskip("numpy")
    actuals = np.array([100.0] * 8)
    result = shadow_comparison(
        champion_preds=np.array([110.0] * 8),
        challenger_preds=np.array([100.0] * 8),
        actuals=actuals,
    )
    assert result.champion_metric == pytest.approx(10.0)
    assert result.challenger_metric == pytest.approx(0.0)
    assert result.improvement_pct == pytest.approx(100.0)
    assert result.decision is DeployDecision.GO
