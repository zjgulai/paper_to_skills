"""uplift_churn_prediction 确定性测试：Qini/AUUC 指标与数据生成器。"""
import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("pandas")
pytest.importorskip("sklearn")
from model import (
    CustomerUpliftAnalyzer,
    UpliftMetrics,
    create_sample_customers,
)


def test_qini_curve_monotonic_thresholds():
    y = np.array([1, 0, 1, 0, 1, 0])
    uplift = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    treatment = np.array([1, 0, 1, 0, 1, 0])
    thresholds, qini = UpliftMetrics.qini_curve(y, uplift, treatment)
    assert len(thresholds) == len(qini) == 6
    assert thresholds[0] == pytest.approx(1 / 6)
    assert thresholds[-1] == pytest.approx(1.0)
    assert float(qini[-1]) == pytest.approx(3.0)


def test_qini_coefficient_all_failures_boundary():
    y = np.zeros(4)
    uplift = np.array([0.1, 0.2, 0.3, 0.4])
    treatment = np.array([1, 0, 1, 0])
    assert UpliftMetrics.qini_coefficient(y, uplift, treatment) == 0


def test_auuc_full_treatment_path():
    y = np.array([0, 1, 0, 1])
    uplift = np.array([0.4, 0.3, 0.2, 0.1])
    treatment = np.ones(4)
    auuc = UpliftMetrics.auuc(y, uplift, treatment)
    assert auuc > 0


def test_create_sample_customers_and_analyzer_rejects_unknown():
    customers = create_sample_customers(10)
    assert len(customers) == 10
    assert all(0 <= c.features[0] <= 1 for c in customers)
    assert all(c.treatment in (0, 1) and c.outcome in (0, 1) for c in customers)
    with pytest.raises(ValueError):
        CustomerUpliftAnalyzer("unknown-model")
