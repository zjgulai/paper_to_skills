"""共形风险量化确定性测试（纯标准库）。"""
from .model import (
    CalibrationRecord,
    ConformalPredictor,
    PredictionInterval,
)


def test_calibration_record_uses_absolute_error():
    rec = CalibrationRecord(actual_value=7.0, predicted_value=10.0)
    assert rec.nonconformity_score == 3.0


def test_interval_quantiles_and_coverage_guarantee():
    predictor = ConformalPredictor()
    predictor.calibrate([CalibrationRecord(v, 10.0) for v in (10, 12, 14, 16)])
    interval = predictor.predict_interval(100.0, alpha=0.1)
    assert (interval.lower, interval.upper) == (94.0, 106.0)
    assert interval.value_at_quantile(0.0) == 94.0
    assert interval.value_at_quantile(0.5) == 100.0
    assert interval.coverage_guarantee == 0.9
    # alpha 越大区间越窄
    assert predictor.predict_interval(100.0, alpha=0.5).upper < interval.upper


def test_boundary_errors():
    predictor = ConformalPredictor()
    try:
        predictor.predict_interval(1.0)
    except RuntimeError as exc:
        assert "calibrate" in str(exc)
    else:
        raise AssertionError("未校准必须抛 RuntimeError")

    try:
        predictor.calibrate([])
    except ValueError:
        pass
    else:
        raise AssertionError("空校准集必须抛 ValueError")

    predictor.calibrate([CalibrationRecord(10, 10)])
    try:
        predictor.predict_interval(10.0, alpha=0)
    except ValueError:
        pass
    else:
        raise AssertionError("alpha=0 必须抛 ValueError")

    interval = PredictionInterval(10, 9, 11, 0.1, 0.9)
    try:
        interval.value_at_quantile(1.5)
    except ValueError:
        pass
    else:
        raise AssertionError("越界分位数必须抛 ValueError")


def test_verify_coverage_counts_in_range():
    predictor = ConformalPredictor()
    predictor.calibrate([CalibrationRecord(v, 10.0) for v in (10, 12, 14, 16)])
    coverage = predictor.verify_coverage(
        [CalibrationRecord(11.0, 10.0), CalibrationRecord(50.0, 10.0)], alpha=0.1
    )
    assert coverage == 0.5


if __name__ == "__main__":
    test_calibration_record_uses_absolute_error()
    test_interval_quantiles_and_coverage_guarantee()
    test_boundary_errors()
    test_verify_coverage_counts_in_range()
    print("OK")
