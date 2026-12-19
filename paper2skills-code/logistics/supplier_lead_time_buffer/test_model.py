"""供应商交货期缓冲模板测试。"""
from datetime import date, timedelta

import pytest

from .model import (
    BufferStockCalculator,
    LeadTimeDistributionEstimator,
    LeadTimeRecord,
)


def _records() -> list[LeadTimeRecord]:
    records = []
    for i in range(12):
        month = 2 if i < 6 else 11
        lt = 20 + (i % 6) * 2 + (10 if i >= 6 else 0)
        order = date(2024, month, 1)
        records.append(LeadTimeRecord(
            supplier_id="SUP-1",
            order_date=order,
            actual_delivery_date=order + timedelta(days=lt),
            expected_delivery_date=order + timedelta(days=28),
        ))
    return records


def test_lead_time_record_properties():
    record = _records()[0]
    assert record.month == 2
    assert record.actual_lead_time_days == 20
    assert record.delay_days == -8


def test_estimator_quantile_and_seasonal_factor():
    estimator = LeadTimeDistributionEstimator(_records())
    assert estimator.estimate_quantile(0.0) == 20
    assert estimator.estimate_quantile(1.0) == 40
    # 6 条淡季 + 6 条旺季：P95 旺季严格大于淡季。
    assert estimator.estimate_quantile(0.95, "peak") > estimator.estimate_quantile(0.95, "off")
    assert estimator.seasonal_factor(0.95) == pytest.approx(
        estimator.estimate_quantile(0.95, "peak") / estimator.estimate_quantile(0.95, "off")
    )
    summary = estimator.summary()
    assert summary["sample_count"] == 12
    assert summary["peak_sample_count"] == 6


def test_estimator_rejects_too_few_records_and_empty_quantile():
    with pytest.raises(ValueError, match="记录数量不足"):
        LeadTimeDistributionEstimator(_records()[:9])
    estimator = LeadTimeDistributionEstimator(_records())
    with pytest.raises(ValueError, match="数据为空"):
        estimator._quantile([], 0.5)


def test_buffer_calculation_and_input_validation():
    estimator = LeadTimeDistributionEstimator(_records())
    calculator = BufferStockCalculator(estimator, daily_demand=10.0)
    result = calculator.calculate(service_level=0.95, season="all", apply_seasonal_factor=False)
    assert result.buffer_days == pytest.approx(round(result.target_quantile_days - result.median_lead_time_days, 1))
    assert result.buffer_stock_units == pytest.approx(result.buffer_days * 10.0)
    assert result.seasonal_factor == 1.0

    peak = calculator.calculate(service_level=0.95, season="peak")
    # 计算先按四舍五入的缓冲天数和季节因子得出结果再取整。
    assert peak.buffer_stock_units == pytest.approx(
        round(peak.buffer_days * 10.0 * round(estimator.seasonal_factor(0.95), 3))
    )
    with pytest.raises(ValueError, match="日均需求"):
        BufferStockCalculator(estimator, daily_demand=0)
