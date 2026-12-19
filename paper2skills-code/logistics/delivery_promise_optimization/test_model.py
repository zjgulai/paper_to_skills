"""配送时效承诺优化模板测试。"""
from .model import (
    DeliveryRecord,
    DynamicAdjuster,
    HistoricalQuantileEstimator,
    PromiseOptimizer,
    generate_sample_records,
)


def _record(order_id: str, actual_days: float, **kwargs) -> DeliveryRecord:
    return DeliveryRecord(
        order_id=order_id,
        promised_days=kwargs.pop("promised_days", 10),
        actual_days=actual_days,
        route=kwargs.pop("route", "CN-US-LA"),
        season=kwargs.pop("season", "regular"),
        **kwargs,
    )


def test_quantile_estimator_sorted_index_and_filters():
    records = [
        _record("a", 5.0, route="R1", season="s1"),
        _record("b", 2.0, route="R1", season="s1"),
        _record("c", 9.0, route="R2", season="s1"),
    ]
    estimator = HistoricalQuantileEstimator()
    assert estimator.estimate(records, quantile=0.0) == 2.0
    assert estimator.estimate(records, quantile=0.5) == 5.0
    assert estimator.estimate(records, quantile=0.99, route="R1") == 5.0
    assert estimator.estimate(records, route="missing") == 7.0
    assert estimator.estimate([]) == 7.0
    assert estimator.estimate_by_groups(records, quantile=0.0) == {"R1|s1": 2.0, "R2|s1": 9.0}


def test_dynamic_adjuster_max_and_custom_factor():
    adjuster = DynamicAdjuster()
    assert adjuster.adjust(20.0) == 20.0
    assert adjuster.adjust(20.0, holiday=True, promo=True, weather=True) == 20.0 * 1.35
    assert adjuster.get_factor(holiday=True) == 1.35
    assert adjuster.adjust(20.0, custom_factor=0.5) == 10.0


def test_promise_optimizer_empty_and_boundary():
    optimizer = PromiseOptimizer(target_on_time_rate=0.95)
    empty = optimizer.optimize([])
    assert (empty.optimal_days, empty.actual_on_time_rate, empty.total_records) == (7, 0.0, 0)

    records = [_record(f"o{i}", 2.0) for i in range(4)] + [_record("late", 30.0)]
    result = optimizer.optimize(records)
    # 4/5 = 0.8 < 0.95 目标；必须承诺到最慢记录才满足约束。
    assert result.optimal_days == 30
    assert result.actual_on_time_rate == 1.0
    # 单一记录：2 天承诺恰好满足 100% 准时率。
    single = optimizer.optimize([_record("solo", 2.0)], holiday=True)
    assert single.optimal_days == 2
    assert single.actual_on_time_rate == 1.0
    assert single.adjusted_days == 2


def test_holiday_adjusted_days_derived_from_optimal():
    records = generate_sample_records(n=20, seed=7)
    optimizer = PromiseOptimizer(target_on_time_rate=0.95)
    normal = optimizer.optimize(records)
    holiday = optimizer.optimize(records, holiday=True)
    assert holiday.adjustment_factor == 1.35
    assert holiday.adjusted_days == int(normal.optimal_days * 1.35)
    assert holiday.actual_on_time_rate >= normal.target_on_time_rate
