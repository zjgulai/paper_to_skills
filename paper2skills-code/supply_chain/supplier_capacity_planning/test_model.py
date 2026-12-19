"""供应商产能规划确定性测试。"""
import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")

from model import SKUPlan, SupplierSpec, pareto_supplier_split, rolling_horizon_plan


def make_skus():
    return [
        SKUPlan("high", [60.0, 60.0, 60.0], 0.5, 5, 0.2, 30.0),
        SKUPlan("low", [40.0, 40.0, 40.0], 0.1, 150, 0.4, 20.0),
    ]


def test_priority_score_floor_and_reliability():
    high, low = make_skus()
    assert high.priority_score == pytest.approx(0.5 * (1 - 5 / 200) * 0.8)
    assert low.priority_score == pytest.approx(0.1 * (1 - 150 / 200) * 0.6)
    floor = SKUPlan("floor", [1.0], 0.4, 500, 2.0, 10.0)
    assert floor.priority_score == pytest.approx(0.4 * 0.1 * 0.5)  # 两个因子均触底
    supplier = SupplierSpec("S", 100, 30.0, 7, 0.22)
    assert supplier.reliability_score == pytest.approx(0.78)


def test_rolling_horizon_allocates_by_priority_and_flags_gap():
    plan = rolling_horizon_plan(make_skus(), monthly_capacity=50, horizon=2)
    assert len(plan["plans"]) == 2
    first = plan["plans"][0]
    assert first["month"] == 1
    assert first["total_demand"] == 100
    assert first["capacity_util"] == 2.0
    assert first["gap"] == 50
    # 高优先级 SKU 先拿满 50，低优先级分不到产能。
    assert first["allocated"] == {"high": 50, "low": 0}
    assert first["rush_order_needed"] == 50
    assert first["strategy"] == "随机规划"
    assert plan["total_rush_cost"] > 0


def test_rolling_horizon_no_gap_for_small_demand():
    plan = rolling_horizon_plan(make_skus(), monthly_capacity=200, horizon=1)
    month = plan["plans"][0]
    assert month["gap"] == 0
    assert month["rush_order_needed"] == 0
    assert plan["total_rush_cost"] == 0
    assert month["strategy"] == "MRP"


def test_pareto_split_endpoints_and_optimal_flag():
    primary = SupplierSpec("primary", 1000, 30.0, 7, 0.2)
    backup = SupplierSpec("backup", 1000, 34.0, 7, 0.0)
    points = pareto_supplier_split(100, primary, backup, 30.0, 50.0, n_points=3)
    assert [p["primary_qty"] for p in points] == [0, 50, 100]
    assert points[0]["total_cost"] == 3400  # 全部备供
    assert points[-1]["total_cost"] == 3000  # 全部主供
    assert points[0]["delay_risk"] == 0.0
    assert points[-1]["delay_risk"] == pytest.approx(0.2, abs=0.001)
    optimal = [p for p in points if p["is_optimal"]]
    assert len(optimal) == 1
    assert optimal[0]["total_expected_cost"] == min(p["total_expected_cost"] for p in points)


if __name__ == "__main__":
    test_priority_score_floor_and_reliability()
    test_rolling_horizon_allocates_by_priority_and_flags_gap()
    test_rolling_horizon_no_gap_for_small_demand()
    test_pareto_split_endpoints_and_optimal_flag()
    print("OK")
