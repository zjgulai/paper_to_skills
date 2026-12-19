"""dynamic_lot_sizing_moq 确定性测试：凑量判据、Wagner-Whitin 边界与单期订货。"""
import sys
from pathlib import Path

import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import LotSizingParams, should_jump_to_discount, wagner_whitin_allunits  # noqa: E402


def make_params(**overrides):
    defaults = dict(
        sku_id="SKU-X", demand_mean=233, demand_std=60,
        unit_price_normal=35.0, unit_price_discount=30.8,
        discount_moq=1000, min_order_qty=500,
    )
    defaults.update(overrides)
    return LotSizingParams(**defaults)


def test_holding_cost_and_jump_criterion():
    params = make_params()
    # h = 35 * 0.2 / 4 = 1.75；h + p' = 32.55 < 0.97*35 = 33.95 → 凑量有利。
    assert params.holding_cost_per_unit_per_period == pytest.approx(1.75)
    jump, detail = should_jump_to_discount(params)
    assert jump is True
    assert detail["lhs"] == pytest.approx(32.55)
    assert detail["alpha_times_p"] == pytest.approx(33.95)


def test_jump_criterion_flips_when_discount_too_shallow():
    # 折扣价几乎等于正价：h + p' > alpha*p，不值得凑量。
    params = make_params(unit_price_discount=34.0)
    jump, detail = should_jump_to_discount(params)
    assert jump is False
    assert "不值得" in detail["verdict"]


def test_wagner_whitin_empty_demand():
    orders, cost = wagner_whitin_allunits(
        demands=[], unit_price=35.0, discount_price=30.8,
        discount_qty=1000, holding_cost_per_unit=0.1, fixed_order_cost=800.0,
    )
    assert orders == []
    assert cost == 0.0


def test_wagner_whitin_single_period_uses_normal_price():
    # 单期需求 100 < 折扣 MOQ 1000，按正价订货 100 件 + 一次固定成本。
    orders, cost = wagner_whitin_allunits(
        demands=[100.0], unit_price=35.0, discount_price=30.8,
        discount_qty=1000, holding_cost_per_unit=0.1, fixed_order_cost=800.0,
    )
    assert orders == [100]
    assert cost == pytest.approx(100 * 35.0 + 800.0)


def test_wagner_whitin_two_periods_one_order_covers_both():
    demands = [50.0, 50.0]
    orders, cost = wagner_whitin_allunits(
        demands=demands, unit_price=10.0, discount_price=8.0,
        discount_qty=1000, holding_cost_per_unit=1.0, fixed_order_cost=100.0,
    )
    # 一次订 100 件覆盖两期：采购 1000 + 固定 100 + 期末持有 50*1 = 1150。
    assert orders == [100, 0]
    assert cost == pytest.approx(1150.0)


if __name__ == "__main__":
    test_holding_cost_and_jump_criterion()
    test_jump_criterion_flips_when_discount_too_shallow()
    test_wagner_whitin_empty_demand()
    test_wagner_whitin_single_period_uses_normal_price()
    test_wagner_whitin_two_periods_one_order_covers_both()
    print("OK")
