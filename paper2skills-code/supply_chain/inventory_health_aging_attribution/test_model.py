"""inventory_health_aging_attribution 确定性测试：SKU 分类属性与方差归因分解。"""
import sys
from pathlib import Path

import pytest

pytest.importorskip("numpy")
pytest.importorskip("pandas")

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import (  # noqa: E402
    FSNCategory,
    SKUInventory,
    StockStatus,
    supply_plan_attribution,
)


def make_sku(**overrides):
    defaults = dict(
        sku_id="SKU-X", current_qty=100, unit_cost=10.0, cubic_feet_per_unit=0.5,
        avg_daily_sales=5.0, demand_forecast_30d=100, days_in_fba=45,
    )
    defaults.update(overrides)
    return SKUInventory(**defaults)


def test_cover_days_fsn_and_hml_boundaries():
    # 100 / 5 = 20 天 → 快动 <30；库存价值 1000 → M。
    sku = make_sku()
    assert sku.cover_days == 20.0
    assert sku.fsn_category is FSNCategory.FAST
    assert sku.hml_category == "M"

    slow = make_sku(current_qty=300, unit_cost=10.0)  # cover=60, value=3000
    assert slow.fsn_category is FSNCategory.SLOW
    assert slow.hml_category == "M"

    dead = make_sku(current_qty=600, unit_cost=10.0)  # cover=120, value=6000
    assert dead.fsn_category is FSNCategory.NONMOVE
    assert dead.hml_category == "H"


def test_stock_status_boundaries():
    # 库存 100 / 预测 100 = 1.0，cover=20 → 正常。
    assert make_sku().stock_status is StockStatus.NORMAL
    # 库存 30 / 预测 100 = 0.3 < 0.7 → 欠库。
    assert make_sku(current_qty=30).stock_status is StockStatus.UNDERSTOCK
    # 库存 200 / 预测 100 = 2.0 > 1.3 且 cover=40>45? 否 → 正常（cover 边界）。
    assert make_sku(current_qty=200).stock_status is StockStatus.NORMAL
    # cover=60>45 且 ratio=2.0>1.3 → 过库。
    assert make_sku(current_qty=300, demand_forecast_30d=100).stock_status is StockStatus.OVERSTOCK


def test_fba_monthly_fee_aging_tiers():
    # 45 天 → 0.87 档：100 件 * 0.5 立方英尺 * 0.87 = 43.5。
    assert make_sku(days_in_fba=45).fba_monthly_fee == pytest.approx(43.5)
    # 200 天 → 4.78 档。
    assert make_sku(days_in_fba=200).fba_monthly_fee == pytest.approx(100 * 0.5 * 4.78)
    # 超出档位（1000 天）→ 0。
    assert make_sku(days_in_fba=1000).fba_monthly_fee == 0.0


def test_supply_plan_attribution_single_root_cause():
    # 仅补货少 50 件：实际期末比计划少 50；其余维度为 0。
    result = supply_plan_attribution(
        sku_id="M5", planned_end_qty=200, actual_end_qty=150,
        demand_forecast=100, actual_demand=100,
        planned_receipt_qty=100, actual_receipt_qty=50,
        planned_receipt_days=30, actual_receipt_days=30,
    )
    assert result["total_gap"] == -50
    assert result["replenishment_failure"]["impact"] == -50
    assert result["demand_error"]["impact"] == 0
    assert result["delivery_delay"]["impact"] == 0
    assert result["residual"] == 0
    assert result["primary_root_cause"] == "补货失败"


def test_supply_plan_attribution_zero_gap_boundary():
    result = supply_plan_attribution(
        sku_id="ZERO", planned_end_qty=100, actual_end_qty=100,
        demand_forecast=50, actual_demand=50,
        planned_receipt_qty=50, actual_receipt_qty=50,
        planned_receipt_days=7, actual_receipt_days=7,
    )
    assert result["total_gap"] == 0
    assert result["residual"] == 0
    assert result["demand_error"]["share"] == "0%"


if __name__ == "__main__":
    test_cover_days_fsn_and_hml_boundaries()
    test_stock_status_boundaries()
    test_fba_monthly_fee_aging_tiers()
    test_supply_plan_attribution_single_root_cause()
    test_supply_plan_attribution_zero_gap_boundary()
    print("OK")
