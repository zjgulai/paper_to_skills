"""SKU 级 P&L 计算器的确定性单元测试（纯标准库模块）。"""
import importlib.util
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    "test_model_" + Path(__file__).parent.name, Path(__file__).parent / "model.py"
)
model = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(model)
FBAConfig = model.FBAConfig
SKUPLCalculator = model.SKUPLCalculator
SKUCosts = model.SKUCosts
run_sku_pl_demo = model.run_sku_pl_demo



def _sku(**overrides):
    defaults = dict(sku_id="S1", title="测试商品", selling_price=20.0, cogs=5.0)
    defaults.update(overrides)
    return SKUCosts(**defaults)


def test_calculate_formula_and_cost_driver():
    calc = SKUPLCalculator()
    pl = calc.calculate(_sku(return_rate=0.0, ad_spend_per_unit=1.0, monthly_units_sold=10))
    # 佣金 = 20*0.08=1.6；仓储=0.2*0.78=0.156；FBA合计=4.25+0.156+0.5=4.906
    assert pl.referral_fee == pytest.approx(1.6)
    assert pl.total_fba_fee == pytest.approx(4.91)
    assert pl.gross_profit == pytest.approx(20 - 5 - 1.6)
    assert pl.contribution_margin == pytest.approx(round(13.4 - 4.906 - 1.0, 2))
    assert pl.contribution_margin_rate == pytest.approx(pl.contribution_margin / 20, abs=1e-3)
    assert pl.monthly_contribution == pytest.approx(round((13.4 - 4.906 - 1.0) * 10, 2))
    assert pl.is_profitable is True
    assert pl.primary_cost_driver == "COGS"
    assert len(pl.title) <= 40


def test_calculate_zero_price_boundary():
    pl = SKUPLCalculator().calculate(_sku(selling_price=0.0, cogs=0.0, return_rate=0.0))
    assert pl.gross_margin == 0
    assert pl.contribution_margin_rate == 0
    assert pl.is_profitable is False


def test_portfolio_analysis_counts_and_top_contributor():
    calc = SKUPLCalculator()
    skus = [
        _sku(sku_id="WIN", selling_price=40, cogs=5, monthly_units_sold=10),
        _sku(sku_id="LOSE", selling_price=5, cogs=5, monthly_units_sold=3),
    ]
    portfolio = calc.portfolio_analysis(skus)
    assert portfolio["profitable_count"] == 1
    assert portfolio["losing_count"] == 1
    assert portfolio["losing_skus"] == ["LOSE"]
    assert portfolio["top_contributor"] == "WIN"
    assert portfolio["total_monthly_contribution"] > 0
    assert len(portfolio["results"]) == 2


def test_pricing_scenario_and_demo_assertions():
    calc = SKUPLCalculator()
    sku = _sku(selling_price=20, cogs=5, monthly_units_sold=100)
    up = calc.pricing_scenario(sku, new_price=24, volume_elasticity=-1.5)
    assert up["new_volume"] == 70  # 100*(1-1.5*0.2)
    assert up["new_cm_rate"] > 0
    assert up["recommendation"] in ("提价有利", "维持原价")
    # 边界：大幅降价时销量至少 1 件
    down = calc.pricing_scenario(sku, new_price=1, volume_elasticity=-1.5)
    assert down["new_volume"] >= 1
    assert run_sku_pl_demo()["top_contributor"] == "M5"


if __name__ == "__main__":
    test_calculate_formula_and_cost_driver()
    test_calculate_zero_price_boundary()
    test_portfolio_analysis_counts_and_top_contributor()
    test_pricing_scenario_and_demo_assertions()
    print("OK")
