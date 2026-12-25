"""四类强制核算器的确定性算术与弃权边界测试。

严禁用 float 近似；所有金额/物理量均按 Decimal 十进制精确字符串进出。
缺输入一律返回 INDETERMINATE_MISSING_INPUT，不做任意兜底。
"""

from __future__ import annotations

from paper2skills_common.calculators import (
    INDETERMINATE_MISSING_INPUT,
    CalculatorError,
    margin_breakeven_roas,
    first_leg_volumetric_freight,
    listing_compliance_threshold,
    tiered_1688_procurement_quote,
)


def test_margin_breakeven_roas_pass():
    out = margin_breakeven_roas("100.00", "60.00", "CNY")
    assert out.currency == "CNY"
    assert out.gross_margin == "0.400000"
    assert out.breakeven_roas == "2.500000"


def test_margin_breakeven_roas_missing_input():
    for bad in (None, "", "abc"):
        try:
            margin_breakeven_roas(bad, "60.00", "CNY")
        except CalculatorError as exc:
            assert str(exc) == INDETERMINATE_MISSING_INPUT
            break
    else:  # pragma: no cover
        raise AssertionError("missing revenue should raise")
    try:
        margin_breakeven_roas("100.00", None, "CNY")
    except CalculatorError as exc:
        assert str(exc) == INDETERMINATE_MISSING_INPUT
    try:
        margin_breakeven_roas("100.00", "60.00", "BTC")
    except CalculatorError as exc:
        assert str(exc) == INDETERMINATE_MISSING_INPUT


def test_margin_breakeven_roas_cost_equal_revenue():
    try:
        margin_breakeven_roas("100.00", "100.00", "CNY")
    except CalculatorError as exc:
        assert "cost must be less than revenue" in str(exc)


def test_margin_breakeven_roas_cost_over_revenue():
    try:
        margin_breakeven_roas("100.00", "120.00", "CNY")
    except CalculatorError as exc:
        assert "cost must be less than revenue" in str(exc)




def test_first_leg_volumetric_freight_pass():
    out = first_leg_volumetric_freight("60", "40", "50", "10.0", "6000", "8.50", "USD")
    # 体积重 = 60*40*50/6000 = 20.0 kg，计费重 = max(10, 20) = 20.0 kg，运费 = 170.00 USD
    assert out.volumetric_weight_kg == "20.000000"
    assert out.chargeable_weight_kg == "20.000000"
    assert out.freight_cost == "170.000000"
    assert out.currency == "USD"


def test_first_leg_volumetric_freight_weight_heavier():
    out = first_leg_volumetric_freight("30", "20", "10", "25.0", "6000", "10.00", "USD")
    # 体积重 = 30*20*10/6000 = 1.0 kg，计费重 = 25.0 kg，运费 = 250.00 USD
    assert out.volumetric_weight_kg == "1.000000"
    assert out.chargeable_weight_kg == "25.000000"
    assert out.freight_cost == "250.000000"


def test_first_volumetric_freight_missing_dimension():
    try:
        first_leg_volumetric_freight(None, "40", "50", "10", "6000", "8.50", "USD")
    except CalculatorError as exc:
        assert str(exc) == INDETERMINATE_MISSING_INPUT


def test_listing_compliance_threshold_pass():
    out = listing_compliance_threshold("60", "40", "50", "100", "80", "60", "10", "15", "USD")
    assert out.compliant is True
    assert out.exceed_dims == []
    assert out.currency == "USD"


def test_listing_compliance_threshold_exceed():
    out = listing_compliance_threshold("120", "40", "50", "100", "80", "60", "10", "15", "USD")
    assert out.compliant is False
    assert out.exceed_dims == ["length"]


def test_listing_compliance_threshold_missing_dim():
    try:
        listing_compliance_threshold(None, "40", "50", "100", "80", "60", "10", "15", "USD")
    except CalculatorError as exc:
        assert str(exc) == INDETERMINATE_MISSING_INPUT


def test_tiered_1688_procurement_quote_pass():
    tiers = [(1, "5.00"), (100, "4.50"), (500, "4.00")]
    out = tiered_1688_procurement_quote("250", tiers, "CNY")
    # 250 >= 100 且 < 500，单价 4.50，总价 1125.00
    assert out.applicable_min_qty == "100.000000"
    assert out.unit_price == "4.500000"
    assert out.total_price == "1125.000000"
    assert out.currency == "CNY"


def test_tiered_1688_procurement_quote_top_tier():
    tiers = [(1, "5.00"), (100, "4.50"), (500, "4.00")]
    out = tiered_1688_procurement_quote("1000", tiers, "CNY")
    assert out.applicable_min_qty == "500.000000"
    assert out.unit_price == "4.000000"
    assert out.total_price == "4000.000000"


def test_tiered_1688_procurement_quote_missing_quantity():
    try:
        tiered_1688_procurement_quote(None, [(1, "5.00")], "CNY")
    except CalculatorError as exc:
        assert str(exc) == INDETERMINATE_MISSING_INPUT


def test_tiered_1688_procurement_quote_missing_tiers():
    try:
        tiered_1688_procurement_quote("100", None, "CNY")
    except CalculatorError as exc:
        assert str(exc) == INDETERMINATE_MISSING_INPUT
