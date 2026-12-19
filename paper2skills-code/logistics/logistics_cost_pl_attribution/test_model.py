"""物流成本 P&L 归因模板测试。"""
import pytest

pytest.importorskip("numpy")
pytest.importorskip("pandas")

from .model import compute_logistics_cost_layers, generate_sample_sku_data


def test_sample_data_shape():
    data = generate_sample_sku_data()
    assert len(data) == 5
    assert "infant_pillow_C" in set(data["sku"])


def test_cost_layers_five_component_sum_and_margin():
    data = generate_sample_sku_data()
    result = compute_logistics_cost_layers(data)
    row = result[result["sku"] == "breast_pump_A"].iloc[0]
    layers = ["L1_fob", "L2_freight", "L3_fba_fulfillment", "L4_storage", "L5_returns"]
    assert row["total_logistics_cost"] == pytest.approx(sum(row[c] for c in layers))
    assert row["total_cost"] == pytest.approx(
        row["total_logistics_cost"] + row["platform_commission"] + row["ad_spend"]
    )
    assert row["net_profit_per_unit"] == pytest.approx(row["price"] - row["total_cost"])
    assert row["net_margin"] == pytest.approx(row["net_profit_per_unit"] / row["price"])
    # 真实净利率必须低于忽略头程/仓储/退货的账面毛利率。
    assert row["net_margin"] < row["gross_margin_naive"]
    # 输入 DataFrame 不被原地修改。
    assert "L1_fob" not in data.columns


def test_boundary_zero_sales_and_long_term_storage():
    data = generate_sample_sku_data().iloc[:1].copy()
    data.loc[data.index[0], ["monthly_sales_units", "avg_storage_days"]] = [0, 200]
    result = compute_logistics_cost_layers(data)
    row = result.iloc[0]
    # L5 通过 clip(lower=1) 避免除零；LTSF 在仓储天数 > 180 时计入。
    assert row["L5_returns"] == pytest.approx(0.0)
    assert row["L4_storage"] == pytest.approx(0.012 * 35.315 * 0.75 + 1.50)


def test_empty_dataframe():
    data = generate_sample_sku_data().iloc[:0].copy()
    result = compute_logistics_cost_layers(data)
    assert len(result) == 0
