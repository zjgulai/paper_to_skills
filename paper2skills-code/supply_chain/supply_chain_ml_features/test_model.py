"""供应链特征工程的无数据泄露与图特征测试（纯标准库依赖）。"""
from __future__ import annotations

import math

from .model import (
    SupplierGraphFeatureBuilder,
    SupplyChainRecord,
    SupplyChainFeaturePipeline,
    TemporalFeatureBuilder,
)


def test_temporal_features_use_only_past_demand():
    records = [
        SupplyChainRecord("SKU", 100.0, 10.0, 7.0),
        SupplyChainRecord("SKU", 200.0, 20.0, 7.0),
        SupplyChainRecord("SKU", 300.0, 40.0, 7.0),
    ]
    rows = TemporalFeatureBuilder(lag_windows=[1], roll_windows=[1]).build(records)
    assert len(rows) == 3
    assert math.isnan(rows[0]["lag_1d"])
    assert math.isnan(rows[0]["roll_mean_1d"])
    assert rows[1]["lag_1d"] == 10.0
    assert rows[1]["roll_mean_1d"] == 10.0
    assert rows[1]["roll_std_1d"] == 0.0
    assert rows[2]["lag_1d"] == 20.0
    assert rows[2]["ewm_14d"] == 0.3 * 20.0 + 0.7 * 0.3 * 10.0 + 0.7**2 * 10.0


def test_temporal_features_empty_and_single_record_boundaries():
    assert TemporalFeatureBuilder().build([]) == []
    single = SupplyChainRecord("SKU", 100.0, 5.0, 9.0)
    row = TemporalFeatureBuilder(lag_windows=[1], roll_windows=[1]).build([single])[0]
    assert math.isnan(row["lag_1d"])
    # 无历史时交货期分位数退化为当前记录值。
    assert row["lead_time_p50"] == 9.0
    assert row["lead_time_p90"] == 9.0
    assert row["lead_time_std"] == 0.0
    assert row["target"] == 5.0


def test_supplier_graph_degree_and_pagerank():
    records = [
        SupplyChainRecord("A", 1.0, 1.0, 7.0, supplier_id="SUP1"),
        SupplyChainRecord("A", 2.0, 1.0, 7.0, supplier_id="SUP2"),
        SupplyChainRecord("B", 1.0, 1.0, 7.0, supplier_id="SUP1"),
        SupplyChainRecord("B", 2.0, 1.0, 7.0, supplier_id="SUP3"),
    ]
    graph = SupplierGraphFeatureBuilder(records)
    assert graph.degree_centrality("SUP1") == 1.0  # 2 个邻居 / (3-1)
    assert graph.degree_centrality("SUP2") == 0.5
    assert graph.get_features("SUP3")["supplier_neighbor_count"] == 1
    assert abs(sum(graph.pagerank(s) for s in ("SUP1", "SUP2", "SUP3")) - 1.0) < 1e-9
    empty = SupplierGraphFeatureBuilder([])
    assert empty.degree_centrality("missing") == 0.0
    assert empty.get_features("missing")["supplier_neighbor_count"] == 0


def test_pipeline_smooths_category_target_encoding():
    records = [
        SupplyChainRecord("A", 1.0, 10.0, 7.0, supplier_id="S1", category="奶粉"),
        SupplyChainRecord("A", 2.0, 20.0, 7.0, supplier_id="S1", category="奶粉"),
        SupplyChainRecord("B", 1.0, 100.0, 7.0, supplier_id="S2", category="辅食"),
    ]
    rows = SupplyChainFeaturePipeline(lag_windows=[1], roll_windows=[1]).fit_transform(records)
    assert len(rows) == 3
    global_mean = (10.0 + 20.0 + 100.0) / 3
    expected_milk = (2 / 12) * 15.0 + (10 / 12) * global_mean
    expected_cereal = (1 / 11) * 100.0 + (10 / 11) * global_mean
    assert rows[0]["category_target_enc"] == expected_milk
    assert rows[2]["category_target_enc"] == expected_cereal
    assert rows[0]["supplier_degree_centrality"] == 0.0  # 无共供边
    assert SupplyChainFeaturePipeline().fit_transform([]) == []


if __name__ == "__main__":
    test_temporal_features_use_only_past_demand()
    test_temporal_features_empty_and_single_record_boundaries()
    test_supplier_graph_degree_and_pagerank()
    test_pipeline_smooths_category_target_encoding()
    print("OK")
