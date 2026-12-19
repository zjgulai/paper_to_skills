"""Skill 全生命周期模板测试。"""
import pytest

pytest.importorskip("numpy")
pytest.importorskip("pandas")
pytest.importorskip("sklearn")

from model import generate_supply_data, run_analysis


def test_generate_supply_data_deterministic():
    a = generate_supply_data(n=5, seed=123)
    b = generate_supply_data(n=5, seed=123)
    assert a.equals(b)
    assert a["demand"].ge(0).all()


def test_generate_supply_data_single_row():
    data = generate_supply_data(n=1)
    assert len(data) == 1
    assert data["lead_time"].iloc[0] in range(7, 30)


def test_run_analysis_tuple_and_fallback():
    assert run_analysis(([1], [])) == {"entities": 1, "relations": 0}
    assert run_analysis(None) == {"processed": True}


def test_run_analysis_dataframe_scaled_stats():
    data = generate_supply_data(n=12, seed=9)
    result = run_analysis(data)
    assert result["n_records"] == 12
    assert result["columns"] == list(data.columns)
    assert abs(result["scaled_mean"]) < 0.01
    assert result["scaled_std"] > 0
