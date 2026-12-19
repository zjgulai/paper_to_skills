"""协同演化 Skill 验证模板测试。"""
import pytest

pytest.importorskip("numpy")
pytest.importorskip("pandas")
pytest.importorskip("sklearn")

from model import generate_supply_data, run_analysis


def test_generate_supply_data_shape_and_range():
    data = generate_supply_data(n=10, seed=7)
    assert len(data) == 10
    assert list(data.columns) == ["date", "demand", "inventory", "price", "lead_time"]
    assert data["demand"].ge(0).all()
    assert data["lead_time"].between(7, 29).all()


def test_generate_supply_data_empty():
    data = generate_supply_data(n=0)
    assert len(data) == 0


def test_run_analysis_tuple_and_non_dataframe():
    assert run_analysis(([1, 2, 3], [(0, 1)])) == {"entities": 3, "relations": 1}
    assert run_analysis("not a dataframe") == {"processed": True}


def test_run_analysis_dataframe_summary():
    data = generate_supply_data(n=8, seed=1)
    result = run_analysis(data)
    assert result["n_records"] == 8
    assert result["numeric_summary"]["lead_time"] == round(float(data["lead_time"].mean()), 4)
    assert result["scaled_mean"] == pytest.approx(0.0, abs=1e-4)
