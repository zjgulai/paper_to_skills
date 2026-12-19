"""auto_skill_synthesis 确定性测试：数据生成形状、DataFrame/元组/兜底分析路径。"""
import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("pandas")
pytest.importorskip("sklearn")
from .model import generate_supply_data, run_analysis


def test_generate_supply_data_shape_and_columns():
    data = generate_supply_data(n=30, seed=7)
    assert len(data) == 30
    assert list(data.columns) == ["date", "demand", "inventory", "price", "lead_time"]
    assert (data["demand"] >= 0).all()
    other = generate_supply_data(n=30, seed=7)
    assert data["demand"].tolist() == other["demand"].tolist()
    assert generate_supply_data(n=30, seed=8)["demand"].tolist() != data["demand"].tolist()


def test_run_analysis_dataframe_and_empty_boundary():
    data = generate_supply_data(n=10, seed=1)
    result = run_analysis(data)
    assert result["n_records"] == 10
    assert len(result["columns"]) == 5
    assert "demand" in result["numeric_summary"]
    assert set(result) >= {"n_records", "columns", "numeric_summary", "scaled_mean", "scaled_std"}
    assert run_analysis(data.iloc[:0])["n_records"] == 0


def test_run_analysis_tuple_and_unsupported_input():
    assert run_analysis(([1, 2, 3], [("a", "b")])) == {"entities": 3, "relations": 1}
    assert run_analysis("not-a-dataset") == {"processed": True}
