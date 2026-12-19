"""product_lifecycle_stage 确定性测试：阶段边界、竞争分档、AVM、数据不足边界。"""
import pytest

pytest.importorskip("numpy")
pytest.importorskip("pandas")
from .model import (
    PLCStage,
    analyze_lifecycle,
    compute_avm,
    find_phase_boundaries,
    get_competition_level,
)


def test_find_phase_boundaries_peak_and_short_series():
    trend = [1, 2, 3, 10, 3, 2, 1]
    result = find_phase_boundaries(trend)
    assert result["peak_idx"] == 3
    short = find_phase_boundaries([1, 2, 3])
    assert short == {"peak_idx": 1, "inflection_idx": 2, "slopes": {}}


def test_get_competition_level_boundaries():
    assert get_competition_level(0) == "low"
    assert get_competition_level(20) == "low"
    assert get_competition_level(21) == "medium"
    assert get_competition_level(80) == "medium"
    assert get_competition_level(81) == "high"


def test_compute_avm_normalizes_to_one():
    assert compute_avm([10, 20, 30]) == 1.0


def test_analyze_lifecycle_insufficient_data_boundary():
    result = analyze_lifecycle("SKU-EMPTY", [1.0, 2.0], months_on_market=2)
    assert result.current_stage is PLCStage.UNKNOWN
    assert result.decision == "WAIT"
    assert result.confidence == 0.0


def test_analyze_lifecycle_growth_scenario():
    sales = [8, 12, 18, 25, 35, 48, 62, 75, 80, 85, 82, 84,
             88, 92, 95, 98, 96, 94, 92, 90, 88, 86, 84, 82]
    result = analyze_lifecycle("SKU-GROW", sales, months_on_market=24, competitor_count=45)
    assert result.sku_id == "SKU-GROW"
    assert result.current_stage in (PLCStage.GROWTH, PLCStage.MATURITY)
    assert result.decision in ("GO", "WAIT")
    assert 0.0 <= result.confidence <= 1.0
