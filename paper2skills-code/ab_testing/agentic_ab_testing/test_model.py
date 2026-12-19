"""agentic_ab_testing 确定性测试（纯标准库）。"""
import sys
import types
from pathlib import Path


def _stub_package_if_broken(package_name: str, relative_dir: str) -> None:
    """避免 pytest 先执行依赖缺失的 __init__.py；测试文件随后自行 importorskip。"""
    if package_name in sys.modules:
        return
    package = types.ModuleType(package_name)
    package.__path__ = [str(Path(__file__).parents[2] / relative_dir)]
    sys.modules[package_name] = package


_stub_package_if_broken(
    "listing_quality_scoring",
    "advertising/listing_quality_scoring",
)

from .model import (
    ExperimentDesigner,
    ExperimentObservation,
    Hypothesis,
    HypothesisGenerator,
    HistoricalExperiment,
    ResultInterpreter,
    RiskLevel,
    ThompsonSamplingMAB,
)


def test_hypothesis_generator_averages_successes_and_ranks():
    history = [
        HistoricalExperiment("image_type", 15.2, "ctr", True),
        HistoricalExperiment("image_type", 12.8, "ctr", True),
        HistoricalExperiment("price", 40.0, "ctr", False),
        HistoricalExperiment("title", 6.5, "cvr", True),
    ]
    hyps = HypothesisGenerator().generate("ctr", 0.023, history)
    assert len(hyps) == 1
    assert hyps[0].expected_lift_pct == 14.0
    assert hyps[0].risk_level == RiskLevel.LOW
    assert hyps[0].confidence_source == "historical_avg_n=2"


def test_hypothesis_generator_empty_history_is_empty():
    assert HypothesisGenerator().generate("ctr", 0.023, []) == []


def test_designer_sample_size_formula_and_total():
    hyp = Hypothesis("ctr", "test", 12.0, 0.023)
    design = ExperimentDesigner().design(hyp, daily_traffic=3000)
    # 2*(1.96+0.842)^2*p*(1-p)/mde^2, mde = 0.023*0.12
    assert design.n_per_group == 46321
    assert design.total_n == 92642
    assert design.n_variants == 2
    assert design.daily_traffic_required == 3000.0


def test_interpreter_detects_lift_and_respects_bonferroni():
    hyp = Hypothesis("ctr", "test", 12.0, 0.023)
    design = ExperimentDesigner().design(hyp, 3000)
    control = ExperimentObservation("Control", 27000, 621, 0.023)
    treatment = ExperimentObservation("Variant_B", 27000, 705, 0.0261)
    result = ResultInterpreter().interpret(control, treatment, design)
    assert result.significant
    assert result.winner == "Variant_B"
    assert result.p_value == 0.02
    corrected = ResultInterpreter().interpret(control, treatment, design, n_metrics_tested=3)
    assert not corrected.significant
    assert corrected.bonferroni_corrected and corrected.n_metrics_tested == 3


def test_mab_single_arm_allocation_is_100_percent():
    mab = ThompsonSamplingMAB(["only"])
    assert mab.select_arm() == "only"
    assert mab.get_allocation_pct() == {"only": 100.0}


if __name__ == "__main__":
    test_hypothesis_generator_averages_successes_and_ranks()
    test_hypothesis_generator_empty_history_is_empty()
    test_designer_sample_size_formula_and_total()
    test_interpreter_detects_lift_and_respects_bonferroni()
    test_mab_single_arm_allocation_is_100_percent()
    print("OK")
