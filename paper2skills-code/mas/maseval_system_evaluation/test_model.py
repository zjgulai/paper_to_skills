"""MASEval 系统级评估确定性测试。"""
import pytest

from .model import AgentSystemConfig, BenchmarkTask, MASEvalRunner


def _config(model="gpt-4o-mini", framework="smolagents", coordination="sequential"):
    return AgentSystemConfig(model=model, framework=framework, coordination_logic=coordination)


def test_system_id_is_model_framework_coordination():
    assert _config().system_id == "gpt-4o-mini__smolagents__sequential"


def test_evaluate_returns_one_result_per_task_bounded():
    tasks = [
        BenchmarkTask(f"t{i}", "选品", {}, {}, "product_discovery") for i in range(3)
    ]
    results = MASEvalRunner(seed=42).evaluate(_config(), tasks)
    assert [r.task_id for r in results] == ["t0", "t1", "t2"]
    for result in results:
        assert 0.0 <= result.accuracy <= 1.0
        assert result.token_cost >= 500
        assert result.framework_overhead_ms == pytest.approx(450 * 0.15)


def test_compare_systems_ranks_and_effect_sizes():
    task = BenchmarkTask("t1", "选品", {}, {}, "product_discovery")
    configs = [_config(framework="smolagents"), _config(framework="crewai")]
    report = MASEvalRunner(seed=7).compare_systems(configs, [task])
    assert set(report.all_results) == {c.system_id for c in configs}
    assert report.best_system in configs
    assert report.performance_gap >= 0.0
    assert report.framework_effect_size >= 0.0
    assert report.model_effect_size == 0.0
    assert "MASEval" in report.summary()
