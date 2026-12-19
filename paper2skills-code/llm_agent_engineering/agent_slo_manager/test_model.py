"""agent_slo_manager 确定性测试：SLI 目标、预算消耗告警、SLO 状态与处置动作。"""
import pytest
from .model import (
    AgentSLO,
    ErrorBudget,
    ExhaustionHandler,
    SLIMetric,
    SLIType,
    SLOStatus,
)


def test_sli_metric_target_and_error_rate():
    metric = SLIMetric("availability", SLIType.SERVICE, 0.99, 0.995, 3600)
    assert metric.is_meeting_target
    assert metric.error_rate == pytest.approx(0.005)
    failing = SLIMetric("quality", SLIType.JUDGMENT_QUALITY, 0.92, 0.90, 3600)
    assert not failing.is_meeting_target
    assert failing.error_rate == pytest.approx(0.10)


def test_error_budget_consumption_and_firing_alerts():
    budget = ErrorBudget(SLIType.SERVICE, 0.99, 3600)
    assert budget.burn_rate == 0.0
    assert budget.total_budget_seconds == pytest.approx(36.0)
    for _ in range(98):
        budget.record(True)
    for _ in range(2):
        budget.record(False)
    assert budget.consumed == pytest.approx(2.0)
    assert budget.is_exhausted
    assert budget.remaining == 0.0
    assert any("EXHAUSTED" in a for a in budget.firing_alerts)


def test_agent_slo_unknown_then_critical_and_handler():
    slo = AgentSLO("wf-a")
    handler = ExhaustionHandler(slo)
    assert slo.evaluate() is SLOStatus.UNKNOWN
    assert handler.handle() == []
    for sli in (SLIType.SERVICE, SLIType.TASK_COMPLETION, SLIType.JUDGMENT_QUALITY):
        for _ in range(10):
            slo.record_event(sli, True)
    assert slo.evaluate() is SLOStatus.HEALTHY
    assert handler.handle() == []
    # 该实现中 burn_rate 与 consumed 恒等，WARNING(2x) 区间被 EXHAUSTED 覆盖，不可达
    for _ in range(10):
        slo.record_event(SLIType.SERVICE, False)
    assert slo.evaluate() is SLOStatus.EXHAUSTED
    actions = handler.handle()
    assert any("CIRCUIT_BREAK" in a for a in actions)
    assert not handler.is_available
    summary = slo.get_metrics_summary()
    assert summary["agent_id"] == "wf-a"
    assert summary["status"] == "exhausted"


def test_handler_exhausted_circuit_break_marks_unavailable():
    slo = AgentSLO("wf-b")
    handler = ExhaustionHandler(slo)
    for sli in (SLIType.SERVICE, SLIType.TASK_COMPLETION, SLIType.JUDGMENT_QUALITY):
        for _ in range(10):
            slo.record_event(sli, False)
    assert slo.evaluate() is SLOStatus.EXHAUSTED
    assert any("CIRCUIT_BREAK" in a for a in handler.handle())
    assert not handler.is_available
