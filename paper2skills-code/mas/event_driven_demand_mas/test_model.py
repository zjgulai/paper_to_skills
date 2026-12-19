"""事件驱动需求 MAS 确定性测试。"""
from .model import (
    DemandEvent,
    EventBus,
    EventDrivenMASOrchestrator,
    EventSeverity,
    EventType,
    make_supply_chain_agent,
)


def _event(event_type=EventType.PLANNED, severity=EventSeverity.MEDIUM, impact=2.0, lead_days=4):
    return DemandEvent(
        event_id="EVT-1",
        event_type=event_type,
        trigger_condition="测试事件",
        expected_impact_pct=impact,
        lead_days=lead_days,
        severity=severity,
    )


def test_urgency_score_formula_and_zero_lead_edge():
    assert _event(impact=4.0, lead_days=4).urgency_score == 2.0
    assert _event(severity=EventSeverity.CRITICAL, impact=4.0, lead_days=4).urgency_score == 8.0
    assert _event(lead_days=0).urgency_score == 2.0


def test_bus_routes_by_type_then_wildcard_and_logs():
    bus = EventBus()
    seen = []
    bus.subscribe(lambda e: seen.append("typed"), EventType.PLANNED)
    bus.subscribe(lambda e: seen.append("wildcard"), None)
    responses = bus.publish(_event())
    assert seen == ["typed", "wildcard"]
    assert responses == []
    assert len(bus.get_event_log()) == 1
    bus.clear()
    assert bus.get_event_log() == []


def test_strategy_matrix_fallback_and_dispatch():
    bus = EventBus()
    orchestrator = EventDrivenMASOrchestrator(bus)
    orchestrator.register_agent("supply", make_supply_chain_agent(), [EventType.PLANNED])
    event = _event(severity=EventSeverity.HIGH)
    assert "备货" in orchestrator.get_strategy(event)
    assert orchestrator.get_strategy(_event(EventType.DERIVATIVE)) == "默认策略：告警 + 常规处理"
    responses = orchestrator.dispatch(event)
    assert len(responses) == 1
    assert responses[0].agent_name == "SupplyChainAgent"
    assert responses[0].result_detail["purchase_multiplier"] == 2.0
