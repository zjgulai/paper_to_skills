"""agent_error_budget 确定性测试：预算边界、窗口滚动、发布 Gate、混沌评分。"""
from .model import (
    AutonomyBudget,
    ChaosExperiment,
    DeliveryStage,
    ErrorBudgetTracker,
    ExperimentType,
    ProgressiveDeliveryGate,
)


def test_autonomy_budget_reward_penalize_clamps():
    budget = AutonomyBudget(agent_id="a", level=9.9, good_behavior_reward=0.5, bad_behavior_penalty=0.5)
    budget.reward()
    assert budget.level == 10.0
    assert budget.is_fully_autonomous
    for _ in range(25):
        budget.penalize()
    assert budget.level == 0.0
    assert budget.requires_human_review


def test_error_budget_window_and_exhaustion():
    tracker = ErrorBudgetTracker(slo_target=0.9, window_size=4)
    assert tracker.allowed_failures == 0
    assert tracker.burn_rate == 0.0
    for _ in range(3):
        tracker.record(True)
    assert tracker.remaining_budget == 0
    tracker.record(False)
    assert tracker.is_exhausted
    tracker.record(True)
    assert len(tracker._events) == 4
    tracker.record(True)
    assert len(tracker._events) == 4  # 超出窗口后弹出最早事件


def test_delivery_gate_healthy_advances_and_rollback():
    gate = ProgressiveDeliveryGate("a", slo_target=0.9, window_size=10)
    # window=10 且 slo=0.9 时 allowed_failures=0，初始即判为预算耗尽
    assert gate.evaluate_gate().passed is False
    assert gate.advance() is None
    assert gate.current_stage is DeliveryStage.ROLLED_BACK
    assert gate.traffic_percentage == 0.0

    healthy = ProgressiveDeliveryGate("b", slo_target=0.999, window_size=1000)
    assert healthy.evaluate_gate().passed
    for _ in range(100):
        healthy.record_request(True)
    assert healthy.advance() is DeliveryStage.PARTIAL
    assert healthy.traffic_percentage == 0.20
    for _ in range(1000):
        healthy.record_request(False)
    assert healthy.advance() is None


def test_chaos_score_policy_and_mttr_boundary():
    budget = AutonomyBudget(agent_id="b")
    chaos = ChaosExperiment(autonomy_budget=budget)
    ok = chaos.inject_fault(ExperimentType.LLM_PROVIDER_DOWN, True, 30.0)
    assert ok.resilience_score == 1.0
    assert budget.level > 5.0
    bad = chaos.inject_fault(ExperimentType.INFERENCE_LOOP, False, 31.0)
    assert bad.resilience_score == 0.0
    assert chaos.measure_resilience() == 0.5
    policy = chaos.inject_fault(ExperimentType.PROMPT_INJECTION, True, 99.0, policy_blocked=False)
    assert policy.resilience_score == 0.0
