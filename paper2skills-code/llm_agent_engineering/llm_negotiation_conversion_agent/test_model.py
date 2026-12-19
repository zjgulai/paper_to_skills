"""LLM 谈判成交 Agent 模板测试。"""
import pytest

pytest.importorskip("numpy")

from .model import BuyerBelief, NegotiationAgent


def _agent() -> NegotiationAgent:
    return NegotiationAgent("Breast Pump", list_price=100.0, cost_price=40.0, min_margin=0.25)


def test_min_price_and_flat_belief_offer():
    agent = _agent()
    assert agent.min_price == 50.0
    # 默认 WTP 0.3/0.4/0.3：期望值恰好为标价中点，第 0 轮无衰减。
    assert agent.compute_optimal_offer() == pytest.approx(75.0)


def test_belief_update_normalizes_and_clamps():
    agent = _agent()
    agent.update_belief("TOO expensive, can you give a discount?")
    b = agent.belief
    assert b.rounds == 1
    assert b.price_sensitive == pytest.approx(0.65)
    assert b.wtp_low + b.wtp_mid + b.wtp_high == pytest.approx(1.0)

    # 边界：空消息仍归一化且轮次自增，不改变偏好。
    before = (b.wtp_low, b.wtp_mid, b.wtp_high)
    agent.update_belief("")
    assert agent.belief.rounds == 2
    assert (agent.belief.wtp_low, agent.belief.wtp_mid, agent.belief.wtp_high) == pytest.approx(before)


def test_offer_floor_after_many_price_sensitive_rounds():
    agent = _agent()
    for _ in range(30):
        agent.update_belief("cheaper please")
    assert agent.belief.price_sensitive == pytest.approx(0.95)
    assert agent.compute_optimal_offer() == pytest.approx(agent.min_price)


def test_generate_response_strategy_and_margin():
    agent = _agent()
    result = agent.generate_response("Is it FDA certified? How is the quality?")
    assert result["strategy"] == "value_emphasis"
    assert result["offer_price"] == 100.0
    assert result["margin"] == 60.0
    assert result["belief_snapshot"]["quality_focused"] == pytest.approx(0.65)


def test_buyer_belief_dataclass_defaults():
    belief = BuyerBelief()
    assert belief.wtp_low + belief.wtp_mid + belief.wtp_high == pytest.approx(1.0)
    assert belief.rounds == 0
