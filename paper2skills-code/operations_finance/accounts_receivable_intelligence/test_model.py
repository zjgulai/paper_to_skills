"""应收账款智能管理的确定性单元测试。"""
import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("numpy")

_spec = importlib.util.spec_from_file_location(
    "test_model_" + Path(__file__).parent.name, Path(__file__).parent / "model.py"
)
model = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(model)
BuyerProfile = model.BuyerProfile
Invoice = model.Invoice
compute_buyer_risk_features = model.compute_buyer_risk_features
generate_collection_strategy = model.generate_collection_strategy
predict_overdue_probability = model.predict_overdue_probability


def test_risk_features_on_time_and_delayed():
    on_time = BuyerProfile("B1", "稳定买家", [
        {"due_days": 30, "actual_days": 28, "amount": 100},
        {"due_days": 30, "actual_days": 30, "amount": 200},
    ])
    features = compute_buyer_risk_features(on_time)
    assert features["avg_delay"] == pytest.approx(-1.0)
    assert features["on_time_rate"] == 1.0
    assert features["avg_amount"] == 150.0

    late = BuyerProfile("B2", "拖延买家", [
        {"due_days": 30, "actual_days": 40, "amount": 100},
        {"due_days": 30, "actual_days": 50, "amount": 300},
    ])
    late_features = compute_buyer_risk_features(late)
    assert late_features["avg_delay"] == 15.0
    assert late_features["on_time_rate"] == 0.0


def test_risk_features_empty_history_defaults():
    features = compute_buyer_risk_features(BuyerProfile("B", "新买家", []))
    assert features == {"avg_delay": 0, "delay_std": 0, "on_time_rate": 1.0,
                        "avg_amount": 0, "trend": 0}


def test_predict_overdue_probability_risk_levels():
    invoice = Invoice("INV-1", "B1", 5000, "2026-06-01", "2026-07-01")
    good = predict_overdue_probability(invoice, BuyerProfile("B1", "稳定", [
        {"due_days": 30, "actual_days": 30, "amount": 5000},
    ], relationship_years=3.0))
    assert good["overdue_probability"] == 0.01  # 下限
    assert good["risk_level"] == "LOW"
    assert good["expected_payment_days"] == 30.0
    assert good["invoice_id"] == "INV-1"

    bad = predict_overdue_probability(invoice, BuyerProfile("B2", "高风险", [
        {"due_days": 30, "actual_days": 50, "amount": 5000},
    ], relationship_years=0.1))
    assert bad["overdue_probability"] == pytest.approx(0.97)  # 0.4+0.25+0.15+0.15
    assert bad["risk_level"] == "HIGH"


def test_generate_collection_strategy_matrix():
    def strategy(risk, amount):
        return generate_collection_strategy({"risk_level": risk, "amount_usd": amount})

    assert strategy("HIGH", 20000)["action_priority"] == "P1"
    assert strategy("HIGH", 20000)["action_timing"] == "立即行动"
    assert strategy("HIGH", 100)["action_timing"] == "本周邮件"
    assert strategy("MEDIUM", 20000)["action_timing"] == "提前提醒"
    assert strategy("LOW", 100)["action_timing"] == "自动处理"
    assert strategy("LOW", 100)["action_priority"] == "P3"
    # 边界：10,000 不算大额
    assert strategy("HIGH", 10000)["action_timing"] == "本周邮件"


if __name__ == "__main__":
    test_risk_features_on_time_and_delayed()
    test_risk_features_empty_history_defaults()
    test_predict_overdue_probability_risk_levels()
    test_generate_collection_strategy_matrix()
    print("OK")
