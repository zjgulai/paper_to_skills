"""弃购挽回规则层测试：不训练模型，断言规则决策。"""
import pytest

pytest.importorskip("numpy")
pytest.importorskip("pandas")
pytest.importorskip("sklearn")

from model import RecoveryAction, RecoverySequenceOptimizer


def test_baseline_plans_and_high_value_vip_step():
    optimizer = RecoverySequenceOptimizer()
    accidental = optimizer.get_recovery_plan("accidental", 50.0)
    assert [a.channel for a in accidental] == ["push", "email"]
    assert all(a.discount_pct == 0 for a in accidental)

    hesitant = optimizer.get_recovery_plan("decision_hesitant", 320.0)
    assert hesitant[-1] == RecoveryAction("sms", 96, "vip_offer", 0.10)
    assert len(hesitant) == 4

    # 边界：客单价恰好 200 不触发 VIP。
    assert len(optimizer.get_recovery_plan("decision_hesitant", 200.0)) == 3


def test_promo_suppresses_discount_only_for_price_comparison():
    optimizer = RecoverySequenceOptimizer()
    normal = optimizer.get_recovery_plan("price_comparison", 100.0)
    assert len(normal) == 3
    # 大促窗口过滤 discount_pct==0，但该类型基线全为 0，因此计划不变。
    near_promo = optimizer.get_recovery_plan("price_comparison", 100.0, days_to_promo=14)
    assert near_promo == normal
    assert optimizer.get_recovery_plan("price_comparison", 100.0, days_to_promo=15) == normal
    # 其他弃购类型的大促窗口不受影响。
    assert optimizer.get_recovery_plan("decision_hesitant", 100.0, days_to_promo=1) == \
        optimizer.get_recovery_plan("decision_hesitant", 100.0)


def test_unknown_type_and_zero_cart_value_boundary():
    optimizer = RecoverySequenceOptimizer()
    assert optimizer.get_recovery_plan("unknown_type", 100.0) == []
    assert optimizer.get_recovery_plan("accidental", 0.0) == \
        optimizer.get_recovery_plan("accidental", 500.0)


if __name__ == "__main__":
    test_baseline_plans_and_high_value_vip_step()
    test_promo_suppresses_discount_only_for_price_comparison()
    test_unknown_type_and_zero_cart_value_boundary()
    print("OK")
