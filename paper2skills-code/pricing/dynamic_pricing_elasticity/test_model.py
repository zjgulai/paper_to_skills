"""动态定价与弹性估计的确定性单元测试。"""
import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")

_spec = importlib.util.spec_from_file_location(
    "test_model_" + Path(__file__).parent.name, Path(__file__).parent / "model.py"
)
model = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(model)
DemandElasticityEstimator = model.DemandElasticityEstimator
DynamicPricingAgent = model.DynamicPricingAgent



def test_bayesian_update_direction_and_zero_change_boundary():
    est = DemandElasticityEstimator(prior_elasticity=-1.5, prior_std=0.5)
    before = est.elasticity
    est.update(price_change_pct=0.0, demand_change_pct=-0.5)
    assert est.n_obs == 0  # 零价格变化不更新
    assert est.elasticity == before

    est.update(price_change_pct=0.1, demand_change_pct=-0.2)
    assert est.n_obs == 1
    assert est.elasticity == pytest.approx(-2.0)  # alpha=0.5 混合
    assert est.std == pytest.approx(0.475)
    est.update(price_change_pct=0.1, demand_change_pct=-0.1)
    assert est.elasticity == pytest.approx(-1.6667, abs=1e-4)  # -2 + (1/3)*(1-2)


def test_optimal_price_inelastic_and_cap():
    inelastic = DemandElasticityEstimator(prior_elasticity=-0.8)
    assert inelastic.optimal_price(cost=80, current_price=100) == pytest.approx(105.0)

    elastic = DemandElasticityEstimator(prior_elasticity=-2.0)
    # margin=0.5, optimal=cost/0.5=200, clipped to 100*1.2
    assert elastic.optimal_price(cost=100, current_price=100) == pytest.approx(120.0)
    # 竞品约束: cost=100 → optimal=200 → min(200, 110*1.15=126.5) → clip 到 120
    assert elastic.optimal_price(cost=100, current_price=100, competitor_price=110) == pytest.approx(120.0)


def test_agent_decide_price_inventory_and_competitor_pressure():
    est = DemandElasticityEstimator(prior_elasticity=-0.8)  # 非弹性 → 基准价 105
    agent = DynamicPricingAgent(cost=80, elasticity_estimator=est)
    # 库存压力：days_of_stock=5 < 14 → adjustment=0.9 → 94.5
    urgent = agent.decide_price(current_price=100, inventory=50,
                                demand_forecast=10, competitor_price=200)
    assert urgent == pytest.approx(94.5)
    # 无库存压力、无竞品压力 → 基准价 105
    normal = agent.decide_price(current_price=100, inventory=2000,
                                demand_forecast=10, competitor_price=200)
    assert normal == pytest.approx(105.0)


def test_agent_observe_updates_elasticity():
    est = DemandElasticityEstimator(prior_elasticity=-1.5)
    agent = DynamicPricingAgent(cost=80, elasticity_estimator=est)
    agent.observe(100, 100)  # 第一条只入历史
    assert est.n_obs == 0
    agent.observe(110, 85)  # +10% 价格, -15% 需求 → 观测弹性 -1.5
    assert est.n_obs == 1
    assert est.elasticity == pytest.approx(-1.5)
    assert agent.price_history == [100, 110]
    assert agent.demand_history == [100, 85]


if __name__ == "__main__":
    test_bayesian_update_direction_and_zero_change_boundary()
    test_optimal_price_inelastic_and_cap()
    test_agent_decide_price_inventory_and_competitor_pressure()
    test_agent_observe_updates_elasticity()
    print("OK")
