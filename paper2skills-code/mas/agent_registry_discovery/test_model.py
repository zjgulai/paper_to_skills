"""Agent 注册与路由确定性测试。"""
import pytest

from .model import (
    AgentCapability,
    AgentRegistration,
    AgentRegistry,
    HealthStatus,
    LoadBalancedRouter,
    RoutingStrategy,
)


def _registration(agent_id, skills, fitness=1.0, latency=100.0):
    return AgentRegistration(
        agent_id=agent_id,
        endpoint=f"http://localhost/{agent_id}",
        capabilities=AgentCapability(
            skill_names=skills,
            domains=["baby_products"],
            slo_target=0.999,
            version="1.0.0",
            fitness=fitness,
            p95_latency_ms=latency,
        ),
    )


def test_matches_jaccard_and_domain_bonus():
    cap = AgentCapability(["a", "b"], ["baby_products"], 0.999, "1.0.0")
    assert cap.matches(["a"]) == pytest.approx(0.5)
    assert cap.matches(["a"], "baby_products") == pytest.approx(0.6)
    assert cap.matches([]) == 0.0


def test_registry_health_check_marks_down_after_three_failures():
    registry = AgentRegistry()
    reg = _registration("agent-a", ["a"])
    reg.last_heartbeat = 0.0
    registry.register(reg)
    assert registry.health_check(current_time=10.0) == []
    assert registry.health_check(current_time=100.0) == []
    assert reg.health_status is HealthStatus.DEGRADED
    assert registry.health_check(current_time=200.0) == []
    assert registry.health_check(current_time=300.0) == ["agent-a"]
    assert reg.health_status is HealthStatus.DOWN
    assert registry.get_available() == []
    assert registry.get_available() == []


def test_router_fitness_and_latency_strategies():
    registry = AgentRegistry()
    registry.register(_registration("slow-but-fit", ["a"], fitness=0.9, latency=500))
    registry.register(_registration("fast", ["a"], fitness=0.5, latency=50))

    fitness_router = LoadBalancedRouter(registry, RoutingStrategy.FITNESS_FIRST)
    assert fitness_router.route(["a"]).agent_id == "slow-but-fit"

    latency_router = LoadBalancedRouter(registry, RoutingStrategy.LATENCY_FIRST)
    assert latency_router.route(["a"]).agent_id == "fast"
    assert latency_router.route([]) is None
