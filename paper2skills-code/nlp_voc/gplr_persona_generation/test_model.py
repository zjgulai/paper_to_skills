"""GPLR persona generation 的确定性单元测试。"""
import pytest

pytest.importorskip("numpy")

from .model import (
    GPLRProfiler,
    InteractionGraph,
    LLMPersonaAssigner,
    UserInteraction,
    generate_momcozy_data,
)


def test_assign_personas_uses_product_rules():
    assigner = LLMPersonaAssigner(["出差旅行妈妈", "职场背奶妈妈"])
    interactions = [
        UserInteraction("U", "S9_便携款", "purchase", "2024-01-01"),
        UserInteraction("U", "S12_静音款", "purchase", "2024-01-02"),
    ]
    personas = assigner.assign_personas("U", interactions)
    assert personas == [("出差旅行妈妈", 0.85), ("职场背奶妈妈", 0.80)]


def test_assign_personas_empty_history_falls_back():
    assigner = LLMPersonaAssigner(["价格敏感型"])
    assert assigner.assign_personas("U", []) == [("价格敏感型", 0.60)]


def test_interaction_graph_jaccard_similarity():
    graph = InteractionGraph()
    for uid, product in [("A", "S12"), ("A", "包"), ("B", "S12"), ("B", "其他"), ("C", "M5")]:
        graph.add_interaction(UserInteraction(uid, product, "purchase", "2024-01-01"))
    graph.build_index()
    assert graph.get_user_index("C") >= 0
    assert graph.get_user_index("UNKNOWN") == -1
    sims = graph.get_similar_users(graph.get_user_index("A"))
    sim_map = {graph.user_ids[idx]: sim for idx, sim in sims}
    assert sim_map["B"] == pytest.approx(1 / 3)
    assert "C" not in sim_map  # 无共同产品 => 不入相似列表


def test_marketing_segments_filters_small_groups():
    profiler = GPLRProfiler(persona_set=["职场背奶妈妈"])
    personas = {
        "U1": [("职场背奶妈妈", 0.9)],
        "U2": [("职场背奶妈妈", 0.8)],
        "U3": [("职场背奶妈妈", 0.1)],  # 低置信度
    }
    segments = profiler.create_marketing_segments(personas)
    assert segments["职场背奶妈妈"]["size"] == 2
    assert set(segments["职场背奶妈妈"]["users"]) == {"U1", "U2"}
    assert segments["职场背奶妈妈"]["estimated_conversion"] == "高"
    assert "推送" in segments["职场背奶妈妈"]["recommended_action"]
    assert not any("U3" in info["users"] for info in segments.values())


def test_generate_personas_with_tiny_graph():
    graph = generate_momcozy_data()
    profiler = GPLRProfiler(
        persona_set=["职场背奶妈妈", "全职新手妈妈", "出差旅行妈妈", "价格敏感型"],
        llm_budget_ratio=0.4,
    )
    personas = profiler.generate_personas(graph)
    assert set(personas) == set(graph.user_ids)
    assert all(isinstance(tags, list) for tags in personas.values())


if __name__ == "__main__":
    test_assign_personas_uses_product_rules()
    test_assign_personas_empty_history_falls_back()
    test_interaction_graph_jaccard_similarity()
    test_marketing_segments_filters_small_groups()
    test_generate_personas_with_tiny_graph()
    print("OK")
