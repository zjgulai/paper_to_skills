"""LLM 会话个性化缓存的确定性单元测试。"""
import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("numpy")

_spec = importlib.util.spec_from_file_location(
    "test_model_" + Path(__file__).parent.name, Path(__file__).parent / "model.py"
)
model = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(model)
build_intent_cache = model.build_intent_cache
build_item_vector = model.build_item_vector
generate_sample_users_and_items = model.generate_sample_users_and_items
personalized_ranking = model.personalized_ranking


def test_build_item_vector_normalized_and_defaults():
    np = pytest.importorskip("numpy")
    item = {"category": "breast_pump", "age_stage": "newborn",
            "price": 100, "attrs": [1, 0, 1, 0, 1]}
    vec = build_item_vector(item)
    assert vec.shape == (13,)
    assert np.linalg.norm(vec) == pytest.approx(1.0, abs=1e-7)
    unknown = build_item_vector({"category": "other", "age_stage": "unknown",
                                 "price": 1000, "attrs": [0] * 5})
    assert unknown[5] == pytest.approx(1.0 / (1 + 1e-8))  # 未知品类 one-hot 第6位
    assert np.isclose(unknown[11], 0.5)  # 未知年龄阶段


def test_intent_cache_layers_and_empty_input():
    np = pytest.importorskip("numpy")
    users, items = generate_sample_users_and_items()
    cache = build_intent_cache(users["U001"], items)
    assert all(cache[key].shape == (13,) for key in ("L1", "L2", "L3"))
    assert not np.array_equal(cache["L1"], cache["L3"])  # 长期 ≠ 即时
    empty = build_intent_cache({"history": [], "session": []}, items)
    assert all(not value.any() for value in empty.values())


def test_personalized_ranking_order_and_keys():
    users, items = generate_sample_users_and_items()
    ranking = personalized_ranking(build_intent_cache(users["U001"], items), items)
    assert len(ranking) == len(items)
    assert [r["score"] for r in ranking] == sorted([r["score"] for r in ranking], reverse=True)
    assert set(ranking[0]) >= {"item_id", "name", "score", "l1", "l2", "l3"}
    assert ranking[0]["score"] == pytest.approx(
        0.3 * ranking[0]["l1"] + 0.3 * ranking[0]["l2"] + 0.4 * ranking[0]["l3"]
    )


def test_ranking_empty_items_and_different_users():
    users, items = generate_sample_users_and_items()
    assert personalized_ranking(build_intent_cache(users["U001"], items), {}) == []
    nursing = personalized_ranking(build_intent_cache(users["U001"], items), items)
    dad = personalized_ranking(build_intent_cache(users["U002"], items), items)
    assert nursing[0]["item_id"] != dad[0]["item_id"]  # 不同用户 Top1 不同


if __name__ == "__main__":
    test_build_item_vector_normalized_and_defaults()
    test_intent_cache_layers_and_empty_input()
    test_personalized_ranking_order_and_keys()
    test_ranking_empty_items_and_different_users()
    print("OK")
