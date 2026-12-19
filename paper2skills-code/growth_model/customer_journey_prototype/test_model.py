"""客户旅程原型检测测试（需要 numpy/pandas）。"""
import importlib.util
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")

# 包的 __init__.py 会提前 import model；按文件路径加载以跳过其副作用
_spec = importlib.util.spec_from_file_location("_journey_model", Path(__file__).with_name("model.py"))
model = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(model)
CustomerJourney = model.CustomerJourney
JourneyEvent = model.JourneyEvent
PrototypeDetector = model.PrototypeDetector
PurchasePredictor = model.PurchasePredictor
SequenceDistance = model.SequenceDistance


def _journey(uid: str, actions: list[str], channel: str = "app") -> CustomerJourney:
    return CustomerJourney(
        user_id=uid,
        events=[JourneyEvent(channel, a, "milk", pd.Timestamp("2024-01-01"), 10.0) for a in actions],
        has_purchase="purchase" in actions,
    )


def test_levenshtein_distance_and_normalized_boundaries():
    seq = ["browse", "click", "cart"]
    assert SequenceDistance.levenshtein_distance(seq, seq) == 0
    assert SequenceDistance.levenshtein_distance(seq, ["browse", "cart"]) == 1
    assert SequenceDistance.levenshtein_distance([], ["browse"]) == 1
    assert SequenceDistance.normalized_distance([], []) == 0.0
    assert SequenceDistance.normalized_distance(seq, ["x", "y", "z"]) == 1.0


def test_journey_distance_ignores_timestamp_and_duration():
    a = _journey("u1", ["browse", "click"])
    b = _journey("u2", ["browse", "click"])
    b.events[0].timestamp = pd.Timestamp("2025-01-01")
    b.events[0].duration = 999.0
    assert SequenceDistance.journey_distance(a, b) == 0.0
    c = _journey("u3", ["browse", "cart"])
    assert SequenceDistance.journey_distance(a, c) == 0.5


def test_prototype_detector_small_input_and_assignment():
    journeys = [_journey("u1", ["browse", "click"]), _journey("u2", ["search", "cart"])]
    detector = PrototypeDetector(n_prototypes=5).fit(journeys)
    assert detector.prototypes == journeys  # 样本数 <= n_prototypes 时全部作为原型
    assert detector.prototype_labels == []

    detector = PrototypeDetector(n_prototypes=1).fit(journeys)
    assert len(detector.prototypes) == 1
    assert detector.prototype_labels == ["App深度浏览型"]
    idx, distance = detector.assign_to_prototype(journeys[0])
    assert idx == 0
    assert distance >= 0.0
    summary = detector.get_prototype_summary()
    assert summary[0]["n_events"] == 2
    assert summary[0]["channel_distribution"] == {"app": 2}


def test_predictor_rates_and_empty_journey():
    journeys = [
        _journey("u1", ["browse", "purchase"]),
        _journey("u2", ["browse", "purchase"]),
        _journey("u3", ["browse"]),
    ]
    detector = PrototypeDetector(n_prototypes=3).fit(journeys)
    predictor = PurchasePredictor(detector)
    predictor.fit(journeys)
    assert sum(predictor.prototype_conversion_rates.values()) > 0
    result = predictor.predict(journeys[0])
    assert 0.0 <= result["purchase_probability"] <= 1.0
    assert result["assigned_prototype"] in (0, 1, 2)
    assert result["confidence"] in ("high", "medium", "low")

    # 边界：空旅程对所有原型距离均为 1.0
    empty = CustomerJourney(user_id="empty", events=[])
    idx, distance = detector.assign_to_prototype(empty)
    assert distance == 1.0
    empty_result = predictor.predict(empty)
    assert empty_result["distance_to_prototype"] == 1.0
    assert empty_result["confidence"] == "low"
