"""虚假评论检测测试（仅使用标准库）。"""
import importlib.util
from pathlib import Path as _Path
_spec = importlib.util.spec_from_file_location("_test_fake_review_detection", _Path(__file__).with_name("model.py"))
_model = importlib.util.module_from_spec(_spec)
import sys as _sys
_sys.modules[_spec.name] = _model
_spec.loader.exec_module(_model)
EvidenceGraph = _model.EvidenceGraph
FraudDetectionPipeline = _model.FraudDetectionPipeline
GraphFraudDetector = _model.GraphFraudDetector
ReviewNode = _model.ReviewNode
SemanticCamouflageDetector = _model.SemanticCamouflageDetector


def _review(rid: str, uid: str, text: str, rating: float, ts: float, verified: bool = False) -> ReviewNode:
    return ReviewNode(rid, uid, text, rating, ts, "amazon", is_verified=verified)


def test_graph_edges_and_neighbor_lookup():
    graph = EvidenceGraph()
    graph.add_review(_review("r1", "u1", "ok", 4.0, 1000.0))
    graph.add_review(_review("r2", "u1", "ok", 4.0, 4000.0))  # 同用户，无时间邻近
    graph.add_review(_review("r3", "u2", "ok", 4.0, 1050.0))  # 不同用户，时间邻近
    graph.build_edges()
    assert sorted(graph.edges) == [
        ("r1", "r2", "same_user"),
        ("r1", "r3", "temporal_proximity"),
        ("r2", "r3", "temporal_proximity"),
    ]
    assert sorted(graph.get_neighbors("r1")) == ["r2", "r3"]
    assert sorted(graph.get_neighbors("r3")) == ["r1", "r2"]
    assert graph.get_neighbors("nonexistent") == []


def test_network_features_and_fraud_score_boundaries():
    graph = EvidenceGraph()
    for i in range(11):
        graph.add_review(_review(f"r{i}", "bot", "Amazing!", 5.0, 1000.0 + i * 10))
    graph.build_edges()
    detector = GraphFraudDetector(graph)
    features = detector.compute_network_features("r0")
    assert features["user_review_count"] == 11
    assert features["extreme_rating"] == 1.0
    assert features["is_verified"] == 0.0
    assert detector.fraud_score(features) == 0.75  # 同用户>10篇 + 极端评分未认证 + 同用户边>3
    assert detector.fraud_score({"user_review_count": 1, "is_verified": 1.0}) == 0.0
    assert detector.compute_network_features("missing") == {}


def test_semantic_camouflage_short_text_penalty():
    detector = SemanticCamouflageDetector()
    fake = "Amazing perfect love must buy highly recommend!"
    genuine = ("Although the suction is strong, I found the assembly complicated "
               "because the parts do not align well and cleaning takes time.")
    assert detector.camouflage_score(fake) > detector.camouflage_score(genuine)
    assert detector.is_camouflaged(fake)
    assert not detector.is_camouflaged(genuine)
    # 空文本：fake_ratio=0，但短文本惩罚 0.3 → 未达阈值 0.6
    assert detector.camouflage_score("") == 0.3
    assert not detector.is_camouflaged("")


def test_pipeline_scores_and_groups():
    pipeline = FraudDetectionPipeline()
    reviews = [
        _review("b1", "b1", "Amazing! Perfect! Must buy!", 5.0, 1000.0),
        _review("b2", "b2", "Love it! Highly recommend!", 5.0, 1050.0),
        _review("b3", "b3", "Amazing perfect love!", 5.0, 1100.0),
        _review("real", "real", "Battery lasts three hours, suction acceptable but assembly is tricky.",
                4.0, 5000.0, verified=True),
    ]
    pipeline.add_reviews(reviews)
    scores = {rid: (score, label) for rid, score, label in pipeline.score_reviews()}
    assert round(scores["b1"][0], 2) == 0.44  # 0.6 图分数 0.4 + 0.4 语义分数 0.8
    assert scores["b1"][0] > scores["real"][0]
    assert scores["b1"][1] == "genuine"  # 组合分数未超过 0.5
    assert scores["real"] == (0.0, "genuine")
    groups = pipeline.get_fraud_groups()
    assert any(len(g) >= 3 for g in groups)

    empty_pipeline = FraudDetectionPipeline()
    assert empty_pipeline.score_reviews() == []
    assert empty_pipeline.get_fraud_groups() == []
