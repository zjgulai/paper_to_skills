"""identity_fraud_detection 确定性行为测试（纯标准库）。"""
from datetime import datetime, timedelta

from .model import (
    AccountGraphAnalyzer,
    AccountProfile,
    BehaviorAnomalyDetector,
    DeviceFingerprintMatcher,
    IdentityFraudDetector,
)


def make_account(account_id, *, fp=None, fraud=False, behavior=None, payment=None, ip=None):
    return AccountProfile(
        account_id=account_id,
        device_fingerprint=fp if fp is not None else {"ua": "Chrome", "os": "Win"},
        behavior_sequence=behavior if behavior is not None else [],
        registration_time=datetime(2024, 1, 1) - timedelta(days=100),
        is_known_fraud=fraud,
        payment_hash=payment,
        ip_prefix=ip,
    )


def test_jaccard_similarity_counts_matching_keys_only():
    matcher = DeviceFingerprintMatcher()
    a = {"ua": "Chrome", "os": "Win", "lang": "en"}
    b = {"ua": "Chrome", "os": "Mac"}
    # 交集 1（ua），并集 3：1/3；缺键 os 与 lang 都不算匹配。
    assert matcher.jaccard_similarity(a, b) == 1 / 3
    assert matcher.jaccard_similarity({}, {}) == 0.0
    assert matcher.jaccard_similarity(a, a) == 1.0


def test_device_score_unique_and_known_fraud_peer():
    matcher = DeviceFingerprintMatcher()
    target = make_account("A", fp={"ua": "Chrome", "os": "Win"})
    unique = make_account("B", fp={"ua": "Firefox", "os": "Mac"})
    score, detail = matcher.compute_device_fraud_score(target, [target, unique])
    assert score == 0.0
    assert "唯一" in detail

    fraud_peer = make_account("F", fp={"ua": "Chrome", "os": "Win"}, fraud=True)
    score, _ = matcher.compute_device_fraud_score(target, [target, fraud_peer])
    # 1 个相似账号且为欺诈：0.3*(1/5) + 0.7*1 = 0.76。
    assert score == 0.3 * (1 / 5) + 0.7


def test_behavior_score_insufficient_baseline_boundary():
    detector = BehaviorAnomalyDetector()
    target = make_account("A", behavior=[{"type": "purchase", "hour": 3}])
    score, detail = detector.compute_behavior_score(target, [target])
    assert score == 0.0
    assert "基线样本不足" in detail

    empty = make_account("E", behavior=[])
    score, detail = detector.compute_behavior_score(empty, [empty])
    assert score == 0.0
    assert "行为数据不足" in detail


def test_build_edges_weights_by_shared_signals():
    analyzer = AccountGraphAnalyzer()
    a = make_account("A", fp={"ua": "x"}, payment="p", ip="1.2.3")
    b = make_account("B", fp={"ua": "x"}, payment="p", ip="1.2.3")
    c = make_account("C", fp={"ua": "y"})
    adj = analyzer.build_edges([a, b, c])
    # 设备 + 支付 + IP，取最大边权 0.9（支付 0.8、IP 0.5 均低于设备）。
    assert dict(adj["A"])["B"] == 0.9
    assert dict(adj["B"])["A"] == 0.9
    assert adj["C"] == []


def test_label_propagation_and_network_score_isolated_boundary():
    analyzer = AccountGraphAnalyzer()
    a = make_account("A", fp={"x": "1"}, fraud=True)
    b = make_account("B", fp={"x": "1"}, fraud=True)
    c = make_account("C", fp={"y": "2"})
    accounts = [a, b, c]
    adj = analyzer.build_edges(accounts)
    labels = analyzer.label_propagation(accounts, adj, n_iterations=5)
    assert labels["A"] == labels["B"]

    isolated_score, detail = analyzer.compute_network_score(c, accounts)
    assert isolated_score == 0.0
    assert "孤立节点" in detail


def test_detect_bounds_and_risk_levels_on_synthetic_accounts():
    normal_fp = {"ua": "Chrome", "os": "Win", "lang": "en"}
    fraud_fp = {"ua": "OldChrome", "os": "Linux", "lang": "zh"}
    accounts = []
    for i in range(3):
        accounts.append(make_account(
            f"USER-{i}", fp=normal_fp,
            behavior=[
                {"type": "purchase", "hour": 10 + i, "category": "stroller"},
                {"type": "purchase", "hour": 11 + i, "category": "formula"},
                {"type": "review", "hour": 20},
            ],
        ))
    for i in range(3):
        accounts.append(make_account(
            f"FRAUD-{i}", fp=fraud_fp, fraud=(i == 0),
            behavior=[
                {"type": "purchase", "hour": 3, "category": "stroller"},
                {"type": "purchase", "hour": 3, "category": "stroller"},
                {"type": "review", "hour": 4},
            ],
            payment="shared-pay",
        ))

    detector = IdentityFraudDetector()
    for target in accounts:
        report = detector.detect(target, accounts)
        assert 0.0 <= report.fraud_score <= 1.0
        assert report.risk_level in {"LOW", "MEDIUM", "HIGH"}
        assert len(report.signals) == 3
    assert detector.detect(accounts[0], accounts).risk_level == "LOW"


if __name__ == "__main__":
    test_jaccard_similarity_counts_matching_keys_only()
    test_device_score_unique_and_known_fraud_peer()
    test_behavior_score_insufficient_baseline_boundary()
    test_build_edges_weights_by_shared_signals()
    test_label_propagation_and_network_score_isolated_boundary()
    test_detect_bounds_and_risk_levels_on_synthetic_accounts()
    print("OK")
