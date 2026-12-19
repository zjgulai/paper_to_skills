"""VOC 供应链信号桥的确定性单元测试。"""
import pytest

pytest.importorskip("numpy")
pytest.importorskip("pandas")

from .model import classify_review_signals, generate_replenishment_signals


def test_classify_review_signals():
    pd = pytest.importorskip("pandas")
    df = pd.DataFrame({
        "date": ["2025-06-01", "2025-06-02", "2025-06-03"],
        "rating": [1, 5, None],
        "text": ["out of stock again", "highly recommend, stock up", "普通评论"],
        "verified": [True, True, False],
    })
    result = classify_review_signals(df)
    assert result["is_stockout"].tolist() == [True, False, False]
    assert result["is_demand_surge"].tolist() == [False, True, False]
    assert result["signals"].tolist()[2] == ["neutral"]
    assert result["sentiment_intensity"].iloc[0] == pytest.approx(1.0)
    assert result["sentiment_intensity"].iloc[1] == 0.0
    assert result["sentiment_intensity"].iloc[2] == 0.5  # NaN 评分走兜底
    assert "signals" not in df.columns  # 输入保持不变


def test_empty_reviews_produces_empty_classification():
    pd = pytest.importorskip("pandas")
    empty = pd.DataFrame({"date": [], "rating": [], "text": [], "verified": []})
    result = classify_review_signals(empty)
    assert len(result) == 0
    assert "is_stockout" in result.columns


def test_generate_replenishment_signals_thresholds():
    pd = pytest.importorskip("pandas")
    rows = pd.DataFrame([
        {"week": "W1", "DPI": 0.30, "competitor_switch_reviews": 0,
         "stockout_rate": 0.5, "demand_surge_reviews": 0},   # P0
        {"week": "W2", "DPI": 0.20, "competitor_switch_reviews": 0,
         "stockout_rate": 0.2, "demand_surge_reviews": 0},   # P1
        {"week": "W3", "DPI": 0.01, "competitor_switch_reviews": 0,
         "stockout_rate": 0.0, "demand_surge_reviews": 6},   # P2
        {"week": "W4", "DPI": 0.0, "competitor_switch_reviews": 0,
         "stockout_rate": 0.0, "demand_surge_reviews": 0},   # 无信号
    ])
    actions = generate_replenishment_signals(rows)
    assert [a["week"] for a in actions] == ["W1", "W2", "W3"]
    assert [a["priority"] for a in actions] == ["P0", "P1", "P2"]
    assert [a["safety_stock_multiplier"] for a in actions] == [2.5, 2.0, 1.8]


def test_empty_dpi_rows_return_no_actions():
    pd = pytest.importorskip("pandas")
    assert generate_replenishment_signals(pd.DataFrame()) == []


if __name__ == "__main__":
    test_classify_review_signals()
    test_empty_reviews_produces_empty_classification()
    test_generate_replenishment_signals_thresholds()
    test_empty_dpi_rows_return_no_actions()
    print("OK")
