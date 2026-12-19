"""长尾 SEO 确定性测试。"""
import pytest

pytest.importorskip("numpy")

from .model import compute_opportunity_score, generate_sample_data, simple_text_embedding


def test_opportunity_score_formula_and_monotonicity():
    score = compute_opportunity_score(15000, 0.35, 0.0)
    assert score == pytest.approx(1.0)
    assert compute_opportunity_score(1000, 0.2, 10.0) < score
    assert compute_opportunity_score(0, 0.0, 15.0) == 0.0


def test_text_embedding_is_normalized_and_deterministic():
    vec = simple_text_embedding("Quiet Breast Pump")
    assert len(vec) == 64
    assert float((vec ** 2).sum()) == pytest.approx(1.0, abs=1e-6)
    assert list(simple_text_embedding("quiet breast pump")) == list(vec)


def test_generate_sample_data_shape():
    terms, products = generate_sample_data()
    assert len(terms) == 12
    assert all(len(term) == 4 for term in terms)
    assert products[0]["id"] == "B08PUMP01"


if __name__ == "__main__":
    test_opportunity_score_formula_and_monotonicity()
    test_text_embedding_is_normalized_and_deterministic()
    test_generate_sample_data_shape()
    print("OK")
