"""营销组合模型确定性测试。"""
import pytest

pytest.importorskip("numpy")
pytest.importorskip("pandas")
pytest.importorskip("scipy")

from model import AdstockTransformer, HillSaturation, SimpleMMM


def test_adstock_recursive_decay():
    out = AdstockTransformer(decay_rate=0.5).transform([10, 0, 0])
    assert list(out) == [10, 5, 2.5]


def test_adstock_single_sample_is_input_unchanged():
    out = AdstockTransformer(decay_rate=0.9).transform([7])
    assert list(out) == [7]


def test_hill_at_half_saturation_point():
    transform = HillSaturation(K=2.0, eta=2.0)
    assert transform.transform(2.0) == pytest.approx(0.5)
    assert transform.transform(0.0) == 0.0


def test_marginal_roas_defaults_to_zero_for_unknown_channel():
    model = SimpleMMM()
    model.coef = {"facebook": 2.5}
    assert model.calculate_marginal_roas("facebook", 100) == 2.5
    assert model.calculate_marginal_roas("unknown", 100) == 0
