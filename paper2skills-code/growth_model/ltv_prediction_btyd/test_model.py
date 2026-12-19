"""BTYD LTV 预测测试（需要 numpy/pandas/scipy）。"""
import pytest

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
pytest.importorskip("scipy")

from model import (  # noqa: E402
    bgnbd_log_likelihood,
    estimate_bgnbd_params,
    predict_clv,
    predict_future_transactions,
    predict_p_alive,
)

PARAMS = {"r": 1.0, "alpha": 2.0, "a": 0.8, "b": 3.0}


def test_log_likelihood_rejects_nonpositive_params_and_scalar():
    assert bgnbd_log_likelihood((0.0, 2.0, 0.8, 3.0), 2, 1.0, 12.0) == 1e10
    value = bgnbd_log_likelihood((1.0, 2.0, 0.8, 3.0), 2, 1.0, 12.0)
    assert np.isfinite(value)


def test_p_alive_zero_frequency_and_bounds():
    assert predict_p_alive(0, 1.0, 12.0, PARAMS) == (3.0 / 3.8) ** 1.0
    for freq in (1, 5, 100):
        p = predict_p_alive(freq, float(freq), 12.0, PARAMS)
        assert 0.0 <= p <= 1.0


def test_future_transactions_formula_and_zero_horizon():
    freq, recency, T = 2, 5.0, 12.0
    expected = predict_p_alive(freq, recency, T, PARAMS) * (freq + 0.5) / (T + 1) * 12
    assert np.isclose(predict_future_transactions(freq, recency, T, 12, PARAMS), expected)
    assert predict_future_transactions(freq, recency, T, 0, PARAMS) == 0.0


def test_estimate_params_and_predict_clv_frame():
    df = pd.DataFrame({
        "customer_id": ["C1", "C2"],
        "frequency": [0, 4],
        "recency": [0.0, 4.0],
        "T": [12.0, 12.0],
        "monetary_value": [40.0, 80.0],
        "acquisition_channel": ["tiktok", "google"],
    })
    params = estimate_bgnbd_params(df)
    assert set(params) == {"r", "alpha", "a", "b"}
    assert params["a"] == 0.8
    assert params["b"] >= 1.0

    clv = predict_clv(df, params, t_future=12)
    assert len(clv) == 2
    assert list(clv.columns[:4]) == ["customer_id", "frequency", "recency", "T"]
    assert (clv["clv_12m"] >= 0).all()
    assert set(clv["segment"]).issubset({"Star", "Sleeper", "Lost", "Fading"})
    # 零购买用户无频率贡献，购买次数应为 0
    assert clv.loc[0, "predicted_purchases_12m"] == 0.0
