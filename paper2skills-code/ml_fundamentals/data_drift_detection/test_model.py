"""数据漂移检测确定性测试。"""
from datetime import date

import pytest

pytest.importorskip("numpy")
pytest.importorskip("pandas")

from model import (
    DriftType,
    classify_drift,
    compute_psi,
    is_promo_window,
    psi_threshold,
)


def test_compute_psi_zero_for_identical_distribution():
    ref = [0.0] * 25 + [1.0] * 25
    assert compute_psi(ref, ref) == pytest.approx(0.0, abs=1e-6)


def test_compute_psi_empty_input_returns_zero():
    assert compute_psi([], []) == 0.0


def test_psi_threshold_small_batch_and_promo_window():
    assert psi_threshold(500) == (0.20, 0.25)
    assert psi_threshold(100) == (0.25, 0.30)
    assert psi_threshold(100, is_promo_window=True) == (0.35, 0.40)


def test_classify_drift_boundaries():
    assert classify_drift(0.05, 1000, False)[0] is DriftType.NO_DRIFT
    assert classify_drift(0.15, 1000, False)[0] is DriftType.WARNING
    assert classify_drift(0.22, 1000, False)[0] is DriftType.ALERT
    assert classify_drift(0.30, 1000, False)[0] is DriftType.CRITICAL
    assert classify_drift(0.30, 1000, True)[0] is DriftType.SEASONAL


def test_is_promo_window_boundaries():
    assert is_promo_window(date(2026, 6, 1))
    assert is_promo_window(date(2026, 11, 30))
    assert not is_promo_window(date(2026, 7, 1))
