"""market_size_estimation 确定性测试：GT 校准、三层切分、自下而上估算。"""
import pytest

pytest.importorskip("numpy")
from .model import (
    bass_diffusion_curve,
    bottomup_estimate,
    calibrate_gt_volume,
    topdown_estimate,
)


def test_calibrate_gt_volume_mid_and_interval():
    low, mid, high = calibrate_gt_volume(25.0, 40_000, anchor_gt_peak=100.0, rounding_error_pct=0.3)
    assert mid == 10_000
    assert low == 7_000
    assert high == 13_000


def test_calibrate_gt_volume_zero_index_boundary():
    assert calibrate_gt_volume(0.0, 40_000) == (0, 0, 0)


def test_topdown_estimate_three_layers():
    assert topdown_estimate(1_000_000.0, 0.5, 0.4, 0.25) == (500_000.0, 200_000.0, 50_000.0)


def test_topdown_estimate_empty_share_boundary():
    assert topdown_estimate(1_000_000.0, 0.0, 0.4, 0.25) == (0.0, 0.0, 0.0)


def test_bottomup_estimate_and_empty_competitors():
    tam, sam, som = bottomup_estimate(
        [100, 50], asp=20.0, market_coverage_multiplier=1.5, own_target_monthly_units=10
    )
    assert sam == 36_000.0
    assert tam == 54_000.0
    assert som == 2_400.0
    assert bottomup_estimate([], asp=20.0)[:2] == (0.0, 0.0)


def test_bass_diffusion_single_period_and_increasing():
    curve = bass_diffusion_curve(1_000.0, p=0.03, q=0.38, periods=6)
    assert len(curve) == 6
    assert float(curve[0]) == pytest.approx(30.0)
    assert float(curve[1]) > float(curve[0])
