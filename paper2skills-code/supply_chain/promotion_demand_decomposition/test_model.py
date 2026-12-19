"""promotion_demand_decomposition 确定性测试：备货分解公式与 PPE 修正边界。"""
import sys
from pathlib import Path

import pytest

pytest.importorskip("numpy")
pytest.importorskip("pandas")

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import PromoPlan, spade_ppe_correction  # noqa: E402


def make_plan(**overrides):
    defaults = dict(
        sku_id="SKU-X", promo_name="618", baseline_daily=100.0,
        lift_multiplier=4.0, promo_days=7,
        post_dip_ratio=0.2, post_dip_days=10,
        pre_dip_ratio=0.1, pre_dip_days=5,
    )
    defaults.update(overrides)
    return PromoPlan(**defaults)


def test_promo_plan_stock_decomposition_exact():
    plan = make_plan()
    # baseline = 100*(5+7+10)=2200；lift=(4-1)*100*7=2100；post_dip=0.2*100*10=200。
    assert plan.baseline_stock == 2200.0
    assert plan.lift_stock == 2100.0
    assert plan.post_dip_reduction == 200.0
    assert plan.optimal_stock == 2200 + 2100 - 200
    # naive = 4*100*(5+7+10)=8800。
    assert plan.naive_stock == 8800.0
    assert plan.saving_vs_naive == 8800 - 4100


def test_promo_plan_no_lift_no_dip_boundary():
    plan = make_plan(lift_multiplier=1.0, post_dip_ratio=0.0)
    assert plan.lift_stock == 0.0
    assert plan.post_dip_reduction == 0.0
    assert plan.optimal_stock == plan.baseline_stock
    assert plan.naive_stock == plan.baseline_stock
    assert plan.saving_vs_naive == 0.0


def test_spade_ppe_correction_no_transition_is_identity():
    import numpy as np
    raw = np.array([10.0, 12.0, 14.0, 16.0])
    flags = np.array([0, 0, 0, 0])
    corrected = spade_ppe_correction(raw, flags)
    assert list(corrected) == list(raw)


def test_spade_ppe_correction_reduces_post_promo_forecast():
    import numpy as np
    raw = np.array([10.0, 30.0, 20.0, 20.0])
    # t=1 为促销，t=2 起进入 PPE。
    flags = np.array([0, 1, 0, 0])
    corrected = spade_ppe_correction(raw, flags, post_promo_window=21, ppe_decay=0.5)
    assert corrected[0] == raw[0]
    assert corrected[1] == raw[1]
    # PPE 修正后预测被向下拉且非负。
    assert corrected[2] < raw[2]
    assert corrected[2] >= 0.0


if __name__ == "__main__":
    test_promo_plan_stock_decomposition_exact()
    test_promo_plan_no_lift_no_dip_boundary()
    test_spade_ppe_correction_no_transition_is_identity()
    test_spade_ppe_correction_reduces_post_promo_forecast()
    print("OK")
