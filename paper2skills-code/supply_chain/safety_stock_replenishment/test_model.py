"""safety_stock_replenishment 确定性测试：安全库存、ROP、EOQ 公式与边界。"""
import sys
from pathlib import Path

import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import calculate_eoq, calculate_rop, calculate_safety_stock  # noqa: E402


def test_safety_stock_normal_quantile_and_zero_volatility():
    # z(0.95)=1.64485，sigma_ltd = 2*sqrt(4) = 4 → SS ≈ 6.579。
    assert calculate_safety_stock(2, 4, 0.95) == pytest.approx(6.579414507805889)
    # 需求无波动 → 安全库存为 0。
    assert calculate_safety_stock(0, 4, 0.95) == pytest.approx(0.0)
    # 提前期为 0 → sigma_ltd = 0。
    assert calculate_safety_stock(2, 0, 0.95) == pytest.approx(0.0)


def test_rop_adds_demand_during_lead_time():
    assert calculate_rop(10, 4, 20) == 60.0
    # 单样本/零需求边界：ROP 仅剩安全库存。
    assert calculate_rop(0, 4, 15) == 15.0


def test_eoq_formula_and_integer_rounding():
    # sqrt(2*5200*100/2) = sqrt(520000) ≈ 721.11 → int() = 721。
    assert calculate_eoq(5200, 100, 2) == 721
    # 极小需求边界：sqrt(2*1*1/100)=0.141 → int() = 0。
    assert calculate_eoq(1, 1, 100) == 0


if __name__ == "__main__":
    test_safety_stock_normal_quantile_and_zero_volatility()
    test_rop_adds_demand_during_lead_time()
    test_eoq_formula_and_integer_rounding()
    print("OK")
