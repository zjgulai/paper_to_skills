"""Guardrailed Uplift Targeting 确定性测试（纯标准库）。

本目录 __init__.py 引用了 model.py 中不存在的导出；先注册同名空包，
让 pytest 跳过该 __init__，再直接按文件加载 model.py。
"""
import importlib.util
import sys
import types
from pathlib import Path

_package_name = "causal_inference.guardrailed_uplift_targeting"
_package = types.ModuleType(_package_name)
_package.__path__ = [str(Path(__file__).parent)]
sys.modules[_package_name] = _package

_spec = importlib.util.spec_from_file_location(
    f"{_package_name}.model", Path(__file__).with_name("model.py")
)
model = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = model
_spec.loader.exec_module(model)

CustomerFeatures = model.CustomerFeatures
SimpleTree = model.SimpleTree
UpliftOptimizer = model.UpliftOptimizer


def test_simple_tree_splits_on_single_feature():
    tree = SimpleTree(max_depth=1, min_samples=1).fit([[0], [1]], [0, 1])
    assert tree.predict([[0], [1]]) == [0, 1]


def test_optimizer_targets_top_persuadables_only():
    customers = [CustomerFeatures(f"C{i}", 1, 0, float(100 * i), False, 12, 100) for i in range(4)]
    policy = UpliftOptimizer(budget_pct=0.5, cost=10).optimize(customers, [0.3, 0.2, -0.1, -0.2])
    assert policy.targeting_rate == 0.5
    assert policy.expected_lift == 0.25
    assert policy.total_cost == 20
    assert policy.n_persuadables == 2
    assert policy.n_sleeping_dogs == 2


def test_optimizer_boundary_no_positive_scores():
    customers = [CustomerFeatures(f"C{i}", 1, 0, 100.0, False, 12, 100) for i in range(4)]
    policy = UpliftOptimizer().optimize(customers, [0.0, -0.1, -0.2, -0.3])
    assert policy.targeting_rate == 0
    assert policy.total_cost == 0
    assert policy.n_sleeping_dogs == 3


if __name__ == "__main__":
    test_simple_tree_splits_on_single_feature()
    test_optimizer_targets_top_persuadables_only()
    test_optimizer_boundary_no_positive_scores()
    print("OK")
