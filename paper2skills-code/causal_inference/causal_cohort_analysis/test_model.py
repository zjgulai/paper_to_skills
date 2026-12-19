"""因果队列分析确定性测试（纯标准库）。"""
import sys
import types
from pathlib import Path


def _stub_package_if_broken(package_name: str) -> None:
    """兄弟目录 __init__.py 引用了不存在的导出，先置空包避免 pytest 收集时报错。"""
    if package_name in sys.modules:
        return
    package = types.ModuleType(package_name)
    package.__path__ = [str(Path(__file__).parent.parent / package_name.rsplit(".", 1)[-1])]
    sys.modules[package_name] = package


_stub_package_if_broken("guardrailed_uplift_targeting")

from .model import CohortRecord, DiDCohortAnalyzer, SyntheticControlCohort


def _records() -> list[CohortRecord]:
    return [
        CohortRecord("t1", "2025-10", True, 100, [120, 115]),
        CohortRecord("t2", "2025-10", True, 100, [120, 115]),
        CohortRecord("c1", "2025-10", False, 90, [95, 95]),
        CohortRecord("c2", "2025-10", False, 90, [95, 95]),
    ]


def test_did_computes_period_att_and_group_counts():
    analyzer = DiDCohortAnalyzer(n_bootstrap=20).fit(_records())
    results = analyzer.compute_all_periods()
    # (120-100) - (95-90) = 15; (115-100) - (95-90) = 10
    assert [r.att for r in results] == [15, 10]
    assert [r.period for r in results] == [1, 2]
    assert all(r.n_treated == 2 and r.n_control == 2 for r in results)
    assert all(r.ci_lower <= r.att <= r.ci_upper for r in results)


def test_did_rejects_single_arm_and_inconsistent_periods():
    records = _records()
    try:
        DiDCohortAnalyzer().fit(records[:2])
    except ValueError:
        pass
    else:
        raise AssertionError("缺少对照组必须抛 ValueError")

    bad = _records()
    bad[0].post_metrics = [120]
    try:
        DiDCohortAnalyzer().fit(bad)
    except ValueError:
        pass
    else:
        raise AssertionError("期数不一致必须抛 ValueError")


def test_synthetic_control_equal_donors_and_counterfactual():
    scm = SyntheticControlCohort(max_iter=10, lr=0.005)
    scm.fit([10, 10], {"a": [10, 10], "b": [10, 10]})
    assert scm._weights == [0.5, 0.5]
    assert scm.predict_counterfactual({"a": [5], "b": [7]}) == [6.0]
    assert scm.compute_att_scm([9], {"a": [5], "b": [7]}) == [3.0]


if __name__ == "__main__":
    test_did_computes_period_att_and_group_counts()
    test_did_rejects_single_arm_and_inconsistent_periods()
    test_synthetic_control_equal_donors_and_counterfactual()
    print("OK")
