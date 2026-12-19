"""品类合规预筛纯函数测试（离线缓存数据，仅标准库）。"""
import importlib.util
from pathlib import Path as _Path
_spec = importlib.util.spec_from_file_location("_test_category_compliance_prescan", _Path(__file__).with_name("model.py"))
_model = importlib.util.module_from_spec(_spec)
import sys as _sys
_sys.modules[_spec.name] = _model
_spec.loader.exec_module(_model)
RiskLevel = _model.RiskLevel
_get_cached_cpsc_data = _model._get_cached_cpsc_data
assess_risk_level = _model.assess_risk_level
determine_fda_class = _model.determine_fda_class
extract_hazard_type = _model.extract_hazard_type
fetch_eu_rapex_count = _model.fetch_eu_rapex_count
get_compliance_requirements = _model.get_compliance_requirements
make_compliance_decision = _model.make_compliance_decision


def test_extract_hazard_type_and_fda_class():
    recalls = _get_cached_cpsc_data("uv sterilizer")
    assert len(recalls) == 2
    assert extract_hazard_type(recalls) == "Radiation"
    assert determine_fda_class(recalls, "Radiation") == "Class I"
    assert extract_hazard_type([]) == "Unknown"


def test_cached_data_and_rapex_proxy_boundaries():
    assert _get_cached_cpsc_data("完全无关的品类") == []
    assert fetch_eu_rapex_count("baby toy") == 45
    assert fetch_eu_rapex_count("完全无关的品类") == 2


def test_requirements_uv_wand_hard_block_patterns():
    req = get_compliance_requirements("uv sterilizer", "handheld wand")
    assert req["hard_block_patterns"] == ["wand", "handheld", "portable", "stick"]
    assert get_compliance_requirements("baby bottle")["cost_usd"] == (5000, 15000)
    default = get_compliance_requirements("unlisted category")
    assert default["cost_usd"] == (3000, 12000)


def test_risk_level_and_decision_boundaries():
    assert assess_risk_level(1, 0, "Class III", False) == RiskLevel.LOW
    assert assess_risk_level(2, 2, "Class III", False) == RiskLevel.MEDIUM
    assert assess_risk_level(6, 4, "Class III", False) == RiskLevel.HIGH
    assert assess_risk_level(2, 2, "Class I", False) == RiskLevel.HIGH
    assert assess_risk_level(2, 2, "Class I", True) == RiskLevel.HIGH
    assert assess_risk_level(1, 0, "Class I", True) == RiskLevel.HIGH
    assert assess_risk_level(0, 0, "Class III", True) == RiskLevel.HIGH

    blocked = make_compliance_decision(RiskLevel.HIGH, True, (25000, 45000))
    assert blocked[0] == "NO-GO"
    high = make_compliance_decision(RiskLevel.HIGH, False, (25000, 45000))
    assert high[0] == "GO-WITH-MOAT"
    assert "25,000" in high[1]
    assert make_compliance_decision(RiskLevel.LOW, False, (100, 200))[0] == "GO"
