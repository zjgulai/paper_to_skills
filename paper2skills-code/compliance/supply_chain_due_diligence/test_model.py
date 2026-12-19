"""供应商尽职调查评分测试（仅使用标准库）。"""
import importlib.util
from pathlib import Path as _Path
_spec = importlib.util.spec_from_file_location("_test_supply_chain_due_diligence", _Path(__file__).with_name("model.py"))
_model = importlib.util.module_from_spec(_spec)
import sys as _sys
_sys.modules[_spec.name] = _model
_spec.loader.exec_module(_model)
DueDiligenceScorer = _model.DueDiligenceScorer
EnvironmentalChecker = _model.EnvironmentalChecker
LaborComplianceChecker = _model.LaborComplianceChecker
ProductCertChecker = _model.ProductCertChecker
RiskLevel = _model.RiskLevel
SupplierProfile = _model.SupplierProfile


def _clean() -> SupplierProfile:
    return SupplierProfile(
        supplier_id="SUP-1", name="优质工厂", country="CN",
        labor_cert="BSCI", labor_cert_valid=True,
        wage_ratio_to_minimum=1.4, max_weekly_hours=55.0,
        env_cert="ISO 14001", env_cert_valid=True,
        has_carbon_data=True, wastewater_compliant=True,
        product_certs=["CE", "FCC"], product_certs_valid=True,
        factory_audit_pass_rate=0.96,
    )


def test_per_checker_scoring_and_deductions():
    clean = _clean()
    assert LaborComplianceChecker().score(clean)[0] == 100.0
    assert EnvironmentalChecker().score(clean)[0] == 100.0
    assert ProductCertChecker().score(clean)[0] == 100.0

    bad = _clean()
    bad.labor_cert_valid = False
    bad.wage_ratio_to_minimum = 0.9
    bad.max_weekly_hours = 70
    score, notes = LaborComplianceChecker().score(bad)
    assert score == 100 - 25 - 20 - 10
    assert len(notes) == 3

    bad.env_cert_valid = False
    bad.has_carbon_data = False
    bad.wastewater_compliant = False
    assert EnvironmentalChecker().score(bad)[0] == 100 - 20 - 15 - 15

    bad.product_certs = []
    bad.product_certs_valid = False
    bad.factory_audit_pass_rate = 0.7
    assert ProductCertChecker().score(bad)[0] == 100 - 30 - 15


def test_uflpa_is_one_vote_veto():
    profile = _clean()
    profile.uflpa_listed = True
    score, notes = LaborComplianceChecker().score(profile)
    assert score == 0.0
    assert len(notes) == 1
    result = DueDiligenceScorer().evaluate(profile)
    assert result.is_blocked
    assert result.risk_level == RiskLevel.BLOCKED
    assert result.total_score == 0.0


def test_overall_weighted_score_and_risk_levels():
    scorer = DueDiligenceScorer()
    good = scorer.evaluate(_clean())
    assert good.total_score == 100.0
    assert good.risk_level == RiskLevel.GREEN
    assert not good.is_blocked

    mid = _clean()
    mid.labor_cert_valid = False  # labor=75 → 75*.4+100*.3+100*.3 = 90
    mid.env_cert_valid = False    # env=80 → 90-6 = 84 → still GREEN
    result = scorer.evaluate(mid)
    assert result.total_score == 84.0
    assert result.risk_level == RiskLevel.GREEN

    bad = _clean()
    bad.labor_cert_valid = False
    bad.wage_ratio_to_minimum = 0.9
    bad.max_weekly_hours = 70  # labor=45
    bad.env_cert_valid = False
    bad.has_carbon_data = False
    bad.wastewater_compliant = False  # env=50
    bad.product_certs = []
    bad.factory_audit_pass_rate = 0.7  # product=55
    result = scorer.evaluate(bad)
    assert result.total_score == round(45 * 0.4 + 50 * 0.3 + 55 * 0.3, 1)
    assert result.risk_level == RiskLevel.RED
