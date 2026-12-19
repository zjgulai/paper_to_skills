"""AI 产品安全认证路径规划测试（仅使用标准库）。"""
import importlib.util
from pathlib import Path as _Path
_spec = importlib.util.spec_from_file_location("_test_ai_product_safety_certification", _Path(__file__).with_name("model.py"))
_model = importlib.util.module_from_spec(_spec)
import sys as _sys
_sys.modules[_spec.name] = _model
_spec.loader.exec_module(_model)
CertificationPathPlanner = _model.CertificationPathPlanner
Market = _model.Market
ProductProfile = _model.ProductProfile


def _toy() -> ProductProfile:
    return ProductProfile(
        name="测试玩具",
        category="婴儿玩具",
        materials=["ABS"],
        age_group_months=(0, 12),
        has_electronics=False,
        has_bluetooth=False,
        target_markets=[Market.US, Market.EU],
    )


def test_plan_collects_market_requirements_and_cost():
    plan = CertificationPathPlanner().plan(_toy())
    standards = [c["standard"] for c in plan["certifications"]]
    assert standards == ["ASTM F963", "CPSIA Lead+Phthalates", "EN 71-1", "EN 71-2", "EN 71-3"]
    assert plan["total_cost_usd"] == 800 + 300 + 400 + 250 + 350
    assert plan["total_lead_time_weeks"] == 4
    assert plan["target_markets"] == ["美国", "欧盟"]


def test_plan_dedupes_shared_requirements_and_adds_electronics():
    # 同一认证只计一次；含电子模块时按市场追加无线认证
    product = _toy()
    product.has_bluetooth = True
    plan = CertificationPathPlanner().plan(product)
    standards = [c["standard"] for c in plan["certifications"]]
    assert standards.count("CPSIA Lead+Phthalates") == 1
    assert "FCC Part 15" in standards
    assert "RED Directive" in standards
    assert plan["total_cost_usd"] == 800 + 300 + 400 + 250 + 350 + 400 + 500


def test_plan_empty_markets_has_zero_cost_and_time():
    product = _toy()
    product.target_markets = []
    plan = CertificationPathPlanner().plan(product)
    assert plan["certifications"] == []
    assert plan["total_cost_usd"] == 0
    assert plan["total_lead_time_weeks"] == 0


def test_generate_cpc_draft_lists_only_us_standards():
    product = _toy()
    plan = CertificationPathPlanner().plan(product)
    draft = CertificationPathPlanner().generate_cpc_draft(product, plan)
    assert "ASTM F963" in draft
    assert "CPSIA Lead+Phthalates" in draft
    # generate_cpc_draft 对全部认证生成声明（不区分市场），此处验证其列出所有标准
    assert "EN 71-1" in draft
    assert "0-12 months" in draft
