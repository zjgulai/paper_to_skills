"""法规变更监控测试（固定基准日期，确定性断言）。"""
from datetime import date

import importlib.util
from pathlib import Path as _Path
_spec = importlib.util.spec_from_file_location("_test_regulatory_change_monitoring", _Path(__file__).with_name("model.py"))
_model = importlib.util.module_from_spec(_spec)
import sys as _sys
_sys.modules[_spec.name] = _model
_spec.loader.exec_module(_model)
AlertPriority = _model.AlertPriority
ChangeType = _model.ChangeType
ComplianceAlertEngine = _model.ComplianceAlertEngine
EffectiveStatus = _model.EffectiveStatus
RegulationDatabase = _model.RegulationDatabase
RegulationUpdate = _model.RegulationUpdate

AS_OF = date(2026, 6, 1)


def _reg(reg_id: str, effective: date, change_type: ChangeType) -> RegulationUpdate:
    return RegulationUpdate(
        reg_id=reg_id,
        agency="CPSC",
        title=f"测试法规 {reg_id}",
        effective_date=effective,
        affected_categories=["婴儿玩具"],
        change_type=change_type,
    )


def test_database_queries_and_match_fallback():
    db = RegulationDatabase()
    direct = _reg("R1", date(2026, 7, 1), ChangeType.NEW_REGULATION)
    inferred = RegulationUpdate(
        reg_id="R2", agency="FDA", title="Infant formula safety rule",
        effective_date=date(2026, 5, 1), affected_categories=[],
        change_type=ChangeType.AMENDMENT, markets=["US"],
    )
    db.add(direct)
    db.add(inferred)
    assert db.get("R1") is direct
    assert db.get("MISSING") is None
    assert len(db.all()) == 2
    assert [r.reg_id for r in db.find_by_category("婴儿玩具")] == ["R1"]
    assert [r.reg_id for r in db.find_by_category("婴儿奶粉")] == ["R2"]
    assert [r.reg_id for r in db.find_by_agency("cpsc")] == ["R1"]
    assert [r.reg_id for r in db.find_by_market("eu")] == ["R1"]
    assert [r.reg_id for r in db.find_by_market("US")] == ["R1", "R2"]
    assert [r.reg_id for r in db.find_upcoming(within_days=30, as_of=AS_OF)] == ["R1"]


def test_engine_priority_and_status_boundaries():
    db = RegulationDatabase()
    # 三天后生效 → TRANSITION / CRITICAL（<=30 天）
    soon = _reg("SOON", date(2026, 6, 4), ChangeType.NEW_REGULATION)
    # 100 天后 → FUTURE / HIGH（31-90 边界外取 91 天）
    mid = _reg("MID", date(2026, 9, 1), ChangeType.AMENDMENT)
    # 昨天生效 → ALREADY_EFFECTIVE / CRITICAL
    past = _reg("PAST", date(2026, 5, 31), ChangeType.NEW_REGULATION)
    # 执法行动即使日期远也算 IMMEDIATE / CRITICAL
    enforcement = _reg("ENF", date(2027, 1, 1), ChangeType.ENFORCEMENT_ACTION)
    for reg in (soon, mid, past, enforcement):
        db.add(reg)

    engine = ComplianceAlertEngine(db)
    a_soon = engine.analyze(soon, as_of=AS_OF)
    assert a_soon.effective_status == EffectiveStatus.TRANSITION
    assert a_soon.priority == AlertPriority.CRITICAL
    assert a_soon.days_remaining == 3
    assert a_soon.affected_products[0].days_until_effective == 3
    assert "24小时" in a_soon.action_required

    a_mid = engine.analyze(mid, as_of=AS_OF)
    assert a_mid.effective_status == EffectiveStatus.FUTURE
    assert a_mid.priority == AlertPriority.MEDIUM  # 92 天 > 90，落在 91-180 区间
    assert any("对比变更前后条款" in a for a in a_mid.affected_products[0].required_actions)  # 列表项为完整句子
    assert engine.analyze(_reg("EDGE90", date(2026, 8, 30), ChangeType.AMENDMENT), as_of=AS_OF).priority == AlertPriority.HIGH

    a_past = engine.analyze(past, as_of=AS_OF)
    assert a_past.effective_status == EffectiveStatus.ALREADY_EFFECTIVE
    assert a_past.priority == AlertPriority.CRITICAL
    assert a_past.days_remaining == -1
    assert a_past.affected_products[0].days_until_effective == 0

    a_enf = engine.analyze(enforcement, as_of=AS_OF)
    assert a_enf.effective_status == EffectiveStatus.IMMEDIATE
    assert a_enf.priority == AlertPriority.CRITICAL
    assert any("紧急停售" in x for x in a_enf.affected_products[0].required_actions)


def test_analyze_all_and_category_risk_are_priority_sorted():
    db = RegulationDatabase()
    low = _reg("LOW", date(2026, 12, 31), ChangeType.GUIDANCE_UPDATE)
    critical = _reg("CRIT", date(2026, 6, 2), ChangeType.NEW_REGULATION)
    db.add(low)
    db.add(critical)
    engine = ComplianceAlertEngine(db)
    assert [a.regulation.reg_id for a in engine.analyze_all(as_of=AS_OF)] == ["CRIT", "LOW"]
    assert [a.regulation.reg_id for a in engine.check_category_risk("婴儿玩具", as_of=AS_OF)] == ["CRIT", "LOW"]
    assert engine.check_category_risk("不存在的品类", as_of=AS_OF) == []
