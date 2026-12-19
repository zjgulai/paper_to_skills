"""跨会话用户画像的确定性测试（纯标准库依赖）。"""
from __future__ import annotations

import math
from datetime import datetime, timezone

from .model import (
    ParentingStage,
    ParentingStageInferrer,
    ProfileAttribute,
    PurchaseEvent,
    UserProfileDimension,
    UserProfileStore,
)


def test_effective_confidence_decays_and_clamps():
    now = datetime(2026, 6, 1, tzinfo=timezone.utc)
    attr = ProfileAttribute("Aptamil", 0.8, "2026-05-02T00:00:00+00:00", decay_rate=0.05)
    assert attr.effective_confidence(now) == round(0.8 * math.exp(-0.05), 4)  # 30 天 = 1 月
    stale = ProfileAttribute("x", 1.0, "2000-01-01T00:00:00+00:00", decay_rate=1.0)
    assert stale.effective_confidence(now) == 0.0
    assert ProfileAttribute("x", 0.5, "2026-06-01T00:00:00+00:00").effective_confidence(now) == 0.5


def test_stage_inference_boundaries_and_unknown_category():
    inferrer = ParentingStageInferrer
    assert inferrer.age_to_stage(3) == ParentingStage.NEWBORN
    assert inferrer.age_to_stage(4) == ParentingStage.INFANT
    assert inferrer.age_to_stage(9) == ParentingStage.CRAWLER
    assert inferrer.age_to_stage(12) == ParentingStage.TODDLER_EARLY
    assert inferrer.age_to_stage(18) == ParentingStage.TODDLER_MID
    assert inferrer.age_to_stage(24) == ParentingStage.TODDLER_LATE
    assert inferrer.age_to_stage(25) == ParentingStage.PRESCHOOL
    assert inferrer.infer_from_purchase(PurchaseEvent("unknown", "2026-01-01")) == (0, 0.0)
    assert inferrer.infer_from_purchase(PurchaseEvent("formula_stage1", "2026-01-01")) == (2, 0.5)
    assert inferrer.infer_from_history([]) == (0, 0.0)
    assert inferrer.infer_from_history([PurchaseEvent("unknown", "2026-01-01")]) == (0, 0.0)


def test_profile_update_accumulates_confidence_and_respects_threshold():
    store = UserProfileStore("user_1")
    assert store.get(UserProfileDimension.BRAND_PREFERENCE) is None
    store.update(UserProfileDimension.BRAND_PREFERENCE, "Aptamil", 0.5)
    store.update(UserProfileDimension.BRAND_PREFERENCE, "Aptamil", 0.5)
    attr = store.get(UserProfileDimension.BRAND_PREFERENCE)
    assert attr.confidence == 0.75  # 1 - 0.5 * 0.5
    assert attr.evidence_count == 2
    assert store.get(UserProfileDimension.BRAND_PREFERENCE, min_confidence=0.8) is None
    assert store.get_all_active(min_confidence=0.99) == {}
    store.reset()
    assert store.get_all_active() == {}


def test_ingest_purchase_and_json_roundtrip():
    store = UserProfileStore("user_2")
    store.ingest_purchase(PurchaseEvent("formula_stage1", "2026-05-01", brand="Aptamil", price=72.0))
    assert store.get(UserProfileDimension.BRAND_PREFERENCE).value == "Aptamil"
    assert store.get(UserProfileDimension.PRICE_SENSITIVITY).value == 72.0
    assert "user_id" not in store.export_anonymized()
    restored = UserProfileStore.from_json("user_2", store.to_json())
    assert restored.get(UserProfileDimension.CATEGORY_AFFINITY).value == "formula_stage1"
    assert set(restored.get_all_active()) == set(store.get_all_active())


if __name__ == "__main__":
    test_effective_confidence_decays_and_clamps()
    test_stage_inference_boundaries_and_unknown_category()
    test_profile_update_accumulates_confidence_and_respects_threshold()
    test_ingest_purchase_and_json_roundtrip()
    print("OK")
