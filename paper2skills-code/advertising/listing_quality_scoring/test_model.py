"""Listing 质量评分确定性测试。"""
import pytest

pytest.importorskip("numpy")

from .model import (
    ListingInput,
    batch_score_and_prioritize,
    score_bullets,
    score_completeness,
    score_image_proxy,
    score_title,
    score_listing,
)


def test_score_title_penalizes_short_generic_title():
    score, issues = score_title("Baby", "baby")
    assert score == 55.0
    assert any("标题过短" in i for i in issues)
    assert any("关键词覆盖率低" in i for i in issues)
    assert any("缺少量化描述" in i for i in issues)


def test_score_bullets_empty_is_zero():
    score, issues = score_bullets([])
    assert score == 0.0
    assert any("仅 0 条" in i for i in issues)


def test_score_completeness_empty_description_and_no_extras():
    listing = ListingInput(asin="B0", title="t", bullet_points=[])
    score, issues = score_completeness(listing)
    assert score == 0.0
    assert len(issues) == 3  # 描述 / A+ / 视频


def test_score_image_proxy_missing_url_is_zero():
    score, issues = score_image_proxy(ListingInput(asin="B0", title="t", bullet_points=[]))
    assert score == 0.0
    assert issues == ["缺少主图 URL，无法评估图片质量"]


def test_batch_score_orders_by_ascending_total():
    weak = ListingInput(asin="weak", title="Baby", bullet_points=[])
    strong = ListingInput(
        asin="strong",
        title="Baby Bottle Sterilizer UV Steam 4-in-1 Pacifier Toy Dryer 150W",
        bullet_points=[
            "Ensures 99.9% bacteria elimination in 3 minutes for baby bottles",
            "Protects newborn with BPA-free food-grade materials and 12 month warranty",
            "Helps parents with compact 4 mode design and auto shutoff safety",
            "Provides hospital grade UV-C sterilization for pacifiers and toys",
            "Supports USB rechargeable 30 cycles per charge for travel use",
        ],
        description="d" * 1000,
        main_image_url="https://img.example/SL1500_.jpg",
        has_aplus=True,
        review_count=100,
        rating=4.8,
    )
    results = batch_score_and_prioritize([strong, weak])
    assert [r.asin for r in results] == ["weak", "strong"]
    assert results[1].grade in ("A", "B")
    assert score_listing(weak).total_score == results[0].total_score


if __name__ == "__main__":
    test_score_title_penalizes_short_generic_title()
    test_score_bullets_empty_is_zero()
    test_score_completeness_empty_description_and_no_extras()
    test_score_image_proxy_missing_url_is_zero()
    test_batch_score_orders_by_ascending_total()
    print("OK")
