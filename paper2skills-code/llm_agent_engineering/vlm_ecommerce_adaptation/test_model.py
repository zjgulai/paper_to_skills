"""VLM 电商适配模板测试。"""
import random

from .model import EcommerceVLMAdapter, MultiViewProductAnalyzer, ProductImage, ViewType


def _image(name: str, view: ViewType, quality: float = 1.0) -> ProductImage:
    return ProductImage(name, f"https://cdn.example.com/{name}.jpg", view, quality_score=quality)


def test_product_image_usable_boundary():
    image = _image("img", ViewType.MAIN, quality=0.4)
    assert image.is_usable() is True
    assert image.is_usable(threshold=0.5) is False


def test_extract_attributes_with_no_usable_images():
    adapter = EcommerceVLMAdapter()
    images = [_image("bad", ViewType.MAIN, quality=0.1)]
    result = adapter.extract_attributes(images, {"material": str, "capacity_ml": int})
    assert result == {
        "material": {"value": None, "confidence": 0.0, "source_image_id": None},
        "capacity_ml": {"value": None, "confidence": 0.0, "source_image_id": None},
    }


def test_detect_certifications_rejects_low_quality_and_filters_confidence():
    adapter = EcommerceVLMAdapter(confidence_threshold=0.5)
    good = _image("cert", ViewType.CERTIFICATION, quality=1.0)
    blank = ProductImage("blank", "url", ViewType.BACK, quality_score=0.0)
    # 所有认证只会出现在高品质的认证图上；低质量图被跳过。
    detections = adapter.detect_certifications([good, blank])
    assert detections
    assert all(d["image_id"] == "cert" for d in detections)
    assert all(d["confidence"] >= 0.5 for d in detections)
    assert len({d["cert_name"] for d in detections}) == len(detections)
    assert blank.quality_score == 0.0


def test_analyze_all_images_unusable_still_returns_report():
    random.seed(0)  # 质量评估含高斯噪声，固定种子保证可断言。
    analyzer = MultiViewProductAnalyzer(EcommerceVLMAdapter())
    images = [_image("bad", ViewType.MAIN, quality=0.0)]
    # 边界：analyze 会先重新评估质量，高分辨率图重新评分后必然 >= 0.4。
    result = analyzer.analyze("NO_SIGNAL", images, {"material": str}, required_certs=["FDA"])
    assert result["quality_summary"]["total_images"] == 1
    assert result["quality_summary"]["usable_images"] == 1
    assert images[0].quality_score >= 0.4
    assert result["listing_ready"] is False
    assert result["compliance_gap"] == ["FDA"]
    assert result["attributes"]["material"]["value"] == "PPSU"
    assert result["attributes"]["material"]["source_image_id"] == "bad"
