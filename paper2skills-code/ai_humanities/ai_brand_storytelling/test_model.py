"""品牌叙事确定性测试（纯标准库）。"""
from .model import (
    AuthenticityScorer,
    BrandStoryGenerator,
    CulturalAdapter,
    NarrativeStructure,
)


def test_narrative_render_and_word_count():
    story = NarrativeStructure("one", "two", "three", "four")
    assert story.render() == "one\n\ntwo\n\nthree\n\nfour"
    assert story.word_count() == 4


def test_cultural_adapter_formats_rules_and_detects_avoid_words():
    adapter = CulturalAdapter()
    us = adapter.adapt({"certifications": ["FDA"], "feature_count": 120}, "US")
    assert us.conflict == "市面上 120 种配方，哪个成分表才真正透明？"
    assert "FDA" in us.resolution
    assert us.market == "US"
    jp = adapter.adapt({}, "JP")
    assert jp.hook.startswith("6-12 个月")
    assert adapter.check_avoid_words("你必须 透明", "US") == ["你必须"]
    assert adapter.check_avoid_words("透明", "US") == []


def test_cultural_adapter_rejects_unknown_market():
    try:
        CulturalAdapter().get_rules("XX")
    except ValueError as exc:
        assert "不支持的市场" in str(exc)
    else:
        raise AssertionError("未知市场应抛 ValueError")


def test_authenticity_scorer_empty_and_extreme_text():
    scorer = AuthenticityScorer()
    assert scorer.score("") == 0.0
    assert scorer.score("perfect best outstanding") == 0.425
    assert scorer.is_authentic("平凡的奶粉，普通的一天，宝宝吃了。", threshold=0.5)


def test_generator_produces_all_requested_markets():
    stories = BrandStoryGenerator().generate_multi_market(
        {"certifications": ["FDA"], "key_feature": "溯源"}, markets=["US", "EU"]
    )
    assert set(stories) == {"US", "EU"}
    assert stories["US"].cta != stories["EU"].cta


if __name__ == "__main__":
    test_narrative_render_and_word_count()
    test_cultural_adapter_formats_rules_and_detects_avoid_words()
    test_cultural_adapter_rejects_unknown_market()
    test_authenticity_scorer_empty_and_extreme_text()
    test_generator_produces_all_requested_markets()
    print("OK")
