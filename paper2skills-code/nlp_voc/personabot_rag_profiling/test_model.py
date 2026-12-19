"""PERSONABOT RAG 画像生成的确定性单元测试。"""
import pytest

pytest.importorskip("numpy")

from .model import (
    MockLLM,
    PERSONABOTProfiler,
    Review,
    ReviewRetriever,
    generate_sample_reviews,
)


def test_mock_llm_role_and_needs_from_reviews():
    llm = MockLLM()
    persona = llm.generate_persona([
        "在公司用背奶，噪音有点大", "静音模式很好，吸力强劲", "新手妈妈第一次用"
    ])
    assert persona.demographics["role"] == "职场背奶妈妈"  # 背奶优先于新手
    assert "静音体验" in persona.needs
    assert "噪音困扰" in persona.pain_points
    assert "静音优先" in persona.preferences
    assert "工作日公司背奶" in persona.usage_scenarios


def test_mock_llm_empty_reviews_defaults():
    persona = MockLLM().generate_persona([])
    assert persona.demographics == {"role": "经验妈妈", "milk_supply": "标准型"}
    assert persona.needs == []
    assert persona.persona_summary == "经验妈妈，"


def test_retriever_by_user_and_segment():
    reviews = [
        Review("R1", "U1", "S12", "公司背奶很安静", 5, "2024-01-01"),
        Review("R2", "U2", "S9", "出差便携", 4, "2024-01-02"),
        Review("R3", "U3", "M5", "新手操作简单", 5, "2024-01-03"),
    ]
    retriever = ReviewRetriever(reviews)
    assert [r.review_id for r in retriever.retrieve_by_user("U1")] == ["R1"]
    assert retriever.retrieve_by_user("UNKNOWN") == []
    assert [r.review_id for r in retriever.retrieve_by_segment(["便携"])] == ["R2"]
    assert retriever.retrieve_similar_users("UNKNOWN") == []


def test_individual_persona_and_missing_user():
    profiler = PERSONABOTProfiler(generate_sample_reviews())
    result = profiler.generate_individual_persona("U001")
    assert result["user_id"] == "U001"
    assert result["based_on_reviews"] == 3
    assert result["persona"]["persona_summary"]
    assert "error" in profiler.generate_individual_persona("NO_SUCH_USER")


def test_segment_persona_topic_frequency():
    profiler = PERSONABOTProfiler(generate_sample_reviews())
    segment = profiler.generate_segment_persona("职场背奶", ["上班", "公司", "背奶"])
    assert segment["segment_size"] == 2  # U001 + U005
    assert segment["topic_distribution"]["噪音"] > 0
    assert all("need" in need for need in segment["core_needs"])
    assert "职场背奶" in segment["marketing_insights"]["key_message"]
    missing = profiler.generate_segment_persona("空人群", ["不存在的关键词"])
    assert "error" in missing


if __name__ == "__main__":
    test_mock_llm_role_and_needs_from_reviews()
    test_mock_llm_empty_reviews_defaults()
    test_retriever_by_user_and_segment()
    test_individual_persona_and_missing_user()
    test_segment_persona_topic_frequency()
    print("OK")
