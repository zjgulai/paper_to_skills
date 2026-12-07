"""④ 技能关联的分区解析回归测试。

这段解析曾经两次静默出错：`替代／对照` 被当成非规范标签整段丢弃，
`对照技能` 落进上一个桶；而正文带粗体、整行以 `**` 结尾的条目会被误判成
「独立粗体标签」，链接被吞掉。这些都不会报错，只会让关系从图上消失。
"""

from __future__ import annotations

import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))

from skills_graph_analyzer import SkillsGraph  # noqa: E402


def _partition(section_body: str) -> dict:
    graph = SkillsGraph.__new__(SkillsGraph)  # 只测解析，不建图
    return graph._partition_relation_section(section_body)


def test_contrast_label_is_recognised():
    buckets = _partition(
        "- **对照技能**：[[Skill-A]]\n"
        "- **替代／对照**：[[Skill-B]]\n"
    )
    assert buckets["contrast"] == ["[[Skill-A]]", "[[Skill-B]]"]


def test_contrast_does_not_leak_into_extension():
    buckets = _partition(
        "- **延伸技能**：[[Skill-Ext]]\n"
        "- **对照技能**：[[Skill-Con]]\n"
        "- **可组合**：[[Skill-Combo]]\n"
    )
    assert buckets["extension"] == ["[[Skill-Ext]]"]
    assert buckets["contrast"] == ["[[Skill-Con]]"]
    assert buckets["combinable"] == ["[[Skill-Combo]]"]


def test_bullet_ending_with_bold_keeps_its_link():
    # 这一行以 ** 结尾，旧实现会把它整行当成粗体标签，链接丢失。
    buckets = _partition(
        "- **对照技能**：[[Skill-Geo]]——它输出的是**单个**估计。**概念相关。**\n"
    )
    assert buckets["contrast"] == ["[[Skill-Geo]]——它输出的是**单个**估计。**概念相关。**"]


def test_standalone_bold_still_works_as_label():
    buckets = _partition("**延伸技能**\n- [[Skill-Ext]]\n")
    # 独立标签后的列表项按原始行收集（保留 "- " 前缀），由下游正则提取 wikilink。
    assert buckets["extension"] == ["- [[Skill-Ext]]"]


def test_related_and_reference_labels_stop_collection():
    buckets = _partition(
        "- **延伸技能**：[[Skill-Ext]]\n"
        "- **相关阅读**：[[Skill-Other]]\n"
    )
    assert buckets["extension"] == ["[[Skill-Ext]]"]
    assert buckets["contrast"] == []


def test_directional_relation_labels_are_classified():
    buckets = _partition(
        "- **上游主数据**：[[Skill-Upstream]]\n"
        "- **下游联动**：[[Skill-Downstream]]\n"
        "- **互补**：[[Skill-Complement]]\n"
    )
    assert buckets["prerequisite"] == ["[[Skill-Upstream]]"]
    assert buckets["extension"] == ["[[Skill-Downstream]]"]
    assert buckets["combinable"] == ["[[Skill-Complement]]"]


def test_uncategorized_skill_link_defaults_to_combinable():
    buckets = _partition(
        "- 幻觉防线联动：[Skill-Guard](./Skill-Guard.md)——责任链互补\n"
    )
    assert buckets["combinable"] == ["[Skill-Guard](./Skill-Guard.md)——责任链互补"]


def test_explicit_related_label_still_does_not_create_graph_edge():
    buckets = _partition("- **相关阅读**：[[Skill-Related]]\n")
    assert buckets["combinable"] == []
