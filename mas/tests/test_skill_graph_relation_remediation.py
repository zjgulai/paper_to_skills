"""Regression contracts for P0-8D-R2-C relation remediation."""

from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

from paper2skills_common.skill_graph import build_runtime_graph_artifacts


ROOT = Path(__file__).resolve().parents[2]
GRAPH_ANALYZER = (
    ROOT
    / "paper2skills-skills"
    / "paper-skills-graph"
    / "scripts"
    / "skills_graph_analyzer.py"
)
SUITE_PATH = (
    ROOT
    / "paper2skills-skills"
    / "paper-skills-graph"
    / "evaluation"
    / "business-shadow-suite-v1.json"
)
OVERLAY_PATH = (
    ROOT
    / "paper2skills-skills"
    / "paper-skills-graph"
    / "evaluation"
    / "business-shadow-suite-v1-relation-label-overlay-r2c.json"
)
OWNER_DECISIONS_PATH = (
    ROOT
    / "artifacts"
    / "p0-8d-r2-relation-ambiguity-2026-08-22"
    / "skill-graph-relation-owner-decisions.json"
)


def _load_graph_module():
    spec = importlib.util.spec_from_file_location(
        "skills_graph_analyzer_relation_remediation_contract",
        GRAPH_ANALYZER,
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("skills graph analyzer cannot be loaded")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _parser():
    module = _load_graph_module()
    graph = object.__new__(module.SkillsGraph)
    return graph


def _snapshot(edges: list[dict]) -> dict:
    skills = [
        {
            "skill_id": skill_id,
            "title": skill_id,
            "domain_key": "relation_remediation",
            "domain_dir": "99-relation-remediation",
            "path": f"paper2skills-vault/99-relation-remediation/{skill_id}.md",
            "algorithm_summary": "relation remediation fixture",
        }
        for skill_id in ("Skill-A", "Skill-B")
    ]
    return build_runtime_graph_artifacts(
        skills=skills,
        edges=edges,
        generated_at="2026-08-22T15:45:00+08:00",
    )[0]


class RelationParserRemediationTests(unittest.TestCase):
    def test_list_relation_markers_do_not_leak_into_later_buckets(self) -> None:
        content = """# Fixture

## ④ 技能关联

- **前置技能**：
  - [[Skill-Prerequisite]]
- **延伸技能**：[[Skill-Extension]]
- **可组合技能**：
  - [Skill-Combinable](./Skill-Combinable.md)

---

- **相关技能**：[[Skill-Related-Not-A-Graph-Relation]]
"""
        graph = _parser()

        self.assertEqual(
            graph._extract_section_items(content, "前置技能"),
            ["Skill-Prerequisite"],
        )
        self.assertEqual(
            graph._extract_section_items(content, "延伸技能"),
            ["Skill-Extension"],
        )
        self.assertEqual(
            graph._extract_section_items(content, "可组合技能"),
            ["Skill-Combinable"],
        )

    def test_table_rows_are_classified_by_their_explicit_relation(self) -> None:
        content = """# Fixture

## ④ 技能关联

| 关系 | 技能 | 说明 |
| --- | --- | --- |
| 前置 | [Skill-Prerequisite](./Skill-Prerequisite.md) | required first |
| 扩展 | [Skill-Extension](./Skill-Extension.md) | next capability |
| 组合 | [[Skill-Combinable]] | works together |
| 相关 | [[Skill-Related-Not-A-Graph-Relation]] | non-canonical |
"""
        graph = _parser()

        self.assertEqual(
            graph._extract_section_items(content, "前置技能"),
            ["Skill-Prerequisite"],
        )
        self.assertEqual(
            graph._extract_section_items(content, "延伸技能"),
            ["Skill-Extension"],
        )
        self.assertEqual(
            graph._extract_section_items(content, "可组合技能"),
            ["Skill-Combinable"],
        )

    def test_heading_and_plain_list_formats_remain_supported(self) -> None:
        content = """# Fixture

## Skill Relations

### 前置技能
- [[Skill-Prerequisite]]

- 延伸技能：[[Skill-Extension]]
- 可组合：[[Skill-Combinable]]
"""
        graph = _parser()

        self.assertEqual(
            graph._extract_section_items(content, "前置技能"),
            ["Skill-Prerequisite"],
        )
        self.assertEqual(
            graph._extract_section_items(content, "延伸技能"),
            ["Skill-Extension"],
        )
        self.assertEqual(
            graph._extract_section_items(content, "可组合技能"),
            ["Skill-Combinable"],
        )

    def test_standalone_bold_markers_partition_relation_buckets(self) -> None:
        content = """# Fixture

## ④ 技能关联

**前置技能**
- [[Skill-Prerequisite]]

**延伸技能（Extends）**
- [[Skill-Extension]]

**可组合技能**
- [[Skill-Combinable]]
"""
        graph = _parser()

        self.assertEqual(
            graph._extract_section_items(content, "前置技能"),
            ["Skill-Prerequisite"],
        )
        self.assertEqual(
            graph._extract_section_items(content, "延伸技能"),
            ["Skill-Extension"],
        )
        self.assertEqual(
            graph._extract_section_items(content, "可组合技能"),
            ["Skill-Combinable"],
        )

    def test_unclosed_wikilink_does_not_consume_the_next_relation_line(self) -> None:
        content = """# Fixture

## ④ 技能关联

### 延伸技能
- [[Skill-Unclosed-
- **延伸（extends）**：[[Skill-Valid-Extension]]
"""
        graph = _parser()

        self.assertEqual(
            graph._extract_section_items(content, "延伸技能"),
            ["Skill-Valid-Extension"],
        )


class RuntimeRelationNormalizationTests(unittest.TestCase):
    def test_inverse_extension_and_prerequisite_claims_are_one_logical_relation(self) -> None:
        from paper2skills_common.skill_graph import SkillGraphIndex

        snapshot = _snapshot(
            [
                {
                    "source": "Skill-A",
                    "target": "Skill-B",
                    "type": "extension",
                    "declared_by": "Skill-A",
                },
                {
                    "source": "Skill-B",
                    "target": "Skill-A",
                    "type": "prerequisite",
                    "declared_by": "Skill-B",
                },
            ]
        )
        index = SkillGraphIndex(snapshot)

        path = index.find_path(
            "Skill-A",
            "Skill-B",
            relation_types=["extension"],
            direction="both",
            max_depth=1,
        )
        neighbors = index.get_neighbors(
            "Skill-A",
            relation_types=["extension"],
            direction="both",
            max_depth=1,
        )

        self.assertTrue(path["found"])
        self.assertEqual(
            path["ambiguity"],
            {"present": False, "status": "none", "hops": []},
        )
        self.assertEqual(len(neighbors["results"]), 1)
        self.assertEqual(
            neighbors["results"][0]["ambiguity"],
            {"present": False, "status": "none"},
        )


class RelationLabelOverlayTests(unittest.TestCase):
    def test_owner_overlay_only_changes_the_three_approved_path_labels(self) -> None:
        from mas.skills.skill_graph_shadow_evaluation import (
            load_shadow_suite,
            load_shadow_suite_with_relation_overlay,
        )

        base_suite = load_shadow_suite(SUITE_PATH)
        effective_suite, binding = load_shadow_suite_with_relation_overlay(
            SUITE_PATH,
            OVERLAY_PATH,
            OWNER_DECISIONS_PATH,
        )
        changed_ids = {
            "path-demand-quantile-to-safety-stock",
            "path-mmm-to-budget-optimizer",
            "path-auto-tagging-to-quality-kpi",
        }
        before = {case["case_id"]: case for case in base_suite["path_cases"]}
        after = {case["case_id"]: case for case in effective_suite["path_cases"]}

        self.assertEqual(set(before), set(after))
        self.assertEqual(binding["changed_case_ids"], sorted(changed_ids))
        for case_id in before:
            expected = ["extension"] if case_id in changed_ids else ["prerequisite"]
            self.assertEqual(after[case_id]["accepted_relation_types"], expected)
            comparable = copy.deepcopy(after[case_id])
            comparable["accepted_relation_types"] = before[case_id][
                "accepted_relation_types"
            ]
            self.assertEqual(comparable, before[case_id])

        for key in base_suite:
            if key != "path_cases":
                self.assertEqual(effective_suite[key], base_suite[key])

    def test_owner_overlay_fails_closed_when_a_change_drifts(self) -> None:
        from mas.skills.skill_graph_shadow_evaluation import (
            ShadowEvaluationContractError,
            load_shadow_suite_with_relation_overlay,
        )

        overlay = json.loads(OVERLAY_PATH.read_text(encoding="utf-8"))
        overlay["changes"][0]["target_skill_id"] = "Skill-Not-Approved"
        with tempfile.TemporaryDirectory() as temp_dir:
            tampered_path = Path(temp_dir) / "overlay.json"
            tampered_path.write_text(
                json.dumps(overlay, ensure_ascii=False),
                encoding="utf-8",
            )
            with self.assertRaises(ShadowEvaluationContractError):
                load_shadow_suite_with_relation_overlay(
                    SUITE_PATH,
                    tampered_path,
                    OWNER_DECISIONS_PATH,
                )


if __name__ == "__main__":
    unittest.main()
