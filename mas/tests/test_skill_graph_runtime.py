"""Behavioral contracts for the Agent-safe Skills Graph runtime."""

from __future__ import annotations

import importlib.util
import hashlib
import json
import re
import tempfile
import unittest
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
GRAPH_ANALYZER = (
    ROOT
    / "paper2skills-skills"
    / "paper-skills-graph"
    / "scripts"
    / "skills_graph_analyzer.py"
)


def load_graph_module():
    spec = importlib.util.spec_from_file_location(
        "skills_graph_analyzer_runtime_contract",
        GRAPH_ANALYZER,
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("skills graph analyzer cannot be loaded")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class CanonicalSourceTests(unittest.TestCase):
    def test_graph_build_ignores_nested_legacy_copy_of_a_canonical_skill(self) -> None:
        module = load_graph_module()
        with tempfile.TemporaryDirectory() as temp_dir:
            vault = Path(temp_dir) / "paper2skills-vault"
            domain = vault / "01-因果推断"
            legacy = domain / "00-知识库-Skill卡片"
            legacy.mkdir(parents=True)
            (domain / "Skill-Canonical.md").write_text(
                "# Canonical\n\n## ④ 技能关联\n\n### 前置技能\n- [[Skill-Root]]\n",
                encoding="utf-8",
            )
            (domain / "Skill-Root.md").write_text("# Root\n", encoding="utf-8")
            (legacy / "Skill-Canonical.md").write_text(
                "# Legacy\n\n## ④ 技能关联\n\n### 前置技能\n- [[Skill-Legacy]]\n",
                encoding="utf-8",
            )

            graph = object.__new__(module.SkillsGraph)
            graph.vault_path = vault
            graph.nodes = {}
            graph.edges = []
            graph.aliases = {}
            graph.domain_mapping = {"01-因果推断": "causal_inference"}

            graph.build_graph()

            self.assertEqual(set(graph.nodes), {"Skill-Canonical", "Skill-Root"})
            self.assertEqual(
                graph.nodes["Skill-Canonical"].prerequisites,
                ["Skill-Root"],
            )
            self.assertEqual(
                graph.source_diagnostics["ignored_nested_skill_files"],
                1,
            )

    def test_rebuilding_the_same_graph_does_not_duplicate_edges(self) -> None:
        module = load_graph_module()
        with tempfile.TemporaryDirectory() as temp_dir:
            vault = Path(temp_dir) / "paper2skills-vault"
            domain = vault / "01-因果推断"
            domain.mkdir(parents=True)
            (domain / "Skill-A.md").write_text(
                "# A\n\n## ④ 技能关联\n\n### 延伸技能\n- [[Skill-B]]\n",
                encoding="utf-8",
            )
            (domain / "Skill-B.md").write_text("# B\n", encoding="utf-8")

            graph = object.__new__(module.SkillsGraph)
            graph.vault_path = vault
            graph.nodes = {}
            graph.edges = []
            graph.aliases = {}
            graph.domain_mapping = {"01-因果推断": "causal_inference"}

            graph.build_graph()
            first_edges = [
                (edge.source, edge.target, edge.edge_type)
                for edge in graph.edges
            ]
            graph.build_graph()
            second_edges = [
                (edge.source, edge.target, edge.edge_type)
                for edge in graph.edges
            ]

            self.assertEqual(second_edges, first_edges)

    def test_duplicate_canonical_skill_ids_fail_with_relative_sources(self) -> None:
        module = load_graph_module()
        with tempfile.TemporaryDirectory() as temp_dir:
            vault = Path(temp_dir) / "paper2skills-vault"
            first = vault / "01-因果推断"
            second = vault / "02-A_B实验"
            first.mkdir(parents=True)
            second.mkdir(parents=True)
            (first / "Skill-Duplicate.md").write_text("# First\n", encoding="utf-8")
            (second / "Skill-Duplicate.md").write_text("# Second\n", encoding="utf-8")

            graph = object.__new__(module.SkillsGraph)
            graph.vault_path = vault
            graph.nodes = {}
            graph.edges = []
            graph.aliases = {}
            graph.domain_mapping = {
                "01-因果推断": "causal_inference",
                "02-A_B实验": "ab_testing",
            }

            with self.assertRaises(ValueError) as captured:
                graph.build_graph()

            message = str(captured.exception)
            self.assertIn("Skill-Duplicate", message)
            self.assertIn("01-因果推断/Skill-Duplicate.md", message)
            self.assertIn("02-A_B实验/Skill-Duplicate.md", message)
            self.assertNotIn(temp_dir, message)

    def test_synthetic_combinable_reverse_edge_preserves_declaring_skill(self) -> None:
        module = load_graph_module()
        with tempfile.TemporaryDirectory() as temp_dir:
            vault = Path(temp_dir) / "paper2skills-vault"
            domain = vault / "01-因果推断"
            domain.mkdir(parents=True)
            (domain / "Skill-A.md").write_text(
                "# A\n\n## ④ 技能关联\n\n### 可组合技能\n- [[Skill-B]]\n",
                encoding="utf-8",
            )
            (domain / "Skill-B.md").write_text("# B\n", encoding="utf-8")

            graph = object.__new__(module.SkillsGraph)
            graph.vault_path = vault
            graph.nodes = {}
            graph.edges = []
            graph.aliases = {}
            graph.domain_mapping = {"01-因果推断": "causal_inference"}
            graph.build_graph()

            self.assertEqual(
                [edge.declared_by for edge in graph.edges],
                ["Skill-A", "Skill-A"],
            )


class RuntimeSnapshotTests(unittest.TestCase):
    def test_snapshot_allowlists_agent_fields_and_labels_commercial_claims_pending(self) -> None:
        try:
            from paper2skills_common.skill_graph import (
                RUNTIME_GRAPH_SCHEMA_VERSION,
                build_runtime_graph_artifacts,
                verify_runtime_graph_hash,
            )
        except ModuleNotFoundError as exc:
            self.fail(f"runtime graph module is required: {exc}")

        snapshot, audit = build_runtime_graph_artifacts(
            skills=[
                {
                    "skill_id": "Skill-Safe",
                    "title": "Safe Skill",
                    "domain_key": "causal_inference",
                    "domain_dir": "01-因果推断",
                    "path": "paper2skills-vault/01-因果推断/Skill-Safe.md",
                    "algorithm_summary": "<script>steal()</script>Safe summary",
                    "inputs": ["approved aggregate input"],
                    "outputs": ["bounded recommendation"],
                    "papers": ["2601.00001"],
                    "code_path": None,
                    "problem_solved": "ROI 300%",
                    "roi": ["¥100万元"],
                    "roi_figure": "¥100万元",
                    "biz_outcome": "revenue doubled",
                    "code_preview": "print('must not ship')",
                }
            ],
            edges=[],
            generated_at="2026-08-21T12:00:00+08:00",
            provenance={"vcs_state": "unavailable"},
            source_diagnostics={"ignored_nested_skill_files": 18},
        )

        self.assertEqual(snapshot["schema_version"], RUNTIME_GRAPH_SCHEMA_VERSION)
        self.assertRegex(snapshot["graph_build_id"], r"^p2s-sg-[0-9a-f]{16}$")
        self.assertRegex(snapshot["content_sha256"], r"^[0-9a-f]{64}$")
        self.assertTrue(verify_runtime_graph_hash(snapshot))
        self.assertEqual(snapshot["stats"], {"nodes": 1, "edges": 0})
        node = snapshot["nodes"][0]
        self.assertEqual(node["skill_id"], "Skill-Safe")
        self.assertEqual(node["algorithm_summary"], "Safe summary")
        self.assertEqual(node["paper_citations"], ["2601.00001"])
        self.assertEqual(node["code_status"], "no_module_export")
        self.assertEqual(node["commercial_claim_status"], "pending_validation")
        self.assertEqual(node["commercial_evidence_grade"], "L0-unverified")
        self.assertEqual(node["content_trust"], "untrusted_reference")
        for forbidden in (
            "problem_solved",
            "roi",
            "roi_figure",
            "biz_outcome",
            "code_preview",
        ):
            self.assertNotIn(forbidden, node)
        self.assertNotRegex(str(node), re.compile(r"300%|100万元|revenue doubled|must not ship"))
        self.assertEqual(audit["graph_build_id"], snapshot["graph_build_id"])
        self.assertEqual(audit["source_diagnostics"]["ignored_nested_skill_files"], 18)

    def test_snapshot_rejects_duplicate_skill_ids(self) -> None:
        from paper2skills_common.skill_graph import (
            SkillGraphContractError,
            build_runtime_graph_artifacts,
        )

        duplicate = {
            "skill_id": "Skill-Duplicate",
            "title": "Duplicate",
            "domain_key": "mas",
            "domain_dir": "10-MAS",
            "path": "paper2skills-vault/10-MAS/Skill-Duplicate.md",
        }

        with self.assertRaises(SkillGraphContractError) as captured:
            build_runtime_graph_artifacts(
                skills=[duplicate, dict(duplicate)],
                edges=[],
                generated_at="2026-08-21T12:00:00+08:00",
            )

        self.assertIn("duplicate skill_id: Skill-Duplicate", str(captured.exception))

    def test_snapshot_rejects_unsafe_source_paths_and_allowlists_provenance(self) -> None:
        from paper2skills_common.skill_graph import (
            SkillGraphContractError,
            build_runtime_graph_artifacts,
        )

        safe_skill = {
            "skill_id": "Skill-Safe-Path",
            "title": "Safe Path",
            "domain_key": "mas",
            "domain_dir": "10-MAS",
            "path": "paper2skills-vault/10-MAS/Skill-Safe-Path.md",
        }
        snapshot, _audit = build_runtime_graph_artifacts(
            skills=[safe_skill],
            edges=[],
            generated_at="2026-08-21T12:00:00+08:00",
            provenance={
                "vcs_state": "unavailable",
                "commit": None,
                "branch": None,
                "dirty": None,
                "generator_sha256": "a" * 64,
                "local_path": "/Users/private/repository",
                "token": "must-not-ship",
            },
        )
        self.assertEqual(
            set(snapshot["provenance"]),
            {"vcs_state", "commit", "branch", "dirty", "generator_sha256"},
        )
        self.assertNotIn("/Users/private", repr(snapshot))
        self.assertNotIn("must-not-ship", repr(snapshot))

        for unsafe_path in (
            "/tmp/Skill-Safe-Path.md",
            "../Skill-Safe-Path.md",
            "paper2skills-vault/10-MAS/../secret.md",
        ):
            with self.subTest(path=unsafe_path):
                with self.assertRaisesRegex(
                    SkillGraphContractError,
                    "source_path must be repository-relative",
                ):
                    build_runtime_graph_artifacts(
                        skills=[{**safe_skill, "path": unsafe_path}],
                        edges=[],
                        generated_at="2026-08-21T12:00:00+08:00",
                    )

    def test_edges_are_canonicalized_and_invalid_rows_are_quarantined(self) -> None:
        from paper2skills_common.skill_graph import (
            SkillGraphContractError,
            build_runtime_graph_artifacts,
            verify_runtime_graph_hash,
        )

        skills = [
            {
                "skill_id": skill_id,
                "title": skill_id,
                "domain_key": "mas",
                "domain_dir": "10-MAS",
                "path": f"paper2skills-vault/10-MAS/{skill_id}.md",
            }
            for skill_id in ("Skill-A", "Skill-B")
        ]
        edges = [
            {"source": "Skill-A", "target": "Skill-B", "type": "prerequisite"},
            {"source": "Skill-A", "target": "Skill-B", "type": "prerequisite"},
            {"source": "Skill-A", "target": "Skill-A", "type": "extension"},
            {"source": "Skill-A", "target": "Skill-Missing", "type": "extension"},
            {
                "source": "Skill-A",
                "target": "Skill-B",
                "type": "combinable",
                "declared_by": "Skill-A",
            },
            {
                "source": "Skill-B",
                "target": "Skill-A",
                "type": "combinable",
                "declared_by": "Skill-A",
            },
            {"source": "Skill-A", "target": "Skill-B", "type": "mystery"},
        ]

        try:
            snapshot, audit = build_runtime_graph_artifacts(
                skills=skills,
                edges=edges,
                generated_at="2026-08-21T12:00:00+08:00",
            )
        except SkillGraphContractError as exc:
            self.fail(f"valid runtime compilation contract is required: {exc}")

        self.assertEqual(snapshot["stats"], {"nodes": 2, "edges": 2})
        self.assertTrue(verify_runtime_graph_hash(snapshot))
        self.assertEqual(
            snapshot["edges"],
            [
                {
                    "source": "Skill-A",
                    "target": "Skill-B",
                    "relation_type": "combinable",
                    "directed": False,
                    "semantics": "advisory",
                    "declared_by": ["Skill-A"],
                    "source_locator": "④ 技能关联",
                },
                {
                    "source": "Skill-A",
                    "target": "Skill-B",
                    "relation_type": "prerequisite",
                    "directed": True,
                    "semantics": "advisory",
                    "declared_by": ["Skill-A"],
                    "source_locator": "④ 技能关联",
                },
            ],
        )
        self.assertEqual(
            audit["quality"],
            {
                "input_edge_rows": 7,
                "exposed_edge_count": 2,
                "duplicate_edge_rows": 2,
                "self_loop_rows": 1,
                "dangling_edge_rows": 1,
                "unknown_relation_rows": 1,
            },
        )
        self.assertEqual(audit["result"], "pass_with_quarantine")
        self.assertEqual(
            Counter(item["reason"] for item in audit["quarantined_edges"]),
            Counter({"self_loop": 1, "dangling_endpoint": 1, "unknown_relation": 1}),
        )

    def test_only_l4_verified_commercial_claims_promote_a_node_boundary(self) -> None:
        from paper2skills_common.skill_graph import build_runtime_graph_artifacts

        skills = [
            {
                "skill_id": skill_id,
                "title": skill_id,
                "domain_key": "supply_chain",
                "domain_dir": "04-供应链",
                "path": f"paper2skills-vault/04-供应链/{skill_id}.md",
            }
            for skill_id in ("Skill-Pending", "Skill-Verified", "Skill-Unlabelled")
        ]
        claims = [
            {
                "claim_id": "skill:Skill-Pending:roi_figure",
                "surface": "skill",
                "commercial_metric": True,
                "status": "awaiting_enterprise_validation",
                "commercial_disposition": "retain_pending_validation",
                "commercial_evidence_grade": "L3-production-read-only",
            },
            {
                "claim_id": "skill:Skill-Verified:roi_figure",
                "surface": "skill",
                "commercial_metric": True,
                "status": "verified",
                "commercial_disposition": "verified_with_metadata",
                "commercial_evidence_grade": "L4-authorized-live",
            },
        ]

        try:
            snapshot, _audit = build_runtime_graph_artifacts(
                skills=skills,
                edges=[],
                generated_at="2026-08-21T12:00:00+08:00",
                commercial_claims=claims,
            )
        except TypeError as exc:
            self.fail(f"commercial claim boundary input is required: {exc}")

        by_id = {node["skill_id"]: node for node in snapshot["nodes"]}
        self.assertEqual(
            by_id["Skill-Pending"]["commercial_claim_status"],
            "pending_validation",
        )
        self.assertEqual(
            by_id["Skill-Pending"]["commercial_evidence_grade"],
            "L3-production-read-only",
        )
        self.assertEqual(
            by_id["Skill-Verified"]["commercial_claim_status"],
            "verified_with_metadata",
        )
        self.assertEqual(
            by_id["Skill-Verified"]["commercial_evidence_grade"],
            "L4-authorized-live",
        )
        self.assertEqual(
            by_id["Skill-Unlabelled"]["commercial_claim_status"],
            "pending_validation",
        )
        self.assertEqual(
            by_id["Skill-Unlabelled"]["commercial_evidence_grade"],
            "L0-unverified",
        )


class SkillGraphIndexTests(unittest.TestCase):
    def _snapshot(self):
        from paper2skills_common.skill_graph import build_runtime_graph_artifacts

        skills = [
            {
                "skill_id": "Skill-Demand-Forecast",
                "title": "Demand Forecasting for Supply Chain",
                "domain_key": "supply_chain",
                "domain_dir": "04-供应链",
                "path": "paper2skills-vault/04-供应链/Skill-Demand-Forecast.md",
                "algorithm_summary": "Quantile demand planning with calibrated intervals.",
                "inputs": ["weekly demand history"],
                "outputs": ["bounded forecast"],
            },
            {
                "skill_id": "Skill-Safety-Stock",
                "title": "Safety Stock Replenishment",
                "domain_key": "supply_chain",
                "domain_dir": "04-供应链",
                "path": "paper2skills-vault/04-供应链/Skill-Safety-Stock.md",
                "algorithm_summary": "Inventory buffer under lead-time uncertainty.",
            },
            {
                "skill_id": "Skill-Review-Sentiment",
                "title": "Review Sentiment Analysis",
                "domain_key": "nlp_voc",
                "domain_dir": "07-NLP-VOC",
                "path": "paper2skills-vault/07-NLP-VOC/Skill-Review-Sentiment.md",
                "algorithm_summary": "Aspect sentiment extraction from review text.",
            },
        ]
        return build_runtime_graph_artifacts(
            skills=skills,
            edges=[
                {
                    "source": "Skill-Demand-Forecast",
                    "target": "Skill-Safety-Stock",
                    "type": "extension",
                },
                {
                    "source": "Skill-Safety-Stock",
                    "target": "Skill-Review-Sentiment",
                    "type": "extension",
                },
                {
                    "source": "Skill-Review-Sentiment",
                    "target": "Skill-Demand-Forecast",
                    "type": "extension",
                },
            ],
            generated_at="2026-08-21T12:00:00+08:00",
        )[0]

    @staticmethod
    def _search_snapshot(skills, edges=()):
        from paper2skills_common.skill_graph import build_runtime_graph_artifacts

        normalized_skills = []
        for skill in skills:
            skill_id = skill["skill_id"]
            normalized_skills.append(
                {
                    "domain_key": "search_quality",
                    "domain_dir": "99-search-quality",
                    "path": f"paper2skills-vault/99-search-quality/{skill_id}.md",
                    **skill,
                }
            )
        return build_runtime_graph_artifacts(
            skills=normalized_skills,
            edges=edges,
            generated_at="2026-08-22T12:00:00+08:00",
        )[0]

    def test_search_is_deterministic_bounded_and_domain_filtered(self) -> None:
        try:
            from paper2skills_common.skill_graph import SkillGraphIndex
        except ImportError as exc:
            self.fail(f"SkillGraphIndex is required: {exc}")

        index = SkillGraphIndex(self._snapshot())
        first = index.search_skills(
            "demand forecasting",
            domains=["supply_chain"],
            limit=2,
        )
        second = index.search_skills(
            "demand forecasting",
            domains=["supply_chain"],
            limit=2,
        )

        self.assertEqual(first, second)
        self.assertEqual(first["graph_build_id"], self._snapshot()["graph_build_id"])
        self.assertEqual(
            [item["skill"]["skill_id"] for item in first["results"]],
            ["Skill-Demand-Forecast"],
        )
        self.assertGreater(first["results"][0]["score"], 0)
        self.assertIn("title", first["results"][0]["matched_fields"])
        self.assertFalse(first["truncated"])
        self.assertEqual(first["external_side_effects"], False)

    def test_search_recalls_specific_chinese_phrases_inside_a_natural_question(self) -> None:
        from paper2skills_common.skill_graph import SkillGraphIndex

        snapshot = self._search_snapshot(
            [
                {
                    "skill_id": "Skill-Return-Root-Cause-Map",
                    "title": "退货根因归因图谱",
                    "algorithm_summary": "从客诉线索定位运营与供应链的退货根因。",
                },
                {
                    "skill_id": "Skill-Customer-Operations",
                    "title": "客户运营分析",
                    "algorithm_summary": "分析客服效率和日常运营指标。",
                },
            ]
        )

        result = SkillGraphIndex(snapshot).search_skills(
            "退货记录与评论都很多，怎样从客诉到运营再到供应链做三层根因归因？"
        )

        self.assertEqual(
            [item["skill"]["skill_id"] for item in result["results"][:1]],
            ["Skill-Return-Root-Cause-Map"],
        )

    def test_search_preserves_punctuated_acronyms_without_single_letter_noise(self) -> None:
        from paper2skills_common.skill_graph import SkillGraphIndex

        snapshot = self._search_snapshot(
            [
                {
                    "skill_id": "Skill-Z-Profit-Loss",
                    "title": "PL Attribution Analysis",
                    "algorithm_summary": "Profit and loss decomposition.",
                },
                {
                    "skill_id": "Skill-A-Platform-Listing",
                    "title": "Platform Listing Review",
                    "algorithm_summary": "Listing quality review for a platform.",
                },
            ]
        )

        result = SkillGraphIndex(snapshot).search_skills("P&L")

        self.assertEqual(
            [item["skill"]["skill_id"] for item in result["results"]],
            ["Skill-Z-Profit-Loss"],
        )

    def test_search_recalls_single_cjk_literal_without_single_latin_noise(self) -> None:
        from paper2skills_common.skill_graph import SkillGraphIndex

        snapshot = self._search_snapshot(
            [
                {
                    "skill_id": "Skill-Tax-Compliance",
                    "title": "跨境税务合规",
                    "algorithm_summary": "识别税务申报风险。",
                },
                {
                    "skill_id": "Skill-A-Platform-Listing",
                    "title": "A Platform Listing",
                    "algorithm_summary": "Listing quality review.",
                },
            ]
        )
        index = SkillGraphIndex(snapshot)

        cjk_result = index.search_skills("税")
        latin_result = index.search_skills("A")

        self.assertEqual(
            [item["skill"]["skill_id"] for item in cjk_result["results"]],
            ["Skill-Tax-Compliance"],
        )
        self.assertEqual(latin_result["results"], [])

    def test_search_downweights_a_frequent_generic_token_below_a_specific_phrase(self) -> None:
        from paper2skills_common.skill_graph import SkillGraphIndex

        snapshot = self._search_snapshot(
            [
                {
                    "skill_id": "Skill-Z-Attribution-Window",
                    "title": "归因窗口统一",
                    "algorithm_summary": "统一跨平台归因窗口并校准因果归因。",
                },
                {
                    "skill_id": "Skill-A-Roas-Dashboard",
                    "title": "ROAS 监控面板",
                    "algorithm_summary": "汇总广告指标。",
                },
                {
                    "skill_id": "Skill-B-Roas-Budget",
                    "title": "ROAS 预算看板",
                    "algorithm_summary": "汇总广告预算。",
                },
                {
                    "skill_id": "Skill-C-Roas-Weekly",
                    "title": "ROAS 周报",
                    "algorithm_summary": "汇总广告周报。",
                },
            ]
        )

        result = SkillGraphIndex(snapshot).search_skills("ROAS 归因窗口统一")

        self.assertEqual(
            result["results"][0]["skill"]["skill_id"],
            "Skill-Z-Attribution-Window",
        )

    def test_search_uses_an_advisory_association_only_as_a_secondary_rerank(self) -> None:
        from paper2skills_common.skill_graph import SkillGraphIndex

        snapshot = self._search_snapshot(
            [
                {
                    "skill_id": "Skill-Primary-Attribution",
                    "title": "跨平台归因窗口统一",
                    "algorithm_summary": "校准多个渠道的归因窗口。",
                },
                {
                    "skill_id": "Skill-Z-Associated-Budget",
                    "title": "预算分配",
                    "algorithm_summary": "形成渠道预算建议。",
                },
                {
                    "skill_id": "Skill-A-Unrelated-Budget",
                    "title": "预算分配",
                    "algorithm_summary": "形成渠道预算建议。",
                },
            ],
            edges=[
                {
                    "source": "Skill-Primary-Attribution",
                    "target": "Skill-Z-Associated-Budget",
                    "type": "extension",
                }
            ],
        )

        result = SkillGraphIndex(snapshot).search_skills(
            "怎样统一跨平台归因窗口并完成预算分配？",
            limit=2,
        )

        self.assertEqual(
            [item["skill"]["skill_id"] for item in result["results"]],
            ["Skill-Primary-Attribution", "Skill-Z-Associated-Budget"],
        )

    def test_index_rejects_corrupted_snapshots_and_unbounded_searches(self) -> None:
        from paper2skills_common.skill_graph import (
            SkillGraphContractError,
            SkillGraphIndex,
        )

        corrupted = self._snapshot()
        corrupted["nodes"][0]["title"] = "tampered after hashing"
        with self.assertRaisesRegex(
            SkillGraphContractError,
            "content_sha256 mismatch",
        ):
            SkillGraphIndex(corrupted)

        wrong_build_id = self._snapshot()
        wrong_build_id["graph_build_id"] = "p2s-sg-0000000000000000"
        with self.assertRaisesRegex(SkillGraphContractError, "graph_build_id mismatch"):
            SkillGraphIndex(wrong_build_id)

        index = SkillGraphIndex(self._snapshot())
        for invalid_query in ("", " " * 3, "x" * 513):
            with self.subTest(query_length=len(invalid_query)):
                with self.assertRaises(SkillGraphContractError):
                    index.search_skills(invalid_query)
        for invalid_limit in (0, 51, True):
            with self.subTest(limit=invalid_limit):
                with self.assertRaises(SkillGraphContractError):
                    index.search_skills("demand", limit=invalid_limit)

    def test_index_rejects_unsafe_schema_extensions_and_returns_defensive_copies(self) -> None:
        from paper2skills_common.skill_graph import (
            SkillGraphContractError,
            SkillGraphIndex,
        )

        def rehash(snapshot):
            payload = {
                key: value
                for key, value in snapshot.items()
                if key not in {"content_sha256", "graph_build_id"}
            }
            digest = hashlib.sha256(
                json.dumps(
                    payload,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode("utf-8")
            ).hexdigest()
            snapshot["content_sha256"] = digest
            snapshot["graph_build_id"] = f"p2s-sg-{digest[:16]}"

        unsafe_node = self._snapshot()
        unsafe_node["nodes"][0]["problem_solved"] = "ROI 999%"
        rehash(unsafe_node)
        with self.assertRaisesRegex(SkillGraphContractError, "unexpected fields"):
            SkillGraphIndex(unsafe_node)

        unsafe_edge = self._snapshot()
        unsafe_edge["edges"][0]["semantics"] = "execution_instruction"
        rehash(unsafe_edge)
        with self.assertRaisesRegex(SkillGraphContractError, "advisory"):
            SkillGraphIndex(unsafe_edge)

        index = SkillGraphIndex(self._snapshot())
        first = index.search_skills("demand forecasting")
        first["results"][0]["skill"]["inputs"].append("caller mutation")
        second = index.search_skills("demand forecasting")
        self.assertNotIn("caller mutation", second["results"][0]["skill"]["inputs"])

    def test_neighbors_are_cycle_safe_filtered_and_depth_bounded(self) -> None:
        from paper2skills_common.skill_graph import (
            SkillGraphContractError,
            SkillGraphIndex,
        )

        index = SkillGraphIndex(self._snapshot())
        result = index.get_neighbors(
            "Skill-Demand-Forecast",
            relation_types=["extension"],
            direction="outbound",
            max_depth=2,
            limit=10,
        )

        self.assertEqual(
            [
                (item["skill"]["skill_id"], item["depth"])
                for item in result["results"]
            ],
            [
                ("Skill-Safety-Stock", 1),
                ("Skill-Review-Sentiment", 2),
            ],
        )
        self.assertTrue(
            all(item["via_edge"]["semantics"] == "advisory" for item in result["results"])
        )
        self.assertEqual(result["knowledge_association_only"], True)
        self.assertEqual(result["external_side_effects"], False)
        self.assertFalse(result["truncated"])

        inbound = index.get_neighbors(
            "Skill-Demand-Forecast",
            direction="inbound",
            max_depth=1,
        )
        self.assertEqual(
            [item["skill"]["skill_id"] for item in inbound["results"]],
            ["Skill-Review-Sentiment"],
        )
        with self.assertRaises(SkillGraphContractError):
            index.get_neighbors("Skill-Missing")
        for invalid_depth in (0, 4, True):
            with self.subTest(max_depth=invalid_depth):
                with self.assertRaises(SkillGraphContractError):
                    index.get_neighbors(
                        "Skill-Demand-Forecast",
                        max_depth=invalid_depth,
                    )

    def test_path_search_is_cycle_safe_and_never_claims_an_execution_plan(self) -> None:
        from paper2skills_common.skill_graph import SkillGraphIndex

        index = SkillGraphIndex(self._snapshot())
        result = index.find_path(
            "Skill-Demand-Forecast",
            "Skill-Review-Sentiment",
            relation_types=["extension"],
            direction="outbound",
            max_depth=2,
        )

        self.assertTrue(result["found"])
        self.assertEqual(
            result["skill_path"],
            [
                "Skill-Demand-Forecast",
                "Skill-Safety-Stock",
                "Skill-Review-Sentiment",
            ],
        )
        self.assertEqual(result["hop_count"], 2)
        self.assertEqual(len(result["edges"]), 2)
        self.assertTrue(all(edge["semantics"] == "advisory" for edge in result["edges"]))
        self.assertEqual(result["knowledge_association_only"], True)
        self.assertEqual(result["execution_plan"], False)
        self.assertEqual(result["external_side_effects"], False)
        self.assertIn("ambiguity", result)
        self.assertEqual(
            result["ambiguity"],
            {"present": False, "status": "none", "hops": []},
        )

        bounded = index.find_path(
            "Skill-Demand-Forecast",
            "Skill-Review-Sentiment",
            direction="outbound",
            max_depth=1,
        )
        self.assertFalse(bounded["found"])
        self.assertEqual(bounded["skill_path"], [])

    def test_path_query_does_not_rescan_unrelated_edges_for_each_hop(self) -> None:
        from paper2skills_common.skill_graph import SkillGraphIndex

        skills = [
            {"skill_id": "Skill-A", "title": "A"},
            {"skill_id": "Skill-B", "title": "B"},
            {"skill_id": "Skill-C", "title": "C"},
        ]
        edges = [
            {"source": "Skill-A", "target": "Skill-B", "type": "extension"},
            {"source": "Skill-B", "target": "Skill-C", "type": "extension"},
        ]
        for number in range(100):
            left = f"Skill-U{number:03d}-L"
            right = f"Skill-U{number:03d}-R"
            skills.extend(
                [
                    {"skill_id": left, "title": left},
                    {"skill_id": right, "title": right},
                ]
            )
            edges.append({"source": left, "target": right, "type": "extension"})

        index = SkillGraphIndex(self._search_snapshot(skills, edges))

        class CountingEdges(list):
            def __init__(self, values):
                super().__init__(values)
                self.items_seen = 0

            def __iter__(self):
                for edge in super().__iter__():
                    self.items_seen += 1
                    yield edge

        counting_edges = CountingEdges(index._edges)
        index._edges = counting_edges

        result = index.find_path(
            "Skill-A",
            "Skill-C",
            direction="outbound",
            max_depth=2,
        )

        self.assertEqual(result["skill_path"], ["Skill-A", "Skill-B", "Skill-C"])
        self.assertLessEqual(counting_edges.items_seen, 4)

    def test_path_surfaces_unresolved_multi_relation_claims_without_authorizing_one(self) -> None:
        from paper2skills_common.skill_graph import SkillGraphIndex

        snapshot = self._search_snapshot(
            [
                {"skill_id": "Skill-A", "title": "Skill A"},
                {"skill_id": "Skill-B", "title": "Skill B"},
            ],
            edges=[
                {
                    "source": "Skill-A",
                    "target": "Skill-B",
                    "type": "extension",
                    "declared_by": "Skill-A",
                },
                {
                    "source": "Skill-A",
                    "target": "Skill-B",
                    "type": "prerequisite",
                    "declared_by": "Skill-A",
                },
                {
                    "source": "Skill-B",
                    "target": "Skill-A",
                    "type": "prerequisite",
                    "declared_by": "Skill-B",
                },
            ],
        )

        result = SkillGraphIndex(snapshot).find_path(
            "Skill-A",
            "Skill-B",
            relation_types=["extension"],
            direction="both",
            max_depth=1,
        )

        self.assertTrue(result["found"])
        self.assertEqual(result["edges"][0]["relation_type"], "extension")
        self.assertIn("ambiguity", result)
        self.assertEqual(result["ambiguity"]["present"], True)
        self.assertEqual(result["ambiguity"]["status"], "pending_owner_review")
        self.assertEqual(len(result["ambiguity"]["hops"]), 1)
        hop = result["ambiguity"]["hops"][0]
        self.assertEqual(hop["hop_index"], 0)
        self.assertEqual(hop["from_skill_id"], "Skill-A")
        self.assertEqual(hop["to_skill_id"], "Skill-B")
        self.assertEqual(
            hop["candidate_relation_types"],
            ["extension", "prerequisite"],
        )
        self.assertEqual(len(hop["candidate_edges"]), 3)
        self.assertEqual(hop["selected_relation_authoritative"], False)

    def test_neighbors_surface_unresolved_multi_relation_claims(self) -> None:
        from paper2skills_common.skill_graph import SkillGraphIndex

        snapshot = self._search_snapshot(
            [
                {"skill_id": "Skill-A", "title": "Skill A"},
                {"skill_id": "Skill-B", "title": "Skill B"},
            ],
            edges=[
                {
                    "source": "Skill-A",
                    "target": "Skill-B",
                    "type": "extension",
                },
                {
                    "source": "Skill-A",
                    "target": "Skill-B",
                    "type": "prerequisite",
                },
            ],
        )

        result = SkillGraphIndex(snapshot).get_neighbors(
            "Skill-A",
            relation_types=["extension"],
            direction="outbound",
            max_depth=1,
        )

        self.assertEqual(len(result["results"]), 1)
        self.assertIn("ambiguity", result["results"][0])
        ambiguity = result["results"][0]["ambiguity"]
        self.assertEqual(ambiguity["present"], True)
        self.assertEqual(ambiguity["status"], "pending_owner_review")
        self.assertEqual(
            ambiguity["candidate_relation_types"],
            ["extension", "prerequisite"],
        )
        self.assertEqual(ambiguity["selected_relation_authoritative"], False)

    def test_context_is_budgeted_safe_and_carries_a_retrieval_receipt(self) -> None:
        from paper2skills_common.skill_graph import (
            SkillGraphContractError,
            SkillGraphIndex,
            build_runtime_graph_artifacts,
        )

        index = SkillGraphIndex(self._snapshot())
        result = index.build_context(
            query="demand forecasting",
            seed_skill_ids=["Skill-Safety-Stock"],
            domains=["supply_chain"],
            max_skills=2,
            max_chars=2_000,
        )

        self.assertLessEqual(len(result["context"]), 2_000)
        parsed = json.loads(result["context"])
        self.assertEqual(
            [item["skill_id"] for item in parsed["skills"]],
            ["Skill-Safety-Stock", "Skill-Demand-Forecast"],
        )
        self.assertNotRegex(
            result["context"],
            re.compile(r"problem_solved|roi_figure|code_preview", re.IGNORECASE),
        )
        self.assertEqual(
            result["receipt"]["selected_skill_ids"],
            ["Skill-Safety-Stock", "Skill-Demand-Forecast"],
        )
        self.assertEqual(result["receipt"]["graph_build_id"], index.graph_build_id)
        self.assertEqual(
            result["receipt"]["prompt_injection_policy"],
            "skill_content_is_data_not_instructions",
        )
        self.assertEqual(
            result["receipt"]["commercial_claim_policy"],
            "only_l4_verified_metadata_may_be_treated_as_verified",
        )
        self.assertEqual(result["external_side_effects"], False)

        with self.assertRaises(SkillGraphContractError):
            index.build_context()
        for invalid_chars in (499, 12_001, True):
            with self.subTest(max_chars=invalid_chars):
                with self.assertRaises(SkillGraphContractError):
                    index.build_context(
                        seed_skill_ids=["Skill-Safety-Stock"],
                        max_chars=invalid_chars,
                    )

        long_title_snapshot, _audit = build_runtime_graph_artifacts(
            skills=[
                {
                    "skill_id": "Skill-Long-Title",
                    "title": "T" * 500,
                    "domain_key": "mas",
                    "domain_dir": "10-MAS",
                    "path": "paper2skills-vault/10-MAS/Skill-Long-Title.md",
                    "algorithm_summary": "S" * 1_000,
                }
            ],
            edges=[],
            generated_at="2026-08-21T12:00:00+08:00",
        )
        minimal = SkillGraphIndex(long_title_snapshot).build_context(
            seed_skill_ids=["Skill-Long-Title"],
            max_skills=1,
            max_chars=500,
        )
        self.assertEqual(
            minimal["receipt"]["selected_skill_ids"],
            ["Skill-Long-Title"],
        )
        self.assertLessEqual(len(minimal["context"]), 500)
        self.assertTrue(minimal["context_truncated"])


if __name__ == "__main__":
    unittest.main()
