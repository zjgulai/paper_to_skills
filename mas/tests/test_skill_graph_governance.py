"""Contracts for the P0-8C read-only Skill Graph owner review queue."""

from __future__ import annotations

import copy
import csv
import io
import json
import tempfile
import unittest
from pathlib import Path

from paper2skills_common.skill_graph import build_runtime_graph_artifacts


class SkillGraphGovernanceTests(unittest.TestCase):
    def _fixture(self):
        from paper2skills_common.skill_graph_governance import (
            build_owner_review_queue,
        )

        skills = [
            {
                "skill_id": skill_id,
                "title": skill_id,
                "domain_key": domain_key,
                "domain_dir": domain_dir,
                "path": f"paper2skills-vault/{domain_dir}/{skill_id}.md",
            }
            for skill_id, domain_key, domain_dir in (
                ("Skill-A", "causal_inference", "01-因果推断"),
                ("Skill-B", "causal_inference", "01-因果推断"),
                ("Skill-C", "ab_testing", "02-A_B实验"),
            )
        ]
        edge_rows = [
            {
                "source": "Skill-A",
                "target": "Skill-B",
                "type": "prerequisite",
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
                "target": "Skill-C",
                "type": "combinable",
                "declared_by": "Skill-B",
            },
            {
                "source": "Skill-C",
                "target": "Skill-B",
                "type": "combinable",
                "declared_by": "Skill-C",
            },
            {
                "source": "Skill-A",
                "target": "Skill-A",
                "type": "extension",
                "declared_by": "Skill-A",
            },
            {
                "source": "Skill-A",
                "target": "Skill-Missing",
                "type": "extension",
                "declared_by": "Skill-A",
            },
        ]
        snapshot, audit = build_runtime_graph_artifacts(
            skills=skills,
            edges=edge_rows,
            generated_at="2026-08-22T12:00:00+08:00",
            source_diagnostics={"ignored_nested_skill_files": 2},
        )
        legacy_copies = [
            {
                "skill_id": "Skill-A",
                "canonical_source_path": (
                    "paper2skills-vault/01-因果推断/Skill-A.md"
                ),
                "legacy_source_path": (
                    "paper2skills-vault/01-因果推断/legacy/Skill-A.md"
                ),
                "canonical_content_sha256": "a" * 64,
                "legacy_content_sha256": "b" * 64,
                "classification": "content_conflict",
            },
            {
                "skill_id": "Skill-B",
                "canonical_source_path": (
                    "paper2skills-vault/01-因果推断/Skill-B.md"
                ),
                "legacy_source_path": (
                    "paper2skills-vault/01-因果推断/legacy/Skill-B.md"
                ),
                "canonical_content_sha256": "c" * 64,
                "legacy_content_sha256": "c" * 64,
                "classification": "byte_identical",
            },
        ]
        queue = build_owner_review_queue(
            snapshot=snapshot,
            audit=audit,
            edge_rows=edge_rows,
            legacy_copies=legacy_copies,
            agent_catalog=[
                {"id": "agent-alpha", "linked_skills": ["Skill-A"]},
                {"id": "agent-beta", "linked_skills": ["Skill-Unrelated"]},
            ],
            generated_at="2026-08-22T12:30:00+08:00",
        )
        return snapshot, audit, edge_rows, legacy_copies, queue

    def test_builds_four_issue_queues_without_authorizing_mutation(self) -> None:
        from paper2skills_common.skill_graph_governance import (
            OWNER_REVIEW_QUEUE_SCHEMA_VERSION,
            verify_owner_review_queue_hash,
        )

        snapshot, _, _, _, queue = self._fixture()

        self.assertEqual(queue["schema_version"], OWNER_REVIEW_QUEUE_SCHEMA_VERSION)
        self.assertEqual(queue["graph_build_id"], snapshot["graph_build_id"])
        self.assertEqual(queue["result"], "owner_review_required")
        self.assertEqual(queue["evidence_grade"], "L2-fixture-or-dry-run")
        self.assertEqual(
            queue["mutation_policy"],
            {
                "auto_mutation_allowed": False,
                "mutation_performed": False,
                "required_gate": "explicit_owner_decision_per_item",
            },
        )
        self.assertEqual(
            queue["triage_provenance"]["strategy_version"],
            "agent-reference-then-runtime-degree.v1",
        )
        self.assertRegex(
            queue["triage_provenance"]["agent_reference_sha256"],
            r"^[0-9a-f]{64}$",
        )
        self.assertEqual(queue["triage_provenance"]["referenced_agent_count"], 1)
        self.assertEqual(queue["triage_provenance"]["referenced_skill_count"], 1)
        self.assertEqual(
            queue["stats"],
            {
                "input_edge_rows": 6,
                "exposed_edge_count": 2,
                "duplicate_edge_rows": 2,
                "duplicate_review_items": 2,
                "self_loop_rows": 1,
                "self_loop_review_items": 1,
                "dangling_edge_rows": 1,
                "dangling_review_items": 1,
                "legacy_copy_files": 2,
                "legacy_conflict_files": 1,
                "legacy_identical_files": 1,
                "legacy_conflict_review_items": 1,
                "review_items": 5,
            },
        )
        self.assertEqual(
            {item["issue_type"] for item in queue["items"]},
            {
                "duplicate_edge",
                "self_loop",
                "dangling_endpoint",
                "legacy_content_conflict",
            },
        )
        self.assertEqual(
            [item["rank"] for item in queue["items"]],
            list(range(1, 6)),
        )
        for item in queue["items"]:
            self.assertEqual(item["status"], "pending_owner_review")
            self.assertFalse(item["auto_mutation_allowed"])
            self.assertIn(item["triage_priority"], {"P0", "P1", "P2"})
            self.assertRegex(item["review_id"], r"^p2s-sg-review-[0-9a-f]{16}$")
            for source_path in item["owner_route"]["source_paths"]:
                self.assertFalse(source_path.startswith("/"))
                self.assertNotIn("..", source_path.split("/"))
        self.assertTrue(verify_owner_review_queue_hash(queue))

    def test_agent_references_outrank_centrality_and_basis_is_explicit(self) -> None:
        _, _, _, _, queue = self._fixture()

        agent_items = [
            item
            for item in queue["items"]
            if item["triage_basis"]["agent_ids"] == ["agent-alpha"]
        ]
        non_agent_items = [
            item
            for item in queue["items"]
            if not item["triage_basis"]["agent_ids"]
        ]
        self.assertTrue(agent_items)
        self.assertTrue(non_agent_items)
        self.assertTrue(
            max(item["rank"] for item in agent_items)
            < min(item["rank"] for item in non_agent_items)
        )
        self.assertTrue(
            all(item["triage_priority"] == "P0" for item in agent_items)
        )
        self.assertTrue(
            all(item["triage_priority"] != "P0" for item in non_agent_items)
        )
        for item in queue["items"]:
            self.assertIn("max_runtime_degree", item["triage_basis"])
            self.assertEqual(
                item["triage_basis"]["interpretation"],
                "triage_signal_not_correctness_evidence",
            )

    def test_duplicate_groups_preserve_counts_declarers_and_review_choices(self) -> None:
        _, _, _, _, queue = self._fixture()
        duplicates = [
            item for item in queue["items"] if item["issue_type"] == "duplicate_edge"
        ]

        by_relation = {item["edge"]["relation_type"]: item for item in duplicates}
        prerequisite = by_relation["prerequisite"]
        combinable = by_relation["combinable"]
        self.assertEqual(prerequisite["occurrence_count"], 2)
        self.assertEqual(prerequisite["duplicate_row_count"], 1)
        self.assertEqual(prerequisite["declared_by"], ["Skill-A"])
        self.assertEqual(combinable["edge"]["source"], "Skill-B")
        self.assertEqual(combinable["edge"]["target"], "Skill-C")
        self.assertEqual(combinable["declared_by"], ["Skill-B", "Skill-C"])
        self.assertEqual(combinable["duplicate_row_count"], 1)
        self.assertIn("retain_one_declaration", prerequisite["allowed_decisions"])
        self.assertIn("document_intentional_duplicate", prerequisite["allowed_decisions"])

    def test_dangling_and_legacy_items_expose_hashes_not_file_content(self) -> None:
        _, _, _, _, queue = self._fixture()
        dangling = next(
            item
            for item in queue["items"]
            if item["issue_type"] == "dangling_endpoint"
        )
        legacy = next(
            item
            for item in queue["items"]
            if item["issue_type"] == "legacy_content_conflict"
        )

        self.assertEqual(dangling["missing_endpoints"], ["Skill-Missing"])
        self.assertEqual(legacy["legacy"]["canonical_content_sha256"], "a" * 64)
        self.assertEqual(legacy["legacy"]["legacy_content_sha256"], "b" * 64)
        serialized = json.dumps(queue, ensure_ascii=False)
        self.assertNotIn("file_content", serialized)
        self.assertNotIn("# Canonical", serialized)

    def test_rejects_snapshot_audit_drift_unknown_relations_and_bad_legacy_hashes(self) -> None:
        from paper2skills_common.skill_graph_governance import (
            SkillGraphGovernanceError,
            build_owner_review_queue,
        )

        snapshot, audit, edge_rows, legacy_copies, _ = self._fixture()
        bad_audit = copy.deepcopy(audit)
        bad_audit["quality"]["duplicate_edge_rows"] = 999
        with self.assertRaisesRegex(SkillGraphGovernanceError, "audit quality mismatch"):
            build_owner_review_queue(
                snapshot=snapshot,
                audit=bad_audit,
                edge_rows=edge_rows,
                legacy_copies=legacy_copies,
                agent_catalog=[],
                generated_at="2026-08-22T12:30:00+08:00",
            )

        declaration_drift = copy.deepcopy(edge_rows)
        declaration_drift[1]["declared_by"] = "Skill-C"
        with self.assertRaisesRegex(
            SkillGraphGovernanceError,
            "edge declaration mismatch",
        ):
            build_owner_review_queue(
                snapshot=snapshot,
                audit=audit,
                edge_rows=declaration_drift,
                legacy_copies=legacy_copies,
                agent_catalog=[],
                generated_at="2026-08-22T12:30:00+08:00",
            )

        legacy_source_drift = copy.deepcopy(audit)
        legacy_source_drift["source_diagnostics"]["ignored_nested_skill_files"] = 3
        with self.assertRaisesRegex(
            SkillGraphGovernanceError,
            "legacy source diagnostics mismatch",
        ):
            build_owner_review_queue(
                snapshot=snapshot,
                audit=legacy_source_drift,
                edge_rows=edge_rows,
                legacy_copies=legacy_copies,
                agent_catalog=[],
                generated_at="2026-08-22T12:30:00+08:00",
            )

        unknown_edges = [
            *edge_rows,
            {"source": "Skill-A", "target": "Skill-B", "type": "mystery"},
        ]
        with self.assertRaisesRegex(SkillGraphGovernanceError, "unknown relation"):
            build_owner_review_queue(
                snapshot=snapshot,
                audit=audit,
                edge_rows=unknown_edges,
                legacy_copies=legacy_copies,
                agent_catalog=[],
                generated_at="2026-08-22T12:30:00+08:00",
            )

        bad_legacy = copy.deepcopy(legacy_copies)
        bad_legacy[0]["legacy_content_sha256"] = "not-a-hash"
        with self.assertRaisesRegex(SkillGraphGovernanceError, "SHA-256"):
            build_owner_review_queue(
                snapshot=snapshot,
                audit=audit,
                edge_rows=edge_rows,
                legacy_copies=bad_legacy,
                agent_catalog=[],
                generated_at="2026-08-22T12:30:00+08:00",
            )

    def test_queue_is_deterministic_and_inputs_are_not_mutated(self) -> None:
        from paper2skills_common.skill_graph_governance import (
            build_owner_review_queue,
        )

        snapshot, audit, edge_rows, legacy_copies, first = self._fixture()
        before = copy.deepcopy((snapshot, audit, edge_rows, legacy_copies))
        second = build_owner_review_queue(
            snapshot=snapshot,
            audit=audit,
            edge_rows=reversed(edge_rows),
            legacy_copies=reversed(legacy_copies),
            agent_catalog=[{"id": "agent-alpha", "linked_skills": ["Skill-A"]}],
            generated_at="2026-08-22T12:30:00+08:00",
        )

        self.assertEqual(first, second)
        self.assertEqual((snapshot, audit, edge_rows, legacy_copies), before)

    def test_collects_byte_hashes_from_validated_repository_relative_legacy_paths(self) -> None:
        from paper2skills_common.skill_graph_governance import (
            SkillGraphGovernanceError,
            collect_legacy_copy_records,
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            vault = root / "paper2skills-vault"
            domain = vault / "01-因果推断"
            legacy = domain / "legacy"
            legacy.mkdir(parents=True)
            canonical_path = domain / "Skill-A.md"
            legacy_path = legacy / "Skill-A.md"
            canonical_path.write_text("# Canonical\n", encoding="utf-8")
            legacy_path.write_text("# Legacy\n", encoding="utf-8")
            snapshot, _ = build_runtime_graph_artifacts(
                skills=[
                    {
                        "skill_id": "Skill-A",
                        "title": "A",
                        "domain_key": "causal_inference",
                        "domain_dir": "01-因果推断",
                        "path": "paper2skills-vault/01-因果推断/Skill-A.md",
                    }
                ],
                edges=[],
                generated_at="2026-08-22T12:00:00+08:00",
            )

            records = collect_legacy_copy_records(
                repository_root=root,
                vault_relative_path="paper2skills-vault",
                snapshot=snapshot,
                ignored_nested_paths=["01-因果推断/legacy/Skill-A.md"],
            )

            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["classification"], "content_conflict")
            self.assertRegex(records[0]["canonical_content_sha256"], r"^[0-9a-f]{64}$")
            self.assertRegex(records[0]["legacy_content_sha256"], r"^[0-9a-f]{64}$")
            with self.assertRaisesRegex(
                SkillGraphGovernanceError,
                "repository-relative",
            ):
                collect_legacy_copy_records(
                    repository_root=root,
                    vault_relative_path="paper2skills-vault",
                    snapshot=snapshot,
                    ignored_nested_paths=["../outside.md"],
                )

            outside = root / "outside"
            outside.mkdir()
            (outside / "Skill-A.md").write_text("# Outside\n", encoding="utf-8")
            outside_snapshot, _ = build_runtime_graph_artifacts(
                skills=[
                    {
                        "skill_id": "Skill-A",
                        "title": "A",
                        "domain_key": "causal_inference",
                        "domain_dir": "01-因果推断",
                        "path": "outside/Skill-A.md",
                    }
                ],
                edges=[],
                generated_at="2026-08-22T12:00:00+08:00",
            )
            with self.assertRaisesRegex(SkillGraphGovernanceError, "canonical.*vault"):
                collect_legacy_copy_records(
                    repository_root=root,
                    vault_relative_path="paper2skills-vault",
                    snapshot=outside_snapshot,
                    ignored_nested_paths=["01-因果推断/legacy/Skill-A.md"],
                )

    def test_writer_refuses_playbook_and_emits_json_and_owner_summary(self) -> None:
        from paper2skills_common.skill_graph_governance import (
            SkillGraphGovernanceError,
            write_owner_review_artifacts,
        )

        _, _, _, _, queue = self._fixture()
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            output = root / "artifacts" / "p0-8c"
            paths = write_owner_review_artifacts(
                queue=queue,
                output_dir=output,
                repository_root=root,
            )
            self.assertEqual(
                set(paths),
                {"queue_json", "owner_review_csv", "owner_summary_markdown"},
            )
            loaded = json.loads(paths["queue_json"].read_text(encoding="utf-8"))
            self.assertEqual(loaded, queue)
            summary = paths["owner_summary_markdown"].read_text(encoding="utf-8")
            self.assertIn("P0-8C Skill Graph owner 审阅队列", summary)
            self.assertIn("不授权自动删除、合并或修改 Skill", summary)
            csv_rows = list(
                csv.DictReader(
                    io.StringIO(paths["owner_review_csv"].read_text(encoding="utf-8"))
                )
            )
            self.assertEqual(len(csv_rows), 5)
            self.assertEqual(csv_rows[0]["rank"], "1")
            self.assertEqual(csv_rows[0]["decision"], "")
            self.assertEqual(csv_rows[0]["owner_note"], "")

            with self.assertRaisesRegex(SkillGraphGovernanceError, "playbook"):
                write_owner_review_artifacts(
                    queue=queue,
                    output_dir=root / "playbook" / "private-audit",
                    repository_root=root,
                )


if __name__ == "__main__":
    unittest.main()
