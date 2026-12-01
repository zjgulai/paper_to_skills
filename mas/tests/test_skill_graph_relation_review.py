"""Contracts for the P0-8D-R2 relation owner review supplement."""

from __future__ import annotations

import copy
import csv
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from mas.skills.skill_graph_shadow_evaluation import evaluate_shadow_suite
from mas.tests.test_skill_graph_shadow_evaluation import _suite as base_shadow_suite
from paper2skills_common.skill_graph import build_runtime_graph_artifacts


ROOT = Path(__file__).resolve().parents[2]
CLI_PATH = (
    ROOT
    / "paper2skills-skills"
    / "paper-skills-graph"
    / "scripts"
    / "build_relation_review_queue.py"
)


def _api():
    try:
        from paper2skills_common import skill_graph_relation_review as api
    except ImportError as error:
        raise AssertionError(
            f"P0-8D-R2 relation review API is required: {error}"
        ) from error
    return api


def _step_clock(step_ns: int = 1_000_000):
    state = {"now": 0}

    def read() -> int:
        state["now"] += step_ns
        return state["now"]

    return read


class SkillGraphRelationReviewTests(unittest.TestCase):
    def _fixture(self) -> tuple[dict, dict, dict]:
        pairs = (
            ("Skill-A", "Skill-B", "01-因果推断"),
            ("Skill-C", "Skill-D", "13-广告分析"),
            ("Skill-E", "Skill-F", "24-标签工程"),
        )
        skills = []
        for source, target, domain_dir in pairs:
            for skill_id in (source, target):
                skills.append(
                    {
                        "skill_id": skill_id,
                        "title": f"{skill_id} owner review fixture",
                        "domain_key": domain_dir.split("-", 1)[1],
                        "domain_dir": domain_dir,
                        "path": f"paper2skills-vault/{domain_dir}/{skill_id}.md",
                        "algorithm_summary": f"{skill_id} relation review fixture.",
                        "inputs": ["fixture input"],
                        "outputs": ["fixture output"],
                    }
                )
        snapshot, _audit = build_runtime_graph_artifacts(
            skills=skills,
            edges=[
                {"source": "Skill-A", "target": "Skill-B", "type": "extension"},
                {"source": "Skill-C", "target": "Skill-D", "type": "extension"},
                {
                    "source": "Skill-C",
                    "target": "Skill-D",
                    "type": "prerequisite",
                },
                {"source": "Skill-E", "target": "Skill-F", "type": "extension"},
                {
                    "source": "Skill-E",
                    "target": "Skill-F",
                    "type": "prerequisite",
                },
                {
                    "source": "Skill-F",
                    "target": "Skill-E",
                    "type": "prerequisite",
                },
            ],
            generated_at="2026-08-22T20:00:00+08:00",
            provenance={"vcs_state": "unavailable"},
        )

        suite = base_shadow_suite()
        suite["suite_id"] = "fixture-relation-review-v1"
        suite["minimum_case_counts"]["path"] = 3
        suite["retrieval_cases"] = [
            {
                "case_id": "ret-a",
                "source_agent_id": "fixture-agent",
                "question": "P2S_PRIVATE_QUESTION_MARKER Skill A",
                "relevant_skill_ids": ["Skill-A"],
            },
            {
                "case_id": "ret-c",
                "source_agent_id": "fixture-agent",
                "question": "Skill C",
                "relevant_skill_ids": ["Skill-C"],
            },
        ]
        suite["path_cases"] = [
            {
                "case_id": "path-single-mismatch",
                "source_skill_id": "Skill-A",
                "target_skill_id": "Skill-B",
                "accepted_relation_types": ["prerequisite"],
                "expected_hop_count": 1,
                "max_depth": 1,
                "rationale": "Owner must decide whether the label or edge is wrong.",
            },
            {
                "case_id": "path-multi-type",
                "source_skill_id": "Skill-C",
                "target_skill_id": "Skill-D",
                "accepted_relation_types": ["prerequisite"],
                "expected_hop_count": 1,
                "max_depth": 1,
                "rationale": "Two relation types exist for the same direction.",
            },
            {
                "case_id": "path-bidirectional",
                "source_skill_id": "Skill-E",
                "target_skill_id": "Skill-F",
                "accepted_relation_types": ["prerequisite"],
                "expected_hop_count": 1,
                "max_depth": 1,
                "rationale": "Both multiple types and reverse direction exist.",
            },
        ]
        suite["context_budget_cases"][0]["query"] = "Skill A"
        suite["context_budget_cases"][0]["seed_skill_ids"] = ["Skill-A"]
        suite["latency_cases"][0]["arguments"] = {"query": "Skill A", "limit": 3}
        suite["latency_cases"][1]["arguments"] = {
            "skill_id": "Skill-A",
            "max_depth": 1,
            "limit": 3,
        }
        suite["latency_cases"][2]["arguments"] = {
            "source_skill_id": "Skill-A",
            "target_skill_id": "Skill-B",
            "max_depth": 1,
        }
        suite["latency_cases"][3]["arguments"] = {
            "seed_skill_ids": ["Skill-A"],
            "max_skills": 2,
            "max_chars": 500,
        }
        report = evaluate_shadow_suite(
            snapshot=snapshot,
            suite=suite,
            evaluated_at="2026-08-22T20:05:00+08:00",
            clock_ns=_step_clock(),
        )
        return snapshot, suite, report

    def test_compiles_all_semantic_failures_without_making_owner_decisions(self) -> None:
        api = _api()

        snapshot, suite, report = self._fixture()
        queue = api.build_relation_review_queue(
            snapshot=snapshot,
            suite=suite,
            report=report,
            generated_at="2026-08-22T20:10:00+08:00",
        )

        self.assertTrue(api.verify_relation_review_queue_hash(queue))
        self.assertEqual(queue["graph_build_id"], snapshot["graph_build_id"])
        self.assertEqual(queue["evaluation_id"], report["evaluation_id"])
        self.assertEqual(queue["stats"]["review_items"], 3)
        self.assertEqual(queue["stats"]["semantic_label_mismatch_items"], 1)
        self.assertEqual(queue["stats"]["multi_relation_ambiguity_items"], 2)
        self.assertEqual(
            [item["candidate_edge_count"] for item in queue["items"]],
            [1, 2, 3],
        )
        self.assertTrue(
            all(item["status"] == "pending_owner_review" for item in queue["items"])
        )
        self.assertTrue(
            all(item["auto_mutation_allowed"] is False for item in queue["items"])
        )
        self.assertTrue(
            all(
                item["owner_decision"]
                == {
                    "decision": None,
                    "canonical_relation_type": None,
                    "canonical_direction": None,
                    "owner": None,
                    "owner_note": None,
                }
                for item in queue["items"]
            )
        )
        self.assertNotIn("P2S_PRIVATE_QUESTION_MARKER", json.dumps(queue))

    def test_fails_closed_when_snapshot_suite_or_report_drift(self) -> None:
        api = _api()

        snapshot, suite, report = self._fixture()
        tampered_report = copy.deepcopy(report)
        tampered_report["case_results"]["path"][0]["relation_types"] = [
            "prerequisite"
        ]
        with self.assertRaisesRegex(
            api.SkillGraphRelationReviewError,
            "functional digest",
        ):
            api.build_relation_review_queue(
                snapshot=snapshot,
                suite=suite,
                report=tampered_report,
                generated_at="2026-08-22T20:10:00+08:00",
            )

        drifted_suite = copy.deepcopy(suite)
        drifted_suite["path_cases"][0]["rationale"] = "changed after evaluation"
        with self.assertRaisesRegex(
            api.SkillGraphRelationReviewError,
            "suite content",
        ):
            api.build_relation_review_queue(
                snapshot=snapshot,
                suite=drifted_suite,
                report=report,
                generated_at="2026-08-22T20:10:00+08:00",
            )

        drifted_snapshot = copy.deepcopy(snapshot)
        drifted_snapshot["content_sha256"] = "0" * 64
        with self.assertRaisesRegex(
            api.SkillGraphRelationReviewError,
            "runtime snapshot",
        ):
            api.build_relation_review_queue(
                snapshot=drifted_snapshot,
                suite=suite,
                report=report,
                generated_at="2026-08-22T20:10:00+08:00",
            )

        drifted_status = copy.deepcopy(report)
        drifted_status["gate"]["status"] = "PASS_L2_LOCAL_SHADOW"
        with self.assertRaisesRegex(
            api.SkillGraphRelationReviewError,
            "gate status",
        ):
            api.build_relation_review_queue(
                snapshot=snapshot,
                suite=suite,
                report=drifted_status,
                generated_at="2026-08-22T20:10:00+08:00",
            )

    def test_renders_fillable_csv_and_blocks_generated_playbook_output(self) -> None:
        api = _api()

        snapshot, suite, report = self._fixture()
        queue = api.build_relation_review_queue(
            snapshot=snapshot,
            suite=suite,
            report=report,
            generated_at="2026-08-22T20:10:00+08:00",
        )
        rows = list(csv.DictReader(io.StringIO(api.render_relation_review_csv(queue))))
        self.assertEqual(len(rows), 3)
        self.assertTrue(all(row["decision"] == "" for row in rows))
        self.assertTrue(all(row["canonical_relation_type"] == "" for row in rows))
        self.assertTrue(all(row["owner_note"] == "" for row in rows))

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            with self.assertRaisesRegex(
                api.SkillGraphRelationReviewError,
                "generated playbook",
            ):
                api.write_relation_review_artifacts(
                    queue=queue,
                    output_dir=root / "playbook" / "r2",
                    repository_root=root,
                )

    def test_cli_runs_outside_repository_and_writes_only_local_review_artifacts(self) -> None:
        snapshot, suite, report = self._fixture()
        with tempfile.TemporaryDirectory() as temp_dir:
            temp = Path(temp_dir)
            repository = temp / "repo"
            asset_root = temp / "assets"
            repository.mkdir()
            asset_root.mkdir()
            (repository / "suite.json").write_text(
                json.dumps(suite, ensure_ascii=False), encoding="utf-8"
            )
            (repository / "report.json").write_text(
                json.dumps(report, ensure_ascii=False), encoding="utf-8"
            )
            (asset_root / "graph.json").write_text(
                json.dumps(snapshot, ensure_ascii=False), encoding="utf-8"
            )

            completed = subprocess.run(
                [
                    sys.executable,
                    str(CLI_PATH),
                    "--root",
                    str(repository),
                    "--asset-root",
                    str(asset_root),
                    "--graph",
                    "graph.json",
                    "--suite",
                    "suite.json",
                    "--report",
                    "report.json",
                    "--expected-graph-build-id",
                    snapshot["graph_build_id"],
                    "--out",
                    "artifacts/r2",
                    "--generated-at",
                    "2026-08-22T20:10:00+08:00",
                ],
                cwd=temp,
                text=True,
                capture_output=True,
                check=False,
            )

            self.assertEqual(completed.returncode, 0, completed.stderr)
            receipt = json.loads(completed.stdout)
            self.assertEqual(receipt["review_items"], 3)
            self.assertEqual(receipt["external_side_effects"], False)
            output = repository / "artifacts" / "r2"
            self.assertEqual(
                sorted(path.name for path in output.iterdir()),
                [
                    "skill-graph-relation-owner-review-queue.json",
                    "skill-graph-relation-owner-review-summary.md",
                    "skill-graph-relation-owner-review.csv",
                ],
            )


if __name__ == "__main__":
    unittest.main()
