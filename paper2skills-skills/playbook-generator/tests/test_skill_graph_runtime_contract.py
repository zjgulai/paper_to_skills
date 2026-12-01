"""Build-source contract for the Agent-safe Skills Graph artifacts."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace


SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "build_playbook.py"
SPEC = importlib.util.spec_from_file_location(
    "build_playbook_skill_graph_runtime_test",
    SCRIPT_PATH,
)
assert SPEC and SPEC.loader
build_playbook = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = build_playbook
SPEC.loader.exec_module(build_playbook)


class SkillGraphRuntimeBuildContractTests(unittest.TestCase):
    def test_generator_writes_valid_safe_snapshot_and_separate_audit(self) -> None:
        from paper2skills_common.skill_graph import SkillGraphIndex

        skills = [
            build_playbook.PlaybookSkill(
                skill_id=skill_id,
                title=title,
                domain_key="supply_chain",
                domain_dir="04-供应链",
                path=f"paper2skills-vault/04-供应链/{skill_id}.md",
                algorithm_summary="Bounded demand method.",
                problem_solved="ROI 999% must stay outside Agent context.",
                roi_figure="999 万元",
            )
            for skill_id, title in (
                ("Skill-A", "Demand Method"),
                ("Skill-B", "Safety Stock"),
            )
        ]
        graph = SimpleNamespace(
            edges=[
                SimpleNamespace(
                    source="Skill-A",
                    target="Skill-B",
                    edge_type="extension",
                    declared_by="Skill-A",
                )
            ],
            source_diagnostics={
                "canonical_skill_files": 2,
                "ignored_nested_skill_files": 1,
                "ignored_nested_paths": ["04-供应链/legacy/Skill-A.md"],
            },
        )
        evidence_audit = {
            "claims": [
                {
                    "claim_id": "skill:Skill-A:roi_figure",
                    "surface": "skill",
                    "commercial_metric": True,
                    "status": "awaiting_enterprise_validation",
                    "commercial_disposition": "retain_pending_validation",
                    "commercial_evidence_grade": "L3-production-read-only",
                }
            ]
        }

        with tempfile.TemporaryDirectory() as temp_dir:
            out = Path(temp_dir) / "playbook"
            summary = build_playbook.write_runtime_graph_assets(
                out=out,
                root=Path(temp_dir),
                skills=skills,
                graph=graph,
                evidence_audit=evidence_audit,
                build_time=datetime(2026, 8, 21, 12, 0, 0),
            )
            snapshot = json.loads(
                (out / "assets" / "skill-graph-runtime.json").read_text(
                    encoding="utf-8"
                )
            )
            audit = json.loads(
                (out / "assets" / "skill-graph-runtime-audit.json").read_text(
                    encoding="utf-8"
                )
            )

        SkillGraphIndex(snapshot)
        self.assertEqual(summary["graph_build_id"], snapshot["graph_build_id"])
        self.assertEqual(summary["nodes"], 2)
        self.assertEqual(summary["edges"], 1)
        self.assertEqual(summary["audit_result"], "pass")
        self.assertEqual(audit["graph_build_id"], snapshot["graph_build_id"])
        self.assertEqual(
            snapshot["edges"][0]["declared_by"],
            ["Skill-A"],
        )
        self.assertEqual(
            snapshot["nodes"][0]["commercial_claim_status"],
            "pending_validation",
        )
        self.assertNotRegex(
            json.dumps(snapshot, ensure_ascii=False),
            r"999%|999 万元|problem_solved|roi_figure",
        )


if __name__ == "__main__":
    unittest.main()
