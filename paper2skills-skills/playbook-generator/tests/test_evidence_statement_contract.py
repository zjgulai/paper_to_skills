"""Behavioral contract for shared statement evidence and the P0-7 audit."""

from __future__ import annotations

from collections import Counter
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path


SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "build_playbook.py"
SPEC = importlib.util.spec_from_file_location("build_playbook_evidence_test", SCRIPT_PATH)
assert SPEC and SPEC.loader
build_playbook = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = build_playbook
SPEC.loader.exec_module(build_playbook)


def make_skill(index: int) -> object:
    return build_playbook.PlaybookSkill(
        skill_id=f"Skill-Audit-{index:02d}",
        title=f"Audit Skill {index:02d}",
        domain_key="llm_agent_engineering",
        domain_dir="16-智能体工程",
        path=f"paper2skills-vault/16-智能体工程/Skill-Audit-{index:02d}.md",
        algorithm_summary="A deterministic audit fixture.",
        problem_solved="A reviewable business diagnosis claim.",
        roi_figure=f"{index + 1}%",
        biz_outcome=f"年度改善 {index + 1}%",
    )


class EvidenceStatementContractTests(unittest.TestCase):
    def test_renderer_labels_and_escapes_a_complete_fact(self) -> None:
        rendered = build_playbook.render_evidence_statement(
            statement_id="build-count",
            statement_type="fact",
            text="Build <1374> Skills",
            source="build-report.json",
            status="verified",
            boundary="Only the controlled local build.",
            surface="maturity",
        )

        self.assertIn('data-evidence-contract="paper2skills.statement.v1"', rendered)
        self.assertIn('data-evidence-type="fact"', rendered)
        self.assertIn('data-evidence-status="verified"', rendered)
        self.assertIn('data-evidence-surface="maturity"', rendered)
        self.assertIn("事实", rendered)
        self.assertIn("已核验", rendered)
        self.assertIn("build-report.json", rendered)
        self.assertIn("Only the controlled local build.", rendered)
        self.assertIn("Build &lt;1374&gt; Skills", rendered)
        self.assertNotIn("Build <1374> Skills", rendered)

    def test_incomplete_commercial_statement_fails_closed(self) -> None:
        rendered = build_playbook.render_evidence_statement(
            statement_id="roi-example",
            statement_type="example",
            text="ROI 预计提升 42%",
            source="Skill card value section",
            status="review_required",
            boundary="Not a customer result.",
            surface="skill",
            commercial=True,
            metadata={"sample": "", "baseline": "unknown"},
        )

        self.assertIn('data-evidence-status="awaiting_enterprise_validation"', rendered)
        self.assertIn('data-evidence-completeness="incomplete"', rendered)
        self.assertIn("待企业数据验证", rendered)
        self.assertIn("样本、基线、时间窗、币种、计算方法", rendered)

    def test_compact_variant_keeps_source_and_boundary_discoverable(self) -> None:
        rendered = build_playbook.render_evidence_statement(
            statement_id="agent-example",
            statement_type="example",
            text="商业效果仅作为待验证示例。",
            source="config/agents_data.py#agent-example",
            status="review_required",
            boundary="Not a live result.",
            surface="agent",
            commercial=True,
            compact=True,
        )

        self.assertIn('data-evidence-variant="compact"', rendered)
        self.assertIn('<details class="evidence-statement-details">', rendered)
        self.assertIn("查看来源与边界", rendered)
        self.assertIn("config/agents_data.py#agent-example", rendered)
        self.assertIn("Not a live result.", rendered)

    def test_skill_agent_and_maturity_share_one_statement_contract(self) -> None:
        skill_html = build_playbook.render_skill_page(make_skill(0))
        agent_html = build_playbook.render_agents_page({})
        maturity_html = build_playbook.render_maturity_report(1374, 15347, 25)

        for surface, document in (
            ("skill", skill_html),
            ("agent", agent_html),
            ("maturity", maturity_html),
        ):
            with self.subTest(surface=surface):
                self.assertIn('data-evidence-contract="paper2skills.statement.v1"', document)
                self.assertIn(f'data-evidence-surface="{surface}"', document)
                self.assertIn("声明类型", document)
                self.assertIn("验证状态", document)
                self.assertIn("适用边界", document)

    def test_commercial_audit_is_deterministic_and_traces_30_claims(self) -> None:
        skills = [make_skill(index) for index in range(20)]
        agents = [
            {"id": f"agent-audit-{index:02d}", "roi": f"年度节省 {index + 1} 万元"}
            for index in range(10)
        ]

        first = build_playbook.build_commercial_claim_audit(skills, agents, sample_size=30)
        second = build_playbook.build_commercial_claim_audit(
            list(reversed(skills)), list(reversed(agents)), sample_size=30
        )

        self.assertEqual(first, second)
        self.assertEqual(first["schema_version"], "paper2skills.commercial-claim-audit.v2")
        self.assertEqual(first["sample_size"], 30)
        self.assertEqual(Counter(item["surface"] for item in first["claims"]), {"agent": 10, "skill": 20})
        for claim in first["claims"]:
            self.assertTrue(claim["claim_id"])
            self.assertEqual(claim["type"], "example")
            self.assertTrue(claim["source"])
            self.assertEqual(claim["status"], "awaiting_enterprise_validation")
            self.assertTrue(claim["applicable_boundary"])
            self.assertEqual(
                claim["missing_required_fields"],
                [
                    "sample",
                    "baseline",
                    "time_window",
                    "currency",
                    "method",
                    "evidence_source",
                ],
            )
        self.assertEqual(
            first["summary"],
            {
                "sampled": 30,
                "traceability_pass_count": 30,
                "commercial_metadata_complete_count": 0,
                "awaiting_enterprise_validation_count": 30,
                "result": "pass_with_pending_validation",
            },
        )

    def test_audit_refuses_to_report_when_30_claims_are_unavailable(self) -> None:
        with self.assertRaisesRegex(ValueError, "at least 30 commercial claims"):
            build_playbook.build_commercial_claim_audit([make_skill(0)], [], sample_size=30)

    def test_audit_writer_emits_machine_readable_asset(self) -> None:
        skills = [make_skill(index) for index in range(20)]
        agents = [
            {"id": f"agent-audit-{index:02d}", "roi": f"年度节省 {index + 1} 万元"}
            for index in range(10)
        ]
        with tempfile.TemporaryDirectory() as temp_dir:
            output = build_playbook.write_commercial_claim_audit(
                Path(temp_dir), skills, agents, sample_size=30
            )
            persisted = json.loads(
                (Path(temp_dir) / "assets" / "evidence-audit.json").read_text(encoding="utf-8")
            )

        self.assertEqual(output, persisted)
        self.assertEqual(persisted["summary"]["traceability_pass_count"], 30)


if __name__ == "__main__":
    unittest.main()
