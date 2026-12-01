"""Behavioral contracts for the P0-7C residual evidence migration."""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any


SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "build_playbook.py"
SPEC = importlib.util.spec_from_file_location("build_playbook_residual_evidence_test", SCRIPT_PATH)
assert SPEC and SPEC.loader
build_playbook = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = build_playbook
SPEC.loader.exec_module(build_playbook)


def make_skill() -> Any:
    return build_playbook.PlaybookSkill(
        skill_id="Skill-Workflow-Evidence",
        title="Workflow Evidence Skill",
        domain_key="advertising",
        domain_dir="13-广告分析",
        path="paper2skills-vault/13-广告分析/Skill-Workflow-Evidence.md",
        algorithm_summary="Reviewable workflow method.",
        difficulty="⭐⭐⭐☆☆",
    )


def make_workflow() -> dict[str, Any]:
    return {
        "id": "wf-evidence",
        "name": "证据治理工作流",
        "description": "用 30 天候选路径复核 GMV 改善目标。",
        "_source_path": (
            "paper2skills-skills/paper-workflow/definitions/wf-evidence.yaml"
        ),
        "target_users": ["运营"],
        "entry_question": "当前问题是否已有可授权基线？",
        "outcomes": ["示例目标为 ROAS 提升 15%"],
        "steps": [
            {
                "id": "step-1",
                "name": "检查基线",
                "question": "是否具备最近 30 天数据？",
                "context": "缺少基线时不得声称收益。",
                "branches": [
                    {
                        "condition": "若 ACoS 高于 30%，先核对口径",
                        "skills": [
                            {
                                "id": "Skill-Workflow-Evidence",
                                "role": "候选方法可降低成本 10%",
                            }
                        ],
                    }
                ],
            },
            {
                "id": "step-2",
                "name": "人工复核",
                "context": "保留人工确认。",
                "skills": [
                    {
                        "id": "Skill-Workflow-Evidence",
                        "role": "只生成待复核清单",
                    }
                ],
            },
        ],
    }


class ResidualEvidenceContractTests(unittest.TestCase):
    def test_workflow_loader_retains_exact_repository_relative_source(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            definitions = (
                root
                / "paper2skills-skills"
                / "paper-workflow"
                / "definitions"
            )
            definitions.mkdir(parents=True)
            (definitions / "wf-evidence.yaml").write_text(
                "id: wf-evidence\nname: Evidence workflow\nsteps: []\n",
                encoding="utf-8",
            )

            workflows = build_playbook.load_workflow_defs(root)

        self.assertEqual(
            workflows["wf-evidence"]["_source_path"],
            "paper2skills-skills/paper-workflow/definitions/wf-evidence.yaml",
        )

    def test_workflow_page_publishes_fail_closed_commercial_scope(self) -> None:
        skill = make_skill()

        document = build_playbook.render_workflow_page(
            make_workflow(), {skill.skill_id: skill}
        )

        self.assertIn(
            'data-statement-id="workflow:wf-evidence:commercial-scope"', document
        )
        self.assertIn('data-evidence-surface="workflow"', document)
        self.assertIn(
            'data-evidence-status="awaiting_enterprise_validation"', document
        )
        self.assertIn(
            "paper2skills-skills/paper-workflow/definitions/wf-evidence.yaml",
            document,
        )
        self.assertIn("待企业数据验证", document)

    def test_full_audit_v5_inventories_every_workflow_assertion(self) -> None:
        audit = build_playbook.build_full_commercial_claim_audit(
            [], [], [], [], {"wf-evidence": make_workflow()}
        )
        claims = {claim["claim_id"]: claim for claim in audit["claims"]}
        expected_ids = {
            "workflow:wf-evidence:description",
            "workflow:wf-evidence:outcomes:0",
            "workflow:wf-evidence:steps:0:context",
            "workflow:wf-evidence:steps:0:branches:0:condition",
            "workflow:wf-evidence:steps:0:branches:0:skills:0:role",
            "workflow:wf-evidence:steps:1:context",
            "workflow:wf-evidence:steps:1:skills:0:role",
        }

        self.assertEqual(
            audit["schema_version"], "paper2skills.commercial-claim-audit.v5"
        )
        self.assertIn("workflow_decision_assertions", audit["declared_scope"])
        self.assertTrue(expected_ids.issubset(claims))
        for claim_id in expected_ids:
            claim = claims[claim_id]
            self.assertEqual(
                claim["source"].split("#", 1)[0],
                "paper2skills-skills/paper-workflow/definitions/wf-evidence.yaml",
            )
            self.assertEqual(
                claim["statement_ids"],
                ["workflow:wf-evidence:commercial-scope"],
            )
        self.assertEqual(
            claims["workflow:wf-evidence:outcomes:0"]["status"],
            "awaiting_enterprise_validation",
        )

    def test_ai_roadmap_is_an_evidence_hold_not_a_customer_result_page(self) -> None:
        document = build_playbook.render_roadmap_page({}, skill_count=1373)

        self.assertIn('data-statement-id="ai-roadmap:commercial-scope"', document)
        self.assertIn('data-evidence-surface="ai-roadmap"', document)
        self.assertIn('data-evidence-contract="paper2skills.statement.v1"', document)
        self.assertIn('data-evidence-status="awaiting_enterprise_validation"', document)
        self.assertIn("待企业数据验证", document)
        self.assertIn("build_playbook.py#_render_roadmap_page_unverified_archive", document)
        self.assertIn("不构成客户结果、收益承诺、实施周期或销售材料", document)
        self.assertIn("样本", document)
        self.assertIn("基线", document)
        self.assertNotIn("所有 ROI 数字来源于真实 A/B 实验或匿名客户案例", document)
        self.assertNotIn("GMV +13%", document)
        self.assertNotIn("3 名员工、72 小时", document)

    def test_five_semantically_reviewed_pages_publish_visible_scopes(self) -> None:
        pages = {
            "chat:capability-boundary": build_playbook.render_chat_page(skill_count=10),
            "domains:index:taxonomy-boundary": build_playbook.render_domain_index_page(
                ["<a>广告与 ROAS</a>"], domain_count=1
            ),
            "playbook-progress:local-state-boundary": (
                build_playbook._render_playbook_progress_page(
                    [
                        {
                            "id": "pb-evidence",
                            "name": "证据手册",
                            "desc": "本地进度",
                            "icon": "P",
                            "steps": [],
                        }
                    ]
                )
            ),
            "pricing:capability-boundary": build_playbook.render_pricing_page(10),
            "privacy:retention-contract": build_playbook.render_privacy_page(),
        }

        for statement_id, document in pages.items():
            with self.subTest(statement_id=statement_id):
                self.assertIn('data-evidence-contract="paper2skills.statement.v1"', document)
                self.assertIn(f'data-statement-id="{statement_id}"', document)
                self.assertIn("适用边界", document)

    def test_full_scan_discovered_indexes_publish_narrow_page_scopes(self) -> None:
        topic_index = build_playbook.render_topic_index_page(
            ["<a>增长与留存 357 Skills</a>"]
        )
        workflow_index = build_playbook.render_workflow_index_page(
            ["<a>增长 4 步骤 · ROI 复核</a>"]
        )

        self.assertIn(
            'data-statement-id="topics:index:taxonomy-boundary"', topic_index
        )
        self.assertIn('data-evidence-surface="topic-index"', topic_index)
        self.assertIn(
            'data-statement-id="workflows:index:commercial-scope"', workflow_index
        )
        self.assertIn('data-evidence-surface="workflow-index"', workflow_index)
        self.assertIn(
            'data-evidence-status="awaiting_enterprise_validation"', workflow_index
        )

    def test_residual_metric_audit_ignores_code_but_fails_on_visible_unscoped_page(self) -> None:
        auditor = getattr(build_playbook, "audit_generated_residual_metrics", None)
        self.assertIsNotNone(auditor, "P0-7C requires a generated residual metric audit")
        assert auditor is not None
        with tempfile.TemporaryDirectory() as temp_dir:
            out = Path(temp_dir)
            (out / "safe.html").write_text(
                "<style>.bar{width:100%}</style><script>const roi='30%'</script>"
                "<p>普通说明，不含量化结果。</p>",
                encoding="utf-8",
            )
            (out / "unsafe.html").write_text(
                "<p>该方案可令 GMV 提升 13%。</p>", encoding="utf-8"
            )

            with self.assertRaisesRegex(ValueError, "unscoped metric pages"):
                auditor(out)

    def test_residual_metric_audit_passes_only_when_every_metric_page_is_scoped(self) -> None:
        auditor = getattr(build_playbook, "audit_generated_residual_metrics", None)
        self.assertIsNotNone(auditor, "P0-7C requires a generated residual metric audit")
        assert auditor is not None
        with tempfile.TemporaryDirectory() as temp_dir:
            out = Path(temp_dir)
            (out / "scoped.html").write_text(
                '<article data-evidence-contract="paper2skills.statement.v1" '
                'data-statement-id="test:scope"><p>GMV 提升 13% 仅为示例。</p>'
                "</article>",
                encoding="utf-8",
            )
            (out / "plain.html").write_text(
                "<style>.bar{width:100%}</style><script>const roi='30%'</script>"
                "<p>普通说明。</p>",
                encoding="utf-8",
            )

            result = auditor(out)

        self.assertEqual(
            result["schema_version"], "paper2skills.residual-metric-audit.v1"
        )
        self.assertEqual(result["result"], "pass")
        self.assertEqual(result["html_page_count"], 2)
        self.assertEqual(result["metric_page_count"], 1)
        self.assertEqual(result["unscoped_metric_page_count"], 0)
        self.assertEqual(result["metric_pages"][0]["path"], "scoped.html")


if __name__ == "__main__":
    unittest.main()
