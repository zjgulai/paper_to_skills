"""Behavioral contracts for the P0-7D commercial-claim disposition gate."""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any


SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "build_playbook.py"
SPEC = importlib.util.spec_from_file_location(
    "build_playbook_evidence_disposition_test", SCRIPT_PATH
)
assert SPEC and SPEC.loader
build_playbook = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = build_playbook
SPEC.loader.exec_module(build_playbook)


CLAIM_ID = "skill:Skill-Disposition-Audit:roi_figure"
STATIC_METRIC_CLAIM_ID = "static:playbook-index-boundary"
REQUIRED_EVIDENCE = [
    "sample",
    "baseline",
    "time_window",
    "currency",
    "method",
    "evidence_source",
]


def make_skill() -> Any:
    return build_playbook.PlaybookSkill(
        skill_id="Skill-Disposition-Audit",
        title="Disposition Audit Skill",
        domain_key="advertising",
        domain_dir="13-广告分析",
        path=(
            "paper2skills-vault/13-广告分析/"
            "Skill-Disposition-Audit.md"
        ),
        algorithm_summary="A reviewable local method.",
        problem_solved="将论文方法映射到待复核业务问题。",
        roi_figure="年化收益示例 10 万元",
        difficulty="⭐⭐⭐☆☆",
    )


def complete_evidence() -> dict[str, str]:
    return {
        "sample": "42 个合成订单批次",
        "baseline": "同一 fixture 的规则基线",
        "time_window": "2026-07-01/2026-07-31",
        "currency": "CNY",
        "method": "固定种子前后差值复算",
        "evidence_source": "artifacts/fixtures/disposition-audit.json#claim-1",
    }


class EvidenceDispositionContractTests(unittest.TestCase):
    def test_every_metric_claim_gets_an_explicit_fail_closed_disposition(self) -> None:
        audit = build_playbook.build_full_commercial_claim_audit(
            [make_skill()], [], [], []
        )
        metric_claims = [claim for claim in audit["claims"] if claim["commercial_metric"]]

        self.assertEqual(
            audit["schema_version"], "paper2skills.commercial-claim-audit.v5"
        )
        self.assertEqual(len(metric_claims), 2)
        claim = next(item for item in metric_claims if item["claim_id"] == CLAIM_ID)
        self.assertEqual(claim["claim_id"], CLAIM_ID)
        self.assertEqual(claim["status"], "awaiting_enterprise_validation")
        self.assertEqual(claim["commercial_disposition"], "retain_pending_validation")
        self.assertEqual(claim["disposition_reason"], "missing_required_commercial_evidence")
        self.assertEqual(claim["missing_required_fields"], REQUIRED_EVIDENCE)
        self.assertEqual(claim["next_required_evidence"], REQUIRED_EVIDENCE)
        self.assertEqual(
            audit["summary"]["commercial_metric_disposition_count"], 2
        )
        self.assertEqual(
            audit["summary"]["undisposed_commercial_metric_count"], 0
        )
        self.assertEqual(audit["summary"]["retain_pending_validation_count"], 2)
        self.assertEqual(audit["summary"]["verified_with_metadata_count"], 0)
        self.assertEqual(
            audit["summary"]["result"],
            "pass_with_all_metrics_disposed_pending_validation",
        )

    def test_partial_metadata_cannot_promote_a_metric_claim(self) -> None:
        audit = build_playbook.build_full_commercial_claim_audit(
            [make_skill()],
            [],
            [],
            [],
            commercial_evidence={
                CLAIM_ID: {
                    "sample": "42 个合成订单批次",
                    "baseline": "同一 fixture 的规则基线",
                }
            },
        )
        claim = next(item for item in audit["claims"] if item["claim_id"] == CLAIM_ID)

        self.assertEqual(claim["status"], "awaiting_enterprise_validation")
        self.assertEqual(claim["commercial_disposition"], "retain_pending_validation")
        self.assertEqual(
            claim["missing_required_fields"],
            ["time_window", "currency", "method", "evidence_source"],
        )
        self.assertEqual(audit["summary"]["verified_with_metadata_count"], 0)

    def test_complete_metadata_without_owner_admission_stays_pending(self) -> None:
        audit = build_playbook.build_full_commercial_claim_audit(
            [make_skill()],
            [],
            [],
            [],
            commercial_evidence={
                CLAIM_ID: complete_evidence(),
                STATIC_METRIC_CLAIM_ID: complete_evidence(),
            },
        )
        claim = next(item for item in audit["claims"] if item["claim_id"] == CLAIM_ID)

        self.assertEqual(claim["type"], "example")
        self.assertEqual(claim["status"], "awaiting_enterprise_validation")
        self.assertEqual(claim["commercial_disposition"], "retain_pending_validation")
        self.assertEqual(
            claim["disposition_reason"], "missing_commercial_evidence_admission"
        )
        self.assertEqual(claim["missing_required_fields"], [])
        self.assertEqual(
            claim["missing_admission_fields"],
            [
                "owner_role",
                "owner_approved_at",
                "owner_approval_reference",
                "sanitized_no_secrets_no_customer_pii",
                "evidence_grade",
                "evidence_sha256",
                "evidence_source_integrity",
            ],
        )
        self.assertEqual(
            claim["next_required_evidence"], claim["missing_admission_fields"]
        )
        self.assertEqual(claim["commercial_metadata"], complete_evidence())
        self.assertEqual(audit["summary"]["verified_with_metadata_count"], 0)
        self.assertEqual(
            audit["summary"]["result"],
            "pass_with_all_metrics_disposed_pending_validation",
        )

    def test_validator_rejects_a_direct_verified_promotion_without_evidence(self) -> None:
        audit = build_playbook.build_full_commercial_claim_audit(
            [make_skill()], [], [], []
        )
        claim = next(item for item in audit["claims"] if item["claim_id"] == CLAIM_ID)
        claim["status"] = "verified"
        claim["commercial_disposition"] = "verified_with_metadata"

        with self.assertRaisesRegex(
            ValueError, "invalid commercial claim disposition.*missing evidence"
        ):
            build_playbook.validate_commercial_claim_dispositions(audit["claims"])

    def test_unknown_evidence_claim_id_fails_closed(self) -> None:
        with self.assertRaisesRegex(ValueError, "unknown commercial evidence claim ids"):
            build_playbook.build_full_commercial_claim_audit(
                [make_skill()],
                [],
                [],
                [],
                commercial_evidence={"skill:missing:roi_figure": complete_evidence()},
            )

    def test_registry_rejects_status_or_type_overrides(self) -> None:
        loader = getattr(build_playbook, "load_commercial_evidence_registry", None)
        self.assertIsNotNone(loader, "P0-7D requires a governed evidence registry loader")
        assert loader is not None
        with tempfile.TemporaryDirectory() as temp_dir:
            registry = Path(temp_dir) / "commercial_claim_evidence.json"
            registry.write_text(
                '{"schema_version":"paper2skills.commercial-claim-evidence.v2",'
                '"claims":{"claim-1":{"status":"verified"}}}',
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "unsupported commercial evidence fields"):
                loader(registry)


if __name__ == "__main__":
    unittest.main()
