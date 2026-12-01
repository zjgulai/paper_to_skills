"""Behavioral contracts for P0-7E owner-approved evidence admission."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any


SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "build_playbook.py"
SPEC = importlib.util.spec_from_file_location(
    "build_playbook_commercial_admission_test", SCRIPT_PATH
)
assert SPEC and SPEC.loader
build_playbook = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = build_playbook
SPEC.loader.exec_module(build_playbook)


CLAIM_ID = "skill:Skill-Admission-Audit:roi_figure"
STOCKOUT_CLAIM_ID = "workflow:wf-a:outcomes:2"


def make_skill() -> Any:
    return build_playbook.PlaybookSkill(
        skill_id="Skill-Admission-Audit",
        title="Admission Audit Skill",
        domain_key="advertising",
        domain_dir="13-广告分析",
        path="paper2skills-vault/13-广告分析/Skill-Admission-Audit.md",
        algorithm_summary="A reviewable local method.",
        problem_solved="将论文方法映射到待复核业务问题。",
        roi_figure="年化收益示例 10 万元",
        difficulty="⭐⭐⭐☆☆",
    )


def admitted_entry(
    *, evidence_grade: str, evidence_source: str, evidence_sha256: str
) -> dict[str, object]:
    return {
        "sample": "42 个已脱敏订单批次",
        "baseline": "同一口径的人工规则基线",
        "time_window": "2026-07-01/2026-07-31",
        "currency": "CNY",
        "method": "固定口径前后差值复算",
        "evidence_source": evidence_source,
        "owner_role": "business_owner",
        "owner_approved_at": "2026-08-16T09:30:00+08:00",
        "owner_approval_reference": "P0-7E-owner-approval:bounded-batch-1",
        "sanitized_no_secrets_no_customer_pii": True,
        "evidence_grade": evidence_grade,
        "evidence_sha256": evidence_sha256,
    }


def write_registry(
    root: Path,
    entry: dict[str, object],
    *, claim_id: str = CLAIM_ID,
) -> Path:
    registry = root / "commercial_claim_evidence.json"
    registry.write_text(
        json.dumps(
            {
                "schema_version": "paper2skills.commercial-claim-evidence.v2",
                "claims": {claim_id: entry},
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return registry


def write_evidence(root: Path, content: str = '{"metric":"roi"}\n') -> tuple[str, str]:
    evidence = root / "artifacts" / "commercial-evidence.json"
    evidence.parent.mkdir(parents=True)
    evidence.write_text(content, encoding="utf-8")
    return (
        "artifacts/commercial-evidence.json#metric",
        hashlib.sha256(content.encode("utf-8")).hexdigest(),
    )


class CommercialEvidenceAdmissionContractTests(unittest.TestCase):
    def test_synthetic_evidence_is_recorded_but_cannot_verify_commercial_outcome(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source, digest = write_evidence(root)
            registry = write_registry(
                root,
                admitted_entry(
                    evidence_grade="LO-S-synthetic",
                    evidence_source=source,
                    evidence_sha256=digest,
                ),
            )

            evidence = build_playbook.load_commercial_evidence_registry(
                registry, evidence_root=root
            )
            audit = build_playbook.build_full_commercial_claim_audit(
                [make_skill()], [], [], [], commercial_evidence=evidence
            )
            claim = next(item for item in audit["claims"] if item["claim_id"] == CLAIM_ID)

        self.assertEqual(claim["type"], "example")
        self.assertEqual(claim["commercial_evidence_grade"], "LO-S-synthetic")
        self.assertEqual(claim["commercial_source_integrity"], "verified")
        self.assertEqual(claim["status"], "awaiting_enterprise_validation")
        self.assertEqual(claim["commercial_disposition"], "retain_pending_validation")
        self.assertEqual(
            claim["disposition_reason"], "insufficient_commercial_evidence_grade"
        )
        self.assertEqual(
            claim["next_required_evidence"], ["evidence_grade:L4-authorized-live"]
        )

    def test_l4_owner_approved_hashed_source_can_verify_without_becoming_fact(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source, digest = write_evidence(root)
            registry = write_registry(
                root,
                admitted_entry(
                    evidence_grade="L4-authorized-live",
                    evidence_source=source,
                    evidence_sha256=digest,
                ),
            )

            evidence = build_playbook.load_commercial_evidence_registry(
                registry, evidence_root=root
            )
            audit = build_playbook.build_full_commercial_claim_audit(
                [make_skill()], [], [], [], commercial_evidence=evidence
            )
            claim = next(item for item in audit["claims"] if item["claim_id"] == CLAIM_ID)

        self.assertEqual(claim["type"], "example")
        self.assertEqual(claim["status"], "verified")
        self.assertEqual(claim["commercial_disposition"], "verified_with_metadata")
        self.assertEqual(claim["missing_required_fields"], [])
        self.assertEqual(claim["missing_admission_fields"], [])
        self.assertEqual(claim["next_required_evidence"], [])

    def test_registry_rejects_entry_without_explicit_owner_approval(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source, digest = write_evidence(root)
            entry = admitted_entry(
                evidence_grade="L4-authorized-live",
                evidence_source=source,
                evidence_sha256=digest,
            )
            del entry["owner_role"]
            registry = write_registry(root, entry)

            with self.assertRaisesRegex(
                ValueError, "missing commercial evidence admission fields.*owner_role"
            ):
                build_playbook.load_commercial_evidence_registry(
                    registry, evidence_root=root
                )

    def test_registry_rejects_evidence_hash_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source, _ = write_evidence(root)
            registry = write_registry(
                root,
                admitted_entry(
                    evidence_grade="L4-authorized-live",
                    evidence_source=source,
                    evidence_sha256="0" * 64,
                ),
            )

            with self.assertRaisesRegex(ValueError, "evidence sha256 mismatch"):
                build_playbook.load_commercial_evidence_registry(
                    registry, evidence_root=root
                )

    def test_registry_rejects_evidence_source_outside_repository_root(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            parent = Path(temp_dir)
            root = parent / "repository"
            root.mkdir()
            outside = parent / "outside.json"
            outside.write_text('{"metric":"roi"}\n', encoding="utf-8")
            digest = hashlib.sha256(outside.read_bytes()).hexdigest()
            registry = write_registry(
                root,
                admitted_entry(
                    evidence_grade="L4-authorized-live",
                    evidence_source="../outside.json#metric",
                    evidence_sha256=digest,
                ),
            )

            with self.assertRaisesRegex(
                ValueError, "evidence source must stay within repository root"
            ):
                build_playbook.load_commercial_evidence_registry(
                    registry, evidence_root=root
                )

    def test_target_stockout_claim_cannot_bypass_method_validation(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source, digest = write_evidence(root, '{"metric":"stockout_rate"}\n')
            registry = write_registry(
                root,
                admitted_entry(
                    evidence_grade="L4-authorized-live",
                    evidence_source=source,
                    evidence_sha256=digest,
                ),
                claim_id=STOCKOUT_CLAIM_ID,
            )

            with self.assertRaisesRegex(
                ValueError, "stockout L4 evidence validation failed"
            ):
                build_playbook.load_commercial_evidence_registry(
                    registry, evidence_root=root
                )


if __name__ == "__main__":
    unittest.main()
