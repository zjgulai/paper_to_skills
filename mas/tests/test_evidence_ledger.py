"""Fail-closed contract tests for newly generated claim ledgers."""

from __future__ import annotations

import copy
import importlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
VALIDATOR = ROOT / "paper2skills-skills" / "paper-审核" / "scripts" / "validate_evidence_ledger.py"


class EvidenceLedgerContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self._temporary_directory = tempfile.TemporaryDirectory()
        self.project_root = Path(self._temporary_directory.name)
        try:
            self.evidence = importlib.import_module("paper2skills_common.evidence")
        except ModuleNotFoundError as exc:
            self.fail(f"paper2skills_common.evidence is required: {exc}")

        self._write_receipt("receipts/local.json")
        self._write_receipt("receipts/simulation.json")
        self._write_receipt("receipts/production-read-only.json")
        self._write_receipt("receipts/authorized-live.json")

    def tearDown(self) -> None:
        self._temporary_directory.cleanup()

    def _write_receipt(self, relative_path: str) -> None:
        path = self.project_root / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('{"status": "observed"}\n', encoding="utf-8")

    def _claims(self) -> dict[str, dict[str, Any]]:
        common = {
            "statement": "A material candidate claim.",
            "supports_candidate_verification": True,
        }
        return {
            "PAPER_RESULT": {
                **common,
                "claim_id": "claim-paper",
                "evidence_type": "PAPER_RESULT",
                "evidence_grade": "L1-public-or-runtime",
                "scope": {"environment": "paper-or-public-source", "subject": "Table 2 result"},
                "source": {"citation": "Example et al. (2026)", "locator": "Table 2"},
            },
            "LOCAL_REPRO": {
                **common,
                "claim_id": "claim-local",
                "evidence_type": "LOCAL_REPRO",
                "evidence_grade": "L2-fixture-or-dry-run",
                "scope": {"environment": "local", "subject": "controlled fixture"},
                "receipt": {
                    "path": "receipts/local.json",
                    "observed_at": "2026-08-15T10:00:00+08:00",
                    "mode": "local",
                },
            },
            "SIMULATION": {
                **common,
                "claim_id": "claim-simulation",
                "evidence_type": "SIMULATION",
                "evidence_grade": "LO-S-synthetic",
                "scope": {"environment": "synthetic", "subject": "fixture scenario"},
                "assumptions": ["Demand is sampled from the declared fixture distribution."],
                "receipt": {
                    "path": "receipts/simulation.json",
                    "observed_at": "2026-08-15T10:01:00+08:00",
                    "mode": "synthetic",
                },
            },
            "BUSINESS_ASSUMPTION": {
                **common,
                "claim_id": "claim-business",
                "evidence_type": "BUSINESS_ASSUMPTION",
                "evidence_grade": "L0-unverified",
                "scope": {"environment": "business-hypothesis", "subject": "ROI forecast"},
                "assumptions": ["Unit margin remains constant for the forecast window."],
                "next_evidence": "Run a bounded finance review against approved inputs.",
                "supports_candidate_verification": False,
            },
            "PRODUCTION_OBSERVED": {
                **common,
                "claim_id": "claim-production",
                "evidence_type": "PRODUCTION_OBSERVED",
                "evidence_grade": "L3-production-read-only",
                "scope": {"environment": "production-read-only", "subject": "aggregate metric"},
                "receipt": {
                    "path": "receipts/production-read-only.json",
                    "observed_at": "2026-08-15T10:02:00+08:00",
                    "mode": "read-only",
                },
            },
            "AUTHORIZED_LIVE": {
                **common,
                "claim_id": "claim-live",
                "evidence_type": "AUTHORIZED_LIVE",
                "evidence_grade": "L4-authorized-live",
                "scope": {"environment": "authorized-live", "subject": "bounded live action"},
                "authorization": {
                    "authorized_by": "owner",
                    "authorized_at": "2026-08-15T10:02:30+08:00",
                    "scope": "one bounded action",
                },
                "receipt": {
                    "path": "receipts/authorized-live.json",
                    "observed_at": "2026-08-15T10:03:00+08:00",
                    "mode": "authorized-live",
                },
            },
            "UNKNOWN": {
                **common,
                "claim_id": "claim-unknown",
                "evidence_type": "UNKNOWN",
                "evidence_grade": "L0-unverified",
                "scope": {"environment": "unknown", "subject": "unestablished outcome"},
                "blocker": "No approved observation exists.",
                "next_evidence": "Obtain an authorized, bounded receipt.",
                "supports_candidate_verification": False,
            },
        }

    def _ledger(self, *evidence_types: str) -> dict[str, Any]:
        claims = self._claims()
        selected = evidence_types or tuple(claims)
        return {
            "schema_version": self.evidence.CLAIM_LEDGER_SCHEMA_VERSION,
            "candidate_id": "CANDIDATE-001",
            "material_claims_complete": True,
            "claims": [copy.deepcopy(claims[evidence_type]) for evidence_type in selected],
        }

    def test_all_seven_evidence_types_require_the_exact_grade_and_scope(self) -> None:
        claims = self._claims()
        self.assertEqual(set(claims), set(self.evidence.EVIDENCE_GRADE_BY_TYPE))

        for evidence_type, claim in claims.items():
            with self.subTest(evidence_type=evidence_type, case="valid"):
                report = self.evidence.validate_claim(claim, project_root=self.project_root)
                self.assertTrue(report.valid, report.errors)

            wrong_grade = copy.deepcopy(claim)
            wrong_grade["evidence_grade"] = "L0-unverified"
            if evidence_type in {"BUSINESS_ASSUMPTION", "UNKNOWN"}:
                wrong_grade["evidence_grade"] = "L4-authorized-live"
            with self.subTest(evidence_type=evidence_type, case="wrong-grade"):
                report = self.evidence.validate_claim(wrong_grade, project_root=self.project_root)
                self.assertFalse(report.valid)
                self.assertTrue(any("evidence_grade" in error for error in report.errors), report.errors)

            wrong_scope = copy.deepcopy(claim)
            wrong_scope["scope"]["environment"] = "production-read-only"
            if evidence_type == "PRODUCTION_OBSERVED":
                wrong_scope["scope"]["environment"] = "local"
            with self.subTest(evidence_type=evidence_type, case="wrong-scope"):
                report = self.evidence.validate_claim(wrong_scope, project_root=self.project_root)
                self.assertFalse(report.valid)
                self.assertTrue(any("scope.environment" in error for error in report.errors), report.errors)

    def test_each_type_rejects_its_missing_required_evidence_field(self) -> None:
        missing_fields = {
            "PAPER_RESULT": "source",
            "LOCAL_REPRO": "receipt",
            "SIMULATION": "assumptions",
            "BUSINESS_ASSUMPTION": "assumptions",
            "PRODUCTION_OBSERVED": "receipt",
            "AUTHORIZED_LIVE": "authorization",
            "UNKNOWN": "blocker",
        }

        for evidence_type, missing_field in missing_fields.items():
            claim = copy.deepcopy(self._claims()[evidence_type])
            del claim[missing_field]
            with self.subTest(evidence_type=evidence_type, missing_field=missing_field):
                report = self.evidence.validate_claim(claim, project_root=self.project_root)
                self.assertFalse(report.valid)
                self.assertTrue(any(missing_field in error for error in report.errors), report.errors)

    def test_receipts_must_be_dated_inspectable_and_repository_relative(self) -> None:
        base = self._claims()["LOCAL_REPRO"]
        without_root = self.evidence.validate_claim(base)
        self.assertFalse(without_root.valid)
        self.assertTrue(any("project_root" in error for error in without_root.errors), without_root.errors)

        invalid_receipts = [
            ({"path": "/tmp/receipt.json"}, "repository-relative"),
            ({"path": "../receipt.json"}, "repository-relative"),
            ({"path": "receipts/missing.json"}, "inspectable"),
            ({"observed_at": "2026-08-15T10:00:00"}, "timezone"),
            ({"mode": "read-only"}, "receipt.mode"),
        ]

        for replacement, expected_error in invalid_receipts:
            claim = copy.deepcopy(base)
            claim["receipt"].update(replacement)
            with self.subTest(replacement=replacement):
                report = self.evidence.validate_claim(claim, project_root=self.project_root)
                self.assertFalse(report.valid)
                self.assertTrue(any(expected_error in error for error in report.errors), report.errors)

    def test_safe_extensions_are_allowed_but_secret_key_variants_are_rejected(self) -> None:
        claim = copy.deepcopy(self._claims()["PAPER_RESULT"])
        claim["x_review_note"] = "safe extension metadata"
        claim["password_policy"] = "ordinary non-secret field"
        claim["monkey"] = "ordinary field containing the letters key"
        self.assertTrue(self.evidence.validate_claim(claim, project_root=self.project_root).valid)

        for secret_key in (
            "apiKey",
            "API-KEY",
            "clientSecret",
            "client.secret",
            "accessToken",
            "Access Token",
            "privateKey",
            "private-key",
            "PASSWORD",
        ):
            unsafe = copy.deepcopy(claim)
            unsafe["source"][secret_key] = "must-not-be-retained"
            with self.subTest(secret_key=secret_key):
                report = self.evidence.validate_claim(unsafe, project_root=self.project_root)
                self.assertFalse(report.valid)
                self.assertTrue(any("secret-like" in error for error in report.errors), report.errors)

    def test_ledger_rejects_incomplete_schema_empty_claims_and_duplicate_ids(self) -> None:
        valid = self._ledger("PAPER_RESULT")
        self.assertTrue(
            self.evidence.validate_ledger(valid, project_root=self.project_root, target_state="verified").valid
        )

        invalid_ledgers: list[tuple[dict[str, Any], str]] = []
        wrong_schema = copy.deepcopy(valid)
        wrong_schema["schema_version"] = "legacy"
        invalid_ledgers.append((wrong_schema, "schema_version"))
        incomplete = copy.deepcopy(valid)
        incomplete["material_claims_complete"] = False
        invalid_ledgers.append((incomplete, "material_claims_complete"))
        empty = copy.deepcopy(valid)
        empty["claims"] = []
        invalid_ledgers.append((empty, "claims"))
        duplicate = copy.deepcopy(valid)
        duplicate["claims"].append(copy.deepcopy(duplicate["claims"][0]))
        invalid_ledgers.append((duplicate, "duplicate claim_id"))
        missing_statement = copy.deepcopy(valid)
        del missing_statement["claims"][0]["statement"]
        invalid_ledgers.append((missing_statement, "statement"))

        for ledger, expected_error in invalid_ledgers:
            with self.subTest(expected_error=expected_error):
                report = self.evidence.validate_ledger(
                    ledger,
                    project_root=self.project_root,
                    target_state="verified",
                )
                self.assertFalse(report.valid)
                self.assertTrue(any(expected_error in error for error in report.errors), report.errors)

    def test_verified_gates_allow_labelled_context_but_require_substantiating_evidence(self) -> None:
        contextual = self._ledger("PAPER_RESULT", "BUSINESS_ASSUMPTION", "UNKNOWN")
        for target_state in ("verified", "reviewed", "synced"):
            with self.subTest(target_state=target_state, case="supported"):
                report = self.evidence.validate_ledger(
                    contextual,
                    project_root=self.project_root,
                    target_state=target_state,
                )
                self.assertTrue(report.valid, report.errors)

        unsupported = self._ledger("BUSINESS_ASSUMPTION", "UNKNOWN")
        report = self.evidence.validate_ledger(
            unsupported,
            project_root=self.project_root,
            target_state="verified",
        )
        self.assertFalse(report.valid)
        self.assertTrue(any("substantiating evidence" in error for error in report.errors), report.errors)

        for evidence_type in ("BUSINESS_ASSUMPTION", "UNKNOWN"):
            claim = copy.deepcopy(self._claims()[evidence_type])
            claim["supports_candidate_verification"] = True
            with self.subTest(evidence_type=evidence_type, case="cannot-substantiate"):
                report = self.evidence.validate_claim(claim, project_root=self.project_root)
                self.assertFalse(report.valid)
                self.assertTrue(
                    any("supports_candidate_verification" in error for error in report.errors),
                    report.errors,
                )

    def test_workflow_state_transition_matrix_is_fail_closed(self) -> None:
        from paper2skills_common.extraction import validate_status_transition

        early_ledger = self._ledger("UNKNOWN")
        verified_ledger = self._ledger("PAPER_RESULT")

        self.assertTrue(validate_status_transition("candidate", "selected"))
        self.assertFalse(validate_status_transition("selected", "extracted"))
        self.assertTrue(
            validate_status_transition(
                "selected",
                "extracted",
                ledger=early_ledger,
                project_root=self.project_root,
                expected_candidate_id="CANDIDATE-001",
            )
        )
        self.assertTrue(
            validate_status_transition(
                "extracted",
                "code_created",
                ledger=early_ledger,
                project_root=self.project_root,
                expected_candidate_id="CANDIDATE-001",
            )
        )
        self.assertFalse(
            validate_status_transition(
                "code_created",
                "verified",
                ledger=early_ledger,
                project_root=self.project_root,
                expected_candidate_id="CANDIDATE-001",
            )
        )
        for current, next_status in (
            ("code_created", "verified"),
            ("verified", "reviewed"),
            ("reviewed", "synced"),
        ):
            with self.subTest(current=current, next_status=next_status):
                self.assertTrue(
                    validate_status_transition(
                        current,
                        next_status,
                        ledger=verified_ledger,
                        project_root=self.project_root,
                        expected_candidate_id="CANDIDATE-001",
                    )
                )

        for current, next_status in (
            ("candidate", "extracted"),
            ("verified", "synced"),
            ("synced", "candidate"),
            ("not-a-state", "selected"),
        ):
            with self.subTest(current=current, next_status=next_status, case="disallowed"):
                self.assertFalse(
                    validate_status_transition(
                        current,
                        next_status,
                        ledger=verified_ledger,
                        project_root=self.project_root,
                        expected_candidate_id="CANDIDATE-001",
                    )
                )

    def test_evidence_gated_transitions_require_matching_candidate_binding(self) -> None:
        from paper2skills_common.extraction import validate_status_transition

        ledger = self._ledger("PAPER_RESULT")

        def transition(expected_candidate_id: str | None) -> bool:
            try:
                return validate_status_transition(
                    "code_created",
                    "verified",
                    ledger=ledger,
                    project_root=self.project_root,
                    expected_candidate_id=expected_candidate_id,
                )
            except TypeError as exc:
                self.fail(f"candidate-bound transition API is required: {exc}")

        for missing_id in (None, ""):
            with self.subTest(expected_candidate_id=missing_id):
                self.assertFalse(transition(missing_id))
        self.assertFalse(transition("OTHER-CANDIDATE"))
        self.assertTrue(transition("CANDIDATE-001"))

    def test_production_observation_requires_authorization_and_new_live_receipt_to_upgrade(self) -> None:
        previous = self._claims()["PRODUCTION_OBSERVED"]
        authorized = self._claims()["AUTHORIZED_LIVE"]
        authorized["claim_id"] = previous["claim_id"]

        without_authorization = copy.deepcopy(authorized)
        del without_authorization["authorization"]
        report = self.evidence.validate_claim_transition(
            previous,
            without_authorization,
            project_root=self.project_root,
        )
        self.assertFalse(report.valid)

        reused_read_only_receipt = copy.deepcopy(authorized)
        reused_read_only_receipt["receipt"] = copy.deepcopy(previous["receipt"])
        report = self.evidence.validate_claim_transition(
            previous,
            reused_read_only_receipt,
            project_root=self.project_root,
        )
        self.assertFalse(report.valid)
        self.assertTrue(any("authorized-live" in error for error in report.errors), report.errors)

        report = self.evidence.validate_claim_transition(
            previous,
            authorized,
            project_root=self.project_root,
        )
        self.assertTrue(report.valid, report.errors)

    def test_l3_to_l4_requires_a_distinct_resolved_receipt(self) -> None:
        previous = self._claims()["PRODUCTION_OBSERVED"]
        authorized = self._claims()["AUTHORIZED_LIVE"]
        authorized["claim_id"] = previous["claim_id"]

        same_path = copy.deepcopy(authorized)
        same_path["receipt"]["path"] = previous["receipt"]["path"]
        report = self.evidence.validate_claim_transition(
            previous,
            same_path,
            project_root=self.project_root,
        )
        self.assertFalse(report.valid)
        self.assertTrue(any("distinct" in error for error in report.errors), report.errors)

        alias_path = self.project_root / "receipts" / "authorized-live-alias.json"
        alias_path.symlink_to("production-read-only.json")
        symlink_alias = copy.deepcopy(authorized)
        symlink_alias["receipt"]["path"] = "receipts/authorized-live-alias.json"
        report = self.evidence.validate_claim_transition(
            previous,
            symlink_alias,
            project_root=self.project_root,
        )
        self.assertFalse(report.valid)
        self.assertTrue(any("distinct" in error for error in report.errors), report.errors)

    def test_l3_to_l4_enforces_authorization_time_window_and_equal_live_boundary(self) -> None:
        previous = self._claims()["PRODUCTION_OBSERVED"]
        authorized = self._claims()["AUTHORIZED_LIVE"]
        authorized["claim_id"] = previous["claim_id"]

        for invalid_time in (
            "2026-08-15T10:01:59+08:00",
            "2026-08-15T10:02:00+08:00",
            "2026-08-15T10:03:01+08:00",
        ):
            invalid = copy.deepcopy(authorized)
            invalid["authorization"]["authorized_at"] = invalid_time
            with self.subTest(authorized_at=invalid_time):
                report = self.evidence.validate_claim_transition(
                    previous,
                    invalid,
                    project_root=self.project_root,
                )
                self.assertFalse(report.valid)
                self.assertTrue(any("chronology" in error for error in report.errors), report.errors)

        equal_live = copy.deepcopy(authorized)
        equal_live["authorization"]["authorized_at"] = "2026-08-15T10:03:00+08:00"
        report = self.evidence.validate_claim_transition(
            previous,
            equal_live,
            project_root=self.project_root,
        )
        self.assertTrue(report.valid, report.errors)

    def test_new_manifests_declare_the_ledger_contract_without_auto_passing(self) -> None:
        from paper2skills_common.extraction import build_skill_bundle_manifest

        candidate = {
            "topic_id": "CANDIDATE-001",
            "domain": "compliance",
            "skill_id": "Skill-Claim-Ledger-Example",
            "arxiv_id": "2608.00001",
        }
        manifest = build_skill_bundle_manifest(ROOT, candidate, status="selected")
        self.assertIn("candidate_id", manifest)
        self.assertEqual(manifest["candidate_id"], "CANDIDATE-001")
        self.assertEqual(
            manifest["claim_ledger_schema_version"],
            self.evidence.CLAIM_LEDGER_SCHEMA_VERSION,
        )
        self.assertTrue(manifest["claim_ledger_path"].endswith("claim-ledger.json"))
        self.assertFalse(Path(manifest["claim_ledger_path"]).is_absolute())
        self.assertEqual(manifest["evidence_gate_status"], "not_evaluated")
        self.assertEqual(manifest["evidence_validation_errors"], ["claim_ledger_not_validated"])

        with self.assertRaises(ValueError):
            build_skill_bundle_manifest(ROOT, candidate, status="extracted")

        for missing_topic_id in (None, "", "   "):
            invalid_candidate: dict[str, Any] = copy.deepcopy(candidate)
            invalid_candidate["topic_id"] = missing_topic_id
            with self.subTest(topic_id=missing_topic_id):
                with self.assertRaises(ValueError):
                    build_skill_bundle_manifest(ROOT, invalid_candidate, status="selected")

        verified_manifest = build_skill_bundle_manifest(
            ROOT,
            candidate,
            status="verified",
            claim_ledger=self._ledger("PAPER_RESULT"),
        )
        self.assertEqual(verified_manifest["evidence_gate_status"], "pass")
        self.assertEqual(verified_manifest["evidence_validation_errors"], [])

        mismatched = self._ledger("PAPER_RESULT")
        mismatched["candidate_id"] = "OTHER-CANDIDATE"
        with self.assertRaises(ValueError):
            build_skill_bundle_manifest(
                ROOT,
                candidate,
                status="verified",
                claim_ledger=mismatched,
            )

    def test_validator_cli_accepts_one_valid_and_rejects_several_invalid_ledgers(self) -> None:
        valid_path = self.project_root / "valid.json"
        valid_path.write_text(
            json.dumps(self._ledger(), ensure_ascii=False),
            encoding="utf-8",
        )
        valid = self._run_validator(valid_path.name)
        self.assertEqual(valid.returncode, 0, valid.stdout + valid.stderr)
        self.assertTrue(json.loads(valid.stdout)["valid"])

        mismatched = self._run_validator(valid_path.name, expected_candidate_id="OTHER-CANDIDATE")
        self.assertNotEqual(mismatched.returncode, 0)
        mismatch_payload = json.loads(mismatched.stdout)
        self.assertFalse(mismatch_payload["valid"])
        self.assertTrue(any("candidate_id" in error for error in mismatch_payload["errors"]))

        wrong_grade = self._ledger("PAPER_RESULT")
        wrong_grade["claims"][0]["evidence_grade"] = "L4-authorized-live"
        wrong_grade_path = self.project_root / "wrong-grade.json"
        wrong_grade_path.write_text(json.dumps(wrong_grade), encoding="utf-8")

        missing_source = self._ledger("PAPER_RESULT")
        del missing_source["claims"][0]["source"]
        missing_source_path = self.project_root / "missing-source.json"
        missing_source_path.write_text(json.dumps(missing_source), encoding="utf-8")

        malformed_path = self.project_root / "malformed.json"
        malformed_path.write_text("{not json", encoding="utf-8")

        for path in (wrong_grade_path, missing_source_path, malformed_path):
            with self.subTest(path=path.name):
                result = self._run_validator(path.name)
                self.assertNotEqual(result.returncode, 0)
                payload = json.loads(result.stdout)
                self.assertFalse(payload["valid"])
                self.assertTrue(payload["errors"])

    def test_validator_cli_rejects_absolute_parent_and_symlink_escape_paths(self) -> None:
        outside_path = self.project_root / "outside.json"
        outside_path.write_text(json.dumps(self._ledger("PAPER_RESULT")), encoding="utf-8")
        cli_root = self.project_root / "cli-root"
        cli_root.mkdir()
        symlink_path = cli_root / "ledger-link.json"
        symlink_path.symlink_to(outside_path)

        for ledger_path in (str(outside_path), "../outside.json", symlink_path.name):
            with self.subTest(ledger_path=ledger_path):
                result = self._run_validator(ledger_path, root=cli_root)
                self.assertNotEqual(result.returncode, 0)
                self.assertTrue(result.stdout, result.stderr)
                payload = json.loads(result.stdout)
                self.assertFalse(payload["valid"])
                self.assertTrue(any("ledger path" in error for error in payload["errors"]), payload)

    def _run_validator(
        self,
        ledger_name: str,
        *,
        root: Path | None = None,
        expected_candidate_id: str = "CANDIDATE-001",
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [
                sys.executable,
                str(VALIDATOR),
                "--root",
                str(root or self.project_root),
                "--ledger",
                ledger_name,
                "--expected-candidate-id",
                expected_candidate_id,
                "--target-state",
                "verified",
                "--json",
            ],
            cwd=ROOT,
            text=True,
            capture_output=True,
            check=False,
        )


if __name__ == "__main__":
    unittest.main()
