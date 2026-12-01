"""Behavioral contract for the bounded WF-A stockout L4 evidence bundle."""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[3]
SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
MODULE_PATH = SCRIPTS_DIR / "stockout_l4_evidence.py"
CLI_PATH = SCRIPTS_DIR / "validate_stockout_l4_evidence.py"
TEMPLATE_PATH = (
    ROOT
    / "artifacts"
    / "p0-7e-stockout-l4-evidence-template-2026-08-21"
    / "stockout-l4-evidence.template.json"
)
BUILD_PATH = SCRIPTS_DIR / "build_playbook.py"


def load_validator():
    spec = importlib.util.spec_from_file_location(
        "stockout_l4_evidence_contract_test", MODULE_PATH
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def load_build_playbook():
    spec = importlib.util.spec_from_file_location(
        "build_playbook_stockout_l4_contract_test", BUILD_PATH
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def completed_payload() -> dict[str, Any]:
    payload = json.loads(TEMPLATE_PATH.read_text(encoding="utf-8"))
    payload["evidence_state"] = "sanitized_aggregate_ready_for_review"

    claim = payload["claim"]
    claim["owner_approved_at"] = "2026-08-21T10:00:00+08:00"
    claim["owner_approval_reference"] = "approval:P0-7E-G2:stockout:001"
    claim["sanitized_no_secrets_no_customer_pii"] = True

    privacy = payload["privacy"]
    privacy["human_sanitization_review_reference"] = (
        "review:P0-7E-G2:sanitization:001"
    )

    time_window = payload["protocol"]["time_window"]
    time_window.update(
        {
            "rollout_date": "2026-04-13",
            "pre_start": "2026-02-16",
            "pre_end": "2026-04-12",
            "stabilization_start": "2026-04-13",
            "stabilization_end": "2026-04-26",
            "post_start": "2026-04-27",
            "post_end": "2026-06-21",
            "marketplace_timezones": [
                {
                    "market_group": "market-group-01",
                    "iana_timezone": "America/Los_Angeles",
                }
            ],
        }
    )

    provenance = payload["provenance"]
    provenance.update(
        {
            "source_description": (
                "脱敏后的小时级可售库存汇总；不含 SKU、订单或客户标识。"
            ),
            "data_as_of_date": "2026-06-22",
            "extraction_completed_at": "2026-08-21T09:30:00+08:00",
            "calculation_reference": "method:P0-7E-G2:stockout:v1",
        }
    )

    sample = payload["sample"]
    sample.update(
        {
            "description": "预先上线组与同期未采用流程的匹配对照组。",
            "initial_treatment_sku_count": 100,
            "matched_treatment_sku_count": 85,
            "matched_control_sku_count": 90,
            "per_protocol_treatment_sku_count": 80,
        }
    )

    matching = payload["matching"]
    matching["exact_strata_all_matched"] = True
    balance_inputs = {
        "baseline_sales": (100.0, 20.0, 99.0, 20.0),
        "baseline_stockout_rate": (0.08, 0.02, 0.079, 0.02),
        "replenishment_lead_time": (30.0, 5.0, 30.25, 5.0),
    }
    for row in matching["balance"]:
        treatment_mean, treatment_sd, control_mean, control_sd = balance_inputs[
            row["covariate"]
        ]
        row.update(
            {
                "treatment_mean": treatment_mean,
                "treatment_sd": treatment_sd,
                "control_mean": control_mean,
                "control_sd": control_sd,
                "reported_abs_smd": 0.05,
            }
        )

    def cell(
        arm: str,
        period: str,
        stockout: int,
        active: int,
        *,
        observed: int = 23880,
        expected: int = 24000,
    ) -> dict[str, Any]:
        return {
            "market_group": "market-group-01",
            "arm": arm,
            "period": period,
            "stockout_sku_days": stockout,
            "active_sku_days": active,
            "eligible_sku_days_before_data_outage": active,
            "expected_hourly_records": expected,
            "observed_hourly_records": observed,
        }

    outcomes = payload["outcomes"]
    outcomes["primary_rollout_assignment"] = [
        cell("treatment", "pre", 80, 1000),
        cell("treatment", "post", 30, 1000),
        cell("control", "pre", 70, 1000),
        cell("control", "post", 65, 1000),
    ]
    outcomes["secondary_per_protocol"] = [
        cell("treatment", "pre", 64, 800, expected=19200, observed=19104),
        cell("treatment", "post", 20, 800, expected=19200, observed=19104),
        cell("control", "pre", 70, 1000),
        cell("control", "post", 65, 1000),
    ]
    return payload


class StockoutL4EvidenceContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.validator = load_validator()
        cls.build_playbook = load_build_playbook()

    def test_unfilled_template_is_safe_but_cannot_claim_l4_readiness(self) -> None:
        payload = json.loads(TEMPLATE_PATH.read_text(encoding="utf-8"))

        template_report = self.validator.validate_stockout_evidence(
            payload, mode="template"
        )
        evidence_report = self.validator.validate_stockout_evidence(
            payload, mode="evidence"
        )

        self.assertEqual(template_report["result"], "PASS_TEMPLATE_CONTRACT")
        self.assertEqual(template_report["maximum_supported_grade"], "L0-unverified")
        self.assertEqual(evidence_report["result"], "BLOCKED_EVIDENCE_GATE")
        self.assertIn("claim.owner_approved_at is required", evidence_report["errors"])
        self.assertNotIn("L4-authorized-live", template_report["supported_claims"])

    def test_completed_aggregate_recomputes_bounded_result_without_causal_upgrade(
        self,
    ) -> None:
        report = self.validator.validate_stockout_evidence(
            completed_payload(), mode="evidence"
        )

        self.assertEqual(report["result"], "PASS_READY_FOR_OWNER_REVIEW")
        self.assertEqual(report["maximum_supported_grade"], "L2-local-validation-only")
        self.assertAlmostEqual(report["computed"]["primary"]["treatment_pre_rate"], 0.08)
        self.assertAlmostEqual(report["computed"]["primary"]["treatment_post_rate"], 0.03)
        self.assertAlmostEqual(report["computed"]["primary"]["did_rate"], -0.045)
        self.assertTrue(report["computed"]["claim_numbers_reproduced"])
        self.assertFalse(report["computed"]["causal_claim_allowed"])
        self.assertIn(
            "single historical cohort example",
            " ".join(report["supported_claims"]),
        )

    def test_result_mismatch_fails_closed_instead_of_rewriting_claim(self) -> None:
        payload = completed_payload()
        primary = payload["outcomes"]["primary_rollout_assignment"]
        primary[1]["stockout_sku_days"] = 50

        report = self.validator.validate_stockout_evidence(payload, mode="evidence")

        self.assertEqual(report["result"], "BLOCKED_EVIDENCE_GATE")
        self.assertIn(
            "primary treatment rates do not reproduce the displayed 8% to 3% claim",
            report["errors"],
        )
        self.assertEqual(
            report["next_action"],
            "retain_pending_and_require_owner_reapproval_for_rewrite",
        )

    def test_bad_dates_balance_or_coverage_each_block_admission(self) -> None:
        cases: list[tuple[str, dict[str, Any], str]] = []

        bad_dates = completed_payload()
        bad_dates["protocol"]["time_window"]["post_end"] = "2026-06-20"
        cases.append(("dates", bad_dates, "post window must contain exactly 56 days"))

        bad_balance = completed_payload()
        bad_balance["matching"]["balance"][0]["reported_abs_smd"] = 0.11
        cases.append(("balance", bad_balance, "matching abs_smd exceeds 0.10"))

        bad_coverage = completed_payload()
        bad_coverage["outcomes"]["primary_rollout_assignment"][0][
            "observed_hourly_records"
        ] = 23000
        cases.append(("coverage", bad_coverage, "hourly record coverage is below 0.99"))

        for name, payload, expected_error in cases:
            with self.subTest(name=name):
                report = self.validator.validate_stockout_evidence(
                    payload, mode="evidence"
                )
                self.assertEqual(report["result"], "BLOCKED_EVIDENCE_GATE")
                self.assertTrue(
                    any(expected_error in error for error in report["errors"]),
                    report["errors"],
                )

    def test_identifier_or_secret_shaped_fields_are_rejected(self) -> None:
        for forbidden_key in ("sku_id", "customer_email", "access_token"):
            with self.subTest(forbidden_key=forbidden_key):
                payload = completed_payload()
                payload["sample"][forbidden_key] = "must-not-enter-evidence-bundle"
                report = self.validator.validate_stockout_evidence(
                    payload, mode="evidence"
                )
                self.assertEqual(report["result"], "BLOCKED_EVIDENCE_GATE")
                self.assertTrue(
                    any("forbidden sensitive field" in item for item in report["errors"]),
                    report["errors"],
                )

    def test_cli_uses_nonzero_exit_for_unfilled_evidence(self) -> None:
        completed = subprocess.run(
            [sys.executable, str(CLI_PATH), str(TEMPLATE_PATH), "--mode", "evidence"],
            cwd=ROOT,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )

        self.assertEqual(completed.returncode, 2)
        report = json.loads(completed.stdout)
        self.assertEqual(report["result"], "BLOCKED_EVIDENCE_GATE")

    def test_method_contract_is_immutable_in_evidence_mode(self) -> None:
        payload = completed_payload()
        payload["protocol"]["metric"]["minimum_consecutive_stockout_hours"] = 6

        report = self.validator.validate_stockout_evidence(payload, mode="evidence")

        self.assertEqual(report["result"], "BLOCKED_EVIDENCE_GATE")
        self.assertIn(
            "protocol.metric.minimum_consecutive_stockout_hours must equal 12",
            report["errors"],
        )

    def test_balance_smd_is_recomputed_from_sanitized_components(self) -> None:
        payload = completed_payload()
        payload["matching"]["balance"][0]["reported_abs_smd"] = 0.01

        report = self.validator.validate_stockout_evidence(payload, mode="evidence")

        self.assertEqual(report["result"], "BLOCKED_EVIDENCE_GATE")
        self.assertTrue(
            any("reported_abs_smd does not match recomputed value" in item for item in report["errors"]),
            report["errors"],
        )

    def test_full_data_outage_days_cannot_be_hidden_from_hourly_coverage(self) -> None:
        payload = completed_payload()
        row = payload["outcomes"]["primary_rollout_assignment"][0]
        row["eligible_sku_days_before_data_outage"] = 1100

        report = self.validator.validate_stockout_evidence(payload, mode="evidence")

        self.assertEqual(report["result"], "BLOCKED_EVIDENCE_GATE")
        self.assertTrue(
            any("expected hourly records must be 23-25 per eligible SKU-day" in item for item in report["errors"]),
            report["errors"],
        )

    def test_owner_approval_must_follow_evidence_extraction(self) -> None:
        payload = completed_payload()
        payload["claim"]["owner_approved_at"] = "2026-08-21T09:00:00+08:00"

        report = self.validator.validate_stockout_evidence(payload, mode="evidence")

        self.assertEqual(report["result"], "BLOCKED_EVIDENCE_GATE")
        self.assertIn(
            "claim.owner_approved_at cannot precede provenance.extraction_completed_at",
            report["errors"],
        )

    def test_completed_target_artifact_can_pass_registry_structure_gate(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            artifact = root / "artifacts" / "stockout-evidence.json"
            artifact.parent.mkdir(parents=True)
            artifact.write_text(
                json.dumps(completed_payload(), ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            digest = hashlib.sha256(artifact.read_bytes()).hexdigest()
            registry = root / "commercial_claim_evidence.json"
            registry.write_text(
                json.dumps(
                    {
                        "schema_version": "paper2skills.commercial-claim-evidence.v2",
                        "claims": {
                            "workflow:wf-a:outcomes:2": {
                                "sample": "单一历史批次的匹配 treatment/control SKU-day 汇总",
                                "baseline": "同期未采用补货流程的匹配对照组",
                                "time_window": "2026-02-16/2026-06-21",
                                "currency": "not_applicable: stockout rate only",
                                "method": "matched control pre/post difference-in-differences",
                                "evidence_source": "artifacts/stockout-evidence.json#computed",
                                "owner_role": "business_owner",
                                "owner_approved_at": "2026-08-21T10:00:00+08:00",
                                "owner_approval_reference": (
                                    "approval:P0-7E-G2:stockout:001"
                                ),
                                "sanitized_no_secrets_no_customer_pii": True,
                                "evidence_grade": "L4-authorized-live",
                                "evidence_sha256": digest,
                            }
                        },
                    },
                    ensure_ascii=False,
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )

            evidence = self.build_playbook.load_commercial_evidence_registry(
                registry, evidence_root=root
            )

        self.assertTrue(
            evidence["workflow:wf-a:outcomes:2"]["_source_integrity_verified"]
        )

    def test_registry_owner_metadata_must_match_hashed_artifact(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            artifact = root / "artifacts" / "stockout-evidence.json"
            artifact.parent.mkdir(parents=True)
            artifact.write_text(
                json.dumps(completed_payload(), ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            digest = hashlib.sha256(artifact.read_bytes()).hexdigest()
            registry = root / "commercial_claim_evidence.json"
            registry.write_text(
                json.dumps(
                    {
                        "schema_version": "paper2skills.commercial-claim-evidence.v2",
                        "claims": {
                            "workflow:wf-a:outcomes:2": {
                                "sample": "单一历史批次汇总",
                                "baseline": "同期匹配对照组",
                                "time_window": "2026-02-16/2026-06-21",
                                "currency": "not_applicable",
                                "method": "matched control pre/post",
                                "evidence_source": "artifacts/stockout-evidence.json#outcomes",
                                "owner_role": "business_owner",
                                "owner_approved_at": "2026-08-21T10:00:00+08:00",
                                "owner_approval_reference": "different-approval-reference",
                                "sanitized_no_secrets_no_customer_pii": True,
                                "evidence_grade": "L4-authorized-live",
                                "evidence_sha256": digest,
                            }
                        },
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(
                ValueError, "stockout L4 owner metadata mismatch"
            ):
                self.build_playbook.load_commercial_evidence_registry(
                    registry, evidence_root=root
                )

    def test_validation_does_not_mutate_the_supplied_payload(self) -> None:
        payload = completed_payload()
        before = copy.deepcopy(payload)

        self.validator.validate_stockout_evidence(payload, mode="evidence")

        self.assertEqual(payload, before)


if __name__ == "__main__":
    unittest.main()
