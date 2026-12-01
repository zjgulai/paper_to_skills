import importlib.util
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import requests
from fastapi.testclient import TestClient


SERVICE_ROOT = Path(__file__).resolve().parents[1]
TEST_STATE = tempfile.TemporaryDirectory(prefix="p2s-diagnosis-contract-")
os.environ["P2S_DB_PATH"] = str(Path(TEST_STATE.name) / "contract.db")
sys.path.insert(0, str(SERVICE_ROOT))

SPEC = importlib.util.spec_from_file_location("p2s_service_app_contract_test", SERVICE_ROOT / "app.py")
assert SPEC and SPEC.loader
APP_MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(APP_MODULE)
CLIENT = TestClient(APP_MODULE.app)


def preview_payload() -> dict:
    return {
        "problem": "最近四周 Amazon 广告 ACoS 持续升高，同时商品页转化率下降",
        "time_window": {
            "start_at": None,
            "end_at": None,
            "timezone": "Asia/Shanghai",
        },
        "platforms": ["amazon", "tiktok"],
        "metrics": [],
        "sku_scope": {"mode": "not_provided", "sku_ids": [], "category": ""},
        "currency": None,
        "data_authorization": {
            "mode": "preview",
            "source_ids": [],
            "consent_confirmed": False,
            "retention_days": 0,
        },
        "sources": [],
        "analysis_mode": "preview",
    }


def complete_payload() -> dict:
    return {
        "problem": "最近四周 Amazon 广告 ACoS 持续升高，同时商品页转化率下降",
        "time_window": {
            "start_at": "2026-07-01T00:00:00+08:00",
            "end_at": "2026-07-31T23:59:59+08:00",
            "timezone": "Asia/Shanghai",
        },
        "platforms": ["amazon"],
        "metrics": [
            {
                "metric_id": "acos",
                "name": "ACoS",
                "value": 42.3,
                "unit": "%",
                "source_ids": ["src-amazon-ads"],
            }
        ],
        "sku_scope": {"mode": "list", "sku_ids": ["SKU-001"], "category": ""},
        "currency": "USD",
        "data_authorization": {
            "mode": "local_only",
            "source_ids": ["src-amazon-ads"],
            "consent_confirmed": True,
            "retention_days": 0,
        },
        "sources": [
            {
                "source_id": "src-amazon-ads",
                "source_type": "platform_export",
                "title": "Amazon Ads 2026-07 export",
                "collected_at": "2026-08-01T09:00:00+08:00",
                "calculation_version": "amazon-export-v1",
                "applicable_boundary": "仅覆盖 SKU-001 在 2026-07 的广告活动。",
                "claim_key": "acos",
                "claim_value": 42.3,
            }
        ],
        "analysis_mode": "preview",
    }


class DiagnosisContractTests(unittest.TestCase):
    def test_preview_missing_data_never_fabricates_root_cause(self):
        response = CLIENT.post("/api/diagnosis", json=preview_payload())

        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["status"], "needs_data")
        self.assertEqual(data["confidence_basis"]["level"], "unconfirmed")
        self.assertIn("无法确认", data["summary"])
        self.assertEqual(data["human_review"]["status"], "not_started")
        missing_fields = {item["field"] for item in data["missing_data"]}
        self.assertTrue({"time_window", "metrics", "sku_scope", "currency"} <= missing_fields)

    def test_every_statement_resolves_to_source_registry(self):
        response = CLIENT.post("/api/diagnosis", json=complete_payload())

        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["status"], "review_required")
        registered = {item["source_id"] for item in data["sources"]}
        statements = data["facts"] + data["external_evidence"] + data["model_inferences"]
        self.assertGreater(len(statements), 0)
        for statement in statements:
            self.assertTrue(statement["source_ids"])
            self.assertTrue(set(statement["source_ids"]) <= registered)
            self.assertTrue(statement["calculation_version"])
            self.assertTrue(statement["applicable_boundary"])

    def test_conflicting_sources_degrade_to_unable_to_confirm(self):
        payload = complete_payload()
        payload["sources"].append(
            {
                "source_id": "src-amazon-ads-reexport",
                "source_type": "platform_export",
                "title": "Amazon Ads corrected export",
                "collected_at": "2026-08-01T10:00:00+08:00",
                "calculation_version": "amazon-export-v2",
                "applicable_boundary": "同一 SKU 与时间窗，待核对导出口径。",
                "claim_key": "acos",
                "claim_value": 35.1,
            }
        )
        payload["data_authorization"]["source_ids"].append("src-amazon-ads-reexport")

        response = CLIENT.post("/api/diagnosis", json=payload)

        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["status"], "unable_to_confirm")
        self.assertIn("source_conflict", data["degradation_reasons"])
        self.assertIn("无法确认", data["summary"])

    def test_mixed_offset_time_window_is_normalized_without_server_error(self):
        payload = complete_payload()
        payload["time_window"]["start_at"] = "2026-07-01T00:00:00"
        client = TestClient(APP_MODULE.app, raise_server_exceptions=False)

        response = client.post("/api/diagnosis", json=payload)

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "review_required")

    def test_naive_time_uses_declared_timezone_for_ordering(self):
        payload = complete_payload()
        payload["time_window"] = {
            "start_at": "2026-07-01T00:00:00",
            "end_at": "2026-06-30T17:00:00Z",
            "timezone": "Asia/Shanghai",
        }

        response = CLIENT.post("/api/diagnosis", json=payload)

        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["status"], "review_required")
        self.assertNotIn("time_window", {item["field"] for item in data["missing_data"]})

    def test_unknown_declared_timezone_is_rejected(self):
        payload = complete_payload()
        payload["time_window"]["timezone"] = "Mars/Olympus"

        response = CLIENT.post("/api/diagnosis", json=payload)

        self.assertEqual(response.status_code, 422)

    def test_non_unique_naive_dst_times_require_explicit_offset(self):
        cases = {
            "ambiguous_fall_back": ("2026-11-01T01:30:00", "2026-11-01T08:00:00Z"),
            "nonexistent_spring_forward": ("2026-03-08T02:30:00", "2026-03-08T08:00:00Z"),
        }
        for label, (start_at, end_at) in cases.items():
            with self.subTest(label=label):
                payload = complete_payload()
                payload["time_window"] = {
                    "start_at": start_at,
                    "end_at": end_at,
                    "timezone": "America/New_York",
                }

                response = CLIENT.post("/api/diagnosis", json=payload)

                self.assertEqual(response.status_code, 422)

    def test_timeout_is_structured_unable_to_confirm(self):
        with mock.patch.object(
            APP_MODULE,
            "execute_diagnosis",
            side_effect=requests.exceptions.Timeout("injected timeout"),
        ):
            response = CLIENT.post("/api/diagnosis", json=complete_payload())

        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["status"], "unable_to_confirm")
        self.assertEqual(data["degradation_reasons"], ["analysis_timeout"])
        self.assertNotIn("injected timeout", response.text)

    def test_model_failure_is_structured_and_does_not_leak_error(self):
        with mock.patch.object(
            APP_MODULE,
            "execute_diagnosis",
            side_effect=RuntimeError("provider-secret-detail"),
        ):
            response = CLIENT.post("/api/diagnosis", json=complete_payload())

        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["status"], "unable_to_confirm")
        self.assertEqual(data["degradation_reasons"], ["model_failure"])
        self.assertNotIn("provider-secret-detail", response.text)

    def test_unapproved_business_source_is_rejected_before_analysis(self):
        payload = complete_payload()
        payload["data_authorization"]["consent_confirmed"] = False
        with mock.patch.object(APP_MODULE, "execute_diagnosis") as execute:
            response = CLIENT.post("/api/diagnosis", json=payload)

        self.assertEqual(response.status_code, 403)
        self.assertEqual(response.json()["error"], "data_authorization_required")
        execute.assert_not_called()

    def test_boundary_confirmation_is_persisted_as_boundary_only(self):
        created = CLIENT.post("/api/diagnosis", json=preview_payload()).json()

        response = CLIENT.post(
            f"/api/diagnosis/{created['diagnosis_id']}/confirm",
            json={"boundary_accepted": True, "reviewer_role": "anonymous_preview"},
        )

        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["human_review"]["status"], "boundary_confirmed")
        self.assertIn("不等同于结论获批", data["message"])

    def test_invalid_request_is_rejected_by_schema(self):
        payload = preview_payload()
        payload["problem"] = "太短"

        response = CLIENT.post("/api/diagnosis", json=payload)

        self.assertEqual(response.status_code, 422)


if __name__ == "__main__":
    unittest.main()
