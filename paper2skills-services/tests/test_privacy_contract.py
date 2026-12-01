from datetime import datetime, timedelta, timezone
import importlib.util
import json
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
from unittest import mock

from fastapi.testclient import TestClient


SERVICE_ROOT = Path(__file__).resolve().parents[1]
TEST_STATE = tempfile.TemporaryDirectory(prefix="p2s-privacy-contract-")
DB_PATH = Path(TEST_STATE.name) / "privacy.db"
os.environ["P2S_DB_PATH"] = str(DB_PATH)
os.environ["P2S_RETENTION_MUTATION_ENABLED"] = "1"
sys.path.insert(0, str(SERVICE_ROOT))

SPEC = importlib.util.spec_from_file_location("p2s_service_app_privacy_test", SERVICE_ROOT / "app.py")
APP_MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(APP_MODULE)
CLIENT = TestClient(APP_MODULE.app)


SESSION_KEY = "privacy-session-key-000001"


def report_payload(consent: bool) -> dict:
    return {
        "session_key": SESSION_KEY,
        "agent_id": "agent-demo",
        "agent_name": "Demo",
        "inputs": {"metric": "example"},
        "result": "示例结果",
        "metadata": {},
        "remote_sync_consent": consent,
    }


class PrivacyContractTests(unittest.TestCase):
    def setUp(self):
        with sqlite3.connect(DB_PATH) as conn:
            conn.execute("DELETE FROM agent_reports")
            conn.execute("DELETE FROM diagnosis_runs")
            conn.execute("DELETE FROM users")
            if conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='session_usage'"
            ).fetchone():
                conn.execute("DELETE FROM session_usage")
            conn.commit()

    def test_status_discloses_defaults_and_retention(self):
        response = CLIENT.get("/api/privacy/status")

        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["report_storage_default"], "browser_only")
        self.assertEqual(data["analytics_default"], "disabled_until_consent")
        self.assertEqual(data["report_server_retention_days"], 30)
        self.assertTrue(data["retention_mutation_enabled"])
        self.assertFalse(data["diagnosis_problem_persisted"])

    def test_retention_mutation_fails_closed_when_not_explicitly_enabled(self):
        expired = (datetime.now(timezone.utc) - timedelta(days=31)).isoformat()
        with sqlite3.connect(DB_PATH) as conn:
            conn.execute(
                "INSERT INTO agent_reports VALUES (?,?,?,?,?,?,?,?)",
                ("guarded-report", SESSION_KEY, "agent", "Agent", "{}", "old", expired, "{}"),
            )
            conn.commit()

        with mock.patch.object(APP_MODULE, "RETENTION_MUTATION_ENABLED", False):
            result = APP_MODULE._purge_expired_records()

        with sqlite3.connect(DB_PATH) as conn:
            count = conn.execute(
                "SELECT count(*) FROM agent_reports WHERE id='guarded-report'"
            ).fetchone()[0]
        self.assertEqual(result, {"reports": 0, "diagnoses": 0, "usage": 0})
        self.assertEqual(count, 1)

    def test_report_remote_sync_requires_explicit_consent(self):
        response = CLIENT.post("/api/reports", json=report_payload(False))

        self.assertEqual(response.status_code, 403)
        self.assertEqual(response.json()["error"], "remote_sync_consent_required")
        with sqlite3.connect(DB_PATH) as conn:
            count = conn.execute("SELECT count(*) FROM agent_reports").fetchone()[0]
        self.assertEqual(count, 0)

    def test_server_export_and_delete_are_session_scoped(self):
        created = CLIENT.post("/api/reports", json=report_payload(True))
        self.assertEqual(created.status_code, 200)

        exported = CLIENT.get("/api/privacy/export", params={"session_key": SESSION_KEY})
        self.assertEqual(exported.status_code, 200)
        reports = exported.json()["server_reports"]
        self.assertEqual(len(reports), 1)
        self.assertEqual(reports[0]["inputs"], {"metric": "example"})

        deleted = CLIENT.request(
            "DELETE",
            "/api/privacy/data",
            json={"session_key": SESSION_KEY, "confirm_delete": True},
        )
        self.assertEqual(deleted.status_code, 200)
        self.assertEqual(deleted.json()["deleted"]["server_reports"], 1)
        self.assertEqual(
            CLIENT.get("/api/privacy/export", params={"session_key": SESSION_KEY}).json()["server_reports"],
            [],
        )

    def test_expired_report_and_diagnosis_metadata_are_purged(self):
        expired = (datetime.now(timezone.utc) - timedelta(days=31)).isoformat()
        with sqlite3.connect(DB_PATH) as conn:
            conn.execute(
                "INSERT INTO agent_reports VALUES (?,?,?,?,?,?,?,?)",
                ("old-report", SESSION_KEY, "agent", "Agent", "{}", "old", expired, "{}"),
            )
            conn.execute(
                "INSERT INTO diagnosis_runs VALUES (?,?,?,?,?,?)",
                ("old-diagnosis", "needs_data", "v1", expired, None, None),
            )
            conn.commit()

        CLIENT.get("/api/privacy/export", params={"session_key": SESSION_KEY})

        with sqlite3.connect(DB_PATH) as conn:
            report_count = conn.execute("SELECT count(*) FROM agent_reports").fetchone()[0]
            diagnosis_count = conn.execute("SELECT count(*) FROM diagnosis_runs").fetchone()[0]
        self.assertEqual((report_count, diagnosis_count), (0, 0))

    def test_single_report_delete_requires_matching_session(self):
        report_id = CLIENT.post("/api/reports", json=report_payload(True)).json()["id"]

        wrong = CLIENT.delete(
            f"/api/reports/{report_id}",
            params={"session_key": "different-session-key-00002"},
        )
        right = CLIENT.delete(
            f"/api/reports/{report_id}",
            params={"session_key": SESSION_KEY},
        )

        self.assertEqual(wrong.status_code, 404)
        self.assertEqual(right.status_code, 200)


if __name__ == "__main__":
    unittest.main()
