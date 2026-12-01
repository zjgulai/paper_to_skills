import importlib.util
import json
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import time
import unittest
from unittest import mock

from fastapi.testclient import TestClient


SERVICE_ROOT = Path(__file__).resolve().parents[1]
TEST_STATE = tempfile.TemporaryDirectory(prefix="p2s-capability-truth-")
DB_PATH = Path(TEST_STATE.name) / "capabilities.db"
os.environ["P2S_DB_PATH"] = str(DB_PATH)
os.environ["P2S_CAPABILITY_TRUTH_PATH"] = str(SERVICE_ROOT / "capabilities.json")
os.environ["JWT_SECRET"] = "p0-6c-test-signing-key-not-for-production"
os.environ["P2S_IDENTITY_MODE"] = "visitor_only"
sys.path.insert(0, str(SERVICE_ROOT))

SPEC = importlib.util.spec_from_file_location("p2s_service_app_capability_test", SERVICE_ROOT / "app.py")
assert SPEC and SPEC.loader
APP_MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(APP_MODULE)
CLIENT = TestClient(APP_MODULE.app)

import feishu_oauth  # noqa: E402

GENERATOR_ROOT = SERVICE_ROOT.parent / "paper2skills-skills" / "playbook-generator" / "scripts"
AGENTS_SPEC = importlib.util.spec_from_file_location(
    "p2s_agents_data_capability_test",
    GENERATOR_ROOT / "config" / "agents_data.py",
)
assert AGENTS_SPEC and AGENTS_SPEC.loader
AGENTS_MODULE = importlib.util.module_from_spec(AGENTS_SPEC)
AGENTS_SPEC.loader.exec_module(AGENTS_MODULE)
AGENT_CATALOG = AGENTS_MODULE.AGENT_CATALOG


def auth_cookie(tier: str) -> dict[str, str]:
    token = feishu_oauth._jwt_encode(
        {
            "sub": f"user-{tier}",
            "name": f"Test {tier}",
            "tier": tier,
            "exp": int(time.time()) + 3600,
        }
    )
    return {"p2s_auth": token}


class CapabilityTruthTests(unittest.TestCase):
    def setUp(self):
        with sqlite3.connect(DB_PATH) as conn:
            if conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='session_usage'"
            ).fetchone():
                conn.execute("DELETE FROM session_usage")
            conn.commit()

    def test_truth_source_has_only_supported_statuses_and_known_roles(self):
        truth = json.loads((SERVICE_ROOT / "capabilities.json").read_text(encoding="utf-8"))
        roles = set(truth["roles"])
        self.assertEqual(roles, {"visitor", "feishu_user", "enterprise_pilot"})
        self.assertGreaterEqual(len(truth["capabilities"]), 8)
        for item in truth["capabilities"].values():
            self.assertIn(item["status"], {"available", "pilot_only", "unavailable"})
            self.assertTrue(set(item["allowed_roles"]) <= roles)

        catalog_label = truth["capabilities"]["agent_catalog"]["label"]
        self.assertIn(str(len(AGENT_CATALOG)), catalog_label)

    def test_visitor_sees_only_evidenced_public_actions(self):
        response = CLIENT.get("/api/capabilities")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["current_role"], "visitor")
        caps = data["capabilities"]
        self.assertTrue(caps["diagnosis_preview"]["action_enabled"])
        self.assertTrue(caps["agent_catalog"]["action_enabled"])
        self.assertFalse(caps["chat_analysis"]["action_enabled"])
        self.assertFalse(caps["agent_analysis"]["action_enabled"])
        self.assertFalse(caps["feishu_data_read"]["action_enabled"])
        self.assertFalse(caps["feishu_automation"]["action_enabled"])
        self.assertFalse(caps["feishu_event_ingest"]["action_enabled"])

    def test_feishu_login_does_not_imply_enterprise_capabilities(self):
        with mock.patch.dict(os.environ, {"P2S_IDENTITY_MODE": "feishu_oauth"}):
            with mock.patch.object(feishu_oauth, "FEISHU_APP_ID", "test-app"):
                with mock.patch.object(feishu_oauth, "FEISHU_APP_SECRET", "test-secret"):
                    with mock.patch.object(feishu_oauth, "_capability_enabled", return_value=True):
                        with TestClient(APP_MODULE.app) as client:
                            client.cookies.update(auth_cookie("free"))
                            response = client.get("/api/capabilities")
        data = response.json()
        self.assertEqual(data["current_role"], "feishu_user")
        self.assertTrue(data["authenticated"])
        self.assertFalse(data["capabilities"]["feishu_data_read"]["action_enabled"])
        self.assertFalse(data["capabilities"]["skill_api"]["action_enabled"])

    def test_enterprise_pilot_is_eligible_only_for_declared_pilot_capabilities(self):
        with mock.patch.dict(os.environ, {"P2S_IDENTITY_MODE": "feishu_oauth"}):
            with mock.patch.object(feishu_oauth, "FEISHU_APP_ID", "test-app"):
                with mock.patch.object(feishu_oauth, "FEISHU_APP_SECRET", "test-secret"):
                    with mock.patch.object(feishu_oauth, "_capability_enabled", return_value=True):
                        with TestClient(APP_MODULE.app) as client:
                            client.cookies.update(auth_cookie("enterprise"))
                            response = client.get("/api/capabilities")
        data = response.json()
        self.assertEqual(data["current_role"], "enterprise_pilot")
        self.assertTrue(data["capabilities"]["feishu_data_read"]["action_enabled"])
        self.assertTrue(data["capabilities"]["skill_api"]["action_enabled"])
        self.assertFalse(data["capabilities"]["chat_analysis"]["action_enabled"])
        self.assertFalse(data["capabilities"]["agent_analysis"]["action_enabled"])
        self.assertFalse(data["capabilities"]["mas_execution"]["action_enabled"])

    def test_default_portal_mode_ignores_even_a_valid_p2s_cookie(self):
        with TestClient(APP_MODULE.app) as client:
            client.cookies.update(auth_cookie("enterprise"))
            response = client.get("/api/capabilities")
        data = response.json()
        self.assertEqual(data["current_role"], "visitor")
        self.assertFalse(data["authenticated"])
        self.assertEqual(data["identity_mode"], "visitor_only")
        self.assertEqual(data["identity_contract"], "portal_visitor_fail_closed")
        self.assertFalse(data["capabilities"]["feishu_data_read"]["action_enabled"])

    def test_login_and_callback_fail_closed_without_identity_contract(self):
        with mock.patch.object(feishu_oauth.requests, "post") as oauth_post:
            login = CLIENT.get("/auth/login", follow_redirects=False)
            callback = CLIENT.get("/auth/callback?code=attacker&state=ignored", follow_redirects=False)
        self.assertEqual(login.status_code, 503)
        self.assertEqual(callback.status_code, 503)
        self.assertEqual(login.json()["capability_id"], "feishu_login")
        oauth_post.assert_not_called()

    def test_oauth_configuration_cannot_override_unavailable_truth(self):
        with mock.patch.dict(os.environ, {"P2S_IDENTITY_MODE": "feishu_oauth"}):
            with mock.patch.object(feishu_oauth, "FEISHU_APP_ID", "configured-app"):
                with mock.patch.object(feishu_oauth, "FEISHU_APP_SECRET", "configured-secret"):
                    with mock.patch.object(feishu_oauth.requests, "post") as oauth_post:
                        response = CLIENT.get("/auth/login", follow_redirects=False)
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["capability_id"], "feishu_login")
        oauth_post.assert_not_called()

    def test_unknown_identity_mode_falls_back_to_visitor_only(self):
        with mock.patch.dict(os.environ, {"P2S_IDENTITY_MODE": "unreviewed_portal_headers"}):
            with TestClient(APP_MODULE.app) as client:
                client.cookies.update(auth_cookie("enterprise"))
                response = client.get("/api/capabilities")
        data = response.json()
        self.assertEqual(data["current_role"], "visitor")
        self.assertEqual(data["identity_mode"], "visitor_only")
        self.assertFalse(data["authenticated"])

    def test_unavailable_model_routes_fail_closed_without_provider_call(self):
        with mock.patch.object(APP_MODULE.requests, "post") as provider_post:
            chat = CLIENT.post("/api/chat", json={"messages": [{"role": "user", "content": "test"}]})
            agent = CLIENT.post("/api/agent", json={"agent_id": "agent-listing-doctor"})
        self.assertEqual(chat.status_code, 503)
        self.assertEqual(agent.status_code, 503)
        self.assertEqual(chat.json()["error"], "capability_unavailable")
        self.assertEqual(agent.json()["error"], "capability_unavailable")
        provider_post.assert_not_called()

    def test_unavailable_agent_does_not_record_usage(self):
        payload = {
            "session_key": "capability-test-session-0001",
            "agent_id": "agent-listing-doctor",
            "inputs": {},
            "skip_limit_check": False,
        }
        response = CLIENT.post("/api/agent/record-usage", json=payload)
        self.assertEqual(response.status_code, 503)
        with sqlite3.connect(DB_PATH) as conn:
            count = conn.execute(
                "SELECT count(*) FROM session_usage"
            ).fetchone()[0] if conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='session_usage'"
            ).fetchone() else 0
        self.assertEqual(count, 0)

    def test_mas_surface_is_fail_closed_while_unavailable(self):
        with mock.patch.object(APP_MODULE, "_get_mas") as get_mas:
            response = CLIENT.post(
                "/api/mas/run",
                json={"workflow_type": "restock", "payload": {}, "operator_id": "test"},
            )
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["capability_id"], "mas_execution")
        get_mas.assert_not_called()

    def test_unverified_feishu_ingress_cannot_trigger_external_side_effects(self):
        with mock.patch.object(APP_MODULE.requests, "post") as external_post:
            callback = CLIENT.post(
                "/api/feishu-callback",
                json={"action": {"value": {"action": "deep_analyze", "inputs_str": "test"}}},
            )
            event = CLIENT.post(
                "/api/feishu-event",
                json={"event": {"message": {"message_type": "text", "content": "{}"}}},
            )
        self.assertEqual(callback.status_code, 503)
        self.assertEqual(event.status_code, 503)
        self.assertEqual(callback.json()["capability_id"], "feishu_automation")
        self.assertEqual(event.json()["capability_id"], "feishu_event_ingest")
        external_post.assert_not_called()

    def test_unavailable_report_sync_cannot_write_server_data(self):
        payload = {
            "session_key": "capability-test-session-0002",
            "agent_id": "agent-demo",
            "agent_name": "Demo",
            "inputs": {},
            "result": "example",
            "metadata": {},
            "remote_sync_consent": True,
        }
        with mock.patch.object(APP_MODULE, "_runtime_capability_enabled", return_value=False):
            response = CLIENT.post("/api/reports", json=payload)

        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["capability_id"], "server_report_sync")
        with sqlite3.connect(DB_PATH) as conn:
            count = conn.execute("SELECT count(*) FROM agent_reports").fetchone()[0]
        self.assertEqual(count, 0)

    def test_unavailable_skill_api_does_not_load_the_index(self):
        with mock.patch.object(APP_MODULE, "_runtime_capability_enabled", return_value=False):
            with mock.patch.object(APP_MODULE, "_check_api_key", return_value=False) as check_key:
                with mock.patch.object(APP_MODULE, "_load_skill_index") as load_index:
                    search = CLIENT.get("/api/v1/skills/search")
                    detail = CLIENT.get("/api/v1/skills/Skill-Demo")

        self.assertEqual(search.status_code, 503)
        self.assertEqual(detail.status_code, 503)
        self.assertEqual(search.json()["capability_id"], "skill_api")
        check_key.assert_not_called()
        load_index.assert_not_called()

    def test_unavailable_feishu_data_does_not_access_credentials_or_upstream(self):
        agent_id = next(iter(APP_MODULE.AGENT_FIELD_SCHEMA))
        with mock.patch.object(APP_MODULE, "_runtime_capability_enabled", return_value=False):
            with mock.patch.object(APP_MODULE, "_check_api_key", return_value=False) as check_key:
                with mock.patch.object(APP_MODULE, "_get_feishu_tenant_token") as get_token:
                    with mock.patch.object(APP_MODULE.requests, "get") as upstream_get:
                        response = CLIENT.get(
                            "/api/feishu-data",
                            params={
                                "app_token": "appDemo",
                                "table_id": "tblDemo",
                                "agent_id": agent_id,
                            },
                        )

        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["capability_id"], "feishu_data_read")
        check_key.assert_not_called()
        get_token.assert_not_called()
        upstream_get.assert_not_called()

    def test_feishu_path_ids_reject_non_segment_values_before_credentials(self):
        agent_id = next(iter(APP_MODULE.AGENT_FIELD_SCHEMA))
        for field in ("app_token", "table_id"):
            with self.subTest(field=field):
                params = {
                    "app_token": "appDemo",
                    "table_id": "tblDemo",
                    "agent_id": agent_id,
                }
                params[field] = "../contact/v3/users?attacker="
                upstream = mock.Mock(status_code=200)
                upstream.json.return_value = {"data": {"items": []}}
                with mock.patch.object(APP_MODULE, "_runtime_capability_enabled", return_value=True):
                    with mock.patch.object(APP_MODULE, "_check_api_key", return_value=True):
                        with mock.patch.object(APP_MODULE, "_get_feishu_tenant_token") as get_token:
                            with mock.patch.object(
                                APP_MODULE.requests, "get", return_value=upstream
                            ) as upstream_get:
                                response = CLIENT.get("/api/feishu-data", params=params)

                self.assertEqual(response.status_code, 422)
                get_token.assert_not_called()
                upstream_get.assert_not_called()

    def test_api_key_requires_exact_server_configuration(self):
        candidate = "p2s_arbitrary_shape_only_key"
        with mock.patch.dict(
            os.environ,
            {"P2S_API_KEY": "", "P2S_API_KEYS": ""},
        ):
            self.assertFalse(APP_MODULE._check_api_key(f"Bearer {candidate}"))
        with mock.patch.dict(
            os.environ,
            {"P2S_API_KEY": candidate, "P2S_API_KEYS": ""},
        ):
            self.assertTrue(APP_MODULE._check_api_key(f"Bearer {candidate}"))
            self.assertFalse(APP_MODULE._check_api_key("Bearer p2s_wrong_key"))

    def test_daily_inspection_fails_closed_when_secret_is_unconfigured(self):
        with mock.patch.dict(os.environ, {"P2S_INSPECT_SECRET": ""}):
            response = CLIENT.post(
                "/api/daily-inspect",
                json={"secret": "", "skus": []},
            )
        self.assertEqual(response.status_code, 401)
        self.assertEqual(response.json()["error"], "unauthorized")


if __name__ == "__main__":
    unittest.main()
