import importlib.util
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import unittest
from unittest import mock

from fastapi.testclient import TestClient


SERVICE_ROOT = Path(__file__).resolve().parents[1]
os.environ["P2S_CAPABILITY_TRUTH_PATH"] = str(SERVICE_ROOT / "capabilities.json")
os.environ["P2S_IDENTITY_MODE"] = "visitor_only"
sys.path.insert(0, str(SERVICE_ROOT))

SPEC = importlib.util.spec_from_file_location("p2s_service_app_capability_test", SERVICE_ROOT / "app.py")
assert SPEC and SPEC.loader
APP_MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(APP_MODULE)
CLIENT = TestClient(APP_MODULE.app)

TRUTH = json.loads((SERVICE_ROOT / "capabilities.json").read_text(encoding="utf-8"))
RETIRED_ROUTE_PREFIXES = (
    "/api/diagnosis",
    "/api/chat",
    "/api/agent",
    "/api/reports",
    "/api/privacy",
    "/api/feishu",
    "/api/v1/",
    "/api/daily-inspect",
    "/auth/",
)


def _route_table() -> list[str]:
    source = (SERVICE_ROOT / "app.py").read_text(encoding="utf-8")
    return re.findall(r'@app\.(?:get|post|delete|put)\("([^"]+)"\)', source)


class CapabilityTruthTests(unittest.TestCase):
    def test_truth_source_has_only_supported_statuses_and_known_roles(self):
        self.assertEqual(TRUTH["default_role"], "visitor")
        known_roles = set(TRUTH["roles"])
        self.assertEqual(known_roles, {"visitor", "feishu_user", "enterprise_pilot"})
        for capability_id, item in TRUTH["capabilities"].items():
            with self.subTest(capability_id=capability_id):
                self.assertIn(item["status"], {"available", "pilot_only", "unavailable"})
                self.assertTrue(set(item["allowed_roles"]) <= known_roles)
                for field in ("label", "surface", "route", "method", "required_auth", "data_boundary", "reason"):
                    self.assertTrue(str(item.get(field, "")).strip(), f"missing {field}")

    def test_visitor_sees_only_declared_public_surfaces(self):
        data = CLIENT.get("/api/capabilities").json()
        self.assertEqual(data["current_role"], "visitor")
        self.assertFalse(data["authenticated"])
        caps = data["capabilities"]
        self.assertEqual(
            sorted(k for k, v in caps.items() if v["action_enabled"]),
            ["agent_catalog", "public_knowledge"],
        )
        self.assertFalse(caps["mas_execution"]["action_enabled"])
        self.assertEqual(caps["mas_execution"]["effective_status"], "unavailable")

    def test_no_capability_declares_a_route_that_does_not_exist(self):
        """Every declared route must be a live API path or a built site page."""
        served = {re.sub(r"\{[^}]+\}", "", path) for path in _route_table()}
        site_root = SERVICE_ROOT.parent / "playbook"
        for capability_id, item in TRUTH["capabilities"].items():
            route = item["route"]
            with self.subTest(capability_id=capability_id):
                if route == "static":
                    continue
                if route.endswith(".html"):
                    if not site_root.exists():
                        continue
                    self.assertTrue(
                        (site_root / route.lstrip("/")).exists(),
                        f"{capability_id} points at missing site page {route}",
                    )
                    continue
                self.assertTrue(
                    any(route == served_path or route.startswith(served_path) for served_path in served),
                    f"{capability_id} points at unimplemented route {route}",
                )

    def test_commercial_interfaces_are_absent_from_routes_and_truth(self):
        for path in _route_table():
            with self.subTest(route=path):
                self.assertFalse(path.startswith(RETIRED_ROUTE_PREFIXES), path)
        for capability_id, item in TRUTH["capabilities"].items():
            with self.subTest(capability_id=capability_id):
                self.assertFalse(item["route"].startswith(RETIRED_ROUTE_PREFIXES), item["route"])

    def test_unknown_identity_mode_falls_back_to_visitor_only(self):
        with mock.patch.dict(os.environ, {"P2S_IDENTITY_MODE": "feishu_oauth"}):
            self.assertEqual(APP_MODULE.identity_mode(), "visitor_only")
            data = CLIENT.get("/api/capabilities").json()
            self.assertEqual(data["identity_mode"], "visitor_only")
            self.assertEqual(data["identity_contract"], "portal_visitor_fail_closed")

    def test_portal_mode_without_assertion_header_stays_visitor(self):
        for mode, contract in (
            ("portal_assertion_v1", "portal_assertion_v1_local_candidate"),
            ("portal_assertion_v2", "portal_assertion_v2_isolated_candidate"),
        ):
            with self.subTest(identity_mode=mode):
                with mock.patch.dict(os.environ, {"P2S_IDENTITY_MODE": mode}):
                    data = CLIENT.get("/api/capabilities").json()
                    self.assertEqual(data["identity_mode"], mode)
                    self.assertEqual(data["identity_contract"], contract)
                    self.assertEqual(data["current_role"], "visitor")
                    self.assertFalse(data["authenticated"])

    def test_invalid_capability_truth_fails_closed(self):
        broken = Path(tempfile.mkstemp(suffix=".json")[1])
        try:
            broken.write_text(json.dumps({"roles": {}, "capabilities": {}}), encoding="utf-8")
            with mock.patch.object(APP_MODULE, "CAPABILITY_TRUTH_PATH", broken):
                self.assertEqual(CLIENT.get("/api/capabilities").status_code, 503)
        finally:
            broken.unlink(missing_ok=True)

    def test_missing_capability_truth_file_fails_closed(self):
        with mock.patch.object(
            APP_MODULE, "CAPABILITY_TRUTH_PATH", SERVICE_ROOT / "no-such-capabilities.json"
        ):
            self.assertEqual(CLIENT.get("/api/capabilities").status_code, 503)
            self.assertFalse(APP_MODULE._runtime_capability_enabled("public_knowledge"))

    def test_status_mutation_is_rejected_before_use(self):
        payload = json.loads(json.dumps(TRUTH))
        payload["capabilities"]["public_knowledge"]["status"] = "beta"
        scratch = Path(tempfile.mkstemp(suffix=".json")[1])
        try:
            scratch.write_text(json.dumps(payload), encoding="utf-8")
            with mock.patch.object(APP_MODULE, "CAPABILITY_TRUTH_PATH", scratch):
                with self.assertRaises(RuntimeError):
                    APP_MODULE._load_capability_truth()
        finally:
            scratch.unlink(missing_ok=True)

    def test_mas_surface_is_fail_closed_without_constructing_the_runtime(self):
        with mock.patch.object(
            APP_MODULE, "_get_mas", side_effect=AssertionError("mas runtime must not load")
        ):
            responses = {
                "run": CLIENT.post("/api/mas/run", json={"workflow_type": "wf-x"}),
                "status": CLIENT.get("/api/mas/run/wf-x-1"),
                "approve": CLIENT.post("/api/mas/approve/wf-x-1", json={"note": ""}),
                "reject": CLIENT.post("/api/mas/reject/wf-x-1", json={"note": ""}),
                "workflows": CLIENT.get("/api/mas/workflows"),
            }
        for name, response in responses.items():
            with self.subTest(endpoint=name):
                self.assertEqual(response.status_code, 503)
                self.assertEqual(response.json()["capability_id"], "mas_execution")
                self.assertEqual(response.json()["capabilities_url"], "/agents.html")

    def test_health_probe_does_not_depend_on_truth_or_runtime(self):
        with mock.patch.object(
            APP_MODULE, "_load_capability_truth", side_effect=RuntimeError("boom")
        ):
            response = CLIENT.get("/healthz")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["identity_mode"], "visitor_only")
        self.assertNotIn("DEEPSEEK", json.dumps(response.json()))

    def test_site_shipped_truth_matches_service_truth(self):
        site_truth = (
            SERVICE_ROOT.parent / "playbook" / "assets" / "capabilities.json"
        )
        if not site_truth.exists():
            self.skipTest("site build output not present")
        self.assertEqual(
            json.loads(site_truth.read_text(encoding="utf-8")),
            TRUTH,
        )


if __name__ == "__main__":
    unittest.main()
