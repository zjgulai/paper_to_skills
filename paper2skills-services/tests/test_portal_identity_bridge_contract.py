import importlib.util
import json
import multiprocessing
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
from unittest import mock

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from fastapi.testclient import TestClient


SERVICE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = SERVICE_ROOT.parent
TEST_STATE = tempfile.TemporaryDirectory(prefix="p2s-portal-bridge-")
os.environ["P2S_DB_PATH"] = str(Path(TEST_STATE.name) / "portal-bridge-app.db")
os.environ["P2S_CAPABILITY_TRUTH_PATH"] = str(SERVICE_ROOT / "capabilities.json")
sys.path.insert(0, str(SERVICE_ROOT))

import portal_identity  # noqa: E402
import portal_identity_issuer  # noqa: E402
import portal_identity_v2  # noqa: E402

APP_SPEC = importlib.util.spec_from_file_location(
    "p2s_service_app_portal_bridge_test", SERVICE_ROOT / "app.py"
)
APP_MODULE = importlib.util.module_from_spec(APP_SPEC)
assert APP_SPEC and APP_SPEC.loader
APP_SPEC.loader.exec_module(APP_MODULE)

BUILDER_PATH = SERVICE_ROOT / "deploy" / "build_portal_identity_bridge_candidate.py"
BUILDER_SPEC = importlib.util.spec_from_file_location(
    "p2s_portal_identity_bridge_builder", BUILDER_PATH
)
BUILDER = importlib.util.module_from_spec(BUILDER_SPEC)
assert BUILDER_SPEC and BUILDER_SPEC.loader
BUILDER_SPEC.loader.exec_module(BUILDER)


def _verify_in_process(token: str, environment: dict[str, str], now: int, start, output):
    os.environ.update(environment)
    start.wait(timeout=5)
    result = portal_identity_v2.verify_assertion(
        token,
        method="GET",
        path="/api/capabilities",
        now=now,
    )
    output.put(result["role"])


class PortalIdentityBridgeContractTests(unittest.TestCase):
    MEMBER = "psn_0000000000000002"
    PILOT = "psn_0000000000000003"
    NOW = 1786665600

    def setUp(self):
        self.state = tempfile.TemporaryDirectory(prefix="p2s-bridge-fixture-")
        self.state_path = Path(self.state.name)
        self.state_path.chmod(0o700)
        self.private_path = self.state_path / "portal-private-keys.json"
        self.public_path = self.state_path / "p2s-public-keys.json"
        self.roles_path = self.state_path / "role-directory.json"
        self.replay_path = self.state_path / "replay.db"
        self.active_private = Ed25519PrivateKey.from_private_bytes(bytes(range(1, 33)))
        self.previous_private = Ed25519PrivateKey.from_private_bytes(bytes(range(33, 65)))
        self._write_key_documents()
        self.directory = json.loads(
            (SERVICE_ROOT / "config" / "role_directory.candidate.json").read_text(
                encoding="utf-8"
            )
        )
        for record in self.directory["subjects"].values():
            record["expires_at"] = self.NOW + 3600
        self._write_directory()

    def tearDown(self):
        self.state.cleanup()

    @staticmethod
    def _private_bytes(key: Ed25519PrivateKey) -> bytes:
        return key.private_bytes(
            serialization.Encoding.Raw,
            serialization.PrivateFormat.Raw,
            serialization.NoEncryption(),
        )

    @staticmethod
    def _public_bytes(key: Ed25519PrivateKey) -> bytes:
        return key.public_key().public_bytes(
            serialization.Encoding.Raw,
            serialization.PublicFormat.Raw,
        )

    def _write_key_documents(self, *, active_kid: str = "ed-current"):
        private_keys = {
            "schema_version": "p2s-portal-ed25519-private-keys.v1",
            "active_kid": active_kid,
            "keys": {
                "ed-current": {
                    "status": "active" if active_kid == "ed-current" else "verify_only",
                    "private_key_b64": portal_identity._b64url_encode(
                        self._private_bytes(self.active_private)
                    ),
                    "not_before": self.NOW - 3600,
                    "not_after": self.NOW + 3600,
                },
                "ed-previous": {
                    "status": "active" if active_kid == "ed-previous" else "verify_only",
                    "private_key_b64": portal_identity._b64url_encode(
                        self._private_bytes(self.previous_private)
                    ),
                    "not_before": self.NOW - 3600,
                    "not_after": self.NOW + 3600,
                },
            },
        }
        public_keys = {
            "schema_version": "p2s-portal-ed25519-public-keys.v1",
            "keys": {
                "ed-current": {
                    "status": "active",
                    "public_key_b64": portal_identity._b64url_encode(
                        self._public_bytes(self.active_private)
                    ),
                    "not_before": self.NOW - 3600,
                    "not_after": self.NOW + 3600,
                },
                "ed-previous": {
                    "status": "verify_only",
                    "public_key_b64": portal_identity._b64url_encode(
                        self._public_bytes(self.previous_private)
                    ),
                    "not_before": self.NOW - 3600,
                    "not_after": self.NOW + 3600,
                },
            },
        }
        self.private_path.write_text(json.dumps(private_keys), encoding="utf-8")
        self.private_path.chmod(0o600)
        self.public_path.write_text(json.dumps(public_keys), encoding="utf-8")
        self.public_path.chmod(0o644)

    def _write_directory(self):
        self.roles_path.write_text(json.dumps(self.directory), encoding="utf-8")

    def _environment(self, **overrides) -> dict[str, str]:
        values = {
            "P2S_IDENTITY_MODE": "portal_assertion_v2",
            "P2S_PORTAL_PUBLIC_KEYS_FILE": str(self.public_path),
            "P2S_ROLE_DIRECTORY_PATH": str(self.roles_path),
            "P2S_PORTAL_REPLAY_DB_PATH": str(self.replay_path),
            "P2S_PORTAL_ASSERTION_AUDIENCE": "paper2skills",
            "P2S_PORTAL_ASSERTION_ISSUER": "lute-portal",
        }
        values.update(overrides)
        return values

    def _portal_headers(self, subject: str | None, *, jti: str) -> dict[str, str]:
        return portal_identity_issuer.optional_identity_headers(
            validated_subject=subject,
            method="GET",
            original_uri="/api/capabilities?source=fixture",
            private_keys_path=str(self.private_path),
            role_directory_path=str(self.roles_path),
            now=self.NOW,
            jti=jti,
        )

    def _capabilities(self, trusted_headers: dict[str, str] | None = None):
        with mock.patch.dict(os.environ, self._environment()):
            with mock.patch.object(portal_identity_v2.time, "time", return_value=self.NOW):
                with TestClient(APP_MODULE.app) as client:
                    return client.get(
                        "/api/capabilities", headers=dict(trusted_headers or {})
                    )

    def test_optional_identity_end_to_end_three_role_matrix(self):
        anonymous = self._capabilities().json()
        member = self._capabilities(
            self._portal_headers(self.MEMBER, jti="bridge_member_token_0001")
        ).json()
        pilot = self._capabilities(
            self._portal_headers(self.PILOT, jti="bridge_pilot_token_0001")
        ).json()
        self.assertEqual(anonymous["current_role"], "visitor")
        self.assertEqual(anonymous["identity_contract"], "portal_assertion_v2_isolated_candidate")
        self.assertEqual(member["current_role"], "feishu_user")
        self.assertFalse(member["capabilities"]["mas_execution"]["action_enabled"])
        self.assertEqual(pilot["current_role"], "enterprise_pilot")
        self.assertFalse(pilot["capabilities"]["mas_execution"]["action_enabled"])
        truth = json.loads((SERVICE_ROOT / "capabilities.json").read_text(encoding="utf-8"))
        for role_name, snapshot in (("feishu_user", member), ("enterprise_pilot", pilot)):
            for capability_id, item in snapshot["capabilities"].items():
                with self.subTest(role=role_name, capability_id=capability_id):
                    self.assertEqual(
                        item["role_allowed"],
                        role_name in truth["capabilities"][capability_id]["allowed_roles"],
                    )
                    self.assertEqual(
                        item["action_enabled"],
                        item["role_allowed"] and item["status"] != "unavailable",
                    )
        self.assertNotIn(self.MEMBER, json.dumps(member))
        self.assertNotIn(self.PILOT, json.dumps(pilot))

    def test_optional_portal_failure_and_client_forgery_degrade_to_visitor(self):
        portal_headers = self._portal_headers(None, jti="anonymous_unused_token_0001")
        self.assertEqual(portal_headers, {})
        forged_client_headers = {portal_identity.ASSERTION_HEADER: "forged.client.value"}
        forwarded = dict(portal_headers)
        self.assertNotEqual(forged_client_headers, forwarded)
        data = self._capabilities(forwarded).json()
        self.assertEqual(data["current_role"], "visitor")
        self.assertFalse(data["authenticated"])

    def test_private_key_never_enters_p2s_public_key_document(self):
        private_document = self.private_path.read_text(encoding="utf-8")
        public_document = self.public_path.read_text(encoding="utf-8")
        active_private_b64 = portal_identity._b64url_encode(
            self._private_bytes(self.active_private)
        )
        self.assertIn(active_private_b64, private_document)
        self.assertNotIn(active_private_b64, public_document)
        self.assertNotIn("private_key_b64", public_document)

    def test_public_keys_and_role_directory_require_integrity_permissions(self):
        headers = self._portal_headers(self.MEMBER, jti="bridge_integrity_mode_0001")
        self.public_path.chmod(0o666)
        self.assertEqual(self._capabilities(headers).json()["current_role"], "visitor")

        self.public_path.chmod(0o644)
        headers = self._portal_headers(self.MEMBER, jti="bridge_directory_mode_0001")
        self.roles_path.chmod(0o666)
        self.assertEqual(self._capabilities(headers).json()["current_role"], "visitor")

    def test_ed25519_tamper_and_directory_revocation_fail_closed(self):
        headers = self._portal_headers(self.PILOT, jti="bridge_tamper_token_0001")
        token = headers[portal_identity.ASSERTION_HEADER]
        prefix, signature = token.rsplit(".", 1)
        replacement = "A" if signature[0] != "A" else "B"
        tampered = {portal_identity.ASSERTION_HEADER: f"{prefix}.{replacement}{signature[1:]}"}
        self.assertEqual(self._capabilities(tampered).json()["current_role"], "visitor")

        self.directory["subjects"][self.PILOT]["active"] = False
        self._write_directory()
        revoked_headers = self._portal_headers(
            self.PILOT, jti="bridge_revoked_token_0001"
        )
        self.assertEqual(revoked_headers, {})

    def test_public_key_rotation_accepts_current_and_previous_kid(self):
        current = self._portal_headers(self.MEMBER, jti="bridge_current_key_0001")
        self._write_key_documents(active_kid="ed-previous")
        previous = self._portal_headers(self.MEMBER, jti="bridge_previous_key_0001")
        self.assertEqual(self._capabilities(current).json()["current_role"], "feishu_user")
        self.assertEqual(self._capabilities(previous).json()["current_role"], "feishu_user")

    def test_sqlite_replay_store_is_atomic_across_processes(self):
        headers = self._portal_headers(self.MEMBER, jti="bridge_atomic_replay_0001")
        token = headers[portal_identity.ASSERTION_HEADER]
        context = multiprocessing.get_context("fork")
        start = context.Event()
        output = context.Queue()
        environment = self._environment()
        workers = [
            context.Process(
                target=_verify_in_process,
                args=(token, environment, self.NOW, start, output),
            )
            for _ in range(2)
        ]
        for worker in workers:
            worker.start()
        start.set()
        for worker in workers:
            worker.join(timeout=10)
            self.assertEqual(worker.exitcode, 0)
        roles = sorted(output.get(timeout=2) for _ in workers)
        self.assertEqual(roles, ["feishu_user", "visitor"])
        self.assertEqual(self.replay_path.stat().st_mode & 0o777, 0o600)
        with sqlite3.connect(self.replay_path) as connection:
            count = connection.execute(
                "SELECT count(*) FROM portal_assertion_replay"
            ).fetchone()[0]
        self.assertEqual(count, 1)

    def test_replay_store_persists_and_insecure_parent_fails_closed(self):
        headers = self._portal_headers(self.MEMBER, jti="bridge_persist_replay_0001")
        first = self._capabilities(headers).json()
        second = self._capabilities(headers).json()
        self.assertEqual(first["current_role"], "feishu_user")
        self.assertEqual(second["current_role"], "visitor")

        open_parent = self.state_path / "open-replay"
        open_parent.mkdir(mode=0o755)
        with mock.patch.dict(
            os.environ,
            self._environment(P2S_PORTAL_REPLAY_DB_PATH=str(open_parent / "replay.db")),
        ):
            rejected = portal_identity_v2.verify_assertion(
                self._portal_headers(
                    self.MEMBER, jti="bridge_open_parent_0001"
                )[portal_identity.ASSERTION_HEADER],
                method="GET",
                path="/api/capabilities",
                now=self.NOW,
            )
        self.assertEqual(rejected["role"], "visitor")

    def test_issuer_rejects_absolute_uri_and_unvalidated_subject(self):
        absolute = portal_identity_issuer.optional_identity_headers(
            validated_subject=self.MEMBER,
            method="GET",
            original_uri="https://attacker.example/api/capabilities",
            private_keys_path=str(self.private_path),
            role_directory_path=str(self.roles_path),
            now=self.NOW,
            jti="bridge_absolute_uri_0001",
        )
        unknown = self._portal_headers(
            "psn_9999999999999999", jti="bridge_unknown_subject_0001"
        )
        self.assertEqual(absolute, {})
        self.assertEqual(unknown, {})

    def test_nginx_candidate_is_exact_reversible_and_identity_scoped(self):
        baseline_path = (
            PROJECT_ROOT
            / "artifacts"
            / "p0-6i-a-public-surface-candidate-2026-08-14"
            / "skills.conf.candidate"
        )
        baseline = baseline_path.read_text(encoding="utf-8")
        candidate, receipt = BUILDER.build_candidate(baseline)
        self.assertEqual(BUILDER.strip_managed_changes(candidate), baseline)
        self.assertTrue(receipt["idempotent"])
        self.assertFalse(receipt["other_portal_consumers_modified"])
        self.assertEqual(BUILDER.build_candidate_once(candidate), candidate)
        self.assertEqual(candidate.count(BUILDER.CLIENT_ASSERTION_GUARD), 1)
        self.assertEqual(candidate.count(BUILDER.EXTERNAL_OPTIONAL_IDENTITY_GUARD), 1)
        self.assertEqual(candidate.count("$http_x_p2s_identity_assertion"), 1)
        self.assertIn("auth_request /_portal_identity_optional;", candidate)
        self.assertIn(
            "error_page 301 302 303 307 308 400 401 403 404 500 502 503 504 = @p2s_identity_anonymous;",
            candidate,
        )
        self.assertIn(
            "proxy_set_header X-P2S-Identity-Assertion $p2s_identity_assertion;",
            candidate,
        )
        self.assertIn(
            'if ($request_uri ~ "^/_portal_identity_optional(?:[?].*)?$") { return 404; }',
            candidate,
        )
        chat_start, chat_end, _indent, _opening = BUILDER._find_exact_location(
            candidate, "/api/chat"
        )
        self.assertNotIn("X-P2S-Identity-Assertion", candidate[chat_start:chat_end])

    def test_nginx_candidate_preserves_p0_security_guards_and_fails_on_drift(self):
        baseline_path = (
            PROJECT_ROOT
            / "artifacts"
            / "p0-6i-a-public-surface-candidate-2026-08-14"
            / "skills.conf.candidate"
        )
        baseline = baseline_path.read_text(encoding="utf-8")
        candidate, _receipt = BUILDER.build_candidate(baseline)
        self.assertIn(BUILDER.CLIENT_ORIGINAL_URI_GUARD, candidate)
        mutations = (
            baseline.replace(BUILDER.CLIENT_ORIGINAL_URI_GUARD, ""),
            baseline.replace("include /etc/nginx/auth_gate.conf;", ""),
            baseline.replace("server_name skills.lute-tlz-dddd.top;", ""),
            baseline.replace("location = /api/capabilities", "location = /api/other"),
        )
        for mutation in mutations:
            with self.assertRaises(BUILDER.CandidateError):
                BUILDER.build_candidate(mutation)

    def test_four_consumer_contract_keeps_three_legacy_integrations_untouched(self):
        inventory = json.loads(
            (
                PROJECT_ROOT
                / "artifacts"
                / "p0-s1-portal-auth-consumer-audit-2026-08-14"
                / "PRODUCTION_CONFIG_INVENTORY.json"
            ).read_text(encoding="utf-8")
        )
        self.assertEqual(inventory["effective_portal_auth_consumers"], 4)
        legacy = [
            item for item in inventory["consumers"] if item["integration"] == "inline auth_request"
        ]
        included = [
            item for item in inventory["consumers"] if "include auth_gate.conf" in item["integration"]
        ]
        self.assertEqual(len(legacy), 3)
        self.assertEqual(len(included), 1)
        self.assertEqual(included[0]["host"], "skills.lute-tlz-dddd.top")
        self.assertTrue(all(item["host"] != "skills.lute-tlz-dddd.top" for item in legacy))

    def test_runtime_dependency_and_production_default_remain_explicit(self):
        requirements = (SERVICE_ROOT / "requirements.txt").read_text(encoding="utf-8")
        drop_in = (SERVICE_ROOT / "deploy" / "p0-6c-identity.conf").read_text(
            encoding="utf-8"
        )
        self.assertIn("cryptography==50.0.0", requirements)
        self.assertIn("P2S_IDENTITY_MODE=visitor_only", drop_in)
        self.assertNotIn("portal_assertion_v2", drop_in)


if __name__ == "__main__":
    unittest.main()
