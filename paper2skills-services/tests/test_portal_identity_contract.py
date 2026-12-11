import importlib.util
import hashlib
import hmac
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest import mock

from fastapi.testclient import TestClient


SERVICE_ROOT = Path(__file__).resolve().parents[1]
TEST_STATE = tempfile.TemporaryDirectory(prefix="p2s-portal-identity-")
os.environ["P2S_DB_PATH"] = str(Path(TEST_STATE.name) / "portal-identity.db")
os.environ["P2S_CAPABILITY_TRUTH_PATH"] = str(SERVICE_ROOT / "capabilities.json")
sys.path.insert(0, str(SERVICE_ROOT))

import portal_identity  # noqa: E402

SPEC = importlib.util.spec_from_file_location(
    "p2s_service_app_portal_identity_test", SERVICE_ROOT / "app.py"
)
APP_MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(APP_MODULE)


class PortalIdentityContractTests(unittest.TestCase):
    MEMBER = "psn_0000000000000002"
    PILOT = "psn_0000000000000003"
    VISITOR = "psn_0000000000000001"
    NOW = 1786665600

    def setUp(self):
        portal_identity.reset_replay_cache_for_tests()
        self.state = tempfile.TemporaryDirectory(prefix="p2s-identity-fixture-")
        self.state_path = Path(self.state.name)
        self.keys_path = self.state_path / "assertion-keys.json"
        self.roles_path = self.state_path / "role-directory.json"
        self.active_secret = bytes(range(32))
        self.previous_secret = bytes(range(32, 64))
        self._write_keys()
        source = SERVICE_ROOT / "config" / "role_directory.candidate.json"
        self.directory = json.loads(source.read_text(encoding="utf-8"))
        for record in self.directory["subjects"].values():
            record["expires_at"] = self.NOW + 3600
        self._write_directory()

    def tearDown(self):
        self.state.cleanup()

    def _write_keys(self, *, private: bool = True):
        document = {
            "schema_version": "p2s-portal-assertion-keys.v1",
            "keys": {
                "candidate-active": {
                    "status": "active",
                    "secret_b64": portal_identity._b64url_encode(self.active_secret),
                    "not_before": self.NOW - 3600,
                    "not_after": self.NOW + 3600,
                },
                "candidate-previous": {
                    "status": "verify_only",
                    "secret_b64": portal_identity._b64url_encode(self.previous_secret),
                    "not_before": self.NOW - 3600,
                    "not_after": self.NOW + 3600,
                },
            },
        }
        self.keys_path.write_text(json.dumps(document), encoding="utf-8")
        self.keys_path.chmod(0o600 if private else 0o644)

    def _write_directory(self):
        self.roles_path.write_text(json.dumps(self.directory), encoding="utf-8")

    def _environment(self, **overrides):
        values = {
            "P2S_IDENTITY_MODE": "portal_assertion_v1",
            "P2S_PORTAL_ASSERTION_KEYS_FILE": str(self.keys_path),
            "P2S_ROLE_DIRECTORY_PATH": str(self.roles_path),
            "P2S_PORTAL_ASSERTION_AUDIENCE": "paper2skills",
            "P2S_PORTAL_ASSERTION_ISSUER": "lute-portal",
        }
        values.update(overrides)
        return mock.patch.dict(os.environ, values)

    def _token(
        self,
        subject: str,
        *,
        secret: bytes | None = None,
        kid: str = "candidate-active",
        role: str | None = None,
        tenant: str | None = None,
        grant_version: int | None = None,
        method: str = "GET",
        path: str = "/api/capabilities",
        audience: str = "paper2skills",
        issuer: str = "lute-portal",
        now: int | None = None,
        ttl_seconds: int = 60,
        jti: str | None = None,
    ) -> str:
        record = self.directory["subjects"][subject]
        return portal_identity.issue_assertion(
            secret=secret or self.active_secret,
            kid=kid,
            subject=subject,
            role=role or record["role"],
            tenant=tenant or record["tenant"],
            grant_version=grant_version or record["grant_version"],
            method=method,
            path=path,
            audience=audience,
            issuer=issuer,
            now=self.NOW if now is None else now,
            ttl_seconds=ttl_seconds,
            jti=jti,
        )

    def _capabilities(self, token: str = "", *, extra_headers=None):
        headers = dict(extra_headers or {})
        if token:
            headers[portal_identity.ASSERTION_HEADER] = token
        with self._environment():
            with mock.patch.object(portal_identity.time, "time", return_value=self.NOW):
                with TestClient(APP_MODULE.app) as client:
                    return client.get("/api/capabilities", headers=headers)

    def _resign(self, token: str, *, header_updates=None, payload_updates=None) -> str:
        encoded_header, encoded_payload, _signature = token.split(".")
        header = json.loads(portal_identity._b64url_decode(encoded_header))
        payload = json.loads(portal_identity._b64url_decode(encoded_payload))
        header.update(header_updates or {})
        payload.update(payload_updates or {})
        encoded_header = portal_identity._b64url_encode(
            json.dumps(header, sort_keys=True, separators=(",", ":")).encode()
        )
        encoded_payload = portal_identity._b64url_encode(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        )
        signing_input = f"{encoded_header}.{encoded_payload}".encode()
        signature = hmac.new(self.active_secret, signing_input, hashlib.sha256).digest()
        return f"{encoded_header}.{encoded_payload}.{portal_identity._b64url_encode(signature)}"

    def test_three_role_matrix_uses_current_directory_grants(self):
        anonymous = self._capabilities().json()
        member = self._capabilities(self._token(self.MEMBER)).json()
        pilot = self._capabilities(self._token(self.PILOT)).json()
        visitor_assertion = self._capabilities(self._token(self.VISITOR)).json()

        self.assertEqual(anonymous["current_role"], "visitor")
        self.assertFalse(anonymous["authenticated"])
        self.assertEqual(member["current_role"], "feishu_user")
        self.assertTrue(member["authenticated"])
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
        self.assertEqual(visitor_assertion["current_role"], "visitor")
        self.assertFalse(visitor_assertion["authenticated"])
        self.assertNotIn(self.MEMBER, json.dumps(member))
        self.assertNotIn(self.PILOT, json.dumps(pilot))
        self.assertNotIn("identity_reason", member)

    def test_local_portal_issuer_derives_claims_from_role_directory(self):
        token = portal_identity.issue_assertion_for_subject(
            secret=self.active_secret,
            kid="candidate-active",
            subject=self.MEMBER,
            method="GET",
            path="/api/capabilities",
            role_directory_path=str(self.roles_path),
            now=self.NOW,
        )
        data = self._capabilities(token).json()
        self.assertEqual(data["current_role"], "feishu_user")
        self.assertTrue(data["authenticated"])

    def test_candidate_directory_is_synthetic_and_audit_complete(self):
        self.assertEqual(set(self.directory["roles"]), portal_identity.SUPPORTED_ROLES)
        audited = {
            (event["subject"], event["grant_version"])
            for event in self.directory["audit_events"]
        }
        for subject, record in self.directory["subjects"].items():
            self.assertRegex(subject, r"^psn_[a-f0-9]{16,64}$")
            self.assertNotIn("@", subject)
            self.assertIn((subject, record["grant_version"]), audited)

    def test_default_mode_ignores_assertion_and_raw_identity_headers(self):
        token = self._token(self.PILOT)
        with mock.patch.dict(os.environ, {"P2S_IDENTITY_MODE": "visitor_only"}):
            with TestClient(APP_MODULE.app) as client:
                response = client.get(
                    "/api/capabilities",
                    headers={
                        portal_identity.ASSERTION_HEADER: token,
                        "X-Portal-Subject": self.PILOT,
                        "X-Portal-Tier": "enterprise_pilot",
                    },
                )
        data = response.json()
        self.assertEqual(data["current_role"], "visitor")
        self.assertEqual(data["identity_mode"], "visitor_only")
        self.assertFalse(data["authenticated"])

    def test_portal_mode_without_key_or_directory_fails_to_visitor(self):
        with self._environment(
            P2S_PORTAL_ASSERTION_KEYS_FILE="",
            P2S_ROLE_DIRECTORY_PATH="",
        ):
            with TestClient(APP_MODULE.app) as client:
                response = client.get(
                    "/api/capabilities",
                    headers={portal_identity.ASSERTION_HEADER: self._token(self.PILOT)},
                )
        self.assertEqual(response.json()["current_role"], "visitor")
        self.assertFalse(response.json()["authenticated"])

    def test_tampered_assertion_fails_to_visitor(self):
        token = self._token(self.PILOT)
        prefix, signature = token.rsplit(".", 1)
        replacement = "A" if signature[0] != "A" else "B"
        data = self._capabilities(f"{prefix}.{replacement}{signature[1:]}").json()
        self.assertEqual(data["current_role"], "visitor")

    def test_algorithm_confusion_unknown_claims_pii_and_oversize_fail_closed(self):
        base = self._token(self.MEMBER)
        cases = [
            self._resign(base, header_updates={"alg": "none"}),
            self._resign(base, payload_updates={"unexpected": "claim"}),
            self._resign(base, payload_updates={"v": 2}),
            self._resign(base, payload_updates={"sub": "person@example.com"}),
        ]
        for token in cases:
            portal_identity.reset_replay_cache_for_tests()
            self.assertEqual(self._capabilities(token).json()["current_role"], "visitor")
        with self._environment():
            rejected = portal_identity.verify_assertion(
                "a" * 8193,
                method="GET",
                path="/api/capabilities",
                now=self.NOW,
            )
        self.assertEqual(rejected["role"], "visitor")

    def test_expired_future_and_excessive_ttl_assertions_fail_closed(self):
        expired = self._token(self.MEMBER, now=self.NOW - 120, ttl_seconds=60)
        future = self._token(self.MEMBER, now=self.NOW + 10, ttl_seconds=60)
        self.assertEqual(self._capabilities(expired).json()["current_role"], "visitor")
        self.assertEqual(self._capabilities(future).json()["current_role"], "visitor")
        with self.assertRaises(portal_identity.IdentityContractError):
            self._token(self.MEMBER, ttl_seconds=121)

    def test_wrong_audience_issuer_method_or_path_fails_closed(self):
        cases = [
            self._token(self.MEMBER, audience="another-service"),
            self._token(self.MEMBER, issuer="another-portal"),
            self._token(self.MEMBER, method="POST"),
            self._token(self.MEMBER, path="/api/reports"),
        ]
        for token in cases:
            portal_identity.reset_replay_cache_for_tests()
            self.assertEqual(self._capabilities(token).json()["current_role"], "visitor")

    def test_role_tenant_and_grant_version_must_match_directory(self):
        cases = [
            self._token(self.MEMBER, role="enterprise_pilot"),
            self._token(self.MEMBER, tenant="tnt_other"),
            self._token(self.MEMBER, grant_version=2),
        ]
        for token in cases:
            portal_identity.reset_replay_cache_for_tests()
            self.assertEqual(self._capabilities(token).json()["current_role"], "visitor")

    def test_revoked_expired_or_unaudited_grant_fails_closed(self):
        token = self._token(self.PILOT)
        self.directory["subjects"][self.PILOT]["active"] = False
        self.directory["audit_events"].append(
            {
                "event_id": "evt_revoke_candidate",
                "subject": self.PILOT,
                "action": "revoke",
                "role": "enterprise_pilot",
                "grant_version": 1,
            }
        )
        self._write_directory()
        self.assertEqual(self._capabilities(token).json()["current_role"], "visitor")

        self.directory["subjects"][self.PILOT]["active"] = True
        self.directory["subjects"][self.PILOT]["expires_at"] = self.NOW
        self._write_directory()
        portal_identity.reset_replay_cache_for_tests()
        self.assertEqual(self._capabilities(token).json()["current_role"], "visitor")

        self.directory["subjects"][self.PILOT]["expires_at"] = self.NOW + 3600
        self.directory["audit_events"] = []
        self._write_directory()
        portal_identity.reset_replay_cache_for_tests()
        self.assertEqual(self._capabilities(token).json()["current_role"], "visitor")

    def test_assertion_is_one_time_within_candidate_process(self):
        token = self._token(self.MEMBER, jti="candidate_replay_token_0001")
        first = self._capabilities(token).json()
        second = self._capabilities(token).json()
        self.assertEqual(first["current_role"], "feishu_user")
        self.assertEqual(second["current_role"], "visitor")

    def test_key_rotation_accepts_verify_only_and_rejects_unknown_kid(self):
        previous = self._token(
            self.MEMBER,
            secret=self.previous_secret,
            kid="candidate-previous",
        )
        unknown = self._token(self.MEMBER, kid="candidate-unknown")
        self.assertEqual(self._capabilities(previous).json()["current_role"], "feishu_user")
        portal_identity.reset_replay_cache_for_tests()
        self.assertEqual(self._capabilities(unknown).json()["current_role"], "visitor")

    def test_key_file_must_be_private_regular_file(self):
        self._write_keys(private=False)
        data = self._capabilities(self._token(self.MEMBER)).json()
        self.assertEqual(data["current_role"], "visitor")
        self.assertFalse(data["authenticated"])

    def test_issuer_rejects_pii_subject_unknown_role_and_short_key(self):
        record = self.directory["subjects"][self.MEMBER]
        common = {
            "kid": "candidate-active",
            "tenant": record["tenant"],
            "grant_version": 1,
            "method": "GET",
            "path": "/api/capabilities",
            "now": self.NOW,
        }
        with self.assertRaises(portal_identity.IdentityContractError):
            portal_identity.issue_assertion(
                secret=self.active_secret,
                subject="person@example.com",
                role="feishu_user",
                **common,
            )
        with self.assertRaises(portal_identity.IdentityContractError):
            portal_identity.issue_assertion(
                secret=self.active_secret,
                subject=self.MEMBER,
                role="super_admin",
                **common,
            )
        with self.assertRaises(portal_identity.IdentityContractError):
            portal_identity.issue_assertion(
                secret=b"short",
                subject=self.MEMBER,
                role="feishu_user",
                **common,
            )


if __name__ == "__main__":
    unittest.main()
