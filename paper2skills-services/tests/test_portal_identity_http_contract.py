import json
from pathlib import Path
import tempfile
import unittest

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

import portal_identity
import portal_identity_http


class PortalIdentityHttpContractTests(unittest.TestCase):
    NOW = 1786665600

    def setUp(self):
        self.state = tempfile.TemporaryDirectory(prefix="p2s-portal-http-")
        self.root = Path(self.state.name)
        self.root.chmod(0o700)
        self.subject_key = self.root / "subject-key.json"
        self.private_keys = self.root / "private-keys.json"
        self.roles = self.root / "roles.json"
        self._write_subject_key()
        self.pseudonym = portal_identity_http.pseudonymize_validated_subject(
            "Member@Example.Invalid",
            subject_key_path=str(self.subject_key),
            now=self.NOW,
        )
        self.transition_pseudonym = portal_identity_http._pseudonym(
            bytes(range(32, 64)), b"member@example.invalid"
        )
        self._write_private_key()
        self._write_roles()

    def tearDown(self):
        self.state.cleanup()

    def _write_subject_key(self):
        document = {
            "schema_version": "p2s-portal-subject-keys.v2",
            "active_kid": "subject-current",
            "keys": {
                "subject-current": {
                    "status": "active",
                    "secret_b64": portal_identity._b64url_encode(bytes(range(32))),
                    "not_before": self.NOW - 60,
                    "not_after": self.NOW + 3600,
                },
                "subject-previous": {
                    "status": "transition",
                    "secret_b64": portal_identity._b64url_encode(bytes(range(32, 64))),
                    "not_before": self.NOW - 60,
                    "not_after": self.NOW + 1800,
                },
            },
        }
        self.subject_key.write_text(json.dumps(document), encoding="utf-8")
        self.subject_key.chmod(0o600)

    def _write_private_key(self):
        private_key = Ed25519PrivateKey.from_private_bytes(bytes(range(1, 33)))
        raw = private_key.private_bytes(
            serialization.Encoding.Raw,
            serialization.PrivateFormat.Raw,
            serialization.NoEncryption(),
        )
        document = {
            "schema_version": "p2s-portal-ed25519-private-keys.v1",
            "active_kid": "ed-current",
            "keys": {
                "ed-current": {
                    "status": "active",
                    "private_key_b64": portal_identity._b64url_encode(raw),
                    "not_before": self.NOW - 60,
                    "not_after": self.NOW + 3600,
                }
            },
        }
        self.private_keys.write_text(json.dumps(document), encoding="utf-8")
        self.private_keys.chmod(0o600)

    def _grant(self, role="feishu_user", tenant="tnt_stage_member", grant_version=1):
        return {
            "role": role,
            "tenant": tenant,
            "active": True,
            "grant_version": grant_version,
            "expires_at": self.NOW + 3600,
        }

    def _write_roles(self, subjects=None):
        if subjects is None:
            subjects = {self.pseudonym: self._grant()}
        document = {
            "schema_version": "p2s-role-directory.v1",
            "audience": "paper2skills",
            "roles": {
                "visitor": {"authenticated": False},
                "feishu_user": {"authenticated": True},
                "enterprise_pilot": {"authenticated": True},
            },
            "subjects": subjects,
            "audit_events": [
                {
                    "subject": subject,
                    "action": "grant",
                    "role": record["role"],
                    "grant_version": record["grant_version"],
                }
                for subject, record in subjects.items()
            ],
        }
        self.roles.write_text(json.dumps(document), encoding="utf-8")
        self.roles.chmod(0o644)

    def test_pseudonym_is_stable_normalized_and_opaque(self):
        repeated = portal_identity_http.pseudonymize_validated_subject(
            " member@example.invalid ",
            subject_key_path=str(self.subject_key),
            now=self.NOW,
        )
        other = portal_identity_http.pseudonymize_validated_subject(
            "other@example.invalid",
            subject_key_path=str(self.subject_key),
            now=self.NOW,
        )
        self.assertEqual(repeated, self.pseudonym)
        self.assertNotEqual(other, self.pseudonym)
        self.assertNotIn("member", self.pseudonym)

    def test_validated_session_issues_without_accepting_a_role_claim(self):
        headers = portal_identity_http.optional_identity_headers_from_validated_session(
            validated_source_subject="member@example.invalid",
            method="GET",
            original_uri="/api/capabilities?stage=1",
            private_keys_path=str(self.private_keys),
            role_directory_path=str(self.roles),
            subject_key_path=str(self.subject_key),
            now=self.NOW,
            jti="portal_http_adapter_0001",
        )
        self.assertEqual(set(headers), {portal_identity.ASSERTION_HEADER})
        self.assertNotIn("member@example.invalid", json.dumps(headers))

    def test_transition_only_grant_remains_valid_during_rotation(self):
        self._write_roles({self.transition_pseudonym: self._grant()})
        headers = portal_identity_http.optional_identity_headers_from_validated_session(
            validated_source_subject="member@example.invalid",
            method="GET",
            original_uri="/api/capabilities",
            private_keys_path=str(self.private_keys),
            role_directory_path=str(self.roles),
            subject_key_path=str(self.subject_key),
            now=self.NOW,
            jti="portal_http_transition_0001",
        )
        token = headers[portal_identity.ASSERTION_HEADER]
        payload = portal_identity._strict_json(
            portal_identity._b64url_decode(token.split(".")[1])
        )
        self.assertEqual(payload["sub"], self.transition_pseudonym)

    def test_dual_mapping_with_same_grant_prefers_active_pseudonym(self):
        self._write_roles(
            {
                self.pseudonym: self._grant(),
                self.transition_pseudonym: self._grant(),
            }
        )
        resolved = portal_identity_http.resolve_granted_pseudonym(
            "member@example.invalid",
            subject_key_path=str(self.subject_key),
            role_directory_path=str(self.roles),
            now=self.NOW,
        )
        self.assertEqual(resolved, self.pseudonym)

    def test_conflicting_dual_mapping_fails_closed(self):
        self._write_roles(
            {
                self.pseudonym: self._grant(),
                self.transition_pseudonym: self._grant(
                    role="enterprise_pilot", tenant="tnt_stage_other", grant_version=2
                ),
            }
        )
        headers = portal_identity_http.optional_identity_headers_from_validated_session(
            validated_source_subject="member@example.invalid",
            method="GET",
            original_uri="/api/capabilities",
            private_keys_path=str(self.private_keys),
            role_directory_path=str(self.roles),
            subject_key_path=str(self.subject_key),
            now=self.NOW,
            jti="portal_http_conflict_0001",
        )
        self.assertEqual(headers, {})

    def test_multiple_active_subject_keys_fail_closed(self):
        document = json.loads(self.subject_key.read_text(encoding="utf-8"))
        document["keys"]["subject-previous"]["status"] = "active"
        self.subject_key.write_text(json.dumps(document), encoding="utf-8")
        self.subject_key.chmod(0o600)
        headers = portal_identity_http.optional_identity_headers_from_validated_session(
            validated_source_subject="member@example.invalid",
            method="GET",
            original_uri="/api/capabilities",
            private_keys_path=str(self.private_keys),
            role_directory_path=str(self.roles),
            subject_key_path=str(self.subject_key),
            now=self.NOW,
            jti="portal_http_active_count_0001",
        )
        self.assertEqual(headers, {})

    def test_anonymous_unknown_and_open_subject_key_fail_closed(self):
        common = {
            "method": "GET",
            "original_uri": "/api/capabilities",
            "private_keys_path": str(self.private_keys),
            "role_directory_path": str(self.roles),
            "subject_key_path": str(self.subject_key),
            "now": self.NOW,
            "jti": "portal_http_adapter_0002",
        }
        self.assertEqual(
            portal_identity_http.optional_identity_headers_from_validated_session(
                validated_source_subject=None, **common
            ),
            {},
        )
        self.assertEqual(
            portal_identity_http.optional_identity_headers_from_validated_session(
                validated_source_subject="unknown@example.invalid", **common
            ),
            {},
        )
        self.subject_key.chmod(0o644)
        self.assertEqual(
            portal_identity_http.optional_identity_headers_from_validated_session(
                validated_source_subject="member@example.invalid", **common
            ),
            {},
        )


if __name__ == "__main__":
    unittest.main()
