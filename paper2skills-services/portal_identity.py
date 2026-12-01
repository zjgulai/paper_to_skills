"""Local candidate for a signed Portal-to-paper2skills identity contract.

This module is inert unless ``P2S_IDENTITY_MODE=portal_assertion_v1`` is set.
Production remains pinned to ``visitor_only`` until a separate activation gate.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import json
import os
from pathlib import Path
import re
import secrets
import stat
import threading
import time
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from fastapi import Request


IDENTITY_MODE = "portal_assertion_v1"
ASSERTION_HEADER = "X-P2S-Identity-Assertion"
ASSERTION_TYPE = "P2S-PORTAL-ASSERTION"
ASSERTION_VERSION = 1
DEFAULT_ISSUER = "lute-portal"
DEFAULT_AUDIENCE = "paper2skills"
DEFAULT_MAX_TTL_SECONDS = 120
DEFAULT_CLOCK_SKEW_SECONDS = 5
SUPPORTED_ROLES = frozenset({"visitor", "feishu_user", "enterprise_pilot"})
AUTHENTICATED_ROLES = frozenset({"feishu_user", "enterprise_pilot"})

_SUBJECT_RE = re.compile(r"^psn_[a-f0-9]{16,64}$")
_TENANT_RE = re.compile(r"^tnt_[a-z0-9_-]{3,64}$")
_JTI_RE = re.compile(r"^[A-Za-z0-9_-]{16,128}$")
_KID_RE = re.compile(r"^[A-Za-z0-9._-]{3,64}$")
_replay_lock = threading.Lock()
_consumed_jtis: dict[tuple[str, str], int] = {}


class IdentityContractError(ValueError):
    """Raised by the local issuer when candidate inputs violate the contract."""


def _visitor(reason: str) -> dict[str, Any]:
    return {
        "role": "visitor",
        "authenticated": False,
        "identity_mode": IDENTITY_MODE,
        "identity_verified": False,
        "identity_reason": reason,
    }


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64url_decode(value: str) -> bytes:
    if not isinstance(value, str) or not value:
        raise IdentityContractError("invalid_base64url")
    padding = "=" * ((4 - len(value) % 4) % 4)
    try:
        return base64.b64decode(
            (value + padding).encode("ascii"), altchars=b"-_", validate=True
        )
    except (ValueError, UnicodeEncodeError, binascii.Error) as exc:
        raise IdentityContractError("invalid_base64url") from exc


def _strict_json(raw: bytes) -> dict[str, Any]:
    def reject_duplicates(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise IdentityContractError("duplicate_json_key")
            result[key] = value
        return result

    try:
        value = json.loads(raw, object_pairs_hook=reject_duplicates)
    except (json.JSONDecodeError, UnicodeDecodeError, TypeError) as exc:
        raise IdentityContractError("invalid_json") from exc
    if not isinstance(value, dict):
        raise IdentityContractError("json_object_required")
    return value


def _load_json_file(path_value: str, *, require_private: bool) -> dict[str, Any]:
    if not path_value:
        raise IdentityContractError("configuration_path_missing")
    path = Path(path_value)
    try:
        metadata = path.lstat()
    except OSError as exc:
        raise IdentityContractError("configuration_unavailable") from exc
    if stat.S_ISLNK(metadata.st_mode) or not stat.S_ISREG(metadata.st_mode):
        raise IdentityContractError("configuration_file_type_invalid")
    if metadata.st_size > 256 * 1024:
        raise IdentityContractError("configuration_too_large")
    permissions = stat.S_IMODE(metadata.st_mode)
    if require_private and permissions & 0o077:
        raise IdentityContractError("key_file_permissions_too_open")
    if not require_private and permissions & 0o022:
        raise IdentityContractError("configuration_integrity_permissions_too_open")
    try:
        return _strict_json(path.read_bytes())
    except OSError as exc:
        raise IdentityContractError("configuration_unavailable") from exc


def _load_verification_key(keys_path: str, kid: str, now: int) -> bytes:
    document = _load_json_file(keys_path, require_private=True)
    if document.get("schema_version") != "p2s-portal-assertion-keys.v1":
        raise IdentityContractError("key_schema_unsupported")
    keys = document.get("keys")
    if not isinstance(keys, dict) or kid not in keys:
        raise IdentityContractError("unknown_kid")
    record = keys[kid]
    if not isinstance(record, dict) or record.get("status") not in {"active", "verify_only"}:
        raise IdentityContractError("key_not_accepted")
    not_before = record.get("not_before", 0)
    not_after = record.get("not_after", 0)
    if type(not_before) is not int or type(not_after) is not int:
        raise IdentityContractError("key_window_invalid")
    if now < not_before or now >= not_after:
        raise IdentityContractError("key_outside_validity_window")
    secret_value = record.get("secret_b64")
    secret = _b64url_decode(secret_value)
    if len(secret) < 32:
        raise IdentityContractError("key_too_short")
    return secret


def _load_role_directory(directory_path: str, audience: str) -> dict[str, Any]:
    document = _load_json_file(directory_path, require_private=False)
    if document.get("schema_version") != "p2s-role-directory.v1":
        raise IdentityContractError("role_directory_schema_unsupported")
    if document.get("audience") != audience:
        raise IdentityContractError("role_directory_audience_mismatch")
    roles = document.get("roles")
    subjects = document.get("subjects")
    audit_events = document.get("audit_events")
    if not isinstance(roles, dict) or set(roles) != SUPPORTED_ROLES:
        raise IdentityContractError("role_directory_roles_invalid")
    if not isinstance(subjects, dict) or not isinstance(audit_events, list):
        raise IdentityContractError("role_directory_structure_invalid")
    return document


def _validate_grant(
    document: dict[str, Any], payload: dict[str, Any], now: int
) -> dict[str, Any]:
    subject = payload["sub"]
    record = document["subjects"].get(subject)
    if not isinstance(record, dict):
        raise IdentityContractError("subject_not_granted")
    if record.get("active") is not True:
        raise IdentityContractError("subject_revoked")
    if record.get("role") != payload["role"]:
        raise IdentityContractError("role_grant_mismatch")
    if record.get("tenant") != payload["tenant"]:
        raise IdentityContractError("tenant_grant_mismatch")
    if record.get("grant_version") != payload["grant_version"]:
        raise IdentityContractError("grant_version_mismatch")
    expires_at = record.get("expires_at")
    if type(expires_at) is not int or expires_at <= now:
        raise IdentityContractError("role_grant_expired")
    matching_events = [
        event
        for event in document["audit_events"]
        if isinstance(event, dict)
        and event.get("subject") == subject
        and event.get("grant_version") == record.get("grant_version")
    ]
    if not matching_events:
        raise IdentityContractError("grant_audit_missing")
    latest = matching_events[-1]
    if latest.get("action") not in {"grant", "update"}:
        raise IdentityContractError("grant_audit_revoked")
    if latest.get("role") != record.get("role"):
        raise IdentityContractError("grant_audit_role_mismatch")
    return record


def _consume_jti(audience: str, jti: str, exp: int, now: int) -> None:
    with _replay_lock:
        expired = [key for key, expiry in _consumed_jtis.items() if expiry <= now]
        for key in expired:
            _consumed_jtis.pop(key, None)
        cache_key = (audience, jti)
        if cache_key in _consumed_jtis:
            raise IdentityContractError("assertion_replayed")
        _consumed_jtis[cache_key] = exp


def reset_replay_cache_for_tests() -> None:
    """Clear only the process-local candidate replay cache."""
    with _replay_lock:
        _consumed_jtis.clear()


def issue_assertion(
    *,
    secret: bytes,
    kid: str,
    subject: str,
    role: str,
    tenant: str,
    grant_version: int,
    method: str,
    path: str,
    audience: str = DEFAULT_AUDIENCE,
    issuer: str = DEFAULT_ISSUER,
    ttl_seconds: int = 60,
    now: int | None = None,
    jti: str | None = None,
) -> str:
    """Issue a fixture/local assertion; never loads or embeds a production key."""
    current = int(time.time()) if now is None else now
    if len(secret) < 32:
        raise IdentityContractError("key_too_short")
    if not _KID_RE.fullmatch(kid):
        raise IdentityContractError("kid_invalid")
    if not _SUBJECT_RE.fullmatch(subject):
        raise IdentityContractError("pseudonymous_subject_required")
    if role not in SUPPORTED_ROLES:
        raise IdentityContractError("role_invalid")
    if not _TENANT_RE.fullmatch(tenant):
        raise IdentityContractError("tenant_invalid")
    if type(grant_version) is not int or grant_version < 1:
        raise IdentityContractError("grant_version_invalid")
    if type(ttl_seconds) is not int or not 1 <= ttl_seconds <= DEFAULT_MAX_TTL_SECONDS:
        raise IdentityContractError("ttl_invalid")
    normalized_method = method.strip().upper()
    if not normalized_method or not path.startswith("/") or "?" in path:
        raise IdentityContractError("request_binding_invalid")
    token_id = jti or secrets.token_urlsafe(24)
    if not _JTI_RE.fullmatch(token_id):
        raise IdentityContractError("jti_invalid")
    header = {"alg": "HS256", "kid": kid, "typ": ASSERTION_TYPE}
    payload = {
        "aud": audience,
        "exp": current + ttl_seconds,
        "grant_version": grant_version,
        "iat": current,
        "iss": issuer,
        "jti": token_id,
        "method": normalized_method,
        "path": path,
        "role": role,
        "sub": subject,
        "tenant": tenant,
        "v": ASSERTION_VERSION,
    }
    encoded_header = _b64url_encode(
        json.dumps(header, sort_keys=True, separators=(",", ":")).encode("utf-8")
    )
    encoded_payload = _b64url_encode(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    )
    signing_input = f"{encoded_header}.{encoded_payload}".encode("ascii")
    signature = hmac.new(secret, signing_input, hashlib.sha256).digest()
    return f"{encoded_header}.{encoded_payload}.{_b64url_encode(signature)}"


def issue_assertion_for_subject(
    *,
    secret: bytes,
    kid: str,
    subject: str,
    method: str,
    path: str,
    role_directory_path: str,
    audience: str = DEFAULT_AUDIENCE,
    issuer: str = DEFAULT_ISSUER,
    ttl_seconds: int = 60,
    now: int | None = None,
    jti: str | None = None,
) -> str:
    """Derive role claims from the authority directory for a local Portal fixture."""
    current = int(time.time()) if now is None else now
    directory = _load_role_directory(role_directory_path, audience)
    record = directory["subjects"].get(subject)
    if not isinstance(record, dict):
        raise IdentityContractError("subject_not_granted")
    candidate_payload = {
        "sub": subject,
        "role": record.get("role"),
        "tenant": record.get("tenant"),
        "grant_version": record.get("grant_version"),
    }
    _validate_grant(directory, candidate_payload, current)
    return issue_assertion(
        secret=secret,
        kid=kid,
        subject=subject,
        role=record["role"],
        tenant=record["tenant"],
        grant_version=record["grant_version"],
        method=method,
        path=path,
        audience=audience,
        issuer=issuer,
        ttl_seconds=ttl_seconds,
        now=current,
        jti=jti,
    )


def verify_assertion(
    token: str,
    *,
    method: str,
    path: str,
    now: int | None = None,
    consume_replay: bool = True,
) -> dict[str, Any]:
    """Verify the assertion and current grant, otherwise resolve to visitor."""
    if not token:
        return _visitor("assertion_missing")
    if len(token) > 8192:
        return _visitor("assertion_too_large")
    current = int(time.time()) if now is None else now
    audience = os.environ.get("P2S_PORTAL_ASSERTION_AUDIENCE", DEFAULT_AUDIENCE).strip()
    issuer = os.environ.get("P2S_PORTAL_ASSERTION_ISSUER", DEFAULT_ISSUER).strip()
    keys_path = os.environ.get("P2S_PORTAL_ASSERTION_KEYS_FILE", "").strip()
    directory_path = os.environ.get("P2S_ROLE_DIRECTORY_PATH", "").strip()
    try:
        parts = token.split(".")
        if len(parts) != 3:
            raise IdentityContractError("assertion_format_invalid")
        encoded_header, encoded_payload, encoded_signature = parts
        header = _strict_json(_b64url_decode(encoded_header))
        payload = _strict_json(_b64url_decode(encoded_payload))
        if set(header) != {"alg", "kid", "typ"}:
            raise IdentityContractError("assertion_header_fields_invalid")
        if header.get("alg") != "HS256" or header.get("typ") != ASSERTION_TYPE:
            raise IdentityContractError("assertion_header_invalid")
        kid = header.get("kid")
        if not isinstance(kid, str) or not _KID_RE.fullmatch(kid):
            raise IdentityContractError("kid_invalid")
        required_payload = {
            "aud",
            "exp",
            "grant_version",
            "iat",
            "iss",
            "jti",
            "method",
            "path",
            "role",
            "sub",
            "tenant",
            "v",
        }
        if set(payload) != required_payload:
            raise IdentityContractError("assertion_payload_fields_invalid")
        secret = _load_verification_key(keys_path, kid, current)
        expected = hmac.new(
            secret,
            f"{encoded_header}.{encoded_payload}".encode("ascii"),
            hashlib.sha256,
        ).digest()
        actual = _b64url_decode(encoded_signature)
        if not hmac.compare_digest(expected, actual):
            raise IdentityContractError("assertion_signature_invalid")
        if payload.get("v") != ASSERTION_VERSION:
            raise IdentityContractError("assertion_version_unsupported")
        if payload.get("iss") != issuer or payload.get("aud") != audience:
            raise IdentityContractError("assertion_scope_invalid")
        issued_at = payload.get("iat")
        expires_at = payload.get("exp")
        if type(issued_at) is not int or type(expires_at) is not int:
            raise IdentityContractError("assertion_time_invalid")
        if issued_at > current + DEFAULT_CLOCK_SKEW_SECONDS:
            raise IdentityContractError("assertion_from_future")
        if expires_at <= current or expires_at <= issued_at:
            raise IdentityContractError("assertion_expired")
        if expires_at - issued_at > DEFAULT_MAX_TTL_SECONDS:
            raise IdentityContractError("assertion_ttl_excessive")
        if payload.get("method") != method.strip().upper() or payload.get("path") != path:
            raise IdentityContractError("assertion_request_binding_mismatch")
        subject = payload.get("sub")
        tenant = payload.get("tenant")
        role = payload.get("role")
        jti = payload.get("jti")
        if not isinstance(subject, str) or not _SUBJECT_RE.fullmatch(subject):
            raise IdentityContractError("pseudonymous_subject_required")
        if not isinstance(tenant, str) or not _TENANT_RE.fullmatch(tenant):
            raise IdentityContractError("tenant_invalid")
        if role not in SUPPORTED_ROLES:
            raise IdentityContractError("role_invalid")
        if not isinstance(jti, str) or not _JTI_RE.fullmatch(jti):
            raise IdentityContractError("jti_invalid")
        if type(payload.get("grant_version")) is not int:
            raise IdentityContractError("grant_version_invalid")
        directory = _load_role_directory(directory_path, audience)
        _validate_grant(directory, payload, current)
        if consume_replay:
            _consume_jti(audience, jti, expires_at, current)
        return {
            "role": role,
            "authenticated": role in AUTHENTICATED_ROLES,
            "identity_mode": IDENTITY_MODE,
            "identity_verified": True,
            "identity_reason": "verified",
        }
    except (IdentityContractError, KeyError, TypeError):
        return _visitor("assertion_rejected")


def request_capability_role(request: "Request") -> dict[str, Any]:
    return verify_assertion(
        request.headers.get(ASSERTION_HEADER, ""),
        method=request.method,
        path=request.url.path,
    )
