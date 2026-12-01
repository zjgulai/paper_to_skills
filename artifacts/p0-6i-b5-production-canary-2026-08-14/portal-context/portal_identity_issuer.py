"""Local Portal-side Ed25519 issuer adapter for P0-6I-B2 fixtures.

The caller must supply a subject that the Portal has already authenticated.
This module exposes no HTTP endpoint and contains no private key material.
"""

from __future__ import annotations

import json
import time
from urllib.parse import urlsplit

from portal_identity import (
    ASSERTION_HEADER,
    ASSERTION_TYPE,
    DEFAULT_AUDIENCE,
    DEFAULT_ISSUER,
    DEFAULT_MAX_TTL_SECONDS,
    IdentityContractError,
    SUPPORTED_ROLES,
    _JTI_RE,
    _KID_RE,
    _SUBJECT_RE,
    _TENANT_RE,
    _b64url_decode,
    _b64url_encode,
    _load_json_file,
    _load_role_directory,
    _validate_grant,
)
from portal_identity_v2 import ASSERTION_VERSION


PRIVATE_KEY_SCHEMA = "p2s-portal-ed25519-private-keys.v1"


def _load_active_private_key(path_value: str, now: int):
    document = _load_json_file(path_value, require_private=True)
    if document.get("schema_version") != PRIVATE_KEY_SCHEMA:
        raise IdentityContractError("private_key_schema_unsupported")
    active_kid = document.get("active_kid")
    keys = document.get("keys")
    if not isinstance(active_kid, str) or not _KID_RE.fullmatch(active_kid):
        raise IdentityContractError("active_kid_invalid")
    if not isinstance(keys, dict) or active_kid not in keys:
        raise IdentityContractError("active_private_key_missing")
    record = keys[active_kid]
    if not isinstance(record, dict) or record.get("status") != "active":
        raise IdentityContractError("private_key_not_active")
    not_before = record.get("not_before", 0)
    not_after = record.get("not_after", 0)
    if type(not_before) is not int or type(not_after) is not int:
        raise IdentityContractError("private_key_window_invalid")
    if now < not_before or now >= not_after:
        raise IdentityContractError("private_key_outside_validity_window")
    raw = _b64url_decode(record.get("private_key_b64"))
    if len(raw) != 32:
        raise IdentityContractError("private_key_length_invalid")
    try:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    except ImportError as exc:
        raise IdentityContractError("ed25519_runtime_unavailable") from exc
    try:
        return active_kid, Ed25519PrivateKey.from_private_bytes(raw)
    except ValueError as exc:
        raise IdentityContractError("private_key_invalid") from exc


def issue_for_validated_subject(
    *,
    validated_subject: str,
    method: str,
    path: str,
    private_keys_path: str,
    role_directory_path: str,
    audience: str = DEFAULT_AUDIENCE,
    issuer: str = DEFAULT_ISSUER,
    ttl_seconds: int = 60,
    now: int | None = None,
    jti: str,
) -> str:
    current = int(time.time()) if now is None else now
    if not _SUBJECT_RE.fullmatch(validated_subject):
        raise IdentityContractError("pseudonymous_subject_required")
    if type(ttl_seconds) is not int or not 1 <= ttl_seconds <= DEFAULT_MAX_TTL_SECONDS:
        raise IdentityContractError("ttl_invalid")
    if not _JTI_RE.fullmatch(jti):
        raise IdentityContractError("jti_invalid")
    normalized_method = method.strip().upper()
    if not normalized_method or not path.startswith("/") or "?" in path:
        raise IdentityContractError("request_binding_invalid")
    directory = _load_role_directory(role_directory_path, audience)
    record = directory["subjects"].get(validated_subject)
    if not isinstance(record, dict):
        raise IdentityContractError("subject_not_granted")
    role = record.get("role")
    tenant = record.get("tenant")
    grant_version = record.get("grant_version")
    if role not in SUPPORTED_ROLES:
        raise IdentityContractError("role_invalid")
    if type(grant_version) is not int or grant_version < 1:
        raise IdentityContractError("grant_version_invalid")
    if not isinstance(tenant, str) or not _TENANT_RE.fullmatch(tenant):
        raise IdentityContractError("tenant_invalid")
    _validate_grant(
        directory,
        {
            "sub": validated_subject,
            "role": role,
            "tenant": tenant,
            "grant_version": grant_version,
        },
        current,
    )
    kid, private_key = _load_active_private_key(private_keys_path, current)
    header = {"alg": "EdDSA", "kid": kid, "typ": ASSERTION_TYPE}
    payload = {
        "aud": audience,
        "exp": current + ttl_seconds,
        "grant_version": grant_version,
        "iat": current,
        "iss": issuer,
        "jti": jti,
        "method": normalized_method,
        "path": path,
        "role": role,
        "sub": validated_subject,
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
    return f"{encoded_header}.{encoded_payload}.{_b64url_encode(private_key.sign(signing_input))}"


def optional_identity_headers(
    *,
    validated_subject: str | None,
    method: str,
    original_uri: str,
    private_keys_path: str,
    role_directory_path: str,
    now: int | None = None,
    jti: str,
) -> dict[str, str]:
    """Return no assertion for anonymous/invalid input so the public route stays open."""
    if not validated_subject:
        return {}
    parsed = urlsplit(original_uri)
    if parsed.scheme or parsed.netloc or not parsed.path.startswith("/"):
        return {}
    try:
        token = issue_for_validated_subject(
            validated_subject=validated_subject,
            method=method,
            path=parsed.path,
            private_keys_path=private_keys_path,
            role_directory_path=role_directory_path,
            now=now,
            jti=jti,
        )
    except (IdentityContractError, KeyError, TypeError):
        return {}
    return {ASSERTION_HEADER: token}
