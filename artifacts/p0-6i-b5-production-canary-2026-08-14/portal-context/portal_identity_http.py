"""Portal-side subject pseudonymization for the v2 identity endpoint.

This module contains no HTTP server and no session parser. A Portal integration
must first validate its own session and pass only that validated source subject.
"""

from __future__ import annotations

import hashlib
import hmac
import time
from typing import Any

from portal_identity import (
    DEFAULT_AUDIENCE,
    IdentityContractError,
    _KID_RE,
    _b64url_decode,
    _load_json_file,
    _load_role_directory,
)
from portal_identity_issuer import optional_identity_headers


SUBJECT_KEY_SCHEMA = "p2s-portal-subject-keys.v2"
SUBJECT_CONTEXT = b"paper2skills-portal-subject-v1\x00"


def _load_subject_keys(path_value: str, now: int) -> list[tuple[str, bytes]]:
    document = _load_json_file(path_value, require_private=True)
    required_fields = {"schema_version", "active_kid", "keys"}
    if set(document) != required_fields:
        raise IdentityContractError("subject_keys_fields_invalid")
    if document.get("schema_version") != SUBJECT_KEY_SCHEMA:
        raise IdentityContractError("subject_keys_schema_unsupported")
    active_kid = document.get("active_kid")
    keys = document.get("keys")
    if not isinstance(active_kid, str) or not _KID_RE.fullmatch(active_kid):
        raise IdentityContractError("subject_active_kid_invalid")
    if not isinstance(keys, dict) or not keys:
        raise IdentityContractError("subject_keys_invalid")

    active: list[tuple[str, bytes]] = []
    transitions: list[tuple[str, bytes]] = []
    for kid, record in sorted(keys.items()):
        if not isinstance(kid, str) or not _KID_RE.fullmatch(kid):
            raise IdentityContractError("subject_key_kid_invalid")
        if not isinstance(record, dict) or set(record) != {
            "status",
            "secret_b64",
            "not_before",
            "not_after",
        }:
            raise IdentityContractError("subject_key_record_invalid")
        status = record.get("status")
        if status not in {"active", "transition"}:
            raise IdentityContractError("subject_key_status_invalid")
        not_before = record.get("not_before")
        not_after = record.get("not_after")
        if type(not_before) is not int or type(not_after) is not int or not_before >= not_after:
            raise IdentityContractError("subject_key_window_invalid")
        secret = _b64url_decode(record.get("secret_b64"))
        if len(secret) < 32:
            raise IdentityContractError("subject_key_too_short")
        if status == "active":
            active.append((kid, secret))
            if kid != active_kid:
                raise IdentityContractError("subject_active_kid_mismatch")
            if now < not_before or now >= not_after:
                raise IdentityContractError("subject_active_key_outside_validity_window")
        elif not_before <= now < not_after:
            transitions.append((kid, secret))
    if len(active) != 1:
        raise IdentityContractError("subject_active_key_count_invalid")
    return active + transitions


def _normalize_source_subject(validated_source_subject: str) -> bytes:
    if not isinstance(validated_source_subject, str):
        raise IdentityContractError("validated_source_subject_invalid")
    normalized = validated_source_subject.strip().lower()
    encoded = normalized.encode("utf-8")
    if not normalized or len(encoded) > 320 or any(ord(char) < 32 for char in normalized):
        raise IdentityContractError("validated_source_subject_invalid")
    return encoded


def _pseudonym(secret: bytes, encoded_subject: bytes) -> str:
    digest = hmac.new(secret, SUBJECT_CONTEXT + encoded_subject, hashlib.sha256).hexdigest()
    return f"psn_{digest[:32]}"


def _grant_identity(record: Any) -> tuple[str, str, int] | None:
    if not isinstance(record, dict):
        return None
    role = record.get("role")
    tenant = record.get("tenant")
    grant_version = record.get("grant_version")
    if not isinstance(role, str) or not isinstance(tenant, str) or type(grant_version) is not int:
        raise IdentityContractError("subject_rotation_grant_invalid")
    return role, tenant, grant_version


def pseudonymize_validated_subject(
    validated_source_subject: str,
    *,
    subject_key_path: str,
    now: int | None = None,
) -> str:
    """Derive a stable opaque subject after Portal session validation."""
    current = int(time.time()) if now is None else now
    encoded = _normalize_source_subject(validated_source_subject)
    _kid, secret = _load_subject_keys(subject_key_path, current)[0]
    return _pseudonym(secret, encoded)


def resolve_granted_pseudonym(
    validated_source_subject: str,
    *,
    subject_key_path: str,
    role_directory_path: str,
    audience: str = DEFAULT_AUDIENCE,
    now: int | None = None,
) -> str | None:
    """Resolve an active/transition pseudonym, rejecting split-brain grants."""
    current = int(time.time()) if now is None else now
    encoded = _normalize_source_subject(validated_source_subject)
    candidates = [
        _pseudonym(secret, encoded)
        for _kid, secret in _load_subject_keys(subject_key_path, current)
    ]
    directory = _load_role_directory(role_directory_path, audience)
    granted = [
        (index, subject, _grant_identity(directory["subjects"].get(subject)))
        for index, subject in enumerate(candidates)
        if isinstance(directory["subjects"].get(subject), dict)
    ]
    if not granted:
        return None
    identities = {identity for _index, _subject, identity in granted}
    if None in identities or len(identities) != 1:
        raise IdentityContractError("subject_rotation_grant_conflict")
    # candidates are active first, so migration converges on the new pseudonym.
    return min(granted, key=lambda item: item[0])[1]


def optional_identity_headers_from_validated_session(
    *,
    validated_source_subject: str | None,
    method: str,
    original_uri: str,
    private_keys_path: str,
    role_directory_path: str,
    subject_key_path: str,
    jti: str,
    now: int | None = None,
) -> dict[str, str]:
    """Issue no header unless the validated session maps to a current grant."""
    if not validated_source_subject:
        return {}
    try:
        pseudonymous_subject = resolve_granted_pseudonym(
            validated_source_subject,
            subject_key_path=subject_key_path,
            role_directory_path=role_directory_path,
            now=now,
        )
        return optional_identity_headers(
            validated_subject=pseudonymous_subject,
            method=method,
            original_uri=original_uri,
            private_keys_path=private_keys_path,
            role_directory_path=role_directory_path,
            now=now,
            jti=jti,
        )
    except (IdentityContractError, KeyError, TypeError, UnicodeError):
        return {}
