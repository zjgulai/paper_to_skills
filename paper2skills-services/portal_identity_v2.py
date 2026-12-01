"""Ed25519 Portal identity verifier with a cross-worker SQLite replay store.

This is an L2 local/isolation candidate. It is inert unless the explicit
``portal_assertion_v2`` identity mode is selected.
"""

from __future__ import annotations

import os
from pathlib import Path
import sqlite3
import stat
import time
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from fastapi import Request

from portal_identity import (
    ASSERTION_HEADER,
    ASSERTION_TYPE,
    AUTHENTICATED_ROLES,
    DEFAULT_AUDIENCE,
    DEFAULT_CLOCK_SKEW_SECONDS,
    DEFAULT_ISSUER,
    DEFAULT_MAX_TTL_SECONDS,
    IdentityContractError,
    SUPPORTED_ROLES,
    _JTI_RE,
    _KID_RE,
    _SUBJECT_RE,
    _TENANT_RE,
    _b64url_decode,
    _load_json_file,
    _load_role_directory,
    _strict_json,
    _validate_grant,
)


IDENTITY_MODE = "portal_assertion_v2"
ASSERTION_VERSION = 2
PUBLIC_KEY_SCHEMA = "p2s-portal-ed25519-public-keys.v1"
REPLAY_TABLE = "portal_assertion_replay"


def _visitor(reason: str) -> dict[str, Any]:
    return {
        "role": "visitor",
        "authenticated": False,
        "identity_mode": IDENTITY_MODE,
        "identity_verified": False,
        "identity_reason": reason,
    }


def _load_ed25519_public_key(path_value: str, kid: str, now: int):
    document = _load_json_file(path_value, require_private=False)
    if document.get("schema_version") != PUBLIC_KEY_SCHEMA:
        raise IdentityContractError("public_key_schema_unsupported")
    keys = document.get("keys")
    if not isinstance(keys, dict) or kid not in keys:
        raise IdentityContractError("unknown_kid")
    record = keys[kid]
    if not isinstance(record, dict) or record.get("status") not in {"active", "verify_only"}:
        raise IdentityContractError("public_key_not_accepted")
    not_before = record.get("not_before", 0)
    not_after = record.get("not_after", 0)
    if type(not_before) is not int or type(not_after) is not int:
        raise IdentityContractError("public_key_window_invalid")
    if now < not_before or now >= not_after:
        raise IdentityContractError("public_key_outside_validity_window")
    raw = _b64url_decode(record.get("public_key_b64"))
    if len(raw) != 32:
        raise IdentityContractError("public_key_length_invalid")
    try:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    except ImportError as exc:
        raise IdentityContractError("ed25519_runtime_unavailable") from exc
    try:
        return Ed25519PublicKey.from_public_bytes(raw)
    except ValueError as exc:
        raise IdentityContractError("public_key_invalid") from exc


def _validate_secure_replay_path(path_value: str) -> Path:
    if not path_value:
        raise IdentityContractError("replay_store_path_missing")
    path = Path(path_value)
    if not path.is_absolute() or path.name in {"", ".", ".."}:
        raise IdentityContractError("replay_store_path_invalid")
    try:
        parent = path.parent.lstat()
    except OSError as exc:
        raise IdentityContractError("replay_store_parent_unavailable") from exc
    if stat.S_ISLNK(parent.st_mode) or not stat.S_ISDIR(parent.st_mode):
        raise IdentityContractError("replay_store_parent_invalid")
    if parent.st_uid != os.geteuid():
        raise IdentityContractError("replay_store_parent_owner_invalid")
    if stat.S_IMODE(parent.st_mode) & 0o077:
        raise IdentityContractError("replay_store_parent_permissions_too_open")
    if path.exists():
        try:
            metadata = path.lstat()
        except OSError as exc:
            raise IdentityContractError("replay_store_unavailable") from exc
        if stat.S_ISLNK(metadata.st_mode) or not stat.S_ISREG(metadata.st_mode):
            raise IdentityContractError("replay_store_file_type_invalid")
        if metadata.st_uid != os.geteuid():
            raise IdentityContractError("replay_store_file_owner_invalid")
        if stat.S_IMODE(metadata.st_mode) & 0o077:
            raise IdentityContractError("replay_store_permissions_too_open")
    return path


def consume_replay_once(audience: str, jti: str, expires_at: int, now: int) -> None:
    """Atomically consume one jti across workers sharing a local filesystem."""
    path = _validate_secure_replay_path(
        os.environ.get("P2S_PORTAL_REPLAY_DB_PATH", "").strip()
    )
    try:
        with sqlite3.connect(path, timeout=2.0, isolation_level=None) as connection:
            path.chmod(0o600)
            connection.execute("PRAGMA trusted_schema=OFF")
            connection.execute("PRAGMA busy_timeout=2000")
            connection.execute("PRAGMA journal_mode=DELETE")
            connection.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {REPLAY_TABLE} (
                    audience TEXT NOT NULL,
                    jti TEXT NOT NULL,
                    expires_at INTEGER NOT NULL,
                    consumed_at INTEGER NOT NULL,
                    PRIMARY KEY (audience, jti)
                )
                """
            )
            connection.execute("BEGIN IMMEDIATE")
            try:
                connection.execute(
                    f"DELETE FROM {REPLAY_TABLE} WHERE expires_at <= ?", (now,)
                )
                connection.execute(
                    f"INSERT INTO {REPLAY_TABLE} (audience, jti, expires_at, consumed_at) VALUES (?, ?, ?, ?)",
                    (audience, jti, expires_at, now),
                )
            except sqlite3.IntegrityError as exc:
                connection.execute("ROLLBACK")
                raise IdentityContractError("assertion_replayed") from exc
            except Exception:
                connection.execute("ROLLBACK")
                raise
            connection.execute("COMMIT")
    except IdentityContractError:
        raise
    except (OSError, sqlite3.Error) as exc:
        raise IdentityContractError("replay_store_unavailable") from exc


def verify_assertion(
    token: str,
    *,
    method: str,
    path: str,
    now: int | None = None,
    consume_replay: bool = True,
) -> dict[str, Any]:
    if not token:
        return _visitor("assertion_missing")
    if len(token) > 8192:
        return _visitor("assertion_too_large")
    current = int(time.time()) if now is None else now
    audience = os.environ.get("P2S_PORTAL_ASSERTION_AUDIENCE", DEFAULT_AUDIENCE).strip()
    issuer = os.environ.get("P2S_PORTAL_ASSERTION_ISSUER", DEFAULT_ISSUER).strip()
    public_keys_path = os.environ.get("P2S_PORTAL_PUBLIC_KEYS_FILE", "").strip()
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
        if header.get("alg") != "EdDSA" or header.get("typ") != ASSERTION_TYPE:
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
        public_key = _load_ed25519_public_key(public_keys_path, kid, current)
        try:
            public_key.verify(
                _b64url_decode(encoded_signature),
                f"{encoded_header}.{encoded_payload}".encode("ascii"),
            )
        except Exception as exc:
            try:
                from cryptography.exceptions import InvalidSignature
            except ImportError:
                InvalidSignature = ValueError
            if isinstance(exc, InvalidSignature):
                raise IdentityContractError("assertion_signature_invalid") from exc
            raise IdentityContractError("assertion_signature_invalid") from exc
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
            consume_replay_once(audience, jti, expires_at, current)
        return {
            "role": role,
            "authenticated": role in AUTHENTICATED_ROLES,
            "identity_mode": IDENTITY_MODE,
            "identity_verified": True,
            "identity_reason": "verified",
        }
    except (IdentityContractError, KeyError, TypeError, sqlite3.Error):
        return _visitor("assertion_rejected")


def request_capability_role(request: "Request") -> dict[str, Any]:
    return verify_assertion(
        request.headers.get(ASSERTION_HEADER, ""),
        method=request.method,
        path=request.url.path,
    )
