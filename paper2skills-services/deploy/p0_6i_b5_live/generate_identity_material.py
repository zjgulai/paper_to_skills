#!/usr/bin/env python3
"""Generate formal B5 identity material without emitting identity or secrets."""

from __future__ import annotations

import argparse
import base64
from datetime import datetime, timezone
import hashlib
import hmac
import json
import os
from pathlib import Path
import stat
import subprocess
import time

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey


RELEASE_ROOT = Path("/opt/paper2skills/releases/p0-6i-b5-20260814T102750Z")
SUBJECT_CONTEXT = b"paper2skills-portal-subject-v1\x00"


def b64url(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: dict) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    path.chmod(0o600)


def sole_account(path: Path) -> str:
    metadata = path.lstat()
    if stat.S_ISLNK(metadata.st_mode) or not stat.S_ISREG(metadata.st_mode):
        raise SystemExit("htpasswd_file_type_invalid")
    accounts = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        source, separator, _hash = line.partition(":")
        if not separator:
            raise SystemExit("htpasswd_record_invalid")
        normalized = source.strip().lower()
        if not normalized or len(normalized.encode("utf-8")) > 320:
            raise SystemExit("htpasswd_subject_invalid")
        accounts.append(normalized)
    unique = sorted(set(accounts))
    if len(accounts) != 1 or len(unique) != 1:
        raise SystemExit("single_account_canary_required")
    return unique[0]


def existing_session_secret() -> bytes:
    raw = subprocess.check_output(["docker", "inspect", "lute_portal_auth"], text=True)
    documents = json.loads(raw)
    if len(documents) != 1:
        raise SystemExit("portal_container_inventory_invalid")
    matches = []
    for item in documents[0].get("Config", {}).get("Env", []):
        if item.startswith("PORTAL_SESSION_SECRET="):
            matches.append(item.split("=", 1)[1].encode("utf-8"))
    if len(matches) != 1 or len(matches[0]) < 32:
        raise SystemExit("portal_session_secret_invalid")
    return matches[0]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--htpasswd", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    root = args.output_root.resolve()
    receipt = args.receipt.resolve()
    if root != RELEASE_ROOT / "runtime" / "generated":
        raise SystemExit("unexpected_output_root")
    if receipt != RELEASE_ROOT / "receipts" / "identity-material.json":
        raise SystemExit("unexpected_receipt_path")
    if root.exists() or root.is_symlink():
        raise SystemExit("identity_output_already_exists")
    root.mkdir(parents=True, mode=0o700)
    root.chmod(0o700)
    portal = root / "portal"
    p2s = root / "p2s"
    portal.mkdir(mode=0o700)
    p2s.mkdir(mode=0o700)

    source_subject = sole_account(args.htpasswd)
    now = int(time.time())
    grant_expires = now + 24 * 60 * 60
    key_expires = now + 30 * 24 * 60 * 60
    subject_expires = now + 90 * 24 * 60 * 60
    signing_kid = "prod-b5-ed-20260814"
    subject_kid = "prod-b5-subject-20260814"

    subject_secret = os.urandom(32)
    subject = "psn_" + hmac.new(
        subject_secret,
        SUBJECT_CONTEXT + source_subject.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()[:32]
    private_key = Ed25519PrivateKey.generate()
    private_raw = private_key.private_bytes(
        serialization.Encoding.Raw,
        serialization.PrivateFormat.Raw,
        serialization.NoEncryption(),
    )
    public_raw = private_key.public_key().public_bytes(
        serialization.Encoding.Raw,
        serialization.PublicFormat.Raw,
    )

    subject_document = {
        "schema_version": "p2s-portal-subject-keys.v2",
        "active_kid": subject_kid,
        "keys": {
            subject_kid: {
                "status": "active",
                "secret_b64": b64url(subject_secret),
                "not_before": now - 300,
                "not_after": subject_expires,
            }
        },
    }
    private_document = {
        "schema_version": "p2s-portal-ed25519-private-keys.v1",
        "active_kid": signing_kid,
        "keys": {
            signing_kid: {
                "status": "active",
                "private_key_b64": b64url(private_raw),
                "not_before": now - 300,
                "not_after": key_expires,
            }
        },
    }
    public_document = {
        "schema_version": "p2s-portal-ed25519-public-keys.v1",
        "keys": {
            signing_kid: {
                "status": "active",
                "public_key_b64": b64url(public_raw),
                "not_before": now - 300,
                "not_after": key_expires,
            }
        },
    }
    role_document = {
        "schema_version": "p2s-role-directory.v1",
        "evidence_label": "L4-authorized-production-single-account-canary",
        "audience": "paper2skills",
        "roles": {
            "visitor": {"label": "visitor", "authenticated": False},
            "feishu_user": {"label": "member", "authenticated": True},
            "enterprise_pilot": {"label": "pilot", "authenticated": True},
        },
        "subjects": {
            subject: {
                "role": "feishu_user",
                "tenant": "tnt_portal_canary",
                "active": True,
                "grant_version": 1,
                "expires_at": grant_expires,
            }
        },
        "audit_events": [
            {
                "event_id": "evt_p0_6i_b5_single_account_grant_v1",
                "subject": subject,
                "action": "grant",
                "role": "feishu_user",
                "grant_version": 1,
                "actor_ref": "p0-6i-b5-user-authorized-gate",
                "occurred_at": now,
            }
        ],
    }

    write_json(portal / "subject-keys.json", subject_document)
    write_json(portal / "portal-private-keys.json", private_document)
    write_json(portal / "role-directory.json", role_document)
    session_path = portal / "portal-session-secret.txt"
    session_path.write_bytes(existing_session_secret())
    session_path.chmod(0o600)
    write_json(p2s / "p2s-public-keys.json", public_document)
    write_json(p2s / "role-directory.json", role_document)

    receipt.parent.mkdir(parents=True, exist_ok=True)
    receipt_payload = {
        "gate": "P0-6I-B5",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "account_count": 1,
        "unique_normalized_account_count": 1,
        "raw_account_recorded": False,
        "role": "feishu_user",
        "enterprise_pilot_grant_count": 0,
        "tenant": "tnt_portal_canary",
        "grant_version": 1,
        "grant_expires_at": grant_expires,
        "signing_key_not_after": key_expires,
        "subject_key_not_after": subject_expires,
        "session_secret_preserved": True,
        "session_secret_recorded": False,
        "private_material_paths_recorded": False,
        "public_key_sha256": sha256(p2s / "p2s-public-keys.json"),
        "portal_role_directory_sha256": sha256(portal / "role-directory.json"),
        "p2s_role_directory_sha256": sha256(p2s / "role-directory.json"),
        "role_directories_equal": sha256(portal / "role-directory.json") == sha256(p2s / "role-directory.json"),
        "custody": {
            "portal_owner": "root:root",
            "portal_directory_mode": "0700",
            "portal_file_mode": "0600",
            "p2s_owner": "ubuntu:ubuntu",
            "p2s_directory_mode": "0700",
            "p2s_file_mode": "0600",
        },
    }
    receipt.write_text(json.dumps(receipt_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    receipt.chmod(0o644)
    print(json.dumps({"generated": True, "account_count": 1, "role": "feishu_user", "grant_expires_at": grant_expires}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
