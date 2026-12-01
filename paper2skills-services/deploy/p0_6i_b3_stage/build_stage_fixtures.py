#!/usr/bin/env python3
"""Generate synthetic, short-lived P0-6I-B3 stage credentials."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import stat
import time

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from portal_identity import _b64url_encode
from portal_identity_http import pseudonymize_validated_subject


SYNTHETIC_IDENTITIES = {
    "member@example.invalid": ("feishu_user", "tnt_stage_member"),
    "pilot@example.invalid": ("enterprise_pilot", "tnt_stage_pilot"),
    "replay@example.invalid": ("feishu_user", "tnt_stage_replay"),
}


def _write_json(path: Path, payload: dict, mode: int) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    path.chmod(mode)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime-root", type=Path, required=True)
    args = parser.parse_args()
    root = args.runtime_root.resolve()
    if not root.is_absolute() or "p0-6i-b3-" not in str(root):
        raise SystemExit("unexpected runtime root")
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    root.chmod(0o700)
    if stat.S_IMODE(root.stat().st_mode) != 0o700:
        raise SystemExit("runtime root must be 0700")

    now = int(time.time())
    not_after = now + 7200
    subject_secret = os.urandom(32)
    subject_key_path = root / "subject-key.json"
    _write_json(
        subject_key_path,
        {
            "schema_version": "p2s-portal-subject-keys.v2",
            "active_kid": "stage-subject-current",
            "keys": {
                "stage-subject-current": {
                    "status": "active",
                    "secret_b64": _b64url_encode(subject_secret),
                    "not_before": now - 300,
                    "not_after": not_after,
                }
            },
        },
        0o600,
    )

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
    _write_json(
        root / "portal-private-keys.json",
        {
            "schema_version": "p2s-portal-ed25519-private-keys.v1",
            "active_kid": "stage-ed-current",
            "keys": {
                "stage-ed-current": {
                    "status": "active",
                    "private_key_b64": _b64url_encode(private_raw),
                    "not_before": now - 300,
                    "not_after": not_after,
                }
            },
        },
        0o600,
    )
    _write_json(
        root / "p2s-public-keys.json",
        {
            "schema_version": "p2s-portal-ed25519-public-keys.v1",
            "keys": {
                "stage-ed-current": {
                    "status": "active",
                    "public_key_b64": _b64url_encode(public_raw),
                    "not_before": now - 300,
                    "not_after": not_after,
                }
            },
        },
        0o644,
    )

    subjects: dict[str, dict] = {}
    audit_events: list[dict] = []
    for source_subject, (role, tenant) in SYNTHETIC_IDENTITIES.items():
        pseudonym = pseudonymize_validated_subject(
            source_subject,
            subject_key_path=str(subject_key_path),
            now=now,
        )
        subjects[pseudonym] = {
            "role": role,
            "tenant": tenant,
            "active": True,
            "grant_version": 1,
            "expires_at": not_after,
        }
        audit_events.append(
            {
                "event_id": f"evt_stage_{role}_{len(audit_events) + 1}",
                "subject": pseudonym,
                "action": "grant",
                "role": role,
                "grant_version": 1,
                "actor_ref": "p0-6i-b3-synthetic-fixture",
                "occurred_at": now,
            }
        )
    _write_json(
        root / "role-directory.json",
        {
            "schema_version": "p2s-role-directory.v1",
            "evidence_label": "L4-stage-only-synthetic",
            "audience": "paper2skills",
            "roles": {
                "visitor": {"label": "访客", "authenticated": False},
                "feishu_user": {"label": "普通登录用户", "authenticated": True},
                "enterprise_pilot": {"label": "企业试点用户", "authenticated": True},
            },
            "subjects": subjects,
            "audit_events": audit_events,
        },
        0o644,
    )
    session_secret_path = root / "portal-session-secret.txt"
    session_secret_path.write_text(_b64url_encode(os.urandom(48)), encoding="ascii")
    session_secret_path.chmod(0o600)
    _write_json(
        root / "fixture-summary.json",
        {
            "evidence_label": "synthetic-stage-only",
            "identity_count": len(SYNTHETIC_IDENTITIES),
            "roles": sorted({role for role, _tenant in SYNTHETIC_IDENTITIES.values()}),
            "contains_production_identity": False,
            "expires_at": not_after,
        },
        0o600,
    )
    print(json.dumps({"fixture_count": len(SYNTHETIC_IDENTITIES), "expires_at": not_after}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
