#!/usr/bin/env python3
"""Generate synthetic B4 identity and subject-rotation fixtures."""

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
from portal_identity_http import _pseudonym


IDENTITIES = {
    "member@example.invalid": ("feishu_user", "tnt_stage_member", "dual"),
    "pilot@example.invalid": ("enterprise_pilot", "tnt_stage_pilot", "transition"),
    "replay@example.invalid": ("feishu_user", "tnt_stage_replay", "active"),
    "conflict@example.invalid": ("feishu_user", "tnt_stage_conflict", "conflict"),
}


def write_json(path: Path, payload: dict, mode: int) -> None:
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
    if not str(root).startswith("/opt/paper2skills/staging/p0-6i-b4-"):
        raise SystemExit("unexpected runtime root")
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    root.chmod(0o700)
    if stat.S_IMODE(root.stat().st_mode) != 0o700:
        raise SystemExit("runtime root must be 0700")
    now = int(time.time())
    not_after = now + 7200
    active_secret = os.urandom(32)
    transition_secret = os.urandom(32)
    write_json(
        root / "subject-keys.json",
        {
            "schema_version": "p2s-portal-subject-keys.v2",
            "active_kid": "stage-subject-active",
            "keys": {
                "stage-subject-active": {
                    "status": "active",
                    "secret_b64": _b64url_encode(active_secret),
                    "not_before": now - 300,
                    "not_after": not_after,
                },
                "stage-subject-previous": {
                    "status": "transition",
                    "secret_b64": _b64url_encode(transition_secret),
                    "not_before": now - 300,
                    "not_after": now + 3600,
                },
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
    write_json(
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
    write_json(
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
    subjects = {}
    audit_events = []
    for source, (role, tenant, migration) in IDENTITIES.items():
        encoded = source.encode("utf-8")
        active = _pseudonym(active_secret, encoded)
        previous = _pseudonym(transition_secret, encoded)
        mappings = []
        if migration in {"active", "dual", "conflict"}:
            mappings.append((active, role, tenant, 1))
        if migration in {"transition", "dual"}:
            mappings.append((previous, role, tenant, 1))
        elif migration == "conflict":
            mappings.append((previous, "enterprise_pilot", "tnt_stage_other", 2))
        for subject, mapped_role, mapped_tenant, grant_version in mappings:
            subjects[subject] = {
                "role": mapped_role,
                "tenant": mapped_tenant,
                "active": True,
                "grant_version": grant_version,
                "expires_at": not_after,
            }
            audit_events.append(
                {
                    "event_id": f"evt_b4_{len(audit_events) + 1}",
                    "subject": subject,
                    "action": "grant",
                    "role": mapped_role,
                    "grant_version": grant_version,
                    "actor_ref": "p0-6i-b4-synthetic-fixture",
                    "occurred_at": now,
                }
            )
    write_json(
        root / "role-directory.json",
        {
            "schema_version": "p2s-role-directory.v1",
            "evidence_label": "L4-stage-only-synthetic",
            "audience": "paper2skills",
            "roles": {
                "visitor": {"label": "visitor", "authenticated": False},
                "feishu_user": {"label": "member", "authenticated": True},
                "enterprise_pilot": {"label": "pilot", "authenticated": True},
            },
            "subjects": subjects,
            "audit_events": audit_events,
        },
        0o644,
    )
    (root / "portal-session-secret.txt").write_text(
        _b64url_encode(os.urandom(48)), encoding="ascii"
    )
    (root / "portal-session-secret.txt").chmod(0o600)
    write_json(
        root / "fixture-summary.json",
        {
            "evidence_label": "synthetic-stage-only",
            "login_identity_count": 5,
            "grant_identity_count": len(IDENTITIES),
            "rotation_cases": ["dual", "transition-only", "active-only", "conflict"],
            "contains_production_identity": False,
            "expires_at": not_after,
        },
        0o600,
    )
    print(json.dumps({"identity_cases": len(IDENTITIES), "expires_at": not_after}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
