#!/usr/bin/env python3
"""Fail-closed B6 revoke/reactivate mutation for the one canary grant."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import tempfile
import time


PORTAL = Path("/opt/paper2skills/identity/portal/role-directory.json")
P2S = Path("/opt/paper2skills/identity/p2s/role-directory.json")
EXPECTED_ROLES = {"visitor", "feishu_user", "enterprise_pilot"}
EXPECTED_GATE = "P0-6I-B6-ROLE-MUTATION-AUTHORIZED"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_equal() -> dict:
    if sha256(PORTAL) != sha256(P2S):
        raise SystemExit("role_directory_split_brain")
    document = json.loads(PORTAL.read_text(encoding="utf-8"))
    if document.get("schema_version") != "p2s-role-directory.v1":
        raise SystemExit("role_directory_schema_invalid")
    if document.get("audience") != "paper2skills":
        raise SystemExit("role_directory_audience_invalid")
    if set(document.get("roles", {})) != EXPECTED_ROLES:
        raise SystemExit("role_inventory_invalid")
    subjects = document.get("subjects")
    if not isinstance(subjects, dict) or len(subjects) != 1:
        raise SystemExit("single_subject_required")
    if any(v.get("role") == "enterprise_pilot" for v in subjects.values() if isinstance(v, dict)):
        raise SystemExit("enterprise_pilot_forbidden")
    return document


def atomic_write(path: Path, payload: bytes, uid: int, gid: int) -> None:
    fd, temporary = tempfile.mkstemp(prefix=".role-directory-b6-", dir=path.parent)
    temporary_path = Path(temporary)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temporary_path, 0o600)
        os.chown(temporary_path, uid, gid)
        os.replace(temporary_path, path)
        directory_fd = os.open(path.parent, os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("revoke", "reactivate"), required=True)
    parser.add_argument("--backup-root", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    if os.geteuid() != 0:
        raise SystemExit("root_required")
    if os.environ.get("P2S_B6_ROLE_MUTATION_GATE") != EXPECTED_GATE:
        raise SystemExit("role_mutation_not_authorized")
    backup_root = args.backup_root.resolve()
    receipt = args.receipt.resolve()
    expected_backup_parent = Path("/opt/paper2skills/backups")
    expected_receipt_parent = Path("/opt/paper2skills/releases/p0-6i-b6-20260814T110445Z/receipts")
    if backup_root.parent != expected_backup_parent or not backup_root.name.startswith("p0-6i-b6-"):
        raise SystemExit("unexpected_backup_root")
    if receipt.parent != expected_receipt_parent:
        raise SystemExit("unexpected_receipt_path")

    document = load_equal()
    subject, record = next(iter(document["subjects"].items()))
    if not isinstance(record, dict) or record.get("role") != "feishu_user":
        raise SystemExit("canary_grant_invalid")
    if type(record.get("grant_version")) is not int or type(record.get("expires_at")) is not int:
        raise SystemExit("grant_metadata_invalid")
    before_version = record["grant_version"]
    before_active = record.get("active")
    now = int(time.time())

    if args.mode == "revoke":
        if before_active is not True or record["expires_at"] <= now:
            raise SystemExit("active_unexpired_grant_required")
        if backup_root.exists() or backup_root.is_symlink():
            raise SystemExit("backup_root_already_exists")
        backup_root.mkdir(mode=0o700)
        os.chown(backup_root, 0, 0)
        shutil.copy2(PORTAL, backup_root / "portal-role-directory.json")
        shutil.copy2(P2S, backup_root / "p2s-role-directory.json")
        for path in backup_root.iterdir():
            os.chmod(path, 0o600)
            os.chown(path, 0, 0)
        record["active"] = False
        document["evidence_label"] = "L4-authorized-production-b6-revoked"
        document["audit_events"].append(
            {
                "event_id": "evt_p0_6i_b6_single_account_revoke_v1",
                "subject": subject,
                "action": "revoke",
                "role": "feishu_user",
                "grant_version": before_version,
                "actor_ref": "p0-6i-b6-user-authorized-gate",
                "occurred_at": now,
            }
        )
        after_version = before_version
        after_active = False
    else:
        if before_active is not False:
            raise SystemExit("revoked_grant_required")
        if not backup_root.is_dir() or backup_root.is_symlink():
            raise SystemExit("revoke_backup_required")
        latest = document.get("audit_events", [])[-1]
        if not isinstance(latest, dict) or latest.get("action") != "revoke":
            raise SystemExit("latest_revoke_audit_required")
        after_version = before_version + 1
        record["active"] = True
        record["grant_version"] = after_version
        document["evidence_label"] = "L4-authorized-production-b6-reactivated-canary"
        document["audit_events"].append(
            {
                "event_id": "evt_p0_6i_b6_single_account_reactivate_v2",
                "subject": subject,
                "action": "update",
                "role": "feishu_user",
                "grant_version": after_version,
                "actor_ref": "p0-6i-b6-user-authorized-gate",
                "occurred_at": now,
            }
        )
        after_active = True

    payload = (json.dumps(document, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode()
    # p2s first is fail closed: during the tiny split window the Portal either emits
    # an assertion the verifier rejects, or emits no assertion at all.
    p2s_meta = P2S.stat()
    portal_meta = PORTAL.stat()
    atomic_write(P2S, payload, p2s_meta.st_uid, p2s_meta.st_gid)
    atomic_write(PORTAL, payload, portal_meta.st_uid, portal_meta.st_gid)
    if sha256(PORTAL) != sha256(P2S):
        raise SystemExit("role_directory_post_write_split_brain")
    if stat.S_IMODE(PORTAL.stat().st_mode) != 0o600 or stat.S_IMODE(P2S.stat().st_mode) != 0o600:
        raise SystemExit("role_directory_mode_drift")

    receipt.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "gate": "P0-6I-B6",
        "mode": args.mode,
        "executed_at": datetime.now(timezone.utc).isoformat(),
        "account_count": 1,
        "subject_recorded": False,
        "role": "feishu_user",
        "enterprise_pilot_grant_count": 0,
        "before_active": before_active,
        "after_active": after_active,
        "before_grant_version": before_version,
        "after_grant_version": after_version,
        "expires_at_unchanged": record["expires_at"],
        "role_directories_equal": True,
        "role_directory_sha256": sha256(PORTAL),
        "portal_mode": f"{stat.S_IMODE(PORTAL.stat().st_mode):04o}",
        "p2s_mode": f"{stat.S_IMODE(P2S.stat().st_mode):04o}",
    }
    receipt.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.chmod(receipt, 0o644)
    print(json.dumps({
        "mode": args.mode,
        "account_count": 1,
        "subject_recorded": False,
        "role": "feishu_user",
        "after_active": after_active,
        "after_grant_version": after_version,
        "expires_at": record["expires_at"],
        "role_directories_equal": True,
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
