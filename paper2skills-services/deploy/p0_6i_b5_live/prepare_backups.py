#!/usr/bin/env python3
"""Materialize three exact, independently verifiable B5 rollback units."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
import stat
import subprocess


BACKUP_ROOT = Path("/opt/paper2skills/backups/p0-6i-b5-20260814T102750Z")
EXPECTED_PORTAL_SOURCE_SHA = "d5ba39a919c51d0bbc92289c27cd51951f8c290ae8416e4d6b293d170e449f2c"
EXPECTED_SKILLS_SHA = "d624fe73f4ef4e5c39e68dcf2d0fe0002ab0a00313cde5b760cab0f15192877d"
EXPECTED_PORTAL_IMAGE = "sha256:dc2d916113703f57da1cf93ba806cd482dce98f6821b70d1cb5aa036f2553c65"

P2S_FILES = (
    "app.py",
    "capabilities.json",
    "feishu_oauth.py",
    "requirements.txt",
    "portal_identity.py",
    "portal_identity_v2.py",
    "portal_identity_issuer.py",
    "portal_identity_http.py",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def output(command: list[str]) -> str:
    return subprocess.check_output(command, text=True).strip()


def copy_regular(source: Path, target: Path) -> None:
    metadata = source.lstat()
    if stat.S_ISLNK(metadata.st_mode) or not stat.S_ISREG(metadata.st_mode):
        raise SystemExit(f"backup_source_invalid:{source}")
    shutil.copyfile(source, target)
    target.chmod(0o600)


def write_sums(unit: Path) -> dict[str, str]:
    files = sorted(
        path for path in unit.rglob("*") if path.is_file() and path.name != "SHA256SUMS"
    )
    checksums = {str(path.relative_to(unit)): sha256(path) for path in files}
    (unit / "SHA256SUMS").write_text(
        "".join(f"{digest}  {name}\n" for name, digest in checksums.items()),
        encoding="ascii",
    )
    (unit / "SHA256SUMS").chmod(0o600)
    return checksums


def main() -> int:
    if BACKUP_ROOT.exists() or BACKUP_ROOT.is_symlink():
        raise SystemExit("backup_root_already_exists")
    portal_source_sha = output(
        ["docker", "exec", "lute_portal_auth", "sha256sum", "/app/app.py"]
    ).split()[0]
    portal_image = output(
        ["docker", "inspect", "--format", "{{.Image}}", "lute_portal_auth"]
    )
    skills_path = Path("/opt/ai-video/deploy/lighthouse/skills.conf")
    if portal_source_sha != EXPECTED_PORTAL_SOURCE_SHA:
        raise SystemExit("portal_source_preflight_drift")
    if portal_image != EXPECTED_PORTAL_IMAGE:
        raise SystemExit("portal_image_preflight_drift")
    if sha256(skills_path) != EXPECTED_SKILLS_SHA:
        raise SystemExit("skills_preflight_drift")

    portal = BACKUP_ROOT / "portal"
    p2s = BACKUP_ROOT / "p2s"
    skills = BACKUP_ROOT / "skills"
    for unit in (portal, p2s, skills):
        unit.mkdir(parents=True, mode=0o700)
        unit.chmod(0o700)

    compose = Path("/opt/ai-video/deploy/lighthouse/docker-compose.prod.yml")
    copy_regular(compose, portal / compose.name)
    (portal / "active-image-id.txt").write_text(portal_image + "\n", encoding="ascii")
    (portal / "active-image-id.txt").chmod(0o600)
    subprocess.check_call(
        ["docker", "image", "save", "--output", str(portal / "active-image.tar"), portal_image]
    )
    (portal / "active-image.tar").chmod(0o600)

    service_root = Path("/opt/paper2skills/service")
    state = {}
    for name in P2S_FILES:
        source = service_root / name
        if source.exists() or source.is_symlink():
            copy_regular(source, p2s / name)
            state[name] = "present"
        else:
            marker = p2s / f"{name}.absent"
            marker.touch(mode=0o600)
            state[name] = "absent"
    reports_db = service_root / "reports.db"
    copy_regular(reports_db, p2s / "reports.db")
    with sqlite3.connect(f"file:{reports_db}?mode=ro", uri=True) as connection:
        integrity = connection.execute("PRAGMA integrity_check").fetchone()[0]
        table_count = connection.execute(
            "SELECT COUNT(*) FROM sqlite_master WHERE type='table'"
        ).fetchone()[0]
    if integrity != "ok":
        raise SystemExit("reports_db_integrity_failed")

    dropin_root = Path("/etc/systemd/system/p2s-service.service.d")
    for name in ("p0-6c-identity.conf", "p0-6i-b5-identity.conf"):
        source = dropin_root / name
        if source.exists() or source.is_symlink():
            copy_regular(source, p2s / name)
            state[name] = "present"
        else:
            marker = p2s / f"{name}.absent"
            marker.touch(mode=0o600)
            state[name] = "absent"

    copy_regular(skills_path, skills / "skills.conf")
    sums = {
        "portal": write_sums(portal),
        "p2s": write_sums(p2s),
        "skills": write_sums(skills),
    }
    manifest = {
        "gate": "P0-6I-B5",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "backup_root": str(BACKUP_ROOT),
        "independent_units": ["portal", "p2s", "skills"],
        "portal_source_sha256": portal_source_sha,
        "portal_image_id": portal_image,
        "skills_sha256": sha256(skills_path),
        "p2s_file_states": state,
        "reports_db": {
            "sha256": sha256(reports_db),
            "integrity": integrity,
            "table_count": table_count,
            "content_read": False,
        },
        "unit_checksums": sums,
    }
    (BACKUP_ROOT / "backup-manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (BACKUP_ROOT / "backup-manifest.json").chmod(0o600)
    BACKUP_ROOT.chmod(0o700)
    print(json.dumps({
        "backup_materialized": True,
        "units": 3,
        "portal_image_archived": True,
        "reports_db_integrity": integrity,
        "raw_data_read": False,
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
