#!/usr/bin/env python3
"""Capture a redacted, hash-bound B5 production state receipt."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
import stat
import subprocess
import urllib.request


RELEASE_RECEIPTS = Path("/opt/paper2skills/releases/p0-6i-b5-20260814T102750Z/receipts")
ACTIVE_FILES = (
    "/opt/paper2skills/service/app.py",
    "/opt/paper2skills/service/feishu_oauth.py",
    "/opt/paper2skills/service/capabilities.json",
    "/opt/paper2skills/service/requirements.txt",
    "/opt/paper2skills/service/portal_identity.py",
    "/opt/paper2skills/service/portal_identity_v2.py",
    "/opt/paper2skills/service/portal_identity_issuer.py",
    "/opt/paper2skills/service/portal_identity_http.py",
    "/opt/ai-video/deploy/lighthouse/skills.conf",
    "/opt/ai-video/deploy/lighthouse/docker-compose.prod.yml",
    "/etc/systemd/system/p2s-service.service.d/p0-6c-identity.conf",
    "/etc/systemd/system/p2s-service.service.d/p0-6i-b5-identity.conf",
)
IDENTITY_FILES = (
    "/opt/paper2skills/identity/portal/portal-session-secret.txt",
    "/opt/paper2skills/identity/portal/portal-private-keys.json",
    "/opt/paper2skills/identity/portal/subject-keys.json",
    "/opt/paper2skills/identity/portal/role-directory.json",
    "/opt/paper2skills/identity/p2s/p2s-public-keys.json",
    "/opt/paper2skills/identity/p2s/role-directory.json",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def output(command: list[str]) -> str:
    return subprocess.check_output(command, text=True).strip()


def file_fact(raw: str) -> dict:
    path = Path(raw)
    if not path.exists() and not path.is_symlink():
        return {"state": "absent"}
    metadata = path.lstat()
    if stat.S_ISLNK(metadata.st_mode) or not stat.S_ISREG(metadata.st_mode):
        return {"state": "invalid_file_type"}
    return {
        "state": "present",
        "sha256": sha256(path),
        "mode": f"{stat.S_IMODE(metadata.st_mode):04o}",
        "uid": metadata.st_uid,
        "gid": metadata.st_gid,
        "bytes": metadata.st_size,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    target = args.output.resolve()
    if target.parent != RELEASE_RECEIPTS:
        raise SystemExit("unexpected_receipt_path")
    target.parent.mkdir(parents=True, exist_ok=True)
    systemd = {}
    for line in output([
        "systemctl", "show", "p2s-service.service",
        "--property=ActiveState,SubState,MainPID,User,Environment", "--no-pager",
    ]).splitlines():
        key, value = line.split("=", 1)
        if key == "Environment":
            systemd["identity_mode_v2_configured"] = "P2S_IDENTITY_MODE=portal_assertion_v2" in value
            systemd["retention_mutation_disabled"] = "P2S_RETENTION_MUTATION_ENABLED=0" in value
        else:
            systemd[key] = value
    containers = {}
    for name in ("lute_portal_auth", "ai_video_nginx"):
        raw = output([
            "docker", "inspect", "--format",
            "{{.Id}}|{{.Image}}|{{.State.StartedAt}}|{{.RestartCount}}|{{.State.Running}}|{{.State.Health.Status}}",
            name,
        ])
        container_id, image_id, started_at, restarts, running, health = raw.split("|", 5)
        containers[name] = {
            "id": container_id,
            "image_id": image_id,
            "started_at": started_at,
            "restart_count": int(restarts),
            "running": running == "true",
            "health": health,
        }
    reports_db = Path("/opt/paper2skills/service/reports.db")
    with sqlite3.connect(f"file:{reports_db}?mode=ro", uri=True) as connection:
        integrity = connection.execute("PRAGMA integrity_check").fetchone()[0]
        table_count = connection.execute(
            "SELECT COUNT(*) FROM sqlite_master WHERE type='table'"
        ).fetchone()[0]
        row_counts = {
            name: connection.execute(f'SELECT COUNT(*) FROM "{name}"').fetchone()[0]
            for (name,) in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
            ).fetchall()
            if name != "sqlite_sequence"
        }
    with urllib.request.urlopen(
        "https://skills.lute-tlz-dddd.top/api/capabilities", timeout=8
    ) as response:
        public = json.loads(response.read())
    payload = {
        "gate": "P0-6I-B5",
        "captured_at": datetime.now(timezone.utc).isoformat(),
        "active_files": {path: file_fact(path) for path in ACTIVE_FILES},
        "identity_files": {path: file_fact(path) for path in IDENTITY_FILES},
        "identity_secret_content_recorded": False,
        "portal_source_sha256": output(
            ["docker", "exec", "lute_portal_auth", "sha256sum", "/app/app.py"]
        ).split()[0],
        "portal_label": output([
            "docker", "inspect", "--format", "{{index .Config.Labels \"org.paper2skills.gate\"}}", "lute_portal_auth"
        ]),
        "p2s_service": systemd,
        "target_containers": containers,
        "reports_db": {
            "sha256": sha256(reports_db),
            "integrity": integrity,
            "table_count": table_count,
            "row_counts": row_counts,
            "row_content_read": False,
        },
        "anonymous_public_capability": {
            "current_role": public.get("current_role"),
            "authenticated": public.get("authenticated"),
            "identity_mode": public.get("identity_mode"),
        },
    }
    target.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    target.chmod(0o644)
    print(json.dumps({"captured": True, "output": str(target)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
