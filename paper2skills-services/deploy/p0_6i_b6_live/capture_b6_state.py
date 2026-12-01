#!/usr/bin/env python3
"""Capture a redacted, hash-bound B6 production state snapshot."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import subprocess
import urllib.request


RECEIPT_ROOT = Path("/opt/paper2skills/releases/p0-6i-b6-20260814T110445Z/receipts")
PORTAL_ROLE = Path("/opt/paper2skills/identity/portal/role-directory.json")
P2S_ROLE = Path("/opt/paper2skills/identity/p2s/role-directory.json")


def output(command: list[str]) -> str:
    return subprocess.check_output(command, text=True).strip()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    target = args.output.resolve()
    if target.parent != RECEIPT_ROOT or not re.fullmatch(r"[A-Z0-9_-]+\.json", target.name):
        raise SystemExit("unexpected_receipt_path")

    inventory: dict[str, dict] = {}
    for line in output([
        "docker", "ps", "-a", "--no-trunc", "--format",
        "{{.Names}}|{{.ID}}|{{.Image}}|{{.Status}}",
    ]).splitlines():
        name, container_id, image, status = line.split("|", 3)
        inventory[name] = {
            "id": container_id,
            "image": image,
            "status": status,
        }

    targets: dict[str, dict] = {}
    for name in ("lute_portal_auth", "ai_video_nginx"):
        raw = output([
            "docker", "inspect", "--format",
            "{{.Id}}|{{.Image}}|{{.RestartCount}}|{{.State.Running}}|{{.State.Health.Status}}",
            name,
        ])
        container_id, image_id, restarts, running, health = raw.split("|", 4)
        targets[name] = {
            "id": container_id,
            "image_id": image_id,
            "restart_count": int(restarts),
            "running": running == "true",
            "health": health,
        }

    role_document = json.loads(PORTAL_ROLE.read_text(encoding="utf-8"))
    subjects = role_document.get("subjects", {})
    grants = [record for record in subjects.values() if isinstance(record, dict)]
    reports_db = Path("/opt/paper2skills/service/reports.db")
    with sqlite3.connect(f"file:{reports_db}?mode=ro", uri=True) as connection:
        integrity = connection.execute("PRAGMA integrity_check").fetchone()[0]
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
    systemd_environment = output([
        "systemctl", "show", "p2s-service.service", "-p", "Environment", "--value"
    ])
    payload = {
        "gate": "P0-6I-B6",
        "phase": args.phase,
        "captured_at": datetime.now(timezone.utc).isoformat(),
        "docker_inventory": inventory,
        "docker_container_count": len(inventory),
        "target_containers": targets,
        "portal_source_sha256": output(
            ["docker", "exec", "lute_portal_auth", "sha256sum", "/app/app.py"]
        ).split()[0],
        "skills_host_sha256": sha256(Path("/opt/ai-video/deploy/lighthouse/skills.conf")),
        "skills_container_sha256": output(
            ["docker", "exec", "ai_video_nginx", "sha256sum", "/etc/nginx/skills.conf"]
        ).split()[0],
        "p2s": {
            "active": output(["systemctl", "is-active", "p2s-service.service"]),
            "app_sha256": sha256(Path("/opt/paper2skills/service/app.py")),
            "identity_mode_v2": "P2S_IDENTITY_MODE=portal_assertion_v2" in systemd_environment,
            "retention_mutation_disabled": "P2S_RETENTION_MUTATION_ENABLED=0" in systemd_environment,
        },
        "reports_db": {
            "sha256": sha256(reports_db),
            "integrity": integrity,
            "row_counts": row_counts,
            "row_content_read": False,
        },
        "role_directory": {
            "portal_p2s_equal": sha256(PORTAL_ROLE) == sha256(P2S_ROLE),
            "sha256": sha256(PORTAL_ROLE),
            "subject_count": len(subjects),
            "active_feishu_user_count": sum(
                record.get("active") is True and record.get("role") == "feishu_user"
                for record in grants
            ),
            "enterprise_pilot_count": sum(
                record.get("role") == "enterprise_pilot" for record in grants
            ),
            "grant_versions": sorted(
                {record.get("grant_version") for record in grants if type(record.get("grant_version")) is int}
            ),
            "expires_at": sorted(
                {record.get("expires_at") for record in grants if type(record.get("expires_at")) is int}
            ),
            "subject_recorded": False,
        },
        "anonymous_public_capability": {
            "current_role": public.get("current_role"),
            "authenticated": public.get("authenticated"),
            "identity_mode": public.get("identity_mode"),
        },
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    target.chmod(0o644)
    print(json.dumps({
        "captured": True,
        "phase": args.phase,
        "docker_container_count": len(inventory),
        "reports_db_integrity": integrity,
        "role_subject_count": len(subjects),
        "role_subject_recorded": False,
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
