#!/usr/bin/env python3
"""Capture only non-secret active-state evidence before/after B3 staging."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from datetime import datetime, timezone


ACTIVE_FILES = (
    "/opt/paper2skills/service/app.py",
    "/opt/paper2skills/service/feishu_oauth.py",
    "/opt/paper2skills/service/capabilities.json",
    "/opt/ai-video/deploy/lighthouse/skills.conf",
    "/opt/ai-video/deploy/lighthouse/auth_gate.conf",
    "/opt/ai-video/deploy/lighthouse/nginx.conf",
)
TARGET_CONTAINERS = ("lute_portal_auth", "ai_video_nginx")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def output(command: list[str]) -> str:
    return subprocess.check_output(command, text=True).strip()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    resolved_output = args.output.resolve()
    if not str(resolved_output).startswith("/opt/paper2skills/staging/p0-6i-b3-"):
        raise SystemExit("unexpected receipt output")
    systemd_fields = {}
    raw_systemd = output(
        [
            "systemctl",
            "show",
            "p2s-service.service",
            "--property=ActiveState,SubState,MainPID",
            "--no-pager",
        ]
    )
    for line in raw_systemd.splitlines():
        key, value = line.split("=", 1)
        systemd_fields[key] = value
    containers = {}
    for name in TARGET_CONTAINERS:
        raw = output(
            [
                "docker",
                "inspect",
                "--format",
                "{{.Id}}|{{.State.StartedAt}}|{{.RestartCount}}|{{.State.Running}}",
                name,
            ]
        )
        container_id, started_at, restarts, running = raw.split("|", 3)
        containers[name] = {
            "id": container_id,
            "started_at": started_at,
            "restart_count": int(restarts),
            "running": running == "true",
        }
    container_set = output(
        ["docker", "ps", "-a", "--no-trunc", "--format", "{{.ID}} {{.Names}} {{.Image}}"]
    )
    payload = {
        "captured_at": datetime.now(timezone.utc).isoformat(),
        "active_file_sha256": {item: sha256(Path(item)) for item in ACTIVE_FILES},
        "p2s_service": systemd_fields,
        "target_containers": containers,
        "all_container_set_sha256": hashlib.sha256(
            "\n".join(sorted(container_set.splitlines())).encode("utf-8")
        ).hexdigest(),
        "secret_content_read": False,
    }
    resolved_output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    resolved_output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"output": str(resolved_output), "captured": True}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
