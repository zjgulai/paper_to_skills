#!/usr/bin/env python3
"""Capture non-secret production state around the isolated B4 gate."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess


ACTIVE_FILES = (
    "/opt/paper2skills/service/app.py",
    "/opt/paper2skills/service/feishu_oauth.py",
    "/opt/paper2skills/service/capabilities.json",
    "/opt/paper2skills/service/requirements.txt",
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


def lines_hash(raw: str) -> str:
    return hashlib.sha256("\n".join(sorted(raw.splitlines())).encode("utf-8")).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    resolved = args.output.resolve()
    if not str(resolved).startswith("/opt/paper2skills/staging/p0-6i-b4-"):
        raise SystemExit("unexpected receipt output")
    systemd = {}
    for line in output(
        [
            "systemctl",
            "show",
            "p2s-service.service",
            "--property=ActiveState,SubState,MainPID",
            "--no-pager",
        ]
    ).splitlines():
        key, value = line.split("=", 1)
        systemd[key] = value
    containers = {}
    for name in TARGET_CONTAINERS:
        raw = output(
            [
                "docker",
                "inspect",
                "--format",
                "{{.Id}}|{{.Image}}|{{.State.StartedAt}}|{{.RestartCount}}|{{.State.Running}}",
                name,
            ]
        )
        container_id, image_id, started_at, restarts, running = raw.split("|", 4)
        containers[name] = {
            "id": container_id,
            "image_id": image_id,
            "started_at": started_at,
            "restart_count": int(restarts),
            "running": running == "true",
        }
    container_set = output(
        ["docker", "ps", "-a", "--no-trunc", "--format", "{{.ID}} {{.Names}} {{.Image}}"]
    )
    image_set = output(
        [
            "docker",
            "image",
            "ls",
            "--no-trunc",
            "--digests",
            "--format",
            "{{.ID}} {{.Repository}}:{{.Tag}} {{.Digest}}",
        ]
    )
    portal_source_sha = output(
        ["docker", "exec", "lute_portal_auth", "sha256sum", "/app/app.py"]
    ).split()[0]
    payload = {
        "captured_at": datetime.now(timezone.utc).isoformat(),
        "active_file_sha256": {item: sha256(Path(item)) for item in ACTIVE_FILES},
        "portal_source_sha256": portal_source_sha,
        "p2s_service": systemd,
        "target_containers": containers,
        "all_container_set_sha256": lines_hash(container_set),
        "all_image_set_sha256": lines_hash(image_set),
        "secret_content_read": False,
    }
    resolved.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    resolved.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"captured": True, "output": str(resolved)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
