#!/usr/bin/env python3
"""Verify the already-activated B5 Portal without reading secret values."""

from __future__ import annotations

import json
import subprocess


EXPECTED_IMAGE = "sha256:9bf798e8875e36fc332f427f16d36ac415a5b072a190058afc28f64b2a72c28a"
EXPECTED_SOURCE = "86313d5edeb7ad46a9a9d774d024eb5faed955ac9400f1cc5941b94804b75d04"


def output(command: list[str]) -> str:
    return subprocess.check_output(command, text=True).strip()


def main() -> int:
    raw = json.loads(output(["docker", "inspect", "lute_portal_auth"]))[0]
    image = raw["Image"]
    health = raw["State"]["Health"]["Status"]
    running = raw["State"]["Running"]
    restart_count = raw["RestartCount"]
    labels = raw["Config"].get("Labels", {})
    mounts = {item["Destination"]: item for item in raw["Mounts"]}
    env = {}
    for item in raw["Config"].get("Env", []):
        key, separator, value = item.partition("=")
        if separator and key in {"PORTAL_SESSION_SECRET", "PORTAL_SESSION_SECRET_FILE"}:
            env[key] = value
    source = output(["docker", "exec", "lute_portal_auth", "sha256sum", "/app/app.py"]).split()[0]
    output([
        "docker", "exec", "lute_portal_auth", "python", "-c",
        'import json,urllib.request; assert json.loads(urllib.request.urlopen("http://127.0.0.1:8787/health", timeout=2).read())["ok"] is True',
    ])
    assert image == EXPECTED_IMAGE
    assert source == EXPECTED_SOURCE
    assert running is True and health == "healthy" and restart_count == 0
    assert labels.get("org.paper2skills.gate") == "p0-6i-b5-authorized-canary"
    assert mounts["/run/p2s-identity"]["RW"] is False
    assert mounts["/app/.portal.htpasswd"]["RW"] is False
    assert env.get("PORTAL_SESSION_SECRET") == ""
    assert env.get("PORTAL_SESSION_SECRET_FILE") == "/run/p2s-identity/portal-session-secret.txt"
    print(json.dumps({
        "portal_activated": True,
        "container_running": running,
        "container_health": health,
        "restart_count": restart_count,
        "image_id": image,
        "source_sha256": source,
        "identity_mount_read_only": True,
        "htpasswd_mount_read_only": True,
        "session_env_secret_removed": True,
        "health_probe_scope": "inside-container-loopback",
        "first_activation_harness_false_negative": "host port 8787 is intentionally unpublished",
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
