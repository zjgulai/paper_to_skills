#!/usr/bin/env python3
"""Append one redacted B6 canary observation sample."""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import sys


B5_SCRIPTS = Path("/opt/paper2skills/releases/p0-6i-b5-20260814T102750Z/scripts")
B6_RECEIPTS = Path("/opt/paper2skills/releases/p0-6i-b6-20260814T110445Z/receipts")
OBSERVATIONS = B6_RECEIPTS / "CANARY_OBSERVATIONS.jsonl"
PORTAL_ROLE = Path("/opt/paper2skills/identity/portal/role-directory.json")
P2S_ROLE = Path("/opt/paper2skills/identity/p2s/role-directory.json")
REPORTS_DB = Path("/opt/paper2skills/service/reports.db")
EXPECTED_GATE = "P0-6I-B6-CANARY-OBSERVE-AUTHORIZED"
GRANT_STARTED_AT = 1786703839
EXPECTED_PORTAL_SOURCE = "86313d5edeb7ad46a9a9d774d024eb5faed955ac9400f1cc5941b94804b75d04"
EXPECTED_P2S_APP = "226e241f42dce9454a1ac3bf007c6f8dde019b600b4a7bf471e382df238f057e"
EXPECTED_SKILLS = "30bdc564a21cc3fde04a461d272fccf0eb3155178767ad70e7ac940ed8d24492"
EXPECTED_REPORTS = "ee30d5153b00094731e37e98859e0407b3b10838d0b71a2dd55715618382b466"


def output(command: list[str]) -> str:
    return subprocess.check_output(command, text=True).strip()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def append_sample(sample: dict) -> None:
    B6_RECEIPTS.mkdir(parents=True, exist_ok=True)
    with OBSERVATIONS.open("a", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        handle.write(json.dumps(sample, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    OBSERVATIONS.chmod(0o644)


def main() -> int:
    if os.geteuid() != 0:
        raise SystemExit("root_required")
    if os.environ.get("P2S_B6_OBSERVATION_GATE") != EXPECTED_GATE:
        raise SystemExit("observation_not_authorized")
    sys.path.insert(0, str(B5_SCRIPTS))
    from public_canary_matrix import json_body, make_cookie, portal_ip, request

    now = int(datetime.now(timezone.utc).timestamp())
    roles = json.loads(PORTAL_ROLE.read_text(encoding="utf-8"))
    subjects = roles.get("subjects", {})
    if len(subjects) != 1:
        raise SystemExit("single_subject_required")
    record = next(iter(subjects.values()))
    expiry = record.get("expires_at")
    if type(expiry) is not int:
        raise SystemExit("grant_expiry_invalid")
    phase = "pre_expiry" if now < expiry else "post_expiry"
    expected_role = "feishu_user" if phase == "pre_expiry" else "visitor"
    expected_authenticated = phase == "pre_expiry"

    cookie = make_cookie()
    anonymous = request("skills.lute-tlz-dddd.top", "/api/capabilities")
    canary = request("skills.lute-tlz-dddd.top", "/api/capabilities", cookie=cookie)
    anonymous_body = json_body(anonymous)
    canary_body = json_body(canary)
    identity = request(
        portal_ip(),
        "/portal/identity",
        cookie=cookie,
        headers={"X-P2S-Original-Method": "GET", "X-P2S-Original-URI": "/api/capabilities"},
        https=False,
        port=8787,
    )
    assertion = identity[1].get("x-p2s-identity-assertion", "")
    replay = {"assertion_present": bool(assertion), "first_use_role": None, "second_use_role": None}
    if assertion:
        first = request(
            "127.0.0.1", "/api/capabilities",
            headers={"X-P2S-Identity-Assertion": assertion}, https=False, port=8765,
        )
        second = request(
            "127.0.0.1", "/api/capabilities",
            headers={"X-P2S-Identity-Assertion": assertion}, https=False, port=8765,
        )
        replay["first_use_role"] = json_body(first).get("current_role")
        replay["second_use_role"] = json_body(second).get("current_role")

    portal_source = output(
        ["docker", "exec", "lute_portal_auth", "sha256sum", "/app/app.py"]
    ).split()[0]
    p2s_app = sha256(Path("/opt/paper2skills/service/app.py"))
    skills_host = sha256(Path("/opt/ai-video/deploy/lighthouse/skills.conf"))
    skills_container = output(
        ["docker", "exec", "ai_video_nginx", "sha256sum", "/etc/nginx/skills.conf"]
    ).split()[0]
    reports_sha = sha256(REPORTS_DB)

    journal = output([
        "journalctl", "-u", "p2s-service.service", f"--since=@{GRANT_STARTED_AT}",
        "--no-pager", "-o", "cat",
    ])
    statuses = Counter(
        match.group(1) for match in re.finditer(r'HTTP/1[.]1" ([1-5][0-9][0-9])', journal)
    )
    four_xx = sum(count for status, count in statuses.items() if status.startswith("4"))
    five_xx = sum(count for status, count in statuses.items() if status.startswith("5"))
    main_pid = output(["systemctl", "show", "p2s-service.service", "-p", "MainPID", "--value"])
    p2s_process = output(["ps", "-p", main_pid, "-o", "pcpu=,rss="])
    docker_stats = {}
    for name in ("lute_portal_auth", "ai_video_nginx"):
        cpu, memory = output([
            "docker", "stats", "--no-stream", "--format", "{{.CPUPerc}}|{{.MemUsage}}", name
        ]).split("|", 1)
        docker_stats[name] = {"cpu": cpu, "memory": memory}

    replay_db = Path("/opt/paper2skills/identity/p2s/runtime/replay.db")
    replay_db_fact = {"present": replay_db.exists()}
    if replay_db.exists():
        with sqlite3.connect(f"file:{replay_db}?mode=ro", uri=True) as connection:
            replay_db_fact.update({
                "integrity": connection.execute("PRAGMA integrity_check").fetchone()[0],
                "row_count": connection.execute("SELECT COUNT(*) FROM portal_assertion_replay").fetchone()[0],
                "row_content_read": False,
            })

    checks = {
        "anonymous_visitor": anonymous[0] == 200 and anonymous_body.get("current_role") == "visitor",
        "canary_expected_role": canary[0] == 200
        and canary_body.get("current_role") == expected_role
        and canary_body.get("authenticated") is expected_authenticated,
        "expiry_behavior": (bool(assertion) and phase == "pre_expiry")
        or (not assertion and phase == "post_expiry"),
        "replay_fails_closed": (replay["first_use_role"] == "feishu_user" and replay["second_use_role"] == "visitor")
        if phase == "pre_expiry" else not assertion,
        "role_directories_equal": sha256(PORTAL_ROLE) == sha256(P2S_ROLE),
        "portal_source_exact": portal_source == EXPECTED_PORTAL_SOURCE,
        "p2s_app_exact": p2s_app == EXPECTED_P2S_APP,
        "skills_exact": skills_host == EXPECTED_SKILLS and skills_container == EXPECTED_SKILLS,
        "reports_db_exact": reports_sha == EXPECTED_REPORTS,
        "no_p2s_5xx_since_grant": five_xx == 0,
    }
    sample = {
        "gate": "P0-6I-B6",
        "observed_at": datetime.now(timezone.utc).isoformat(),
        "observed_epoch": now,
        "grant_started_at": GRANT_STARTED_AT,
        "grant_expires_at": expiry,
        "phase": phase,
        "grant_version": record.get("grant_version"),
        "account_count": 1,
        "account_or_subject_recorded": False,
        "enterprise_pilot_grant_count": 0,
        "public": {
            "anonymous": [anonymous[0], anonymous_body.get("current_role"), anonymous_body.get("authenticated")],
            "canary": [canary[0], canary_body.get("current_role"), canary_body.get("authenticated")],
        },
        "replay": replay,
        "health": {
            "portal": output(["docker", "inspect", "--format", "{{.State.Health.Status}}", "lute_portal_auth"]),
            "portal_restart_count": int(output(["docker", "inspect", "--format", "{{.RestartCount}}", "lute_portal_auth"])),
            "nginx": output(["docker", "inspect", "--format", "{{.State.Health.Status}}", "ai_video_nginx"]),
            "nginx_restart_count": int(output(["docker", "inspect", "--format", "{{.RestartCount}}", "ai_video_nginx"])),
            "p2s_active": output(["systemctl", "is-active", "p2s-service.service"]),
            "p2s_nrestarts": int(output(["systemctl", "show", "p2s-service.service", "-p", "NRestarts", "--value"])),
        },
        "resources": {"docker": docker_stats, "p2s_process_pcpu_rss_kb": p2s_process},
        "http_since_grant": {"status_counts": dict(sorted(statuses.items())), "4xx": four_xx, "5xx": five_xx},
        "hashes": {
            "portal_source": portal_source,
            "p2s_app": p2s_app,
            "skills_host": skills_host,
            "skills_container": skills_container,
            "reports_db": reports_sha,
        },
        "replay_db": replay_db_fact,
        "checks": checks,
        "result": "pass" if all(checks.values()) else "fail",
        "cookie_assertion_secret_or_row_content_recorded": False,
    }
    serialized = json.dumps(sample, sort_keys=True)
    if cookie in serialized or assertion and assertion in serialized:
        raise SystemExit("secret_material_in_receipt")
    append_sample(sample)
    print(serialized)
    return 0 if sample["result"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
