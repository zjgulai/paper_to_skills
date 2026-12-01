#!/usr/bin/env python3
"""Localhost-only P0-6E post-restart smoke and no-purge proof."""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sqlite3
import time
from urllib.error import HTTPError
from urllib.error import URLError
from urllib.request import Request, urlopen


BASE = "http://127.0.0.1:8765"


def request(path: str, method: str = "GET", payload: dict | None = None) -> tuple[int, dict]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = Request(
        BASE + path,
        data=data,
        method=method,
        headers={"Content-Type": "application/json"},
    )
    for attempt in range(20):
        try:
            with urlopen(req, timeout=5) as response:
                return response.status, json.loads(response.read())
        except HTTPError as exc:
            return exc.code, json.loads(exc.read())
        except URLError:
            if attempt == 19:
                raise
            time.sleep(0.25)
    raise RuntimeError("unreachable readiness loop")


def expect_unavailable(path: str, capability_id: str, method: str = "GET", payload: dict | None = None) -> None:
    status, body = request(path, method, payload)
    if status != 503 or body.get("error") != "capability_unavailable" or body.get("capability_id") != capability_id:
        raise RuntimeError(f"unexpected fail-closed response: {path}:{status}:{body}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    status, caps = request("/api/capabilities")
    if status != 200:
        raise RuntimeError(f"capability truth status: {status}")
    if (
        caps.get("schema_version") != "2026-08-13.v2"
        or caps.get("current_role") != "visitor"
        or caps.get("authenticated") is not False
        or caps.get("identity_mode") != "visitor_only"
        or caps.get("identity_contract") != "portal_visitor_fail_closed"
    ):
        raise RuntimeError("visitor capability truth mismatch")
    for capability_id in (
        "chat_analysis",
        "agent_analysis",
        "feishu_login",
        "feishu_automation",
        "feishu_event_ingest",
    ):
        item = caps["capabilities"][capability_id]
        if item["action_enabled"] is not False or item["effective_status"] != "unavailable":
            raise RuntimeError(f"capability not failed closed: {capability_id}")

    expect_unavailable("/api/chat", "chat_analysis", "POST", {"messages": []})
    expect_unavailable("/api/agent", "agent_analysis", "POST", {"agent_id": "agent-listing-doctor"})
    expect_unavailable("/auth/login", "feishu_login")
    expect_unavailable("/auth/callback?code=attacker&state=ignored", "feishu_login")
    expect_unavailable("/api/feishu-callback", "feishu_automation", "POST", {"action": {}})
    expect_unavailable("/api/feishu-event", "feishu_event_ingest", "POST", {"type": "url_verification", "challenge": "must-not-echo"})
    agent_body = {"session_key": "p0-6e-smoke-session", "agent_id": "agent-listing-doctor", "inputs": {}}
    expect_unavailable("/api/agent/check-limit", "agent_analysis", "POST", agent_body)
    expect_unavailable("/api/agent/record-usage", "agent_analysis", "POST", agent_body)

    status, privacy = request("/api/privacy/status")
    if status != 200 or privacy.get("retention_mutation_enabled") is not False:
        raise RuntimeError("retention mutation is not failed closed")

    cutoff = (datetime.now(timezone.utc) - timedelta(days=30)).isoformat()
    month = datetime.now(timezone.utc).strftime("%Y-%m")
    conn = sqlite3.connect("file:/opt/paper2skills/service/reports.db?mode=ro", uri=True)
    old_reports = conn.execute("SELECT COUNT(*) FROM agent_reports WHERE created_at < ?", (cutoff,)).fetchone()[0]
    old_usage = conn.execute("SELECT COUNT(*) FROM session_usage WHERE month < ?", (month,)).fetchone()[0]
    diagnosis_rows = conn.execute("SELECT COUNT(*) FROM diagnosis_runs").fetchone()[0]
    conn.close()
    if (old_reports, old_usage, diagnosis_rows) != (4, 2, 0):
        raise RuntimeError(f"pre-existing data not preserved: {(old_reports, old_usage, diagnosis_rows)}")

    receipt = {
        "capability_truth": "PASS",
        "identity_mode": "visitor_only",
        "failed_closed_endpoint_count": 8,
        "retention_mutation_enabled": False,
        "preexisting_old_reports_preserved": old_reports,
        "preexisting_old_usage_preserved": old_usage,
        "diagnosis_rows": diagnosis_rows,
        "localhost_only": True,
    }
    args.output.write_text(json.dumps(receipt, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(receipt, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
