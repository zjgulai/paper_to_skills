#!/usr/bin/env python3
"""Fail-closed public route smoke for P0-6I-A2."""

from __future__ import annotations

import argparse
import json
import ssl
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path


BASE_URL = "https://skills.lute-tlz-dddd.top"
PORTAL_LOGIN = "https://lute-tlz-dddd.top/login.html?next="

TARGET_PUBLIC = {
    "/": "证据型业务诊断",
    "/index.html": "证据型业务诊断",
    "/diagnostic.html": "诊断中心",
    "/agents.html": "智能体广场",
    "/capabilities.html": "能力与权限说明",
    "/privacy.html": "隐私",
    "/pricing.html": "先确认能交付什么",
    "/ai-roadmap.html": "AI",
    "/maturity-report.html": "成熟度",
    "/chat.html": "在线分析未开放",
    "/skills/index.html": "Skills",
    "/domains/index.html": "按领域浏览",
    "/topics/index.html": "按主题浏览",
    "/graph/overview.html": "技能关系图谱",
    "/playbooks/index.html": "场景手册",
    "/solutions/index.html": "方案库",
    "/workflows/index.html": "业务工作流",
}

TARGET_ASSETS = (
    "/assets/playbook-data.js",
    "/assets/playbook-data.json",
    "/assets/style.css",
    "/build-report.json",
)

PROTECTED_REDIRECTS = (
    "/settings.html",
    "/settings.html?gate_probe=1",
    "/agent-report.html",
    "/auth/",
    "/__p0_6i_a2_unknown__",
)

SENSITIVE_NON_PUBLIC = (
    "/.env",
    "/.git/config",
    "/reports.db",
)


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def request(opener, path, *, method="GET", payload=None, headers=None):
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    request_headers = {"User-Agent": "p0-6i-a2-gate/1.0"}
    if body is not None:
        request_headers["Content-Type"] = "application/json"
    if headers:
        request_headers.update(headers)
    req = urllib.request.Request(
        BASE_URL + path,
        data=body,
        method=method,
        headers=request_headers,
    )
    try:
        with opener.open(req, timeout=10) as response:
            raw = response.read(250000)
            return response.status, response.headers.get("Location", ""), raw
    except urllib.error.HTTPError as exc:
        return exc.code, exc.headers.get("Location", ""), exc.read(250000)
    except Exception as exc:
        return 0, "", type(exc).__name__.encode("ascii", "replace")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--expect", choices=("baseline", "target"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    context = ssl.create_default_context()
    opener = urllib.request.build_opener(
        urllib.request.HTTPSHandler(context=context), NoRedirect()
    )
    failures = []
    checks = []

    def check(name, path, expected, *, marker=None, method="GET", payload=None, headers=None):
        status, location, raw = request(
            opener, path, method=method, payload=payload, headers=headers
        )
        row = {
            "name": name,
            "path": path,
            "status": status,
            "expected": sorted(expected),
        }
        if location:
            row["location"] = location
        ok = status in expected
        decoded = raw.decode("utf-8", "replace")
        if marker is not None:
            row["marker"] = marker
            row["marker_present"] = marker in decoded
            ok = ok and row["marker_present"]
        if status == 302:
            row["portal_redirect"] = location.startswith(PORTAL_LOGIN)
            ok = ok and row["portal_redirect"]
        row["pass"] = ok
        checks.append(row)
        if not ok:
            failures.append(name)
        return status, raw

    target_only = tuple(TARGET_PUBLIC)
    if args.expect == "baseline":
        for path in target_only:
            if path.startswith("/skills/"):
                check("baseline_public_skill", path, {200}, marker=TARGET_PUBLIC[path])
            else:
                check("baseline_portal_protected", path, {302})
    else:
        for path, marker in TARGET_PUBLIC.items():
            check("target_public", path, {200}, marker=marker)

    for path in TARGET_ASSETS:
        if args.expect == "baseline" and path.startswith("/assets/playbook-data."):
            check("baseline_portal_protected_asset", path, {302})
        else:
            check("public_asset", path, {200})

    for path in PROTECTED_REDIRECTS:
        check("protected_redirect", path, {302})

    for path in SENSITIVE_NON_PUBLIC:
        check("sensitive_non_public", path, {302, 404})

    status, raw = check("capability_truth", "/api/capabilities", {200})
    if status == 200:
        try:
            capability = json.loads(raw)
        except Exception:
            capability = {}
        identity_ok = (
            capability.get("current_role") == "visitor"
            and capability.get("identity_mode") == "visitor_only"
        )
        checks.append(
            {
                "name": "capability_identity",
                "current_role": capability.get("current_role"),
                "identity_mode": capability.get("identity_mode"),
                "pass": identity_ok,
            }
        )
        if not identity_ok:
            failures.append("capability_identity")

    check(
        "chat_fail_closed",
        "/api/chat",
        {503},
        method="POST",
        payload={"message": "gate-smoke"},
    )
    check(
        "agent_fail_closed",
        "/api/agent",
        {503},
        method="POST",
        payload={"agent_id": "agent-supply-sentinel", "input": {}},
    )
    check(
        "client_original_uri_spoof",
        "/api/capabilities",
        {400},
        headers={"X-Original-URI": "/forged"},
    )

    receipt = {
        "gate_id": "P0-6I-A2",
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "expect": args.expect,
        "result": "PASS" if not failures else "FAIL",
        "failures": failures,
        "checks": checks,
    }
    args.output.write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"expect": args.expect, "result": receipt["result"], "checks": len(checks)}), flush=True)
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
