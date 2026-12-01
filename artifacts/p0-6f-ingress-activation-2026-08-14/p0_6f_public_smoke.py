#!/usr/bin/env python3
"""P0-6F anonymous public ingress smoke without reading browser credentials."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import HTTPRedirectHandler, Request, build_opener


BASE = "https://skills.lute-tlz-dddd.top"


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


OPENER = build_opener(NoRedirect)


def request(path: str, method: str = "GET", payload: dict | None = None, headers: dict | None = None):
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    merged = {"Content-Type": "application/json", "User-Agent": "p2s-p0-6f-smoke/1.0"}
    merged.update(headers or {})
    req = Request(BASE + path, data=body, method=method, headers=merged)
    try:
        with OPENER.open(req, timeout=8) as response:
            return response.status, {key.lower(): value for key, value in response.headers.items()}, response.read()
    except HTTPError as exc:
        return exc.code, {key.lower(): value for key, value in exc.headers.items()}, exc.read()


def expect_json(path: str, expected_status: int, capability_id: str | None = None, method: str = "GET", payload: dict | None = None):
    status, _headers, body = request(path, method, payload)
    if status != expected_status:
        raise RuntimeError(f"unexpected status {path}: {status}")
    data = json.loads(body)
    if capability_id and (
        data.get("error") != "capability_unavailable"
        or data.get("capability_id") != capability_id
    ):
        raise RuntimeError(f"unexpected fail-closed body {path}: {data}")
    return data


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    root_status, root_headers, _body = request("/")
    if root_status != 302 or "lute-tlz-dddd.top/login.html" not in root_headers.get("location", ""):
        raise RuntimeError("normal Portal boundary mismatch")
    spoof_status, _headers, _body = request(
        "/", headers={"X-Original-URI": "/api/v1/health"}
    )
    if spoof_status != 400:
        raise RuntimeError(f"client header bypass remains: {spoof_status}")

    caps = expect_json("/api/capabilities", 200)
    if (
        caps.get("schema_version") != "2026-08-13.v2"
        or caps.get("current_role") != "visitor"
        or caps.get("identity_mode") != "visitor_only"
    ):
        raise RuntimeError("public capability truth mismatch")
    expect_json("/api/chat", 503, "chat_analysis", "POST", {"messages": []})
    expect_json("/api/agent", 503, "agent_analysis", "POST", {"agent_id": "agent-listing-doctor"})

    build_status, _headers, build_body = request("/build-report.json")
    build_sha = hashlib.sha256(build_body).hexdigest()
    if build_status != 200 or build_sha != "0724df27cd0bc7c29790394f6d4d375befced09d966a500fbaae5bc9e22e56a1":
        raise RuntimeError("static build boundary changed")
    receipt = {
        "anonymous_portal_root": 302,
        "client_original_uri_spoof": 400,
        "public_capabilities": 200,
        "public_chat": 503,
        "public_agent": 503,
        "current_role": "visitor",
        "identity_mode": "visitor_only",
        "static_build_sha256": build_sha,
    }
    args.output.write_text(json.dumps(receipt, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(receipt, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
