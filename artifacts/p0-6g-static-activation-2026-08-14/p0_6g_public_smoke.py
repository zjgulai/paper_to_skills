#!/usr/bin/env python3
"""Verify P0-6G public assets and unchanged fail-closed API boundaries."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import HTTPRedirectHandler, Request, build_opener


BASE = "https://skills.lute-tlz-dddd.top"
EXPECTED_ASSETS = {
    "/build-report.json": "4a5f01bfb83a152272c1011f69c14e84df15bd435b1465dec046d496d8cfe823",
    "/assets/capabilities.json": "2f7d7faaf0a0a85d4c18aaaeefcc0ba807c21a049b7437656f2132bc34b2025c",
    "/assets/capability-gate.js": "eb810951db155af4b1528c7308cdf25ec062929fe1d7776b33af697b33177138",
    "/assets/chat-page.js": "6af5ecb4185e7e5223a05b328199d017009666febc6597cf965e99270f4fafd3",
}


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


OPENER = build_opener(NoRedirect)


def request(path: str, method: str = "GET", payload: dict | None = None, headers: dict | None = None):
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    merged = {"Content-Type": "application/json", "User-Agent": "p2s-p0-6g-smoke/1.0", "Cache-Control": "no-cache"}
    merged.update(headers or {})
    req = Request(BASE + path, data=body, method=method, headers=merged)
    try:
        with OPENER.open(req, timeout=10) as response:
            return response.status, {key.lower(): value for key, value in response.headers.items()}, response.read()
    except HTTPError as exc:
        return exc.code, {key.lower(): value for key, value in exc.headers.items()}, exc.read()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    asset_results = {}
    for path, expected_hash in EXPECTED_ASSETS.items():
        status, _headers, body = request(path + "?p0_6g=20260814T105059")
        observed_hash = hashlib.sha256(body).hexdigest()
        if status != 200 or observed_hash != expected_hash:
            raise RuntimeError(f"asset mismatch {path}: {status} {observed_hash}")
        asset_results[path] = {"status": status, "sha256": observed_hash}
    build = json.loads(request("/build-report.json?p0_6g=verify")[2])
    if {key: build.get(key) for key in ("skill_pages", "domains", "edges")} != {
        "skill_pages": 1373,
        "domains": 25,
        "edges": 15337,
    }:
        raise RuntimeError("build report metrics mismatch")

    root_status, root_headers, _body = request("/")
    if root_status != 302 or "lute-tlz-dddd.top/login.html" not in root_headers.get("location", ""):
        raise RuntimeError("portal root boundary mismatch")
    page_status, _headers, _body = request("/capabilities.html")
    if page_status != 302:
        raise RuntimeError(f"capability page portal boundary mismatch: {page_status}")
    spoof_status, _headers, _body = request("/", headers={"X-Original-URI": "/api/v1/health"})
    if spoof_status != 400:
        raise RuntimeError(f"client header guard mismatch: {spoof_status}")

    caps_status, _headers, caps_body = request("/api/capabilities")
    caps = json.loads(caps_body)
    if caps_status != 200 or caps.get("current_role") != "visitor" or caps.get("identity_mode") != "visitor_only":
        raise RuntimeError("capability truth mismatch")
    chat_status, _headers, chat_body = request("/api/chat", "POST", {"messages": []})
    agent_status, _headers, agent_body = request("/api/agent", "POST", {"agent_id": "agent-listing-doctor"})
    chat = json.loads(chat_body)
    agent = json.loads(agent_body)
    if chat_status != 503 or chat.get("capability_id") != "chat_analysis":
        raise RuntimeError("chat fail-closed mismatch")
    if agent_status != 503 or agent.get("capability_id") != "agent_analysis":
        raise RuntimeError("agent fail-closed mismatch")

    receipt = {
        "status": "PASS",
        "assets": asset_results,
        "build_report": {key: build[key] for key in ("skill_pages", "domains", "edges", "generated_at")},
        "anonymous_root": 302,
        "capabilities_page_anonymous": 302,
        "client_original_uri_spoof": 400,
        "public_capabilities": 200,
        "current_role": "visitor",
        "identity_mode": "visitor_only",
        "public_chat": 503,
        "public_agent": 503,
    }
    args.output.write_text(json.dumps(receipt, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(receipt, ensure_ascii=False, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
