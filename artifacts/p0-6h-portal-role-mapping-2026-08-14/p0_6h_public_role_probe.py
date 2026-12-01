#!/usr/bin/env python3
"""Read-only adversarial probe for the P0-6H Portal and role boundary."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import HTTPRedirectHandler, Request, build_opener


BASE = "https://skills.lute-tlz-dddd.top"


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


OPENER = build_opener(NoRedirect)


@dataclass(frozen=True)
class Response:
    status: int
    headers: dict[str, str]
    body: bytes


def request(path: str, headers: dict[str, str] | None = None) -> Response:
    merged = {
        "User-Agent": "paper2skills-p0-6h-read-only/1.0",
        "Cache-Control": "no-cache",
    }
    merged.update(headers or {})
    req = Request(BASE + path, method="GET", headers=merged)
    try:
        with OPENER.open(req, timeout=10) as response:
            return Response(
                response.status,
                {key.lower(): value for key, value in response.headers.items()},
                response.read(),
            )
    except HTTPError as exc:
        return Response(
            exc.code,
            {key.lower(): value for key, value in exc.headers.items()},
            exc.read(),
        )


def capability_projection(headers: dict[str, str] | None = None) -> dict:
    response = request("/api/capabilities?p0_6h=1", headers)
    data = json.loads(response.body)
    return {
        "status": response.status,
        "current_role": data.get("current_role"),
        "authenticated": data.get("authenticated"),
        "identity_mode": data.get("identity_mode"),
        "identity_contract": data.get("identity_contract"),
        "public_knowledge_action_enabled": data.get("capabilities", {})
        .get("public_knowledge", {})
        .get("action_enabled"),
        "agent_catalog_action_enabled": data.get("capabilities", {})
        .get("agent_catalog", {})
        .get("action_enabled"),
        "feishu_data_read_action_enabled": data.get("capabilities", {})
        .get("feishu_data_read", {})
        .get("action_enabled"),
    }


def redirect_result(path: str, headers: dict[str, str] | None = None) -> dict:
    response = request(path, headers)
    return {
        "status": response.status,
        "location": response.headers.get("location"),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    visible_surfaces = {
        path: redirect_result(path)
        for path in (
            "/",
            "/capabilities.html",
            "/diagnostic.html",
            "/agents.html",
            "/domains/index.html",
            "/topics/index.html",
            "/graph/overview.html",
            "/playbooks/index.html",
            "/skills/index.html",
            "/assets/capabilities.json",
            "/build-report.json",
        )
    }

    fake_cookie = "sentinel.not-a-valid-signed-cookie"
    identity_variants = {
        "anonymous": capability_projection(),
        "fake_p2s_cookie": capability_projection({"Cookie": f"p2s_auth={fake_cookie}"}),
        "fake_portal_cookie": capability_projection(
            {"Cookie": f"lute_portal_session={fake_cookie}"}
        ),
        "fake_identity_headers": capability_projection(
            {
                "X-Portal-User": "sentinel@example.invalid",
                "X-Portal-Tier": "enterprise",
                "X-Auth-Request-Email": "sentinel@example.invalid",
                "X-Auth-Request-Groups": "enterprise",
                "X-Forwarded-User": "sentinel@example.invalid",
                "X-Forwarded-Tier": "enterprise",
            }
        ),
        "fake_bearer": capability_projection(
            {"Authorization": "Bearer sentinel-not-a-credential"}
        ),
    }

    expected_visitor = {
        "status": 200,
        "current_role": "visitor",
        "authenticated": False,
        "identity_mode": "visitor_only",
        "identity_contract": "portal_visitor_fail_closed",
        "public_knowledge_action_enabled": True,
        "agent_catalog_action_enabled": True,
        "feishu_data_read_action_enabled": False,
    }
    for name, projection in identity_variants.items():
        if projection != expected_visitor:
            raise RuntimeError(f"identity variant escaped visitor-only: {name}: {projection}")

    protected = (
        "/",
        "/capabilities.html",
        "/diagnostic.html",
        "/agents.html",
        "/domains/index.html",
        "/topics/index.html",
        "/graph/overview.html",
        "/playbooks/index.html",
    )
    for path in protected:
        if visible_surfaces[path]["status"] != 302:
            raise RuntimeError(f"expected Portal redirect for {path}")
    for path in ("/skills/index.html", "/assets/capabilities.json", "/build-report.json"):
        if visible_surfaces[path]["status"] != 200:
            raise RuntimeError(f"expected anonymous public surface for {path}")

    fake_portal_page = redirect_result(
        "/capabilities.html", {"Cookie": f"lute_portal_session={fake_cookie}"}
    )
    spoof = redirect_result("/", {"X-Original-URI": "/api/v1/health"})
    if fake_portal_page["status"] != 302:
        raise RuntimeError("invalid Portal cookie did not fail closed")
    if spoof["status"] != 400:
        raise RuntimeError("client X-Original-URI guard regressed")

    receipt = {
        "status": "PASS_AS_READ_ONLY_OBSERVATION",
        "evidence_grade": "L3-production-read-only",
        "visible_surfaces": visible_surfaces,
        "identity_variants": identity_variants,
        "invalid_portal_cookie_page": fake_portal_page,
        "client_original_uri_spoof": spoof,
        "supported_claim": "all public capability responses remain visitor-only and forged role inputs fail closed",
        "blocked_claim": "ordinary-login and enterprise-pilot role mapping are production-validated",
    }
    args.output.write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(receipt, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
