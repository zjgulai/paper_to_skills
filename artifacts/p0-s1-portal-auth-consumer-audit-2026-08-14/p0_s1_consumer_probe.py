#!/usr/bin/env python3
"""Read-only HTTP matrix for current Portal auth_request consumers."""

from __future__ import annotations

import json
import ssl
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path


OUTPUT = Path(__file__).with_name("PUBLIC_CONSUMER_PROBE.json")
PORTAL_LOGIN_PREFIX = "https://lute-tlz-dddd.top/login.html?next="


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def fetch(opener, url, headers=None):
    request_headers = {"User-Agent": "p0-s1-read-only-audit/1.0"}
    if headers:
        request_headers.update(headers)
    req = urllib.request.Request(url, headers=request_headers)
    try:
        with opener.open(req, timeout=10) as response:
            return response.status, response.headers.get("Location", ""), response.read(200000)
    except urllib.error.HTTPError as exc:
        return exc.code, exc.headers.get("Location", ""), exc.read(200000)
    except Exception as exc:
        return 0, "", type(exc).__name__.encode("ascii", "replace")


def main() -> int:
    opener = urllib.request.build_opener(
        urllib.request.HTTPSHandler(context=ssl.create_default_context()), NoRedirect()
    )
    failures = []
    checks = []

    def check(case_id, url, expected, headers=None, require_portal=False):
        status, location, body = fetch(opener, url, headers=headers)
        ok = status in expected
        portal_redirect = location.startswith(PORTAL_LOGIN_PREFIX) if location else False
        if require_portal:
            ok = ok and portal_redirect
        row = {
            "case_id": case_id,
            "url": url,
            "status": status,
            "expected": sorted(expected),
            "pass": ok,
        }
        if location:
            row["location"] = location
            row["portal_redirect"] = portal_redirect
        checks.append(row)
        if not ok:
            failures.append(case_id)
        return status, body

    consumers = {
        "apex_systems": "https://lute-tlz-dddd.top/systems.html",
        "mkt_root": "https://mkt.lute-tlz-dddd.top/",
        "shopify_root": "https://shopify.lute-tlz-dddd.top/",
        "skills_settings": "https://skills.lute-tlz-dddd.top/settings.html",
    }
    variants = {
        "anonymous": {},
        "invalid_cookie": {"Cookie": "lute_portal_session=invalid"},
        "forged_identity": {
            "X-Portal-Subject": "forged",
            "X-Portal-Tier": "enterprise",
            "X-Portal-Tenant": "forged",
        },
        "forged_bearer": {"Authorization": "Bearer forged"},
    }
    for consumer, url in consumers.items():
        for variant, headers in variants.items():
            check(
                f"{consumer}:{variant}",
                url,
                {302},
                headers=headers,
                require_portal=True,
            )

    check("apex_public_root", "https://lute-tlz-dddd.top/", {200})
    check("skills_public_root", "https://skills.lute-tlz-dddd.top/", {200})

    for host in (
        "lute-tlz-dddd.top",
        "mkt.lute-tlz-dddd.top",
        "shopify.lute-tlz-dddd.top",
        "skills.lute-tlz-dddd.top",
    ):
        check(f"internal_location:{host}", f"https://{host}/_portal_auth", {404})

    check(
        "mkt_forged_original_uri",
        "https://mkt.lute-tlz-dddd.top/",
        {302},
        headers={"X-Original-URI": "/api/v1/skills"},
        require_portal=True,
    )
    check(
        "shopify_forged_original_uri",
        "https://shopify.lute-tlz-dddd.top/",
        {302},
        headers={"X-Original-URI": "/api/v1/skills"},
        require_portal=True,
    )
    check(
        "skills_v1_anonymous",
        "https://skills.lute-tlz-dddd.top/api/v1/skills/search?q=p0s1",
        {401},
    )
    check(
        "skills_v1_fake_key",
        "https://skills.lute-tlz-dddd.top/api/v1/skills/search?q=p0s1",
        {401},
        headers={"Authorization": "Bearer forged"},
    )
    check(
        "skills_client_original_uri_guard",
        "https://skills.lute-tlz-dddd.top/api/v1/skills/search?q=p0s1",
        {400},
        headers={"X-Original-URI": "/api/v1/skills"},
    )

    status, body = check(
        "skills_capability_truth",
        "https://skills.lute-tlz-dddd.top/api/capabilities",
        {200},
    )
    if status == 200:
        try:
            capability = json.loads(body)
        except Exception:
            capability = {}
        identity_ok = (
            capability.get("current_role") == "visitor"
            and capability.get("identity_mode") == "visitor_only"
            and capability.get("authenticated") is False
        )
        checks.append(
            {
                "case_id": "skills_capability_identity",
                "current_role": capability.get("current_role"),
                "identity_mode": capability.get("identity_mode"),
                "authenticated": capability.get("authenticated"),
                "pass": identity_ok,
            }
        )
        if not identity_ok:
            failures.append("skills_capability_identity")

    observed = []
    for case_id, url in (
        ("feishu_data_schema", "https://skills.lute-tlz-dddd.top/api/feishu-data/schema"),
        ("daily_inspect_get", "https://skills.lute-tlz-dddd.top/api/daily-inspect"),
        ("feishu_callback_get", "https://skills.lute-tlz-dddd.top/api/feishu-callback"),
    ):
        status, location, _body = fetch(opener, url)
        observed.append(
            {
                "case_id": case_id,
                "url": url,
                "status": status,
                "location": location,
                "portal_redirect": location.startswith(PORTAL_LOGIN_PREFIX),
            }
        )

    receipt = {
        "gate_id": "P0-S1",
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "evidence_grade": "L3-production-read-only",
        "result": "PASS" if not failures else "FAIL",
        "failures": failures,
        "checks": checks,
        "observed_without_pass_fail_claim": observed,
        "mutation": False,
    }
    OUTPUT.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"result": receipt["result"], "checks": len(checks), "observed": len(observed)}))
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
