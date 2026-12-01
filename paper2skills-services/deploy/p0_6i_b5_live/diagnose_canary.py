#!/usr/bin/env python3
"""Redacted layer-by-layer diagnosis for the B5 production canary."""

from __future__ import annotations

import json

from public_canary_matrix import json_body, make_cookie, portal_ip, request


def main() -> int:
    cookie = make_cookie()
    portal_host = portal_ip()
    auth = request(
        portal_host, "/portal/auth", cookie=cookie,
        headers={"X-Original-URI": "/settings.html"}, https=False, port=8787,
    )
    identity = request(
        portal_host, "/portal/identity", cookie=cookie,
        headers={"X-P2S-Original-Method": "GET", "X-P2S-Original-URI": "/api/capabilities"},
        https=False, port=8787,
    )
    assertion = identity[1].get("x-p2s-identity-assertion", "")
    if assertion:
        p2s = request(
            "127.0.0.1", "/api/capabilities",
            headers={"X-P2S-Identity-Assertion": assertion}, https=False, port=8765,
        )
        p2s_role = json_body(p2s).get("current_role") if p2s[0] == 200 else "not_json_200"
        p2s_authenticated = json_body(p2s).get("authenticated") if p2s[0] == 200 else False
    else:
        p2s = (0, {}, b"")
        p2s_role = "not_attempted"
        p2s_authenticated = False
    public = request("skills.lute-tlz-dddd.top", "/api/capabilities", cookie=cookie)
    internal_anonymous = request("skills.lute-tlz-dddd.top", "/_portal_identity_optional")
    internal_canary = request("skills.lute-tlz-dddd.top", "/_portal_identity_optional", cookie=cookie)
    public_body = json_body(public) if public[0] == 200 else {}
    result = {
        "session_auth_status": auth[0],
        "portal_identity_status": identity[0],
        "portal_assertion_present": bool(assertion),
        "direct_p2s_status": p2s[0],
        "direct_p2s_role": p2s_role,
        "direct_p2s_authenticated": p2s_authenticated,
        "public_status": public[0],
        "public_role": public_body.get("current_role"),
        "public_authenticated": public_body.get("authenticated"),
        "public_identity_mode": public_body.get("identity_mode"),
        "internal_anonymous_status": internal_anonymous[0],
        "internal_canary_status": internal_canary[0],
        "internal_canary_assertion_header_present": bool(
            internal_canary[1].get("x-p2s-identity-assertion", "")
        ),
        "account_cookie_assertion_or_secret_recorded": False,
    }
    serialized = json.dumps(result, indent=2, sort_keys=True)
    assert cookie not in serialized and assertion not in serialized
    print(serialized)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
