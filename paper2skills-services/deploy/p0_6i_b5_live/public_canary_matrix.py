#!/usr/bin/env python3
"""Run a redacted production canary using the one pre-existing Portal account."""

from __future__ import annotations

import base64
import hashlib
import hmac
import http.client
import json
from pathlib import Path
import ssl
import subprocess
import time


HTPASSWD = Path("/opt/ai-video/deploy/lighthouse/landing/.portal.htpasswd")
SESSION_SECRET = Path("/opt/paper2skills/identity/portal/portal-session-secret.txt")
COOKIE_NAME = "lute_portal_session"


def b64url(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def sole_account() -> str:
    values = []
    for line in HTPASSWD.read_text(encoding="utf-8").splitlines():
        if line.strip():
            source, separator, _hash = line.partition(":")
            if not separator:
                raise SystemExit("htpasswd_record_invalid")
            values.append(source.strip().lower())
    if len(values) != 1 or len(set(values)) != 1:
        raise SystemExit("single_account_canary_required")
    return values[0]


def make_cookie() -> str:
    now = int(time.time())
    payload = {"sub": sole_account(), "iat": now, "exp": now + 1800}
    payload_part = b64url(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    signature = hmac.new(SESSION_SECRET.read_bytes().strip(), payload_part.encode("ascii"), hashlib.sha256).digest()
    return f"{COOKIE_NAME}={payload_part}.{b64url(signature)}"


def portal_ip() -> str:
    value = subprocess.check_output(
        ["docker", "inspect", "--format", "{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}", "lute_portal_auth"],
        text=True,
    ).strip()
    parts = value.split(".")
    if len(parts) != 4 or not all(part.isdigit() and 0 <= int(part) <= 255 for part in parts):
        raise SystemExit("portal_container_ip_invalid")
    return value


def request(
    host: str,
    path: str,
    *,
    cookie: str = "",
    headers: dict[str, str] | None = None,
    https: bool = True,
    port: int | None = None,
) -> tuple[int, dict[str, str], bytes]:
    merged = {"Host": host, "Connection": "close"}
    if cookie:
        merged["Cookie"] = cookie
    merged.update(headers or {})
    if https:
        connection = http.client.HTTPSConnection(host, port or 443, timeout=8, context=ssl.create_default_context())
    else:
        connection = http.client.HTTPConnection(host, port or 80, timeout=8)
    connection.request("GET", path, headers=merged)
    response = connection.getresponse()
    body = response.read()
    result_headers = {key.lower(): value for key, value in response.getheaders()}
    status = response.status
    connection.close()
    return status, result_headers, body


def json_body(result: tuple[int, dict[str, str], bytes]) -> dict:
    return json.loads(result[2].decode("utf-8"))


def main() -> int:
    cookie = make_cookie()
    anonymous = request("skills.lute-tlz-dddd.top", "/api/capabilities")
    canary = request("skills.lute-tlz-dddd.top", "/api/capabilities", cookie=cookie)
    invalid = request("skills.lute-tlz-dddd.top", "/api/capabilities", cookie=f"{COOKIE_NAME}=invalid.b5.token")
    forged = request(
        "skills.lute-tlz-dddd.top",
        "/api/capabilities",
        headers={"X-P2S-Identity-Assertion": "forged.client.value"},
    )
    anonymous_body = json_body(anonymous)
    canary_body = json_body(canary)
    invalid_body = json_body(invalid)
    assert anonymous[0] == 200 and anonymous_body["current_role"] == "visitor" and anonymous_body["authenticated"] is False
    assert canary[0] == 200 and canary_body["current_role"] == "feishu_user" and canary_body["authenticated"] is True
    assert invalid[0] == 200 and invalid_body["current_role"] == "visitor"
    assert forged[0] == 400

    direct_identity = request(
        portal_ip(),
        "/portal/identity",
        cookie=cookie,
        headers={"X-P2S-Original-Method": "GET", "X-P2S-Original-URI": "/api/capabilities"},
        https=False,
        port=8787,
    )
    assertion = direct_identity[1].get("x-p2s-identity-assertion", "")
    assert direct_identity[0] == 204 and len(assertion.split(".")) == 3
    direct_first = request(
        "127.0.0.1", "/api/capabilities",
        headers={"X-P2S-Identity-Assertion": assertion}, https=False, port=8765,
    )
    direct_replay = request(
        "127.0.0.1", "/api/capabilities",
        headers={"X-P2S-Identity-Assertion": assertion}, https=False, port=8765,
    )
    assert direct_first[0] == 200 and json_body(direct_first)["current_role"] == "feishu_user"
    assert direct_replay[0] == 200 and json_body(direct_replay)["current_role"] == "visitor"

    consumers = []
    for host, path in (
        ("lute-tlz-dddd.top", "/systems.html"),
        ("mkt.lute-tlz-dddd.top", "/"),
        ("shopify.lute-tlz-dddd.top", "/"),
        ("skills.lute-tlz-dddd.top", "/settings.html"),
    ):
        anonymous_result = request(host, path)
        canary_result = request(host, path, cookie=cookie)
        assert anonymous_result[0] == 302
        assert canary_result[0] == 200
        consumers.append({
            "host": host,
            "path": path,
            "anonymous_status": anonymous_result[0],
            "canary_session_status": canary_result[0],
        })

    internal_anonymous = request("skills.lute-tlz-dddd.top", "/_portal_identity_optional")
    internal_canary = request("skills.lute-tlz-dddd.top", "/_portal_identity_optional", cookie=cookie)
    public_root = request("skills.lute-tlz-dddd.top", "/")
    public_capabilities_page = request("skills.lute-tlz-dddd.top", "/capabilities.html")
    assert internal_anonymous[0] == 404 and internal_canary[0] == 404
    assert "x-p2s-identity-assertion" not in internal_canary[1]
    assert public_root[0] == 200 and public_capabilities_page[0] == 200

    result = {
        "gate": "P0-6I-B5",
        "evidence_grade": "L4-authorized-production-single-account-canary",
        "account_count": 1,
        "account_identifier_recorded": False,
        "password_login_tested": False,
        "session_minted_from_preserved_server_secret": True,
        "cookie_assertion_or_secret_recorded": False,
        "capability_matrix": {
            "anonymous": [anonymous[0], anonymous_body["current_role"], anonymous_body["authenticated"]],
            "canary": [canary[0], canary_body["current_role"], canary_body["authenticated"]],
            "invalid_session": [invalid[0], invalid_body["current_role"]],
            "forged_assertion_status": forged[0],
        },
        "direct_assertion": {
            "identity_endpoint_status": direct_identity[0],
            "assertion_present": True,
            "first_use_role": json_body(direct_first)["current_role"],
            "replay_role": json_body(direct_replay)["current_role"],
        },
        "legacy_four_consumer_matrix": consumers,
        "internal_identity_location": {
            "anonymous_status": internal_anonymous[0],
            "canary_session_status": internal_canary[0],
            "externally_accessible": False,
        },
        "public_root_status": public_root[0],
        "public_capabilities_page_status": public_capabilities_page[0],
        "enterprise_pilot_granted": False,
    }
    serialized = json.dumps(result, indent=2, sort_keys=True)
    assert sole_account() not in serialized and cookie not in serialized and assertion not in serialized
    print(serialized)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
