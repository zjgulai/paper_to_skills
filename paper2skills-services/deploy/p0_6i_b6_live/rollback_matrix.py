#!/usr/bin/env python3
"""Verify fail-closed behavior while one B5 production unit is rolled back."""

from __future__ import annotations

import argparse
import base64
import hashlib
import hmac
import http.client
import json
from pathlib import Path
import ssl
import time


HTPASSWD = Path("/opt/ai-video/deploy/lighthouse/landing/.portal.htpasswd")
SESSION_SECRET = Path("/opt/paper2skills/identity/portal/portal-session-secret.txt")
COOKIE_NAME = "lute_portal_session"


def b64url(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def sole_account() -> str:
    values: list[str] = []
    for line in HTPASSWD.read_text(encoding="utf-8").splitlines():
        if line.strip():
            source, separator, _password_hash = line.partition(":")
            if not separator:
                raise SystemExit("htpasswd_record_invalid")
            values.append(source.strip().lower())
    if len(values) != 1 or len(set(values)) != 1:
        raise SystemExit("single_account_canary_required")
    return values[0]


def make_cookie() -> str:
    now = int(time.time())
    payload = {"sub": sole_account(), "iat": now, "exp": now + 900}
    payload_part = b64url(json.dumps(payload, separators=(",", ":")).encode())
    signature = hmac.new(
        SESSION_SECRET.read_bytes().strip(), payload_part.encode("ascii"), hashlib.sha256
    ).digest()
    return f"{COOKIE_NAME}={payload_part}.{b64url(signature)}"


def request(host: str, path: str, *, cookie: str = "") -> tuple[int, bytes]:
    headers = {"Host": host, "Connection": "close"}
    if cookie:
        headers["Cookie"] = cookie
    connection = http.client.HTTPSConnection(
        host, 443, timeout=8, context=ssl.create_default_context()
    )
    connection.request("GET", path, headers=headers)
    response = connection.getresponse()
    body = response.read()
    status = response.status
    connection.close()
    return status, body


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--unit", choices=("skills", "p2s", "portal", "revoke"), required=True)
    args = parser.parse_args()
    cookie = make_cookie()
    anonymous = request("skills.lute-tlz-dddd.top", "/api/capabilities")
    canary = (0, b"")
    canary_body: dict = {}
    stabilization_attempts = 0
    for stabilization_attempts in range(1, 31):
        canary = request("skills.lute-tlz-dddd.top", "/api/capabilities", cookie=cookie)
        try:
            canary_body = json.loads(canary[1])
        except json.JSONDecodeError:
            canary_body = {}
        if (
            canary[0] == 200
            and canary_body.get("current_role") == "visitor"
            and canary_body.get("authenticated") is False
        ):
            break
        time.sleep(0.2)
    invalid = request(
        "skills.lute-tlz-dddd.top",
        "/api/capabilities",
        cookie=f"{COOKIE_NAME}=invalid.b6.token",
    )
    anonymous_body = json.loads(anonymous[1])
    invalid_body = json.loads(invalid[1])
    expected_canary_role = "visitor"
    expected_canary_authenticated = False
    assert anonymous[0] == 200 and anonymous_body["current_role"] == "visitor"
    assert canary[0] == 200 and canary_body["current_role"] == expected_canary_role
    assert canary_body["authenticated"] is expected_canary_authenticated
    assert invalid[0] == 200 and invalid_body["current_role"] == "visitor"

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
        consumers.append(
            {
                "host": host,
                "path": path,
                "anonymous_status": anonymous_result[0],
                "preserved_session_status": canary_result[0],
            }
        )

    root = request("skills.lute-tlz-dddd.top", "/")
    capabilities_page = request("skills.lute-tlz-dddd.top", "/capabilities.html")
    assert root[0] == 200 and capabilities_page[0] == 200
    result = {
        "gate": "P0-6I-B6",
        "rolled_back_or_revoked_unit": args.unit,
        "expected_canary_role": expected_canary_role,
        "stabilization_attempts": stabilization_attempts,
        "anonymous_capability": [anonymous[0], anonymous_body["current_role"]],
        "canary_session_capability": [
            canary[0],
            canary_body["current_role"],
            canary_body["authenticated"],
        ],
        "invalid_session_capability": [invalid[0], invalid_body["current_role"]],
        "legacy_four_consumer_matrix": consumers,
        "public_root_status": root[0],
        "public_capabilities_page_status": capabilities_page[0],
        "account_identifier_recorded": False,
        "cookie_assertion_or_secret_recorded": False,
    }
    serialized = json.dumps(result, indent=2, sort_keys=True)
    assert sole_account() not in serialized and cookie not in serialized
    print(serialized)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
