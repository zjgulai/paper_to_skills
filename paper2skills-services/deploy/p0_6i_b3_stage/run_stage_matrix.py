#!/usr/bin/env python3
"""Execute the redacted P0-6I-B3 real HTTP runtime matrix."""

from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
import hmac
import http.client
import json
import os
from pathlib import Path
import time


STAGE_ROOT = Path(os.environ["P2S_B3_STAGE_ROOT"])
SESSION_SECRET = (STAGE_ROOT / "runtime/portal-session-secret.txt").read_text(
    encoding="ascii"
).strip().encode("utf-8")
COOKIE_NAME = "lute_portal_session"
NGINX_PORT = 28081
PORTAL_PORT = 28787


def _b64url(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def session_token(subject: str) -> str:
    now = int(time.time())
    payload = {"sub": subject, "iat": now, "exp": now + 1800}
    payload_part = _b64url(
        json.dumps(payload, separators=(",", ":")).encode("utf-8")
    )
    signature = hmac.new(SESSION_SECRET, payload_part.encode("ascii"), hashlib.sha256).digest()
    return f"{payload_part}.{_b64url(signature)}"


def request(
    *,
    port: int,
    path: str,
    host: str,
    cookie: str = "",
    extra_headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    headers = {"Host": host, "Connection": "close"}
    if cookie:
        headers["Cookie"] = cookie
    headers.update(extra_headers or {})
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    connection.request("GET", path, headers=headers)
    response = connection.getresponse()
    body = response.read()
    response_headers = {key.lower(): value for key, value in response.getheaders()}
    status = response.status
    connection.close()
    return status, response_headers, body


def decoded(body: bytes) -> dict:
    return json.loads(body.decode("utf-8"))


def capability(cookie: str = "", headers: dict[str, str] | None = None):
    status, response_headers, body = request(
        port=NGINX_PORT,
        path="/api/capabilities",
        host="skills.lute-tlz-dddd.top",
        cookie=cookie,
        extra_headers=headers,
    )
    content_type = response_headers.get("content-type", "").lower()
    data = decoded(body) if body and "application/json" in content_type else {}
    return status, response_headers, data


def main() -> int:
    member_cookie = f"{COOKIE_NAME}={session_token('member@example.invalid')}"
    pilot_cookie = f"{COOKIE_NAME}={session_token('pilot@example.invalid')}"
    replay_cookie = f"{COOKIE_NAME}={session_token('replay@example.invalid')}"

    direct_status, direct_headers, _direct_body = request(
        port=PORTAL_PORT,
        path="/portal/identity",
        host="portal-stage",
        cookie=member_cookie,
        extra_headers={
            "X-P2S-Original-Method": "GET",
            "X-P2S-Original-URI": "/api/capabilities",
        },
    )
    assertion = direct_headers.get("x-p2s-identity-assertion", "")
    assert direct_status == 204 and len(assertion.split(".")) == 3

    anonymous = capability()
    member = capability(member_cookie)
    pilot = capability(pilot_cookie)
    invalid = capability(f"{COOKIE_NAME}=invalid.stage.token")
    forged = capability(headers={"X-P2S-Identity-Assertion": "forged.client.value"})
    redirected = capability("p2s_stage_redirect=1")
    failed = capability("p2s_stage_failure=1")
    assert anonymous[0] == 200 and anonymous[2]["current_role"] == "visitor"
    assert member[0] == 200 and member[2]["current_role"] == "feishu_user"
    assert pilot[0] == 200 and pilot[2]["current_role"] == "enterprise_pilot"
    assert invalid[0] == 200 and invalid[2]["current_role"] == "visitor"
    assert forged[0] == 400
    assert redirected[0] == 200 and redirected[2]["current_role"] == "visitor"
    assert failed[0] == 200 and failed[2]["current_role"] == "visitor"

    legacy_hosts = (
        "lute-tlz-dddd.top",
        "mkt.lute-tlz-dddd.top",
        "shopify.lute-tlz-dddd.top",
        "skills.lute-tlz-dddd.top",
    )
    legacy_matrix = []
    for host in legacy_hosts:
        anonymous_status, _headers, _body = request(
            port=NGINX_PORT, path="/legacy-probe", host=host
        )
        invalid_status, _headers, _body = request(
            port=NGINX_PORT,
            path="/legacy-probe",
            host=host,
            cookie=f"{COOKIE_NAME}=invalid.stage.token",
        )
        valid_status, _headers, valid_body = request(
            port=NGINX_PORT,
            path="/legacy-probe",
            host=host,
            cookie=member_cookie,
        )
        valid_data = decoded(valid_body)
        assert anonymous_status == 401
        assert invalid_status == 401
        assert valid_status == 200 and valid_data["current_role"] == "visitor"
        legacy_matrix.append(
            {
                "host": host,
                "anonymous_status": anonymous_status,
                "invalid_status": invalid_status,
                "old_valid_session_status": valid_status,
                "identity_forwarded": False,
            }
        )

    with ThreadPoolExecutor(max_workers=12) as executor:
        replay_results = list(executor.map(lambda _index: capability(replay_cookie), range(12)))
    replay_roles = [result[2]["current_role"] for result in replay_results]
    replay_pids = {
        result[1].get("x-p2s-stage-worker-pid", "") for result in replay_results
    }
    replay_pids.discard("")
    assert replay_roles.count("feishu_user") == 1
    assert replay_roles.count("visitor") == 11

    observed_worker_pids = set(replay_pids)
    for _index in range(40):
        result = capability(member_cookie)
        observed_worker_pids.add(result[1].get("x-p2s-stage-worker-pid", ""))
    observed_worker_pids.discard("")
    assert len(observed_worker_pids) == 2

    redacted_results = {
        "evidence_grade": "L4-authorized-live-stage-only",
        "portal_http_assertion": {
            "status": direct_status,
            "header_present": True,
            "compact_segments": 3,
            "token_recorded": False,
        },
        "capability_matrix": {
            "anonymous": [anonymous[0], anonymous[2]["current_role"]],
            "member": [member[0], member[2]["current_role"]],
            "pilot": [pilot[0], pilot[2]["current_role"]],
            "invalid_session": [invalid[0], invalid[2]["current_role"]],
            "forged_assertion_status": forged[0],
            "portal_redirect": [redirected[0], redirected[2]["current_role"]],
            "portal_failure": [failed[0], failed[2]["current_role"]],
        },
        "legacy_four_consumer_matrix": legacy_matrix,
        "replay": {
            "request_count": len(replay_roles),
            "authenticated_count": replay_roles.count("feishu_user"),
            "visitor_count": replay_roles.count("visitor"),
            "worker_count_observed": len(observed_worker_pids),
        },
        "synthetic_identities_only": True,
        "secrets_or_tokens_recorded": False,
    }
    serialized = json.dumps(redacted_results, ensure_ascii=False, indent=2, sort_keys=True)
    for forbidden in ("member@example.invalid", "pilot@example.invalid", "replay@example.invalid", assertion):
        assert forbidden not in serialized
    print(serialized)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
