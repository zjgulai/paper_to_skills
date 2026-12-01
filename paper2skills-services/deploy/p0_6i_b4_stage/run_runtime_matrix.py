#!/usr/bin/env python3
"""Exercise the formal B4 Portal image and p2s package with redacted evidence."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import http.client
import json


NGINX_PORT = 28082
PORTAL_PORT = 28887
P2S_PORT = 28865
COOKIE_NAME = "lute_portal_session"
PASSWORD = "B4Synthetic-Only!"


def request(
    *,
    port: int,
    path: str,
    host: str,
    method: str = "GET",
    cookie: str = "",
    headers: dict[str, str] | None = None,
    payload: dict | None = None,
) -> tuple[int, dict[str, str], bytes]:
    body = b""
    merged = {"Host": host, "Connection": "close"}
    if cookie:
        merged["Cookie"] = cookie
    if payload is not None:
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        merged["Content-Type"] = "application/json"
        merged["Content-Length"] = str(len(body))
    merged.update(headers or {})
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=8)
    connection.request(method, path, body=body, headers=merged)
    response = connection.getresponse()
    raw = response.read()
    response_headers = {key.lower(): value for key, value in response.getheaders()}
    status = response.status
    connection.close()
    return status, response_headers, raw


def login(email: str, password: str = PASSWORD) -> tuple[int, str]:
    status, headers, _body = request(
        port=PORTAL_PORT,
        path="/portal/session",
        host="portal-b4-stage",
        method="POST",
        payload={"email": email, "password": password},
    )
    raw_cookie = headers.get("set-cookie", "")
    return status, raw_cookie.split(";", 1)[0]


def capability(cookie: str = "", headers: dict[str, str] | None = None):
    status, response_headers, body = request(
        port=NGINX_PORT,
        path="/api/capabilities",
        host="skills.lute-tlz-dddd.top",
        cookie=cookie,
        headers=headers,
    )
    content_type = response_headers.get("content-type", "").lower()
    data = (
        json.loads(body.decode("utf-8"))
        if body and "application/json" in content_type
        else {}
    )
    return status, response_headers, data


def main() -> int:
    identities = {
        name: login(f"{name}@example.invalid")
        for name in ("member", "pilot", "replay", "conflict", "unmapped")
    }
    for status, cookie in identities.values():
        assert status == 200 and cookie.startswith(f"{COOKIE_NAME}=")
    invalid_login = login("member@example.invalid", "wrong-synthetic-password")
    assert invalid_login == (401, "")

    direct_status, direct_headers, _body = request(
        port=PORTAL_PORT,
        path="/portal/identity",
        host="portal-b4-stage",
        cookie=identities["replay"][1],
        headers={
            "X-P2S-Original-Method": "GET",
            "X-P2S-Original-URI": "/api/capabilities",
        },
    )
    assertion = direct_headers.get("x-p2s-identity-assertion", "")
    assert direct_status == 204 and len(assertion.split(".")) == 3

    anonymous = capability()
    member = capability(identities["member"][1])
    pilot = capability(identities["pilot"][1])
    conflict = capability(identities["conflict"][1])
    unmapped = capability(identities["unmapped"][1])
    invalid_session = capability(f"{COOKIE_NAME}=invalid.stage.token")
    forged = capability(headers={"X-P2S-Identity-Assertion": "forged.client.value"})
    assert anonymous[0] == 200 and anonymous[2]["current_role"] == "visitor"
    assert member[0] == 200 and member[2]["current_role"] == "feishu_user"
    assert pilot[0] == 200 and pilot[2]["current_role"] == "enterprise_pilot"
    assert conflict[0] == 200 and conflict[2]["current_role"] == "visitor"
    assert unmapped[0] == 200 and unmapped[2]["current_role"] == "visitor"
    assert invalid_session[0] == 200 and invalid_session[2]["current_role"] == "visitor"
    assert forged[0] == 400

    def replay(_index: int):
        return request(
            port=P2S_PORT,
            path="/api/capabilities",
            host="p2s-b4-stage",
            headers={"X-P2S-Identity-Assertion": assertion},
        )

    with ThreadPoolExecutor(max_workers=12) as executor:
        replay_results = list(executor.map(replay, range(12)))
    replay_roles = [json.loads(item[2].decode("utf-8"))["current_role"] for item in replay_results]
    assert replay_roles.count("feishu_user") == 1
    assert replay_roles.count("visitor") == 11
    worker_pids = {item[1].get("x-p2s-stage-worker-pid", "") for item in replay_results}
    for _index in range(40):
        worker_pids.add(capability(identities["member"][1])[1].get("x-p2s-stage-worker-pid", ""))
    worker_pids.discard("")
    assert len(worker_pids) == 2

    legacy = []
    for host in (
        "lute-tlz-dddd.top",
        "mkt.lute-tlz-dddd.top",
        "shopify.lute-tlz-dddd.top",
        "skills.lute-tlz-dddd.top",
    ):
        anonymous_status, _headers, _body = request(
            port=NGINX_PORT, path="/legacy-probe", host=host
        )
        valid_status, _headers, valid_body = request(
            port=NGINX_PORT,
            path="/legacy-probe",
            host=host,
            cookie=identities["member"][1],
        )
        assert anonymous_status == 401
        assert valid_status == 200
        assert json.loads(valid_body.decode("utf-8"))["current_role"] == "visitor"
        legacy.append(
            {
                "host": host,
                "anonymous_status": anonymous_status,
                "valid_legacy_session_status": valid_status,
                "identity_forwarded": False,
            }
        )

    result = {
        "evidence_grade": "L4-authorized-live-stage-only",
        "portal_image": {
            "real_password_session_success": True,
            "invalid_password_status": invalid_login[0],
            "identity_endpoint_status": direct_status,
            "assertion_present": True,
            "assertion_recorded": False,
        },
        "capability_matrix": {
            "anonymous": [anonymous[0], anonymous[2]["current_role"]],
            "dual_mapped_active_preferred": [member[0], member[2]["current_role"]],
            "transition_only": [pilot[0], pilot[2]["current_role"]],
            "conflicting_rotation": [conflict[0], conflict[2]["current_role"]],
            "unmapped_authenticated_session": [unmapped[0], unmapped[2]["current_role"]],
            "invalid_session": [invalid_session[0], invalid_session[2]["current_role"]],
            "forged_assertion_status": forged[0],
        },
        "replay": {
            "request_count": len(replay_roles),
            "authenticated_count": replay_roles.count("feishu_user"),
            "visitor_count": replay_roles.count("visitor"),
            "worker_count_observed": len(worker_pids),
        },
        "legacy_four_consumer_matrix": legacy,
        "synthetic_identities_only": True,
        "secrets_cookies_or_tokens_recorded": False,
        "production_applied": False,
    }
    serialized = json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True)
    for forbidden in (
        "member@example.invalid",
        "pilot@example.invalid",
        "replay@example.invalid",
        "conflict@example.invalid",
        "unmapped@example.invalid",
        PASSWORD,
        assertion,
    ):
        assert forbidden not in serialized
    print(serialized)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
