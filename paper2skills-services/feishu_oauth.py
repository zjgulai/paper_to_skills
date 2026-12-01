import base64 as _b64
import binascii as _binascii
import hashlib
import hmac
import json
import os
import secrets as _secrets
import sqlite3
import time
from datetime import datetime, timezone
from urllib.parse import urlencode as _urlencode

import requests
from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from portal_identity import (
    IDENTITY_MODE as IDENTITY_MODE_PORTAL_ASSERTION,
    request_capability_role as request_portal_capability_role,
)
from portal_identity_v2 import (
    IDENTITY_MODE as IDENTITY_MODE_PORTAL_ASSERTION_V2,
    request_capability_role as request_portal_capability_role_v2,
)

DB_PATH = os.environ.get("P2S_DB_PATH", "/opt/paper2skills/service/reports.db")
FEISHU_APP_ID = os.environ.get("FEISHU_APP_ID", "")
FEISHU_APP_SECRET = os.environ.get("FEISHU_APP_SECRET", "")
JWT_SECRET = os.environ.get("JWT_SECRET", _secrets.token_hex(32))
SITE_URL = os.environ.get("SITE_URL", "https://skill.sagegogo.com")
CAPABILITY_TRUTH_PATH = os.environ.get(
    "P2S_CAPABILITY_TRUTH_PATH",
    os.path.join(os.path.dirname(__file__), "capabilities.json"),
)

IDENTITY_MODE_VISITOR_ONLY = "visitor_only"
IDENTITY_MODE_FEISHU_OAUTH = "feishu_oauth"

router = APIRouter()


def identity_mode() -> str:
    """Return a supported identity mode, defaulting to the fail-closed mode."""
    configured = os.environ.get("P2S_IDENTITY_MODE", IDENTITY_MODE_VISITOR_ONLY).strip().lower()
    if configured in {
        IDENTITY_MODE_FEISHU_OAUTH,
        IDENTITY_MODE_PORTAL_ASSERTION,
        IDENTITY_MODE_PORTAL_ASSERTION_V2,
    }:
        return configured
    return IDENTITY_MODE_VISITOR_ONLY


def _capability_enabled(capability_id: str) -> bool:
    """Resolve auth surface availability from the same truth used by the API/UI."""
    try:
        with open(CAPABILITY_TRUTH_PATH, encoding="utf-8") as handle:
            item = json.load(handle)["capabilities"][capability_id]
    except (OSError, json.JSONDecodeError, KeyError, TypeError):
        return False
    return item.get("status") == "available" and bool(item.get("allowed_roles"))


def _oauth_identity_enabled() -> bool:
    """Require an explicit mode, persistent signing key, credentials and truth entry."""
    return all(
        (
            identity_mode() == IDENTITY_MODE_FEISHU_OAUTH,
            bool(os.environ.get("JWT_SECRET", "").strip()),
            bool(FEISHU_APP_ID.strip()),
            bool(FEISHU_APP_SECRET.strip()),
            _capability_enabled("feishu_login"),
        )
    )


def _login_unavailable_response() -> JSONResponse:
    return JSONResponse(
        {
            "error": "capability_unavailable",
            "capability_id": "feishu_login",
            "status": "unavailable",
            "message": "当前生产身份由 Portal 管理，尚未建立可验证的角色映射；飞书登录入口失败关闭。",
            "capabilities_url": "/capabilities.html",
        },
        status_code=503,
    )


def _jwt_encode(payload: dict) -> str:
    header = _b64.urlsafe_b64encode(b'{"alg":"HS256","typ":"JWT"}').rstrip(b"=").decode()
    body = _b64.urlsafe_b64encode(json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()).rstrip(b"=").decode()
    sig = hmac.new(JWT_SECRET.encode(), f"{header}.{body}".encode(), hashlib.sha256).digest()
    return f"{header}.{body}.{_b64.urlsafe_b64encode(sig).rstrip(b'=').decode()}"


def _jwt_decode(token: str) -> dict | None:
    try:
        header, body, sig = token.split(".")
        expected = hmac.new(JWT_SECRET.encode(), f"{header}.{body}".encode(), hashlib.sha256).digest()
        actual = _b64.urlsafe_b64decode(sig + "==")
        if not hmac.compare_digest(expected, actual):
            return None
        payload = json.loads(_b64.urlsafe_b64decode(body + "=="))
        if payload.get("exp", 0) < time.time():
            return None
        return payload
    except (ValueError, json.JSONDecodeError, _binascii.Error, UnicodeDecodeError):
        return None


@router.get("/auth/login")
async def auth_login():
    if not _oauth_identity_enabled():
        return _login_unavailable_response()
    params = _urlencode({
        "app_id": FEISHU_APP_ID,
        "redirect_uri": f"{SITE_URL}/auth/callback",
        "response_type": "code",
        "state": _secrets.token_urlsafe(8),
    })
    return RedirectResponse(f"https://open.feishu.cn/open-apis/authen/v1/authorize?{params}")


@router.get("/auth/callback")
async def auth_callback(code: str = "", state: str = ""):
    if not _oauth_identity_enabled():
        return _login_unavailable_response()
    if not code:
        return HTMLResponse("<script>window.location='/'</script>")
    token_resp = requests.post("https://open.feishu.cn/open-apis/authen/v1/oidc/access_token", json={
        "grant_type": "authorization_code",
        "code": code,
        "client_id": FEISHU_APP_ID,
        "client_secret": FEISHU_APP_SECRET,
    }, timeout=10)
    token_data = token_resp.json().get("data", {})
    user_token = token_data.get("access_token", "")
    if not user_token:
        return HTMLResponse("<script>alert('登录失败，请重试');window.location='/'</script>")
    user_resp = requests.get(
        "https://open.feishu.cn/open-apis/authen/v1/user_info",
        headers={"Authorization": f"Bearer {user_token}"},
        timeout=10,
    )
    user_data = user_resp.json().get("data", {})
    feishu_id = user_data.get("open_id", "")
    name = user_data.get("name", "用户")
    now = datetime.now(timezone.utc).isoformat()
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            INSERT INTO users (feishu_id, name, org, tier, created_at, last_seen, usage_count)
            VALUES (?,?,?,?,?,?,0)
            ON CONFLICT(feishu_id) DO UPDATE SET name=excluded.name, last_seen=excluded.last_seen
            """,
            (feishu_id, name, "", "free", now, now),
        )
        conn.commit()
    jwt = _jwt_encode({"sub": feishu_id, "name": name, "tier": "free", "exp": int(time.time()) + 7 * 86400})
    resp = RedirectResponse("/", status_code=302)
    resp.set_cookie("p2s_auth", jwt, max_age=7 * 86400, httponly=True, samesite="lax", secure=SITE_URL.startswith("https"))
    return resp


@router.get("/auth/me")
async def auth_me(request: Request):
    if not _oauth_identity_enabled():
        return JSONResponse({"feishu_id": None, "name": None, "tier": "free", "identity_mode": identity_mode()})
    token = request.cookies.get("p2s_auth", "")
    payload = _jwt_decode(token) if token else None
    if not payload:
        return JSONResponse({"feishu_id": None, "name": None, "tier": "free"})
    return JSONResponse({"feishu_id": payload["sub"], "name": payload["name"], "tier": payload.get("tier", "free")})


def request_capability_role(request: Request) -> dict:
    """Resolve only the minimum identity context needed for capability gating."""
    if identity_mode() == IDENTITY_MODE_PORTAL_ASSERTION_V2:
        return request_portal_capability_role_v2(request)
    if identity_mode() == IDENTITY_MODE_PORTAL_ASSERTION:
        return request_portal_capability_role(request)
    if not _oauth_identity_enabled():
        return {
            "role": "visitor",
            "authenticated": False,
            "identity_mode": identity_mode(),
        }
    token = request.cookies.get("p2s_auth", "")
    payload = _jwt_decode(token) if token else None
    if not payload:
        return {
            "role": "visitor",
            "authenticated": False,
            "identity_mode": identity_mode(),
        }
    tier = str(payload.get("tier", "free")).strip().lower()
    pilot_tiers = {"pilot", "team", "enterprise", "enterprise_pilot"}
    return {
        "role": "enterprise_pilot" if tier in pilot_tiers else "feishu_user",
        "authenticated": True,
        "identity_mode": identity_mode(),
    }


@router.post("/auth/logout")
async def auth_logout():
    resp = RedirectResponse("/", status_code=302)
    resp.delete_cookie("p2s_auth")
    return resp


async def delete_current_user(request: Request):
    if not _oauth_identity_enabled():
        return _login_unavailable_response()
    token = request.cookies.get("p2s_auth", "")
    payload = _jwt_decode(token) if token else None
    if not payload:
        return JSONResponse({"error": "authentication_required"}, status_code=401)
    with sqlite3.connect(DB_PATH) as conn:
        cursor = conn.execute(
            "DELETE FROM users WHERE feishu_id=?",
            (payload["sub"],),
        )
        conn.commit()
    resp = JSONResponse({"deleted": cursor.rowcount, "scope": "feishu_account_profile"})
    resp.delete_cookie("p2s_auth")
    return resp
