import base64
import hashlib
import hmac
import json
import os
import time
from http import cookies
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from passlib.apache import HtpasswdFile


HOST = "0.0.0.0"
PORT = int(os.environ.get("PORT", "8787"))
HTPASSWD_PATH = os.environ.get("PORTAL_HTPASSWD_PATH", "/app/.portal.htpasswd")
COOKIE_NAME = os.environ.get("PORTAL_COOKIE_NAME", "lute_portal_session")
COOKIE_DOMAIN = os.environ.get("PORTAL_COOKIE_DOMAIN", "").strip()
SESSION_TTL_SECONDS = int(os.environ.get("PORTAL_SESSION_TTL_SECONDS", "86400"))
SESSION_SECRET = os.environ["PORTAL_SESSION_SECRET"].encode("utf-8")


def b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def b64url_decode(value: str) -> bytes:
    padding = "=" * (-len(value) % 4)
    return base64.urlsafe_b64decode((value + padding).encode("ascii"))


def load_users() -> HtpasswdFile:
    return HtpasswdFile(HTPASSWD_PATH)


def verify_password(email: str, password: str) -> bool:
    if not email or not password:
        return False
    users = load_users()
    return bool(users.check_password(email.strip().lower(), password))


def make_token(email: str) -> str:
    payload = {
        "sub": email.strip().lower(),
        "iat": int(time.time()),
        "exp": int(time.time()) + SESSION_TTL_SECONDS,
    }
    payload_part = b64url_encode(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    signature = hmac.new(SESSION_SECRET, payload_part.encode("ascii"), hashlib.sha256).digest()
    return f"{payload_part}.{b64url_encode(signature)}"


def verify_token(token: str) -> bool:
    try:
        payload_part, signature_part = token.split(".", 1)
        expected = b64url_encode(
            hmac.new(SESSION_SECRET, payload_part.encode("ascii"), hashlib.sha256).digest()
        )
        if not hmac.compare_digest(signature_part, expected):
            return False
        payload = json.loads(b64url_decode(payload_part))
    except Exception:
        return False

    if int(payload.get("exp", 0)) <= int(time.time()):
        return False
    return bool(payload.get("sub"))


def cookie_header(token: str, max_age: int) -> str:
    parts = [f"{COOKIE_NAME}={token}", f"Max-Age={max_age}"]
    if COOKIE_DOMAIN:
        parts.append(f"Domain={COOKIE_DOMAIN}")
    parts.extend(["Path=/", "HttpOnly", "Secure", "SameSite=Lax"])
    return "; ".join(parts)


class PortalAuthHandler(BaseHTTPRequestHandler):
    server_version = "LutePortalAuth/1.0"

    def log_message(self, fmt, *args):
        return

    def read_json(self) -> dict:
        length = min(int(self.headers.get("Content-Length") or "0"), 8192)
        raw = self.rfile.read(length) if length else b"{}"
        return json.loads(raw.decode("utf-8") or "{}")

    def send_json(self, status: int, payload: dict, extra_headers: dict | None = None):
        data = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
        self.send_header("X-Content-Type-Options", "nosniff")
        for key, value in (extra_headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(data)

    def send_empty(self, status: int, extra_headers: dict | None = None):
        self.send_response(status)
        self.send_header("Content-Length", "0")
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
        for key, value in (extra_headers or {}).items():
            self.send_header(key, value)
        self.end_headers()

    def current_token(self) -> str:
        jar = cookies.SimpleCookie(self.headers.get("Cookie", ""))
        morsel = jar.get(COOKIE_NAME)
        return morsel.value if morsel else ""

    def do_GET(self):
        if self.path == "/health":
            self.send_json(200, {"ok": True})
            return
        if self.path == "/portal/auth":
            public_paths = ["/build-report.json", "/assets/", "/skills/", "/api/"]
            original_uri = self.headers.get("X-Original-URI", "")
            original_path = original_uri.split("?", 1)[0]
            protected_data_assets = {
                "/assets/playbook-data.js",
                "/assets/playbook-data.json",
            }
            if original_path not in protected_data_assets and any(
                original_path == path or original_path.startswith(path)
                for path in public_paths
            ):
                self.send_empty(204)
                return
            if verify_token(self.current_token()):
                self.send_empty(204)
                return
            self.send_json(401, {"ok": False, "error": "unauthorized"})
            return
        self.send_json(404, {"ok": False, "error": "not_found"})

    def do_POST(self):
        if self.path == "/portal/session":
            try:
                payload = self.read_json()
            except Exception:
                self.send_json(400, {"ok": False, "error": "invalid_json"})
                return

            email = str(payload.get("email") or "")
            password = str(payload.get("password") or "")
            if not verify_password(email, password):
                time.sleep(0.15)
                self.send_json(401, {"ok": False, "error": "invalid_credentials"})
                return

            token = make_token(email)
            self.send_json(
                200,
                {"ok": True},
                {"Set-Cookie": cookie_header(token, SESSION_TTL_SECONDS)},
            )
            return

        if self.path == "/portal/logout":
            self.send_json(
                200,
                {"ok": True},
                {"Set-Cookie": cookie_header("", 0)},
            )
            return

        self.send_json(404, {"ok": False, "error": "not_found"})


if __name__ == "__main__":
    ThreadingHTTPServer((HOST, PORT), PortalAuthHandler).serve_forever()
