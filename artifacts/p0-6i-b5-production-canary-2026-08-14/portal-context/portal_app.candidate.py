import base64
import hashlib
import hmac
import json
import os
# P0-6I-B4 IDENTITY IMPORTS BEGIN
import secrets
import stat
from pathlib import Path
from urllib.parse import urlsplit

from portal_identity_http import optional_identity_headers_from_validated_session
# P0-6I-B4 IDENTITY IMPORTS END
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
# P0-6I-B4 SESSION SECRET FILE BEGIN
def load_session_secret() -> bytes:
    secret_file = os.environ.get("PORTAL_SESSION_SECRET_FILE", "").strip()
    if not secret_file:
        secret = os.environ["PORTAL_SESSION_SECRET"].encode("utf-8")
    else:
        path = Path(secret_file)
        if not path.is_absolute():
            raise RuntimeError("portal_session_secret_path_not_absolute")
        metadata = path.lstat()
        if stat.S_ISLNK(metadata.st_mode) or not stat.S_ISREG(metadata.st_mode):
            raise RuntimeError("portal_session_secret_file_invalid")
        if stat.S_IMODE(metadata.st_mode) & 0o077:
            raise RuntimeError("portal_session_secret_permissions_too_open")
        if metadata.st_size > 4096:
            raise RuntimeError("portal_session_secret_file_too_large")
        secret = path.read_bytes().strip()
    if len(secret) < 32:
        raise RuntimeError("portal_session_secret_too_short")
    return secret


SESSION_SECRET = load_session_secret()
# P0-6I-B4 SESSION SECRET FILE END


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


# P0-6I-B4 VERIFIED SUBJECT BEGIN
def verified_subject(token: str) -> str | None:
    try:
        payload_part, signature_part = token.split(".", 1)
        expected = b64url_encode(
            hmac.new(SESSION_SECRET, payload_part.encode("ascii"), hashlib.sha256).digest()
        )
        if not hmac.compare_digest(signature_part, expected):
            return None
        payload = json.loads(b64url_decode(payload_part))
        if int(payload.get("exp", 0)) <= int(time.time()):
            return None
        subject = payload.get("sub")
        if not isinstance(subject, str):
            return None
        normalized = subject.strip().lower()
        encoded = normalized.encode("utf-8")
        if not normalized or len(encoded) > 320 or any(ord(char) < 32 for char in normalized):
            return None
        return normalized
    except Exception:
        return None


def verify_token(token: str) -> bool:
    return verified_subject(token) is not None
# P0-6I-B4 VERIFIED SUBJECT END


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
        # P0-6I-B4 IDENTITY ENDPOINT BEGIN
        if urlsplit(self.path).path == "/portal/identity":
            headers = optional_identity_headers_from_validated_session(
                validated_source_subject=verified_subject(self.current_token()),
                method=self.headers.get("X-P2S-Original-Method", ""),
                original_uri=self.headers.get("X-P2S-Original-URI", ""),
                private_keys_path=os.environ.get("PORTAL_IDENTITY_PRIVATE_KEYS_FILE", ""),
                role_directory_path=os.environ.get("PORTAL_IDENTITY_ROLE_DIRECTORY_FILE", ""),
                subject_key_path=os.environ.get("PORTAL_IDENTITY_SUBJECT_KEYS_FILE", ""),
                jti=secrets.token_urlsafe(24),
            )
            self.send_empty(204, headers)
            return
        # P0-6I-B4 IDENTITY ENDPOINT END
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
