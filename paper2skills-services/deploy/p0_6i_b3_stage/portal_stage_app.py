#!/usr/bin/env python3
"""Stage-only HTTP adapter over the exact production Portal source snapshot."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import secrets
import sys
import types
from urllib.parse import urlsplit


STAGE_ROOT = Path(os.environ["P2S_B3_STAGE_ROOT"]).resolve()
RUNTIME_ROOT = STAGE_ROOT / "runtime"
BASELINE_PATH = STAGE_ROOT / "portal" / "portal_app.baseline.py"
os.environ["PORTAL_SESSION_SECRET"] = (
    RUNTIME_ROOT / "portal-session-secret.txt"
).read_text(encoding="ascii").strip()
os.environ["PORT"] = os.environ.get("P2S_B3_PORTAL_PORT", "28787")

# The host p2s runtime intentionally has no passlib. B3 never exercises the
# password endpoint, so provide a fail-closed placeholder before loading the
# exact Portal source. Existing signed-session verification remains unchanged.
try:
    import passlib.apache  # type: ignore[import-not-found]  # noqa: F401
except ImportError:
    passlib_module = types.ModuleType("passlib")
    apache_module = types.ModuleType("passlib.apache")

    class StageDisabledHtpasswdFile:
        def __init__(self, *_args, **_kwargs):
            pass

        def check_password(self, *_args, **_kwargs):
            return False

    apache_module.HtpasswdFile = StageDisabledHtpasswdFile
    passlib_module.apache = apache_module
    sys.modules["passlib"] = passlib_module
    sys.modules["passlib.apache"] = apache_module

SPEC = importlib.util.spec_from_file_location("p2s_b3_portal_baseline", BASELINE_PATH)
BASE = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(BASE)

from portal_identity_http import optional_identity_headers_from_validated_session  # noqa: E402


def _validated_source_subject(token: str) -> str | None:
    if not token or not BASE.verify_token(token):
        return None
    try:
        payload_part = token.split(".", 1)[0]
        payload = json.loads(BASE.b64url_decode(payload_part))
        subject = str(payload.get("sub") or "").strip().lower()
    except (ValueError, TypeError, json.JSONDecodeError, UnicodeDecodeError):
        return None
    return subject or None


class PortalIdentityStageHandler(BASE.PortalAuthHandler):
    server_version = "LutePortalAuthStage/1.0"

    def do_GET(self):
        if urlsplit(self.path).path != "/portal/identity":
            return super().do_GET()
        control_cookie = self.headers.get("Cookie", "")
        if "p2s_stage_redirect=1" in control_cookie:
            self.send_empty(302, {"Location": "/portal/login"})
            return
        if "p2s_stage_failure=1" in control_cookie:
            self.send_json(503, {"ok": False, "error": "stage_injected_failure"})
            return
        source_subject = _validated_source_subject(self.current_token())
        jti = (
            "stage_fixed_replay_jti_0001"
            if source_subject == "replay@example.invalid"
            else secrets.token_urlsafe(24)
        )
        headers = optional_identity_headers_from_validated_session(
            validated_source_subject=source_subject,
            method=self.headers.get("X-P2S-Original-Method", ""),
            original_uri=self.headers.get("X-P2S-Original-URI", ""),
            private_keys_path=str(RUNTIME_ROOT / "portal-private-keys.json"),
            role_directory_path=str(RUNTIME_ROOT / "role-directory.json"),
            subject_key_path=str(RUNTIME_ROOT / "subject-key.json"),
            jti=jti,
        )
        self.send_empty(204, headers)


if __name__ == "__main__":
    port = int(os.environ["P2S_B3_PORTAL_PORT"])
    BASE.ThreadingHTTPServer(("127.0.0.1", port), PortalIdentityStageHandler).serve_forever()
