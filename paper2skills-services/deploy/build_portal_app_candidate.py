#!/usr/bin/env python3
"""Build the B4 Portal endpoint candidate from one exact production source SHA."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
import re


IMPORT_BEGIN = "# P0-6I-B4 IDENTITY IMPORTS BEGIN"
IMPORT_END = "# P0-6I-B4 IDENTITY IMPORTS END"
SECRET_BEGIN = "# P0-6I-B4 SESSION SECRET FILE BEGIN"
SECRET_END = "# P0-6I-B4 SESSION SECRET FILE END"
TOKEN_BEGIN = "# P0-6I-B4 VERIFIED SUBJECT BEGIN"
TOKEN_END = "# P0-6I-B4 VERIFIED SUBJECT END"
ENDPOINT_BEGIN = "# P0-6I-B4 IDENTITY ENDPOINT BEGIN"
ENDPOINT_END = "# P0-6I-B4 IDENTITY ENDPOINT END"

BASE_IMPORT = "import os\n"
BASE_SECRET = 'SESSION_SECRET = os.environ["PORTAL_SESSION_SECRET"].encode("utf-8")\n'
BASE_TOKEN = '''def verify_token(token: str) -> bool:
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
'''
BASE_ENDPOINT_ANCHOR = '''    def do_GET(self):
        if self.path == "/health":
            self.send_json(200, {"ok": True})
            return
'''


class CandidateError(RuntimeError):
    pass


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _replace_once(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise CandidateError(f"{label}_count:{count}")
    return text.replace(old, new, 1)


def _imports() -> str:
    return '''import os
# P0-6I-B4 IDENTITY IMPORTS BEGIN
import secrets
import stat
from pathlib import Path
from urllib.parse import urlsplit

from portal_identity_http import optional_identity_headers_from_validated_session
# P0-6I-B4 IDENTITY IMPORTS END
'''


def _secret_loader() -> str:
    return '''# P0-6I-B4 SESSION SECRET FILE BEGIN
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
'''


def _verified_subject() -> str:
    return '''# P0-6I-B4 VERIFIED SUBJECT BEGIN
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
'''


def _endpoint() -> str:
    return '''    def do_GET(self):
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
'''


def strip_managed_changes(candidate: str) -> str:
    text = candidate
    text = _replace_once(text, _endpoint(), BASE_ENDPOINT_ANCHOR, "endpoint_region")
    text = _replace_once(text, _verified_subject(), BASE_TOKEN, "token_region")
    text = _replace_once(text, _secret_loader(), BASE_SECRET, "secret_region")
    text = _replace_once(text, _imports(), BASE_IMPORT, "import_region")
    return text


def verify_candidate(candidate: str, baseline: str) -> dict[str, object]:
    if strip_managed_changes(candidate) != baseline:
        raise CandidateError("candidate_changes_escape_managed_scope")
    ast.parse(candidate)
    for marker in (
        IMPORT_BEGIN,
        IMPORT_END,
        SECRET_BEGIN,
        SECRET_END,
        TOKEN_BEGIN,
        TOKEN_END,
        ENDPOINT_BEGIN,
        ENDPOINT_END,
    ):
        if candidate.count(marker) != 1:
            raise CandidateError(f"marker_count:{marker}")
    required = (
        'if urlsplit(self.path).path == "/portal/identity":',
        'PORTAL_SESSION_SECRET_FILE',
        'PORTAL_IDENTITY_PRIVATE_KEYS_FILE',
        'PORTAL_IDENTITY_ROLE_DIRECTORY_FILE',
        'PORTAL_IDENTITY_SUBJECT_KEYS_FILE',
        'def verify_token(token: str) -> bool:',
        'return verified_subject(token) is not None',
        'if self.path == "/portal/auth":',
        'if self.path == "/portal/session":',
    )
    for item in required:
        if item not in candidate:
            raise CandidateError(f"candidate_requirement_missing:{item}")
    return {
        "candidate_sha256": sha256_bytes(candidate.encode("utf-8")),
        "exact_baseline_reversible": True,
        "legacy_auth_route_preserved": True,
        "legacy_session_route_preserved": True,
        "portal_identity_route_added": True,
        "session_secret_file_supported": True,
        "session_secret_env_fallback_preserved": True,
        "production_applied": False,
    }


def build_candidate(baseline: str) -> tuple[str, dict[str, object]]:
    for marker in (IMPORT_BEGIN, SECRET_BEGIN, TOKEN_BEGIN, ENDPOINT_BEGIN):
        if marker in baseline:
            raise CandidateError("baseline_already_contains_managed_region")
    candidate = _replace_once(baseline, BASE_IMPORT, _imports(), "base_import")
    candidate = _replace_once(candidate, BASE_SECRET, _secret_loader(), "base_secret")
    candidate = _replace_once(candidate, BASE_TOKEN, _verified_subject(), "base_token")
    candidate = _replace_once(candidate, BASE_ENDPOINT_ANCHOR, _endpoint(), "endpoint_anchor")
    receipt = verify_candidate(candidate, baseline)
    receipt["baseline_sha256"] = sha256_bytes(baseline.encode("utf-8"))
    return candidate, receipt


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--expected-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-f]{64}", args.expected_sha256):
        raise SystemExit("expected SHA-256 must be 64 lowercase hex characters")
    baseline_bytes = args.baseline.read_bytes()
    actual = sha256_bytes(baseline_bytes)
    if actual != args.expected_sha256:
        raise SystemExit(
            f"baseline SHA-256 mismatch: expected {args.expected_sha256}, got {actual}"
        )
    candidate, receipt = build_candidate(baseline_bytes.decode("utf-8"))
    receipt.update(
        {
            "evidence_grade": "L2-local-candidate",
            "source_compiled": True,
            "runtime_tested": False,
        }
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(candidate, encoding="utf-8")
    args.receipt.write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(receipt, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
