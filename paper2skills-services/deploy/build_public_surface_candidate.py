#!/usr/bin/env python3
"""Build a skills-domain-only anonymous value-surface Nginx candidate.

The tool is offline and fail-closed: it requires an exact baseline SHA-256,
does not connect to production, and never reloads Nginx.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path


PUBLIC_EXACT_ROUTES = (
    "/",
    "/index.html",
    "/diagnostic.html",
    "/agents.html",
    "/capabilities.html",
    "/privacy.html",
    "/pricing.html",
    "/ai-roadmap.html",
    "/maturity-report.html",
    "/chat.html",
)

PUBLIC_PREFIX_ROUTES = (
    "/skills/",
    "/domains/",
    "/topics/",
    "/graph/",
    "/playbooks/",
    "/solutions/",
    "/workflows/",
)

PROTECTED_EXACT_ROUTES = (
    "/settings.html",
    "/agent-report.html",
)

PUBLIC_BEGIN = "# P0-6I-A PUBLIC VALUE SURFACE BEGIN"
PUBLIC_END = "# P0-6I-A PUBLIC VALUE SURFACE END"
PLAYBOOK_DATA_COMMENT = "# P0-6I-A: anonymous value pages require this generated read-only data asset."
CLIENT_ORIGINAL_URI_GUARD = 'if ($http_x_original_uri != "") { return 400; }'


class CandidateError(RuntimeError):
    """Raised when the baseline or generated candidate violates the gate."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _balanced_block_end(text: str, opening_brace: int) -> int:
    depth = 0
    quote = ""
    escaped = False
    comment = False
    for index in range(opening_brace, len(text)):
        char = text[index]
        if comment:
            if char == "\n":
                comment = False
            continue
        if quote:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = ""
            continue
        if char == "#":
            comment = True
        elif char in {"'", '"'}:
            quote = char
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return index + 1
    raise CandidateError("unbalanced_nginx_block")


def _find_block_containing(text: str, header_fragment: str) -> tuple[int, int, str]:
    matches = []
    for match in re.finditer(r"(?m)^(?P<indent>[ \t]*)location\b[^\n]*\{", text):
        header = match.group(0)
        if header_fragment not in header:
            continue
        opening = text.find("{", match.start(), match.end())
        matches.append((match.start(), _balanced_block_end(text, opening), match.group("indent")))
    if len(matches) != 1:
        raise CandidateError(f"location_block_count:{header_fragment}:{len(matches)}")
    return matches[0]


def _strip_managed_changes(text: str) -> str:
    begin = text.find(PUBLIC_BEGIN)
    end = text.find(PUBLIC_END)
    if (begin == -1) != (end == -1):
        raise CandidateError("partial_public_surface_marker")
    if begin != -1:
        line_start = text.rfind("\n", 0, begin) + 1
        line_end = text.find("\n", end)
        if line_end == -1:
            line_end = len(text)
        else:
            line_end += 1
        if line_end < len(text) and text[line_end] == "\n":
            line_end += 1
        text = text[:line_start] + text[line_end:]

    data_injection = re.compile(
        rf"(?m)^[ \t]*{re.escape(PLAYBOOK_DATA_COMMENT)}\n[ \t]*auth_request off;\n"
    )
    text, count = data_injection.subn("", text)
    if count > 1:
        raise CandidateError("duplicate_playbook_data_injection")
    return text


def _route_pattern(route: str, modifier: str) -> re.Pattern[str]:
    return re.compile(
        rf"(?m)^[ \t]*location[ \t]+{re.escape(modifier)}[ \t]+{re.escape(route)}[ \t]*\{{"
    )


def _verify_baseline(text: str) -> None:
    if "server_name skills.lute-tlz-dddd.top;" not in text:
        raise CandidateError("unexpected_server_name")
    if text.count("include /etc/nginx/auth_gate.conf;") != 1:
        raise CandidateError("portal_auth_gate_missing_or_duplicated")
    if text.count(CLIENT_ORIGINAL_URI_GUARD) != 1:
        raise CandidateError("client_original_uri_guard_missing_or_duplicated")
    if "api.deepseek.com" in text.lower():
        raise CandidateError("direct_model_upstream_present")
    _find_block_containing(text, "location / {")
    _find_block_containing(text, "location ~* /assets/playbook-data")
    for route in PUBLIC_EXACT_ROUTES:
        if _route_pattern(route, "=").search(text):
            raise CandidateError(f"preexisting_public_exact_route:{route}")
    for route in PUBLIC_PREFIX_ROUTES:
        if _route_pattern(route, "^~").search(text):
            raise CandidateError(f"preexisting_public_prefix_route:{route}")


def _public_exact_block(indent: str, route: str) -> str:
    target = "/index.html" if route == "/" else "$uri"
    return (
        f"{indent}location = {route} {{\n"
        f"{indent}    auth_request off;\n"
        f"{indent}    try_files {target} =404;\n"
        f"{indent}    add_header Cache-Control \"public, max-age=3600\";\n"
        f"{indent}    add_header X-Content-Type-Options nosniff;\n"
        f"{indent}}}\n\n"
    )


def _public_prefix_block(indent: str, route: str) -> str:
    return (
        f"{indent}location ^~ {route} {{\n"
        f"{indent}    auth_request off;\n"
        f"{indent}    try_files $uri $uri/ $uri.html =404;\n"
        f"{indent}    add_header Cache-Control \"public, max-age=3600\";\n"
        f"{indent}    add_header X-Content-Type-Options nosniff;\n"
        f"{indent}}}\n\n"
    )


def _managed_public_blocks(indent: str) -> str:
    blocks = [f"{indent}{PUBLIC_BEGIN}\n"]
    blocks.extend(_public_exact_block(indent, route) for route in PUBLIC_EXACT_ROUTES)
    blocks.extend(_public_prefix_block(indent, route) for route in PUBLIC_PREFIX_ROUTES)
    blocks.append(f"{indent}{PUBLIC_END}\n\n")
    return "".join(blocks)


def _inject_playbook_data_public(text: str) -> str:
    start, end, indent = _find_block_containing(text, "location ~* /assets/playbook-data")
    block = text[start:end]
    if re.search(r"(?m)^\s*auth_request\s+off\s*;", block):
        raise CandidateError("playbook_data_auth_already_overridden")
    opening_line_end = text.find("\n", start, end)
    if opening_line_end == -1:
        raise CandidateError("playbook_data_header_malformed")
    inner = indent + "    "
    injection = f"\n{inner}{PLAYBOOK_DATA_COMMENT}\n{inner}auth_request off;"
    return text[:opening_line_end] + injection + text[opening_line_end:]


def verify_candidate(candidate: str, baseline: str) -> dict[str, object]:
    if candidate.count(PUBLIC_BEGIN) != 1 or candidate.count(PUBLIC_END) != 1:
        raise CandidateError("public_surface_marker_count")
    if candidate.count(PLAYBOOK_DATA_COMMENT) != 1:
        raise CandidateError("playbook_data_marker_count")
    if "api.deepseek.com" in candidate.lower():
        raise CandidateError("direct_model_upstream_present")
    if candidate.count(CLIENT_ORIGINAL_URI_GUARD) != 1:
        raise CandidateError("client_original_uri_guard_changed")
    if _strip_managed_changes(candidate) != baseline:
        raise CandidateError("candidate_changes_escape_managed_scope")

    for route in PUBLIC_EXACT_ROUTES:
        match = _route_pattern(route, "=").search(candidate)
        if match is None:
            raise CandidateError(f"public_exact_route_missing:{route}")
        end = _balanced_block_end(candidate, candidate.find("{", match.start(), match.end()))
        block = candidate[match.start():end]
        if block.count("auth_request off;") != 1 or "proxy_pass" in block:
            raise CandidateError(f"unsafe_public_exact_route:{route}")

    for route in PUBLIC_PREFIX_ROUTES:
        match = _route_pattern(route, "^~").search(candidate)
        if match is None:
            raise CandidateError(f"public_prefix_route_missing:{route}")
        end = _balanced_block_end(candidate, candidate.find("{", match.start(), match.end()))
        block = candidate[match.start():end]
        if block.count("auth_request off;") != 1 or "proxy_pass" in block:
            raise CandidateError(f"unsafe_public_prefix_route:{route}")

    fallback_start, fallback_end, _indent = _find_block_containing(candidate, "location / {")
    fallback = candidate[fallback_start:fallback_end]
    if "auth_request off;" in fallback:
        raise CandidateError("fallback_must_remain_portal_protected")
    for route in PROTECTED_EXACT_ROUTES:
        if _route_pattern(route, "=").search(candidate):
            raise CandidateError(f"protected_route_overridden:{route}")

    data_start, data_end, _indent = _find_block_containing(
        candidate, "location ~* /assets/playbook-data"
    )
    data_block = candidate[data_start:data_end]
    if data_block.count("auth_request off;") != 1:
        raise CandidateError("playbook_data_not_public_exactly_once")

    return {
        "public_exact_routes": list(PUBLIC_EXACT_ROUTES),
        "public_prefix_routes": list(PUBLIC_PREFIX_ROUTES),
        "protected_exact_routes": list(PROTECTED_EXACT_ROUTES),
        "playbook_data_public": True,
        "fallback_portal_protected": True,
        "portal_auth_gate_preserved": True,
        "client_original_uri_guard_preserved": True,
        "direct_model_upstream_absent": True,
        "managed_scope_reversible_to_exact_baseline": True,
        "candidate_sha256": sha256_bytes(candidate.encode("utf-8")),
    }


def build_candidate(raw: str) -> tuple[str, dict[str, object]]:
    baseline = _strip_managed_changes(raw)
    _verify_baseline(baseline)
    fallback_start, _fallback_end, indent = _find_block_containing(baseline, "location / {")
    candidate = baseline[:fallback_start] + _managed_public_blocks(indent) + baseline[fallback_start:]
    candidate = _inject_playbook_data_public(candidate)
    receipt = verify_candidate(candidate, baseline)
    receipt["baseline_sha256"] = sha256_bytes(baseline.encode("utf-8"))
    receipt["idempotent"] = build_candidate_once_for_idempotency(candidate) == candidate
    if not receipt["idempotent"]:
        raise CandidateError("candidate_not_idempotent")
    return candidate, receipt


def build_candidate_once_for_idempotency(raw: str) -> str:
    baseline = _strip_managed_changes(raw)
    _verify_baseline(baseline)
    fallback_start, _fallback_end, indent = _find_block_containing(baseline, "location / {")
    candidate = baseline[:fallback_start] + _managed_public_blocks(indent) + baseline[fallback_start:]
    return _inject_playbook_data_public(candidate)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--expected-sha256", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--receipt", required=True, type=Path)
    args = parser.parse_args()

    raw = args.baseline.read_bytes()
    actual = sha256_bytes(raw)
    if not re.fullmatch(r"[0-9a-f]{64}", args.expected_sha256):
        raise SystemExit("expected SHA-256 must be 64 lowercase hex characters")
    if actual != args.expected_sha256:
        raise SystemExit(
            f"baseline SHA-256 mismatch: expected {args.expected_sha256}, got {actual}"
        )

    candidate, receipt = build_candidate(raw.decode("utf-8"))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(candidate, encoding="utf-8")
    receipt.update(
        {
            "gate_id": "P0-6I-A",
            "evidence_grade": "L2-local-candidate",
            "nginx_syntax_tested": False,
            "production_applied": False,
        }
    )
    args.receipt.write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(receipt, ensure_ascii=False, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
