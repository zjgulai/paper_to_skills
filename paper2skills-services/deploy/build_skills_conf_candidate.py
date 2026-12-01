#!/usr/bin/env python3
"""Build a minimal paper2skills ingress closure from a pinned skills.conf baseline.

This tool never connects to a host and never reloads Nginx. The caller must supply
an exact baseline SHA-256 so a stale or unexpected shared-ingress file fails closed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from urllib.parse import urlsplit


TARGET_ROUTES = ("/api/capabilities", "/api/chat", "/api/agent")
CLIENT_ORIGINAL_URI_GUARD = 'if ($http_x_original_uri != "") { return 400; }'
UPSTREAM_SOURCE_ROUTES = (
    "/api/feishu-callback",
    "/api/reports",
    "/api/v1/",
    "/api/",
)


class CandidateError(RuntimeError):
    """Raised when the shared-ingress baseline cannot be transformed safely."""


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


def find_location_blocks(text: str, route: str) -> list[tuple[int, int, str]]:
    pattern = re.compile(
        rf"(?m)^(?P<indent>[ \t]*)location[ \t]+(?:=[ \t]+)?{re.escape(route)}[ \t]*\{{"
    )
    blocks: list[tuple[int, int, str]] = []
    for match in pattern.finditer(text):
        opening = text.find("{", match.start(), match.end())
        end = _balanced_block_end(text, opening)
        while end < len(text) and text[end] in " \t":
            end += 1
        if end < len(text) and text[end] == "\n":
            end += 1
        blocks.append((match.start(), end, match.group("indent")))
    return blocks


def _proxy_pass_from_block(block: str) -> str | None:
    match = re.search(r"(?m)^\s*proxy_pass\s+(http[^;\s]+)\s*;", block)
    return match.group(1) if match else None


def discover_p2s_upstream(text: str) -> tuple[str, str]:
    for route in UPSTREAM_SOURCE_ROUTES:
        for start, end, _indent in find_location_blocks(text, route):
            upstream = _proxy_pass_from_block(text[start:end])
            if upstream and "deepseek" not in upstream.lower():
                parsed = urlsplit(upstream)
                if parsed.scheme not in {"http", "https"} or not parsed.netloc:
                    continue
                # Source locations often use a route-specific proxy_pass URI.
                # Exact Chat/Agent/capability locations must preserve their own
                # incoming path, so only the backend origin may be reused.
                return f"{parsed.scheme}://{parsed.netloc}", route
    raise CandidateError("p2s_upstream_not_found")


def _route_block(indent: str, route: str, upstream: str) -> str:
    timeout = "15s" if route == "/api/capabilities" else "30s"
    return (
        f"{indent}# P0-6C: paper2skills capability truth / fail-closed model route\n"
        f"{indent}location = {route} {{\n"
        f"{indent}    proxy_pass {upstream};\n"
        f"{indent}    proxy_set_header Host $host;\n"
        f"{indent}    proxy_set_header X-Real-IP $remote_addr;\n"
        f"{indent}    proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;\n"
        f"{indent}    proxy_set_header X-Forwarded-Proto $scheme;\n"
        f"{indent}    proxy_read_timeout {timeout};\n"
        f"{indent}}}\n\n"
    )


def verify_candidate(text: str, expected_upstream: str) -> dict[str, object]:
    if "include /etc/nginx/auth_gate.conf;" not in text:
        raise CandidateError("portal_auth_gate_missing")
    if "api.deepseek.com" in text.lower():
        raise CandidateError("direct_deepseek_upstream_remains")
    if text.count(CLIENT_ORIGINAL_URI_GUARD) != 1:
        raise CandidateError("client_original_uri_guard_missing_or_duplicated")

    routes: dict[str, str] = {}
    for route in TARGET_ROUTES:
        blocks = find_location_blocks(text, route)
        if len(blocks) != 1:
            raise CandidateError(f"route_block_count:{route}:{len(blocks)}")
        start, end, _indent = blocks[0]
        block = text[start:end]
        upstream = _proxy_pass_from_block(block)
        if upstream != expected_upstream:
            raise CandidateError(f"unexpected_route_upstream:{route}")
        if re.search(r"(?im)^\s*proxy_set_header\s+Authorization\b", block):
            raise CandidateError(f"authorization_header_remains:{route}")
        routes[route] = upstream
    return {
        "portal_auth_gate_preserved": True,
        "client_original_uri_rejected": True,
        "direct_deepseek_absent": True,
        "routes": routes,
    }


def build_candidate(baseline: str) -> tuple[str, dict[str, object]]:
    if "server_name skills.lute-tlz-dddd.top;" not in baseline:
        raise CandidateError("unexpected_server_name")
    if "include /etc/nginx/auth_gate.conf;" not in baseline:
        raise CandidateError("portal_auth_gate_missing")

    upstream, upstream_source = discover_p2s_upstream(baseline)
    edits: list[tuple[int, int]] = []
    for route in TARGET_ROUTES:
        edits.extend((start, end) for start, end, _indent in find_location_blocks(baseline, route))
    candidate = baseline
    for start, end in sorted(edits, reverse=True):
        candidate = candidate[:start] + candidate[end:]

    if CLIENT_ORIGINAL_URI_GUARD not in candidate:
        auth_gate = re.search(
            r"(?m)^(?P<indent>[ \t]*)include /etc/nginx/auth_gate\.conf;[ \t]*$",
            candidate,
        )
        if auth_gate is None:
            raise CandidateError("portal_auth_gate_missing")
        indent = auth_gate.group("indent")
        guard = (
            f"{indent}# Reject client-controlled auth bypass input before auth_request.\n"
            f"{indent}{CLIENT_ORIGINAL_URI_GUARD}\n"
        )
        candidate = candidate[:auth_gate.start()] + guard + candidate[auth_gate.start():]

    fallback_blocks = find_location_blocks(candidate, "/")
    if len(fallback_blocks) != 1:
        raise CandidateError(f"static_fallback_block_count:{len(fallback_blocks)}")
    insertion, _end, indent = fallback_blocks[0]
    route_blocks = "".join(_route_block(indent, route, upstream) for route in TARGET_ROUTES)
    candidate = candidate[:insertion] + route_blocks + candidate[insertion:]
    verification = verify_candidate(candidate, upstream)
    verification["upstream_source_route"] = upstream_source
    verification["candidate_sha256"] = sha256_bytes(candidate.encode("utf-8"))
    return candidate, verification


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--expected-sha256", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--receipt", type=Path)
    args = parser.parse_args()

    baseline_bytes = args.baseline.read_bytes()
    actual = sha256_bytes(baseline_bytes)
    if not re.fullmatch(r"[0-9a-f]{64}", args.expected_sha256):
        raise SystemExit("expected SHA-256 must be 64 lowercase hex characters")
    if actual != args.expected_sha256:
        raise SystemExit(f"baseline SHA-256 mismatch: expected {args.expected_sha256}, got {actual}")

    candidate, verification = build_candidate(baseline_bytes.decode("utf-8"))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(candidate, encoding="utf-8")
    receipt = {
        "baseline_sha256": actual,
        **verification,
        "nginx_syntax_tested": False,
        "production_applied": False,
    }
    if args.receipt:
        args.receipt.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
