#!/usr/bin/env python3
"""Build a skills-only optional Portal identity bridge from an exact baseline.

The transformer is offline and reversible. It never connects to a host, changes
the shared main Nginx config, or reloads a process.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re


SERVER_BEGIN = "# P0-6I-B2 OPTIONAL IDENTITY BRIDGE SERVER BEGIN"
SERVER_END = "# P0-6I-B2 OPTIONAL IDENTITY BRIDGE SERVER END"
CAPABILITY_BEGIN = "# P0-6I-B2 CAPABILITY IDENTITY CAPTURE BEGIN"
CAPABILITY_END = "# P0-6I-B2 CAPABILITY IDENTITY CAPTURE END"
CLIENT_ASSERTION_GUARD = 'if ($http_x_p2s_identity_assertion != "") { return 400; }'
CLIENT_ORIGINAL_URI_GUARD = 'if ($http_x_original_uri != "") { return 400; }'
EXTERNAL_OPTIONAL_IDENTITY_GUARD = (
    'if ($request_uri ~ "^/_portal_identity_optional(?:[?].*)?$") { return 404; }'
)
CAPABILITY_ROUTE = "/api/capabilities"


class CandidateError(RuntimeError):
    pass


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


def _find_exact_location(text: str, route: str) -> tuple[int, int, str, int]:
    pattern = re.compile(
        rf"(?m)^(?P<indent>[ \t]*)location[ \t]+=[ \t]+{re.escape(route)}[ \t]*\{{"
    )
    matches = list(pattern.finditer(text))
    if len(matches) != 1:
        raise CandidateError(f"location_count:{route}:{len(matches)}")
    match = matches[0]
    opening = text.find("{", match.start(), match.end())
    return match.start(), _balanced_block_end(text, opening), match.group("indent"), opening


def _strip_region(text: str, begin_marker: str, end_marker: str) -> str:
    begin_count = text.count(begin_marker)
    end_count = text.count(end_marker)
    if begin_count != end_count or begin_count not in {0, 1}:
        raise CandidateError(f"managed_marker_count:{begin_marker}:{begin_count}:{end_count}")
    if begin_count == 0:
        return text
    begin = text.index(begin_marker)
    end = text.index(end_marker)
    if end < begin:
        raise CandidateError(f"managed_marker_order:{begin_marker}")
    line_start = text.rfind("\n", 0, begin) + 1
    line_end = text.find("\n", end)
    if line_end == -1:
        line_end = len(text)
    else:
        line_end += 1
    if line_end < len(text) and text[line_end] == "\n":
        line_end += 1
    return text[:line_start] + text[line_end:]


def strip_managed_changes(text: str) -> str:
    text = _strip_region(text, CAPABILITY_BEGIN, CAPABILITY_END)
    return _strip_region(text, SERVER_BEGIN, SERVER_END)


def _verify_baseline(text: str) -> None:
    if text.count("server_name skills.lute-tlz-dddd.top;") != 1:
        raise CandidateError("unexpected_skills_server_count")
    if text.count("include /etc/nginx/auth_gate.conf;") != 1:
        raise CandidateError("portal_auth_gate_missing_or_duplicated")
    if "api.deepseek.com" in text.lower():
        raise CandidateError("direct_model_upstream_present")
    if text.count(CLIENT_ORIGINAL_URI_GUARD) != 1:
        raise CandidateError("client_original_uri_guard_missing_or_duplicated")
    if CLIENT_ASSERTION_GUARD in text:
        raise CandidateError("unmanaged_assertion_guard_present")
    start, end, _indent, _opening = _find_exact_location(text, CAPABILITY_ROUTE)
    block = text[start:end]
    for forbidden in (
        "auth_request /_portal_identity_optional;",
        "auth_request_set $p2s_identity_assertion",
        "proxy_set_header X-P2S-Identity-Assertion",
    ):
        if forbidden in block:
            raise CandidateError("unmanaged_capability_identity_bridge_present")


def _server_region(indent: str) -> str:
    inner = indent + "    "
    return (
        f"{indent}{SERVER_BEGIN}\n"
        f"{indent}# Reject client-supplied identity before any optional auth subrequest.\n"
        f"{indent}{CLIENT_ASSERTION_GUARD}\n\n"
        f"{indent}# Keep the auth-only location unreachable as a top-level request.\n"
        f"{indent}{EXTERNAL_OPTIONAL_IDENTITY_GUARD}\n\n"
        f"{indent}location = /_portal_identity_optional {{\n"
        f"{inner}internal;\n"
        f"{inner}auth_request off;\n"
        f"{inner}proxy_pass http://portal_auth/portal/identity;\n"
        f"{inner}proxy_pass_request_body off;\n"
        f"{inner}proxy_set_header Content-Length \"\";\n"
        f"{inner}proxy_set_header Cookie $http_cookie;\n"
        f"{inner}proxy_set_header X-P2S-Original-Method $request_method;\n"
        f"{inner}proxy_set_header X-P2S-Original-URI $request_uri;\n"
        f"{inner}proxy_set_header X-P2S-Identity-Assertion \"\";\n"
        f"{inner}proxy_intercept_errors on;\n"
        f"{inner}error_page 301 302 303 307 308 400 401 403 404 500 502 503 504 = @p2s_identity_anonymous;\n"
        f"{indent}}}\n\n"
        f"{indent}location @p2s_identity_anonymous {{\n"
        f"{inner}internal;\n"
        f"{inner}return 204;\n"
        f"{indent}}}\n"
        f"{indent}{SERVER_END}\n\n"
    )


def _capability_region(inner: str) -> str:
    return (
        f"{inner}{CAPABILITY_BEGIN}\n"
        f"{inner}auth_request /_portal_identity_optional;\n"
        f"{inner}auth_request_set $p2s_identity_assertion $upstream_http_x_p2s_identity_assertion;\n"
        f"{inner}proxy_set_header X-P2S-Identity-Assertion $p2s_identity_assertion;\n"
        f"{inner}{CAPABILITY_END}\n"
    )


def _server_region_insertion(text: str, location_start: int, indent: str) -> int:
    previous_start = text.rfind("\n", 0, max(0, location_start - 1)) + 1
    previous_line = text[previous_start:location_start].strip()
    if previous_line == "# P0-6C: paper2skills capability truth / fail-closed model route":
        return previous_start
    return location_start


def verify_candidate(candidate: str, baseline: str) -> dict[str, object]:
    if strip_managed_changes(candidate) != baseline:
        raise CandidateError("candidate_changes_escape_managed_scope")
    for marker in (SERVER_BEGIN, SERVER_END, CAPABILITY_BEGIN, CAPABILITY_END):
        if candidate.count(marker) != 1:
            raise CandidateError(f"marker_count:{marker}")
    if candidate.count(CLIENT_ASSERTION_GUARD) != 1:
        raise CandidateError("client_assertion_guard_count")
    if candidate.count(CLIENT_ORIGINAL_URI_GUARD) != 1:
        raise CandidateError("client_original_uri_guard_changed")
    if candidate.count(EXTERNAL_OPTIONAL_IDENTITY_GUARD) != 1:
        raise CandidateError("external_optional_identity_guard_count")
    if candidate.count("$http_x_p2s_identity_assertion") != 1:
        raise CandidateError("client_assertion_variable_must_only_feed_guard")
    if candidate.count("location = /_portal_identity_optional {") != 1:
        raise CandidateError("optional_identity_location_count")
    if candidate.count("location @p2s_identity_anonymous {") != 1:
        raise CandidateError("anonymous_fallback_location_count")
    start, end, _indent, _opening = _find_exact_location(candidate, CAPABILITY_ROUTE)
    block = candidate[start:end]
    required = (
        "auth_request /_portal_identity_optional;",
        "auth_request_set $p2s_identity_assertion $upstream_http_x_p2s_identity_assertion;",
        "proxy_set_header X-P2S-Identity-Assertion $p2s_identity_assertion;",
    )
    for directive in required:
        if block.count(directive) != 1:
            raise CandidateError(f"capability_directive_count:{directive}")
    if "proxy_set_header X-P2S-Identity-Assertion $http_" in candidate:
        raise CandidateError("client_identity_forwarding_present")
    optional_start = candidate.index("location = /_portal_identity_optional {")
    optional_end = _balanced_block_end(
        candidate, candidate.index("{", optional_start)
    )
    optional = candidate[optional_start:optional_end]
    for directive in (
        "internal;",
        "auth_request off;",
        "proxy_pass http://portal_auth/portal/identity;",
        'proxy_set_header X-P2S-Identity-Assertion "";',
        "proxy_intercept_errors on;",
        "error_page 301 302 303 307 308 400 401 403 404 500 502 503 504 = @p2s_identity_anonymous;",
    ):
        if directive not in optional:
            raise CandidateError(f"optional_identity_boundary_missing:{directive}")
    return {
        "scope": "skills.conf only",
        "other_portal_consumers_modified": False,
        "client_assertion_rejected": True,
        "external_optional_identity_rejected": True,
        "optional_identity_subrequest": True,
        "anonymous_and_portal_failure_degrade_to_visitor": True,
        "capability_forwards_only_subrequest_assertion": True,
        "managed_scope_reversible_to_exact_baseline": True,
        "candidate_sha256": sha256_bytes(candidate.encode("utf-8")),
    }


def build_candidate(raw: str) -> tuple[str, dict[str, object]]:
    baseline = strip_managed_changes(raw)
    _verify_baseline(baseline)
    start, _end, indent, _opening = _find_exact_location(baseline, CAPABILITY_ROUTE)
    insertion = _server_region_insertion(baseline, start, indent)
    candidate = baseline[:insertion] + _server_region(indent) + baseline[insertion:]
    _shifted_start, _shifted_end, shifted_indent, shifted_opening = _find_exact_location(
        candidate, CAPABILITY_ROUTE
    )
    line_end = candidate.find("\n", shifted_opening)
    if line_end == -1:
        raise CandidateError("capability_location_header_malformed")
    candidate = (
        candidate[: line_end + 1]
        + _capability_region(shifted_indent + "    ")
        + candidate[line_end + 1 :]
    )
    receipt = verify_candidate(candidate, baseline)
    receipt["baseline_sha256"] = sha256_bytes(baseline.encode("utf-8"))
    receipt["idempotent"] = build_candidate_once(candidate) == candidate
    if not receipt["idempotent"]:
        raise CandidateError("candidate_not_idempotent")
    return candidate, receipt


def build_candidate_once(raw: str) -> str:
    baseline = strip_managed_changes(raw)
    _verify_baseline(baseline)
    start, _end, indent, _opening = _find_exact_location(baseline, CAPABILITY_ROUTE)
    insertion = _server_region_insertion(baseline, start, indent)
    candidate = baseline[:insertion] + _server_region(indent) + baseline[insertion:]
    _start, _end, cap_indent, opening = _find_exact_location(candidate, CAPABILITY_ROUTE)
    line_end = candidate.find("\n", opening)
    if line_end == -1:
        raise CandidateError("capability_location_header_malformed")
    return (
        candidate[: line_end + 1]
        + _capability_region(cap_indent + "    ")
        + candidate[line_end + 1 :]
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--expected-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    baseline_bytes = args.baseline.read_bytes()
    actual = sha256_bytes(baseline_bytes)
    if not re.fullmatch(r"[0-9a-f]{64}", args.expected_sha256):
        raise SystemExit("expected SHA-256 must be 64 lowercase hex characters")
    if actual != args.expected_sha256:
        raise SystemExit(
            f"baseline SHA-256 mismatch: expected {args.expected_sha256}, got {actual}"
        )
    candidate, receipt = build_candidate(baseline_bytes.decode("utf-8"))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(candidate, encoding="utf-8")
    receipt.update(
        {
            "evidence_grade": "L2-fixture-or-dry-run",
            "nginx_syntax_tested": False,
            "production_applied": False,
        }
    )
    args.receipt.write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(receipt, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
