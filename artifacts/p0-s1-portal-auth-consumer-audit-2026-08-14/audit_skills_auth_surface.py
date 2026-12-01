#!/usr/bin/env python3
"""Summarize auth inheritance for the exact active skills.conf without secrets."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path


ROOT = Path(__file__).parents[1]
SOURCE = ROOT / "p0-6i-a-public-surface-candidate-2026-08-14" / "skills.conf.candidate"
OUTPUT = Path(__file__).with_name("SKILLS_AUTH_SURFACE.json")


def balanced_end(text: str, opening: int) -> int:
    depth = 0
    quote = ""
    escaped = False
    comment = False
    for index in range(opening, len(text)):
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
    raise RuntimeError("unbalanced nginx block")


def main() -> int:
    raw = SOURCE.read_bytes()
    text = raw.decode("utf-8")
    locations = []
    for match in re.finditer(r"(?m)^\s*location\s+([^\n{]+)\s*\{", text):
        opening = text.find("{", match.start(), match.end())
        end = balanced_end(text, opening)
        block = text[match.start():end]
        proxy = re.search(r"(?m)^\s*proxy_pass\s+([^;]+);", block)
        explicit_off = bool(re.search(r"(?m)^\s*auth_request\s+off\s*;", block))
        locations.append(
            {
                "location": " ".join(match.group(1).split()),
                "explicit_auth_request_off": explicit_off,
                "inherits_portal_auth": not explicit_off,
                "proxy_pass": proxy.group(1) if proxy else None,
                "uses_internal_secret_header_include": "skills-secret-headers.conf" in block,
                "forwards_client_authorization": "proxy_set_header Authorization $http_authorization;" in block,
            }
        )

    receipt = {
        "gate_id": "P0-S1",
        "source": str(SOURCE),
        "source_sha256": hashlib.sha256(raw).hexdigest(),
        "server_name": "skills.lute-tlz-dddd.top",
        "server_includes_auth_gate": text.count("include /etc/nginx/auth_gate.conf;") == 1,
        "client_original_uri_guard_count": text.count('if ($http_x_original_uri != "") { return 400; }'),
        "auth_request_set_count": len(re.findall(r"(?m)^\s*auth_request_set\s+", text)),
        "location_count": len(locations),
        "explicit_auth_off_count": sum(x["explicit_auth_request_off"] for x in locations),
        "inherited_portal_auth_count": sum(x["inherits_portal_auth"] for x in locations),
        "locations": locations,
        "secret_header_file_content_inspected": False,
    }
    OUTPUT.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"locations": len(locations), "auth_off": receipt["explicit_auth_off_count"], "inherits": receipt["inherited_portal_auth_count"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
