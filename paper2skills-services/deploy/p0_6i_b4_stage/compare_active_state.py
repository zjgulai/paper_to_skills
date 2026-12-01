#!/usr/bin/env python3
"""Fail if isolated B4 work changes any active file, service, container, or image."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--after", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    before = json.loads(args.before.read_text(encoding="utf-8"))
    after = json.loads(args.after.read_text(encoding="utf-8"))
    keys = (
        "active_file_sha256",
        "portal_source_sha256",
        "p2s_service",
        "target_containers",
        "all_container_set_sha256",
        "all_image_set_sha256",
    )
    checks = {key: before.get(key) == after.get(key) for key in keys}
    payload = {
        "checks": checks,
        "pass": all(checks.values()),
        "production_mutated": False,
        "secret_content_read": False,
    }
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(payload, sort_keys=True))
    return 0 if payload["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
