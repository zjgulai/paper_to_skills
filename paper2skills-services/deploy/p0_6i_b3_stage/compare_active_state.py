#!/usr/bin/env python3
"""Compare B3 active-state snapshots and write a fail-closed receipt."""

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
    fields = (
        "active_file_sha256",
        "p2s_service",
        "target_containers",
        "all_container_set_sha256",
    )
    comparisons = {field: before.get(field) == after.get(field) for field in fields}
    cleanup_path = args.output.parent / "cleanup.txt"
    cleanup_lines = cleanup_path.read_text(encoding="utf-8").splitlines()
    required_cleanup = {
        "temporary_nginx_removed=true",
        "port_28765_free=true",
        "port_28787_free=true",
        "port_28081_free=true",
        "secret_runtime_removed=true",
    }
    cleanup_pass = required_cleanup.issubset(set(cleanup_lines))
    result = {
        "evidence_grade": "L4-authorized-live-stage-only",
        "comparisons": comparisons,
        "cleanup_pass": cleanup_pass,
        "active_state_zero_drift": all(comparisons.values()),
        "production_applied": False,
    }
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    if not result["active_state_zero_drift"] or not cleanup_pass:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
