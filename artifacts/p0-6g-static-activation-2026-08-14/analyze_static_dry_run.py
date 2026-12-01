#!/usr/bin/env python3
"""Analyze the exact rsync dry-run before P0-6G activation."""

from __future__ import annotations

import argparse
import json
from pathlib import PurePosixPath


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    lines = [line.rstrip("\n") for line in open(args.input, encoding="utf-8") if line.strip()]
    deletions: list[str] = []
    changes: list[dict[str, str]] = []
    for line in lines:
        if line.startswith("*deleting"):
            deletions.append(line.split(None, 1)[1].lstrip("|"))
            continue
        if "|" in line:
            itemized, name = line.split("|", 1)
            changes.append({"itemized": itemized, "path": name})
    non_appledouble_deletions = [
        name for name in deletions if not PurePosixPath(name.rstrip("/")).name.startswith("._")
    ]
    added_files = [item for item in changes if item["itemized"].startswith(">f+++++++++")]
    receipt = {
        "status": "PASS" if len(deletions) == 1565 and not non_appledouble_deletions and len(added_files) == 5 else "FAIL",
        "line_count": len(lines),
        "deletion_count": len(deletions),
        "appledouble_deletion_count": len(deletions) - len(non_appledouble_deletions),
        "non_appledouble_deletions": non_appledouble_deletions,
        "change_count": len(changes),
        "added_file_count": len(added_files),
        "added_files": added_files,
    }
    with open(args.output, "w", encoding="utf-8") as handle:
        handle.write(json.dumps(receipt, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    print(json.dumps(receipt, ensure_ascii=False, sort_keys=True), flush=True)
    return 0 if receipt["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
