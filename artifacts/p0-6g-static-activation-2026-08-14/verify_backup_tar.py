#!/usr/bin/env python3
"""Verify that the exact production static backup is safe to extract."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import PurePosixPath
import tarfile


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    unsafe: list[str] = []
    regular_files = 0
    digest = hashlib.sha256()
    with open(args.archive, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    with tarfile.open(args.archive, "r:gz") as archive:
        members = archive.getmembers()
        for member in members:
            name = member.name[2:] if member.name.startswith("./") else member.name
            pure = PurePosixPath(name or ".")
            if pure.is_absolute() or ".." in pure.parts or member.name.startswith("/"):
                unsafe.append(f"path:{member.name}")
            if not (member.isfile() or member.isdir()):
                unsafe.append(f"type:{member.name}:{member.type!r}")
            if member.isfile():
                regular_files += 1
    receipt = {
        "status": "PASS" if not unsafe and regular_files == 3121 else "FAIL",
        "archive_sha256": digest.hexdigest(),
        "member_count": len(members),
        "regular_file_count": regular_files,
        "unsafe_members": unsafe,
    }
    with open(args.output, "w", encoding="utf-8") as handle:
        handle.write(json.dumps(receipt, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    print(json.dumps(receipt, ensure_ascii=False, sort_keys=True), flush=True)
    return 0 if receipt["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
