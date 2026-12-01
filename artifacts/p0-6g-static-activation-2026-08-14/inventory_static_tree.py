#!/usr/bin/env python3
"""Create a content-only receipt for the paper2skills static tree."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path


KEY_FILES = (
    "index.html",
    "capabilities.html",
    "chat.html",
    "agents.html",
    "agent-report.html",
    "pricing.html",
    "settings.html",
    "build-report.json",
    "assets/capabilities.json",
    "assets/capability-gate.js",
    "assets/chat-page.js",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inventory(root: Path) -> dict:
    root = root.resolve()
    if not root.is_dir():
        raise SystemExit(f"static root missing: {root}")
    files: list[dict] = []
    symlinks: list[str] = []
    appledouble: list[str] = []
    for directory, dirnames, filenames in os.walk(root, followlinks=False):
        current = Path(directory)
        for name in sorted(dirnames):
            path = current / name
            if path.is_symlink():
                symlinks.append(path.relative_to(root).as_posix())
        for name in sorted(filenames):
            path = current / name
            relative = path.relative_to(root).as_posix()
            if path.is_symlink():
                symlinks.append(relative)
                continue
            if name.startswith("._"):
                appledouble.append(relative)
            stat = path.stat()
            files.append(
                {
                    "path": relative,
                    "sha256": sha256_file(path),
                    "bytes": stat.st_size,
                    "mode": f"{stat.st_mode & 0o777:04o}",
                }
            )
    files.sort(key=lambda item: item["path"])
    tree = hashlib.sha256()
    for item in files:
        tree.update(
            (
                f"{item['path']}\0{item['sha256']}\0{item['bytes']}\0{item['mode']}\n"
            ).encode("utf-8")
        )
    file_map = {item["path"]: item for item in files}
    return {
        "observed_at": datetime.now(timezone.utc).isoformat(),
        "root": str(root),
        "tree_sha256": tree.hexdigest(),
        "file_count": len(files),
        "total_bytes": sum(item["bytes"] for item in files),
        "symlinks": symlinks,
        "symlink_count": len(symlinks),
        "appledouble": appledouble,
        "appledouble_count": len(appledouble),
        "key_files": {name: file_map.get(name) for name in KEY_FILES},
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    receipt = inventory(args.root)
    rendered = json.dumps(receipt, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.write_text(rendered, encoding="utf-8")
        summary = {
            key: receipt[key]
            for key in (
                "observed_at",
                "root",
                "tree_sha256",
                "file_count",
                "total_bytes",
                "symlink_count",
                "appledouble_count",
                "key_files",
            )
        }
        print(json.dumps(summary, ensure_ascii=False, sort_keys=True), flush=True)
    else:
        print(rendered, end="", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
