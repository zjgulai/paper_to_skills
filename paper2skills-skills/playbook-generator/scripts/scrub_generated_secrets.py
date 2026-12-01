#!/usr/bin/env python3
"""Remove credential-shaped material from existing generated text artifacts.

This is a recovery utility for outputs created before write_file() gained its
fail-closed redaction gate. It reports paths and counts only; secret values are
never printed.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from build_playbook import redact_generated_secrets


TEXT_SUFFIXES = {
    ".css",
    ".html",
    ".js",
    ".json",
    ".md",
    ".py",
    ".sh",
    ".toml",
    ".txt",
    ".xml",
    ".yaml",
    ".yml",
}


def scrub_tree(root: Path) -> tuple[int, int]:
    changed_files = 0
    replacements = 0
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.is_symlink() or path.suffix.lower() not in TEXT_SUFFIXES:
            continue
        try:
            original = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        sanitized = redact_generated_secrets(original)
        if sanitized == original:
            continue
        changed_files += 1
        replacements += sum(
            original.count(marker)
            for marker in (
                "https://open.feishu.cn/open-apis/bot/v2/hook/",
                "sk-",
                "PRIVATE KEY-----",
            )
        )
        path.write_text(sanitized, encoding="utf-8")
        print(path)
    return changed_files, replacements


def main() -> int:
    parser = argparse.ArgumentParser(description="Scrub secrets from generated paper2skills artifacts")
    parser.add_argument("root", nargs="?", default="playbook")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    if not root.is_dir():
        parser.error(f"output directory does not exist: {root}")
    changed_files, replacements = scrub_tree(root)
    print(f"changed_files={changed_files} replacement_upper_bound={replacements}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
