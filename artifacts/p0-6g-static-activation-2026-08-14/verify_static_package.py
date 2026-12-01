#!/usr/bin/env python3
"""Fail closed on unsafe or non-reproducible P0-6G static archives."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import tarfile


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--package", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    expected_package = manifest["package"]
    failures: list[str] = []
    if sha256_file(args.package) != expected_package["sha256"]:
        failures.append("package_hash_mismatch")
    observed: dict[str, str] = {}
    target_tree = hashlib.sha256()
    unsafe: list[str] = []
    with tarfile.open(args.package, "r:gz") as archive:
        members = archive.getmembers()
        for member in members:
            pure = PurePosixPath(member.name)
            if pure.is_absolute() or ".." in pure.parts or member.name.startswith("/"):
                unsafe.append(f"path:{member.name}")
            if not member.isfile():
                unsafe.append(f"type:{member.name}:{member.type!r}")
            if pure.name.startswith("._"):
                unsafe.append(f"appledouble:{member.name}")
            if pure.suffix.lower() in {".pem", ".key", ".p12", ".pfx"}:
                unsafe.append(f"credential:{member.name}")
            extracted = archive.extractfile(member)
            if extracted is not None:
                observed[member.name] = hashlib.sha256(extracted.read()).hexdigest()
    for member in sorted((item for item in members if item.name in observed), key=lambda item: item.name):
        target_tree.update(
            f"{member.name}\0{observed[member.name]}\0{member.size}\0{member.mode:04o}\n".encode("utf-8")
        )
    if unsafe:
        failures.append("unsafe_members")
    if observed != manifest["package_members"]:
        failures.append("member_hash_mismatch")
    if len(observed) != expected_package["member_count"]:
        failures.append("member_count_mismatch")
    if target_tree.hexdigest() != manifest["target_tree_sha256"]:
        failures.append("target_tree_hash_mismatch")
    receipt = {
        "status": "PASS" if not failures else "FAIL",
        "package_sha256": sha256_file(args.package),
        "member_count": len(observed),
        "unsafe_members": unsafe,
        "member_hashes_match": observed == manifest["package_members"],
        "target_tree_sha256": target_tree.hexdigest(),
        "failures": failures,
    }
    args.output.write_text(json.dumps(receipt, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(receipt, ensure_ascii=False, sort_keys=True), flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
