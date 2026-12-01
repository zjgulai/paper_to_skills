#!/usr/bin/env python3
"""Verify and safely extract the exact B2 service package for B3 staging."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import tarfile


EXPECTED_MEMBERS = {
    "app.py",
    "capabilities.json",
    "feishu_oauth.py",
    "p0-6c-identity.conf",
    "portal_identity.py",
    "portal_identity_v2.py",
    "requirements.txt",
}
RUNTIME_PACKAGES = ("fastapi", "starlette", "uvicorn", "requests", "cryptography")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-root", type=Path, required=True)
    args = parser.parse_args()
    stage = args.stage_root.resolve()
    if not str(stage).startswith("/opt/paper2skills/staging/p0-6i-b3-"):
        raise SystemExit("unexpected stage root")
    manifest_path = stage / "packages/service-release-manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("release_id") != "p0-6i-b2-local":
        raise SystemExit("unexpected release id")
    if manifest.get("production_authorized") is not False:
        raise SystemExit("package must remain production-unauthorized")
    package = stage / "packages" / manifest["package"]["name"]
    if sha256(package) != manifest["package"]["sha256"]:
        raise SystemExit("service package hash mismatch")
    candidate = stage / "service"
    if candidate.exists():
        raise SystemExit("service candidate directory already exists")
    with tarfile.open(package, "r:gz") as archive:
        members = archive.getmembers()
        names = {member.name for member in members}
        if names != EXPECTED_MEMBERS:
            raise SystemExit(f"unexpected members: {sorted(names)}")
        for member in members:
            member_path = Path(member.name)
            if member_path.is_absolute() or ".." in member_path.parts or not member.isfile():
                raise SystemExit(f"unsafe member: {member.name}")
        candidate.mkdir(mode=0o700)
        archive.extractall(candidate)
    for member_name, expected_hash in manifest["package_members"].items():
        if sha256(candidate / member_name) != expected_hash:
            raise SystemExit(f"member hash mismatch: {member_name}")

    requirements = {}
    for line in (candidate / "requirements.txt").read_text(encoding="utf-8").splitlines():
        if "==" in line:
            package_name, version = line.split("==", 1)
            requirements[package_name.strip().lower()] = version.strip()
    runtime = {name: importlib.metadata.version(name) for name in RUNTIME_PACKAGES}
    mismatches = {
        name: {"required": requirements.get(name), "observed": version}
        for name, version in runtime.items()
        if requirements.get(name) != version
    }
    compile(
        (candidate / "portal_identity_v2.py").read_text(encoding="utf-8"),
        str(candidate / "portal_identity_v2.py"),
        "exec",
    )
    receipt = {
        "evidence_grade": "L4-authorized-live-stage-only",
        "package_sha256": sha256(package),
        "member_count": len(members),
        "safe_extract": True,
        "runtime": runtime,
        "runtime_requirement_exact_match": not mismatches,
        "runtime_requirement_mismatches": mismatches,
        "production_applied": False,
    }
    receipts = stage / "receipts"
    receipts.mkdir(mode=0o700, exist_ok=True)
    (receipts / "service-preflight.json").write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(receipt, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
