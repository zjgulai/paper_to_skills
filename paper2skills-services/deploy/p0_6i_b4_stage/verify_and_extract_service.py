#!/usr/bin/env python3
"""Verify and safely extract the exact B4 p2s candidate package."""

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
    "p0-6i-b4-identity.conf",
    "portal_identity.py",
    "portal_identity_http.py",
    "portal_identity_issuer.py",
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
    if not str(stage).startswith("/opt/paper2skills/staging/p0-6i-b4-"):
        raise SystemExit("unexpected stage root")
    manifest = json.loads(
        (stage / "packages/service-release-manifest.json").read_text(encoding="utf-8")
    )
    if manifest.get("release_id") != "p0-6i-b4-20260814":
        raise SystemExit("unexpected release id")
    if manifest.get("identity_drop_in") != "p0-6i-b4-identity.conf":
        raise SystemExit("unexpected identity drop-in")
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
            path = Path(member.name)
            if path.is_absolute() or ".." in path.parts or not member.isfile():
                raise SystemExit(f"unsafe member: {member.name}")
        candidate.mkdir(mode=0o700)
        archive.extractall(candidate)
    for name, expected in manifest["package_members"].items():
        if sha256(candidate / name) != expected:
            raise SystemExit(f"member hash mismatch: {name}")
    requirements = {}
    for line in (candidate / "requirements.txt").read_text(encoding="utf-8").splitlines():
        if "==" in line:
            name, version = line.split("==", 1)
            requirements[name.strip().lower()] = version.strip()
    runtime = {name: importlib.metadata.version(name) for name in RUNTIME_PACKAGES}
    mismatches = {
        name: {"required": requirements.get(name), "observed": version}
        for name, version in runtime.items()
        if requirements.get(name) != version
    }
    for name in EXPECTED_MEMBERS:
        if name.endswith(".py"):
            compile((candidate / name).read_text(encoding="utf-8"), name, "exec")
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
    (stage / "receipts/service-preflight.json").write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(receipt, ensure_ascii=False, sort_keys=True))
    return 0 if not mismatches else 1


if __name__ == "__main__":
    raise SystemExit(main())
