#!/usr/bin/env python3
"""Verify and extract the exact P0-6E service package inside isolated staging."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
from pathlib import Path
import re
import subprocess
import sys
import tarfile


EXPECTED_STAGE = Path("/opt/paper2skills/staging/p0-6e-20260814T100042+0800")
PACKAGE_NAME = "p2s-service-p0-6e-20260814.tar.gz"
EXPECTED_MEMBERS = {
    "app.py",
    "capabilities.json",
    "feishu_oauth.py",
    "p0-6c-identity.conf",
    "requirements.txt",
}
EXPECTED_RUNTIME = {
    "fastapi": "0.138.0",
    "starlette": "1.3.1",
    "uvicorn": "0.49.0",
    "requests": "2.34.2",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    if len(sys.argv) != 2 or Path(sys.argv[1]).resolve() != EXPECTED_STAGE:
        raise SystemExit("unexpected P0-6E stage path")
    stage = EXPECTED_STAGE
    manifest = json.loads((stage / "service-release-manifest.json").read_text(encoding="utf-8"))
    if manifest.get("release_id") != "p0-6e-20260814" or manifest.get("scope") != "service-only":
        raise SystemExit("unexpected service manifest")
    package = stage / PACKAGE_NAME
    if sha256(package) != manifest["package"]["sha256"]:
        raise SystemExit("service package hash mismatch")

    with tarfile.open(package, "r:gz") as archive:
        members = archive.getmembers()
        names = {item.name for item in members}
        if names != EXPECTED_MEMBERS:
            raise SystemExit("service package member set mismatch")
        for item in members:
            path = Path(item.name)
            if path.is_absolute() or ".." in path.parts or not item.isfile():
                raise SystemExit(f"unsafe package member: {item.name}")
        candidate = stage / "service-candidate"
        if candidate.exists():
            raise SystemExit("service candidate directory already exists")
        candidate.mkdir(mode=0o700)
        archive.extractall(candidate)

    for name, expected in manifest["package_members"].items():
        if sha256(candidate / name) != expected:
            raise SystemExit(f"candidate member hash mismatch: {name}")
    app_text = (candidate / "app.py").read_text(encoding="utf-8")
    drop_in = (candidate / "p0-6c-identity.conf").read_text(encoding="utf-8")
    if not re.search(r'P2S_RETENTION_MUTATION_ENABLED"\s*,\s*"0"', app_text):
        raise SystemExit("retention mutation is not default-off")
    if "Environment=P2S_IDENTITY_MODE=visitor_only" not in drop_in:
        raise SystemExit("visitor-only identity drop-in missing")
    if "Environment=P2S_RETENTION_MUTATION_ENABLED=0" not in drop_in:
        raise SystemExit("retention mutation drop-in guard missing")

    subprocess.run(
        [sys.executable, "-m", "py_compile", str(candidate / "app.py"), str(candidate / "feishu_oauth.py")],
        check=True,
    )
    observed_runtime = {
        name: importlib.metadata.version(name)
        for name in EXPECTED_RUNTIME
    }
    if observed_runtime != EXPECTED_RUNTIME:
        raise SystemExit(f"runtime dependency drift: {observed_runtime}")
    receipt = {
        "stage": str(stage),
        "package_sha256": sha256(package),
        "candidate_member_count": len(EXPECTED_MEMBERS),
        "runtime_dependencies": observed_runtime,
        "candidate_compile": "PASS",
        "visitor_only": True,
        "retention_mutation_enabled": False,
        "production_applied": False,
    }
    (stage / "SERVICE_PREFLIGHT.json").write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(receipt, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
