#!/usr/bin/env python3
"""Build a reproducible, service-only P0-6E activation candidate."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from build_release_candidate import write_reproducible_tar


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SERVICE_ROOT = PROJECT_ROOT / "paper2skills-services"
DEPLOY_ROOT = SERVICE_ROOT / "deploy"
DEFAULT_OUTPUT = PROJECT_ROOT / "artifacts" / "p0-6e-service-activation-2026-08-14" / "packages"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--release-id", default="p0-6e-20260814")
    parser.add_argument(
        "--identity-drop-in",
        type=Path,
        default=DEPLOY_ROOT / "p0-6c-identity.conf",
    )
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)

    entries = [
        (SERVICE_ROOT / name, name)
        for name in (
            "app.py",
            "capabilities.json",
            "feishu_oauth.py",
            "portal_identity.py",
            "portal_identity_v2.py",
            "portal_identity_issuer.py",
            "portal_identity_http.py",
            "requirements.txt",
        )
    ]
    identity_drop_in = args.identity_drop_in.resolve()
    if identity_drop_in.parent != DEPLOY_ROOT.resolve() or not identity_drop_in.is_file():
        raise SystemExit("identity drop-in must be a regular file in the deploy directory")
    entries.append((identity_drop_in, identity_drop_in.name))
    package_name = f"p2s-service-{args.release_id}.tar.gz"
    members = write_reproducible_tar(output / package_name, entries)
    package = {
        "name": package_name,
        "sha256": sha256_file(output / package_name),
        "bytes": (output / package_name).stat().st_size,
        "member_count": len(members),
    }
    manifest = {
        "release_id": args.release_id,
        "evidence_grade": "L2-fixture-or-dry-run",
        "production_authorized": False,
        "production_applied": False,
        "scope": "service-only",
        "runtime_dependency_strategy": (
            "requirements pinned; B4 remote staging must match the target runtime before activation"
        ),
        "identity_drop_in": identity_drop_in.name,
        "retention_mutation": "disabled until a separate data-operation gate",
        "package": package,
        "package_members": members,
    }
    manifest_path = output / "service-release-manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    sums = output / "SHA256SUMS"
    sums.write_text(
        f"{package['sha256']}  {package_name}\n"
        f"{sha256_file(manifest_path)}  {manifest_path.name}\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
