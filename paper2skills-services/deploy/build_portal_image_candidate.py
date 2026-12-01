#!/usr/bin/env python3
"""Package the verified B4 Portal offline build context reproducibly."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from build_release_candidate import write_reproducible_tar


EXPECTED_APP_SHA = "86313d5edeb7ad46a9a9d774d024eb5faed955ac9400f1cc5941b94804b75d04"
EXPECTED_WHEELS = {
    "cffi-2.1.1-cp312-cp312-musllinux_1_2_x86_64.whl": "210019b6c7cf07f081b4c54635c8cf744377001350e29cc0f81c4377b4797735",
    "cryptography-50.0.0-cp311-abi3-musllinux_1_2_x86_64.whl": "7cec5b856506da6defb290f30c9ee687d5f5e8cb0bd3f6459dde43b0b4fa40ef",
    "pycparser-3.0-py3-none-any.whl": "b727414169a36b7d524c1c3e31839a521725078d7b2ff038656844266160a992",
}
EXPECTED_ROOT_FILES = {
    "Dockerfile",
    "portal-source-candidate.json",
    "portal_app.candidate.py",
    "portal_identity.py",
    "portal_identity_http.py",
    "portal_identity_issuer.py",
    "portal_identity_v2.py",
    "requirements.lock",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--context", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    context = args.context.resolve()
    output = args.output.resolve()
    root_files = {path.name for path in context.iterdir() if path.is_file()}
    if root_files != EXPECTED_ROOT_FILES:
        raise SystemExit(f"unexpected Portal root files: {sorted(root_files)}")
    if sha256(context / "portal_app.candidate.py") != EXPECTED_APP_SHA:
        raise SystemExit("Portal candidate source hash mismatch")
    wheel_files = {path.name for path in (context / "wheelhouse").iterdir() if path.is_file()}
    if wheel_files != set(EXPECTED_WHEELS):
        raise SystemExit(f"unexpected Portal wheels: {sorted(wheel_files)}")
    for name, expected in EXPECTED_WHEELS.items():
        if sha256(context / "wheelhouse" / name) != expected:
            raise SystemExit(f"wheel hash mismatch: {name}")
    entries = []
    for path in sorted(context.rglob("*")):
        relative = path.relative_to(context)
        if relative.parts and relative.parts[0].startswith("packages-"):
            continue
        if path.is_symlink():
            raise SystemExit(f"symlink not allowed: {path}")
        if not path.is_file() or "__pycache__" in path.parts or path.suffix == ".pyc":
            continue
        if path.suffix.lower() in {".pem", ".key", ".p12", ".pfx"}:
            raise SystemExit(f"credential artifact not allowed: {path}")
        entries.append((path, str(relative)))
    output.mkdir(parents=True, exist_ok=True)
    package_name = "p2s-portal-image-context-p0-6i-b4-20260814.tar.gz"
    members = write_reproducible_tar(output / package_name, entries)
    manifest = {
        "release_id": "p0-6i-b4-20260814",
        "evidence_grade": "L4-authorized-live-stage-only",
        "production_authorized": False,
        "production_applied": False,
        "base_image_id": "sha256:dc2d916113703f57da1cf93ba806cd482dce98f6821b70d1cb5aa036f2553c65",
        "verified_stage_candidate_image_id": "sha256:4447654dbe4334c2d0b5ce6aa96dcd0eb3f53b459cc053f28e34774e3b81c16e",
        "build_network": "none",
        "package": {
            "name": package_name,
            "sha256": sha256(output / package_name),
            "bytes": (output / package_name).stat().st_size,
            "member_count": len(members),
        },
        "package_members": members,
        "wheel_sha256": EXPECTED_WHEELS,
        "contains_runtime_secret": False,
    }
    manifest_path = output / "portal-image-manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (output / "SHA256SUMS").write_text(
        f"{manifest['package']['sha256']}  {package_name}\n"
        f"{sha256(manifest_path)}  {manifest_path.name}\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
