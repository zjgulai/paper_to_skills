#!/usr/bin/env python3
"""Create reproducible P0-6C packages without any network or production access."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import tarfile
from typing import Iterable


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SERVICE_ROOT = PROJECT_ROOT / "paper2skills-services"
STATIC_ROOT = PROJECT_ROOT / "playbook"
DEPLOY_ROOT = SERVICE_ROOT / "deploy"
DEFAULT_OUTPUT = PROJECT_ROOT / "artifacts" / "p0-6c-local-release-candidate-2026-08-13" / "packages"
RELEASE_ID = "p0-6c-20260813"
# Coarse "the corpus is actually here" floor, mirroring the assertion in
# .github/workflows/build-check.yml. Deliberately not an exact count: the site
# grows every batch, so pinned totals reject legitimate work and hide stale trees.
MIN_SKILL_PAGES = 1000


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_source_files(root: Path) -> list[Path]:
    files: list[Path] = []
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise RuntimeError(f"symlink_not_allowed:{path}")
        if not path.is_file():
            continue
        relative = path.relative_to(root)
        if "__pycache__" in relative.parts or path.suffix == ".pyc":
            continue
        if path.name.startswith("._"):
            raise RuntimeError(f"appledouble_not_allowed:{path}")
        if path.suffix.lower() in {".pem", ".key", ".p12", ".pfx"}:
            raise RuntimeError(f"credential_file_not_allowed:{path}")
        files.append(path)
    return files


def _tar_info(arcname: str, source: Path) -> tarfile.TarInfo:
    info = tarfile.TarInfo(str(PurePosixPath(arcname)))
    stat = source.stat()
    info.size = stat.st_size
    info.mtime = 0
    info.uid = 0
    info.gid = 0
    info.uname = "root"
    info.gname = "root"
    info.mode = 0o755 if os.access(source, os.X_OK) else 0o644
    return info


def write_reproducible_tar(output: Path, entries: Iterable[tuple[Path, str]]) -> dict[str, str]:
    output.parent.mkdir(parents=True, exist_ok=True)
    members: dict[str, str] = {}
    with output.open("wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as compressed:
            with tarfile.open(fileobj=compressed, mode="w") as archive:
                for source, arcname in sorted(entries, key=lambda item: item[1]):
                    data_hash = sha256_file(source)
                    with source.open("rb") as handle:
                        archive.addfile(_tar_info(arcname, source), handle)
                    members[arcname] = data_hash
    return members


def _listing_pages(directory: Path) -> list[Path]:
    if not directory.is_dir():
        raise SystemExit(f"missing expected directory: {directory}")
    return [path for path in sorted(directory.glob("*.html")) if path.name != "index.html"]


def verify_build_report(static_root: Path, build_report: dict) -> dict:
    """Assert build-report.json describes the tree that is about to be packaged.

    Every count is derived from the artifact itself rather than compared to a
    frozen snapshot, so the guard survives content growth while still catching a
    stale or partial `playbook/` directory.
    """
    skill_pages = len(_listing_pages(static_root / "skills"))
    domains = len(_listing_pages(static_root / "domains"))
    graph = json.loads((static_root / "assets/graph-data.json").read_text(encoding="utf-8"))
    derived = {"skill_pages": skill_pages, "domains": domains, "edges": len(graph["links"])}
    mismatched = {key: (build_report.get(key), value) for key, value in derived.items() if build_report.get(key) != value}
    if mismatched:
        detail = ", ".join(f"{key}: report={reported} tree={actual}" for key, (reported, actual) in sorted(mismatched.items()))
        raise SystemExit(f"build-report disagrees with the tree being packaged: {detail}")
    if derived["skill_pages"] < MIN_SKILL_PAGES:
        raise SystemExit(f"skill_pages {derived['skill_pages']} is below the corpus floor {MIN_SKILL_PAGES}: partial build?")
    return {key: build_report[key] for key in derived}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)

    build_report = json.loads((STATIC_ROOT / "build-report.json").read_text(encoding="utf-8"))
    observed = verify_build_report(STATIC_ROOT, build_report)

    static_entries = [
        (path, str(path.relative_to(STATIC_ROOT)))
        for path in _safe_source_files(STATIC_ROOT)
    ]
    service_names = (
        "app.py",
        "feishu_oauth.py",
        "portal_identity.py",
        "portal_identity_v2.py",
        "portal_identity_issuer.py",
        "portal_identity_http.py",
        "capabilities.json",
        "requirements.txt",
    )
    service_entries = [(SERVICE_ROOT / name, name) for name in service_names]
    service_entries.append((DEPLOY_ROOT / "p0-6c-identity.conf", "p0-6c-identity.conf"))
    tooling_entries = [
        (path, str(path.relative_to(DEPLOY_ROOT)))
        for path in _safe_source_files(DEPLOY_ROOT)
        if path.name != "build_release_candidate.py"
    ]

    package_specs = {
        f"p2s-static-{RELEASE_ID}.tar.gz": static_entries,
        f"p2s-service-{RELEASE_ID}.tar.gz": service_entries,
        f"p2s-operator-tooling-{RELEASE_ID}.tar.gz": tooling_entries,
    }
    package_members: dict[str, dict[str, str]] = {}
    for name, entries in package_specs.items():
        package_members[name] = write_reproducible_tar(output / name, entries)

    packages = {
        name: {
            "sha256": sha256_file(output / name),
            "bytes": (output / name).stat().st_size,
            "member_count": len(package_members[name]),
        }
        for name in sorted(package_specs)
    }
    manifest = {
        "release_id": RELEASE_ID,
        "evidence_grade": "L2-fixture-or-dry-run",
        "production_authorized": False,
        "production_applied": False,
        "identity_strategy": "portal users resolve to visitor; P2S_IDENTITY_MODE=visitor_only",
        "build_report": observed,
        "packages": packages,
        "package_members": package_members,
        "targets": {
            "static": "/opt/paper2skills/html",
            "service": "/opt/paper2skills/service",
            "identity_drop_in": "/etc/systemd/system/p2s-service.service.d/p0-6c-identity.conf",
            "ingress": "/opt/ai-video/deploy/lighthouse/skills.conf",
        },
        "ingress_candidate": {
            "status": "offline transformer verified against sanitized fixture",
            "exact_production_candidate": False,
            "next_evidence": "fresh production baseline + full SHA-256 + generated diff + nginx -t",
        },
        "live_gate_required_for": [
            "upload or file replacement",
            "p2s-service restart",
            "shared Nginx syntax test and reload",
            "static synchronization or deletion",
        ],
    }
    manifest_path = output / "release-manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    sums = [f"{metadata['sha256']}  {name}" for name, metadata in sorted(packages.items())]
    sums.append(f"{sha256_file(manifest_path)}  {manifest_path.name}")
    (output / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output), "packages": packages}, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
