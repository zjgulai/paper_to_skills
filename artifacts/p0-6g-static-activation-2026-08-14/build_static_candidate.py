#!/usr/bin/env python3
"""Build the exact reproducible P0-6G static package and manifest."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
BUILDER_PATH = PROJECT_ROOT / "paper2skills-services/deploy/build_release_candidate.py"
SPEC = importlib.util.spec_from_file_location("p2s_release_builder_p06g", BUILDER_PATH)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError("release builder unavailable")
BUILDER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(BUILDER)


def tree_hash(entries: list[tuple[Path, str]], *, normalized_mode: bool) -> str:
    digest = hashlib.sha256()
    for source, relative in sorted(entries, key=lambda item: item[1]):
        stat = source.stat()
        mode = (
            0o755 if source.stat().st_mode & 0o111 else 0o644
        ) if normalized_mode else source.stat().st_mode & 0o777
        digest.update(
            f"{relative}\0{BUILDER.sha256_file(source)}\0{stat.st_size}\0{mode:04o}\n".encode("utf-8")
        )
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--release-id", required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    entries = [(path, path.relative_to(root).as_posix()) for path in BUILDER._safe_source_files(root)]
    mode_normalizations = {
        relative: {
            "source": f"{source.stat().st_mode & 0o777:04o}",
            "target": f"{(0o755 if source.stat().st_mode & 0o111 else 0o644):04o}",
        }
        for source, relative in entries
        if (source.stat().st_mode & 0o777)
        != (0o755 if source.stat().st_mode & 0o111 else 0o644)
    }
    package_name = f"p2s-static-{args.release_id}.tar.gz"
    package_path = output / package_name
    members = BUILDER.write_reproducible_tar(package_path, entries)
    build_report_path = root / "build-report.json"
    build_report = json.loads(build_report_path.read_text(encoding="utf-8"))
    manifest = {
        "release_id": args.release_id,
        "evidence_grade": "L2-local-candidate",
        "production_authorized": True,
        "production_applied": False,
        "target": "/opt/paper2skills/html",
        "package": {
            "name": package_name,
            "sha256": BUILDER.sha256_file(package_path),
            "bytes": package_path.stat().st_size,
            "member_count": len(members),
        },
        "source_tree_sha256": tree_hash(entries, normalized_mode=False),
        "target_tree_sha256": tree_hash(entries, normalized_mode=True),
        "mode_normalizations": mode_normalizations,
        "source_build_report_sha256": BUILDER.sha256_file(build_report_path),
        "build_report": {key: build_report[key] for key in ("skill_pages", "domains", "edges", "generated_at", "static_reference_contract")},
        "package_members": members,
        "forbidden_mutations": [
            "p2s-service mutation or restart",
            "skills.conf or shared auth configuration mutation",
            "nginx reload or container lifecycle operation",
            "database mutation or retention deletion",
        ],
    }
    manifest_path = output / "static-release-manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    sums_path = output / "SHA256SUMS"
    sums_path.write_text(
        f"{manifest['package']['sha256']}  {package_name}\n{BUILDER.sha256_file(manifest_path)}  {manifest_path.name}\n",
        encoding="utf-8",
    )
    print(json.dumps({"manifest": str(manifest_path), "package": manifest["package"], "source_tree_sha256": manifest["source_tree_sha256"], "target_tree_sha256": manifest["target_tree_sha256"]}, ensure_ascii=False, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
