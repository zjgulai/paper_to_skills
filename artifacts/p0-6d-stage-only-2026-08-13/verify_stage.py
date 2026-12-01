#!/usr/bin/env python3
"""Verify a P0-6D staging directory without touching active production paths."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import tempfile


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_tar_members(path: Path) -> list[tarfile.TarInfo]:
    with tarfile.open(path, "r:gz") as archive:
        members = archive.getmembers()
    for member in members:
        member_path = Path(member.name)
        if member_path.is_absolute() or ".." in member_path.parts or member.issym() or member.islnk():
            raise RuntimeError(f"unsafe_tar_member:{path.name}:{member.name}")
        if member_path.name.startswith("._"):
            raise RuntimeError(f"appledouble_member:{path.name}:{member.name}")
    return members


def main() -> int:
    if len(sys.argv) != 2:
        raise SystemExit("usage: verify_stage.py /opt/paper2skills/staging/p0-6d-<id>")
    stage = Path(sys.argv[1]).resolve()
    if stage.parent != Path("/opt/paper2skills/staging") or not stage.name.startswith("p0-6d-"):
        raise SystemExit("unexpected staging path")
    manifest_path = stage / "P0-6D-STAGE-MANIFEST.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["remote_stage_path"] != str(stage) or manifest["activation_authorized"] is not False:
        raise SystemExit("manifest boundary mismatch")

    verified_files: dict[str, str] = {}
    for name, expected in manifest["files"].items():
        path = stage / name
        if not path.is_file():
            raise SystemExit(f"missing stage file: {name}")
        actual = sha256(path)
        if actual != expected["sha256"] or path.stat().st_size != expected["bytes"]:
            raise SystemExit(f"stage file mismatch: {name}")
        verified_files[name] = actual

    package_counts = {}
    for name in (
        "p2s-static-p0-6c-20260813.tar.gz",
        "p2s-service-p0-6c-20260813.tar.gz",
        "p2s-operator-tooling-p0-6c-20260813.tar.gz",
    ):
        package_counts[name] = len(safe_tar_members(stage / name))

    with tarfile.open(stage / "p2s-service-p0-6c-20260813.tar.gz", "r:gz") as archive:
        capability_file = archive.extractfile("capabilities.json")
        if capability_file is None:
            raise SystemExit("service capability truth missing")
        truth = json.load(capability_file)
        if truth.get("schema_version") != "2026-08-13.v2":
            raise SystemExit("unexpected capability schema")
        if truth["capabilities"]["feishu_login"]["status"] != "unavailable":
            raise SystemExit("login capability is not fail closed")

    candidate = (stage / "skills.conf.candidate").read_text(encoding="utf-8")
    if "api.deepseek.com" in candidate.lower() or re.search(r"\bsk-[A-Za-z0-9_-]{8,}", candidate):
        raise SystemExit("candidate contains direct provider or secret pattern")
    for route in ("/api/capabilities", "/api/chat", "/api/agent"):
        pattern = re.compile(rf"(?ms)^\s*location\s+=\s+{re.escape(route)}\s*\{{.*?^\s*\}}")
        blocks = pattern.findall(candidate)
        if len(blocks) != 1 or "proxy_pass http://10.0.0.16:8765;" not in blocks[0]:
            raise SystemExit(f"candidate route mismatch: {route}")
        if "/api/feishu-callback" in blocks[0] or re.search(r"(?im)^\s*proxy_set_header\s+Authorization\b", blocks[0]):
            raise SystemExit(f"candidate route is not isolated: {route}")

    syntax_receipt = json.loads((stage / "NGINX_SYNTAX_TEST.json").read_text(encoding="utf-8"))
    if (
        syntax_receipt.get("result") != "PASS"
        or syntax_receipt.get("candidate_sha256") != manifest["candidate"]["skills_conf_sha256"]
        or syntax_receipt.get("active_skills_conf_sha256_after") != manifest["baseline"]["skills_conf_sha256"]
        or syntax_receipt.get("nginx_reload_performed") is not False
        or syntax_receipt.get("temporary_path_removed") is not True
    ):
        raise SystemExit("nginx syntax receipt boundary mismatch")

    unchanged_receipt = json.loads((stage / "ACTIVE_PATH_UNCHANGED.json").read_text(encoding="utf-8"))
    baseline = manifest["baseline"]
    if (
        unchanged_receipt.get("active_paths_modified") is not False
        or unchanged_receipt.get("service_restart_performed") is not False
        or unchanged_receipt.get("nginx_reload_performed") is not False
        or unchanged_receipt.get("static_active_directory_written") is not False
        or unchanged_receipt.get("active_skills_conf_sha256_before") != baseline["skills_conf_sha256"]
        or unchanged_receipt.get("active_skills_conf_sha256_after") != baseline["skills_conf_sha256"]
        or unchanged_receipt.get("active_service_app_sha256_before") != baseline["service_app_sha256"]
        or unchanged_receipt.get("active_service_app_sha256_after") != baseline["service_app_sha256"]
        or unchanged_receipt.get("active_service_oauth_sha256_before") != baseline["service_oauth_sha256"]
        or unchanged_receipt.get("active_service_oauth_sha256_after") != baseline["service_oauth_sha256"]
        or unchanged_receipt.get("active_static_build_sha256_before") != baseline["static_build_sha256"]
        or unchanged_receipt.get("active_static_build_sha256_after") != baseline["static_build_sha256"]
        or unchanged_receipt.get("active_capabilities_before") != baseline["service_capabilities"]
        or unchanged_receipt.get("active_capabilities_after") != baseline["service_capabilities"]
        or unchanged_receipt.get("service_main_pid_before") != unchanged_receipt.get("service_main_pid_after")
        or unchanged_receipt.get("nginx_started_at_before") != unchanged_receipt.get("nginx_started_at_after")
        or unchanged_receipt.get("public_build_sha256") != baseline["static_build_sha256"]
    ):
        raise SystemExit("active path unchanged receipt mismatch")

    verification_root = stage / "verification"
    verification_root.mkdir(mode=0o700, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="service-compile-", dir=verification_root) as temp:
        with tarfile.open(stage / "p2s-service-p0-6c-20260813.tar.gz", "r:gz") as archive:
            archive.extractall(temp, filter="data")
        subprocess.run(
            [sys.executable, "-m", "py_compile", str(Path(temp) / "app.py"), str(Path(temp) / "feishu_oauth.py")],
            check=True,
        )

    receipt = {
        "stage_id": manifest["stage_id"],
        "stage_path": str(stage),
        "activation_authorized": False,
        "verified_file_count": len(verified_files),
        "package_member_counts": package_counts,
        "service_compile": "PASS",
        "capability_truth": "PASS",
        "candidate_route_contract": "PASS",
        "production_active_paths_checked": True,
        "production_active_paths_unchanged": True,
        "nginx_syntax_tested": True,
        "nginx_syntax_result": syntax_receipt["result"],
    }
    (stage / "STAGE_VERIFICATION.json").write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(receipt, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
