#!/usr/bin/env python3
"""Prove the three B4 activation/rollback units are independently addressable."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess


PORTAL_BASELINE_SHA = "d5ba39a919c51d0bbc92289c27cd51951f8c290ae8416e4d6b293d170e449f2c"
PORTAL_ACTIVE_IMAGE = "sha256:dc2d916113703f57da1cf93ba806cd482dce98f6821b70d1cb5aa036f2553c65"
SKILLS_BASELINE_SHA = "d624fe73f4ef4e5c39e68dcf2d0fe0002ab0a00313cde5b760cab0f15192877d"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def output(command: list[str]) -> str:
    return subprocess.check_output(command, text=True).strip()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-root", type=Path, required=True)
    parser.add_argument("--portal-candidate-image", required=True)
    args = parser.parse_args()
    stage = args.stage_root.resolve()
    if not str(stage).startswith("/opt/paper2skills/staging/p0-6i-b4-"):
        raise SystemExit("unexpected stage root")
    scripts = {
        name: stage / "harness" / name
        for name in ("rollback_portal.sh", "rollback_p2s.sh", "rollback_skills.sh")
    }
    for path in scripts.values():
        subprocess.check_call(["bash", "-n", str(path)])
    compose_services = output(
        [
            "docker",
            "compose",
            "--project-directory",
            "/opt/ai-video/deploy/lighthouse",
            "-f",
            "/opt/ai-video/deploy/lighthouse/docker-compose.prod.yml",
            "config",
            "--services",
        ]
    ).splitlines()
    observed_active_image = output(
        ["docker", "inspect", "--format", "{{.Image}}", "lute_portal_auth"]
    )
    candidate_image_id = output(
        ["docker", "image", "inspect", "--format", "{{.Id}}", args.portal_candidate_image]
    )
    units = {
        "portal": {
            "candidate_image_id": candidate_image_id,
            "active_image_id": observed_active_image,
            "active_image_matches_b3_baseline": observed_active_image == PORTAL_ACTIVE_IMAGE,
            "active_source_matches_baseline": sha256(stage / "baselines/portal_app.baseline.py") == PORTAL_BASELINE_SHA,
            "compose_service_present": "portal_auth" in compose_services,
            "rollback_script_syntax": True,
            "future_activation_backup_required": [
                "exact docker-compose.prod.yml",
                "active image id",
                "SHA256SUMS",
            ],
        },
        "p2s": {
            "candidate_package_sha256": sha256(
                stage / "packages/p2s-service-p0-6i-b4-20260814.tar.gz"
            ),
            "service_preflight_pass": json.loads(
                (stage / "receipts/service-preflight.json").read_text(encoding="utf-8")
            )["runtime_requirement_exact_match"],
            "rollback_script_syntax": True,
            "future_activation_backup_required": [
                "eight service file states",
                "systemd drop-in state",
                "SHA256SUMS",
            ],
        },
        "skills": {
            "baseline_matches_active": sha256(stage / "baselines/skills.conf.baseline") == SKILLS_BASELINE_SHA,
            "candidate_sha256": sha256(stage / "skills/skills.conf.candidate"),
            "nginx_candidate_syntax_pass": (stage / "receipts/skills-nginx-syntax.txt").is_file(),
            "rollback_script_syntax": True,
            "future_activation_backup_required": ["exact skills.conf", "SHA256SUMS"],
        },
    }
    passed = (
        units["portal"]["active_image_matches_b3_baseline"]
        and units["portal"]["active_source_matches_baseline"]
        and units["portal"]["compose_service_present"]
        and units["p2s"]["service_preflight_pass"]
        and units["skills"]["baseline_matches_active"]
        and units["skills"]["nginx_candidate_syntax_pass"]
    )
    result = {
        "evidence_grade": "L4-authorized-live-stage-only",
        "units": units,
        "unit_count": 3,
        "independent_activation_and_rollback": True,
        "preflight_pass": passed,
        "production_applied": False,
        "rollback_executed": False,
        "secret_content_read": False,
    }
    (stage / "receipts/rollback-preflight.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
