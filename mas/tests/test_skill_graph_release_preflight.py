"""Contracts for the local-only Skill Graph release preflight."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import pytest


ROOT = Path(__file__).resolve().parents[2]
GENERATED_AT = "2026-08-22T20:00:00+08:00"
GRAPH_BUILD_ID = "p2s-sg-4f69e8ecba20bffe"
GRAPH_CONTENT_SHA256 = (
    "4f69e8ecba20bffe4ddf2bc6c4a596cee1f2c3bbcda699e3830a690559109d11"
)


def _bound_inputs() -> dict[str, dict[str, str]]:
    bindings = {
        "runtime_graph": {
            "path": "artifacts/p0-8d-r3-shadow-reevaluation-2026-08-22/candidate-assets/skill-graph-runtime.json",
            "sha256": "3b816db7082db66385995e93bc1d686645891dff5e7741aa53e08a1bad6e53f6",
        },
        "runtime_audit": {
            "path": "artifacts/p0-8d-r3-shadow-reevaluation-2026-08-22/candidate-assets/skill-graph-runtime-audit.json",
            "sha256": "14cd20e2289a8088dd6fff6902a86960da6962eeb5dd195e48e852009e3d4155",
        },
        "candidate_build_report": {
            "path": "artifacts/p0-8d-r3-shadow-reevaluation-2026-08-22/candidate-build-report.json",
            "sha256": "9f9dcf80063d6efaa550597190d622336a11e4b97b2d50f49761da2aaa910740",
        },
        "graph_data": {
            "path": "artifacts/p0-8d-r3-shadow-reevaluation-2026-08-22/candidate-assets/graph-data.json",
            "sha256": "013fbfc6877ce8b9c2b730eed576cb2294112ec5150d03bf3ae362739e27100f",
        },
        "r3_gate_report": {
            "path": "artifacts/p0-8d-r3-shadow-reevaluation-2026-08-22/r3-gate-report.json",
            "sha256": "89c4f40d1a95c7c502eb0c5e24a9e1e8efeccc7a662524d9abe332eef182ed36",
        },
        "shadow_report": {
            "path": "artifacts/p0-8d-r3-shadow-reevaluation-2026-08-22/skill-graph-shadow-evaluation.json",
            "sha256": "5e7ee715410b160274c67e164b70b4618bdb0121bd4695c3660a0d323275aa62",
        },
        "owner_queue": {
            "path": "artifacts/p0-8c-candidate-governance-refresh-2026-08-22/skill-graph-owner-review-queue.json",
            "sha256": "062622768de9e6823ec8f8f3b61f4b66c8c3ab20208fe9ffcb7981fab3b5b329",
        },
        "capabilities": {
            "path": "artifacts/p2s-capability-truth-r3-pin-2026-12-11/capabilities.r3-pinned.json",
            # R3 (2026-08-22) was evaluated against this truth; the live file drifted on 2026-12-11.
            "sha256": "27caf1936c9b4b2a8995b530954f1c55807aa3f2ac16b87594483f548c6a4068",
        },
        "adapter_source": {
            "path": "mas/skills/mcp_servers/skill_graph_adapter.py",
            "sha256": "e62a6d95a0bacdaceb57aa46cef5be4b35f9f094a643c2deb685f32473162216",
        },
        "mcp_server_source": {
            "path": "mas/skills/mcp_servers/skill_graph_mcp_stdio.py",
            "sha256": "c5cedd8ce21f9c2f7185a5dee5ba5a2c9ea93594c8fb08754840a5f8c551e76c",
        },
        "base_shadow_suite": {
            "path": "paper2skills-skills/paper-skills-graph/evaluation/business-shadow-suite-v1.json",
            "sha256": "e8677653abb124bf26b06efcfeb54e8175bc7a944baabe773a0d8495f9bfacc2",
        },
        "relation_label_overlay": {
            "path": "paper2skills-skills/paper-skills-graph/evaluation/business-shadow-suite-v1-relation-label-overlay-r2c.json",
            "sha256": "157b7f57c8eda1a8473226e84adc5489809ba94cee37b7dca161ac247e08ed14",
        },
        "owner_decisions": {
            "path": "artifacts/p0-8d-r2-relation-ambiguity-2026-08-22/skill-graph-relation-owner-decisions.json",
            "sha256": "a066c1488f8c45e17328b994e26f82d95109d19f5eddc5bf04c1b8730524ed03",
        },
    }
    for label, path in {
        "preflight_compiler_source": Path(
            "paper2skills_common/skill_graph_release_preflight.py"
        ),
        "preflight_cli_source": Path(
            "paper2skills-skills/paper-skills-graph/scripts/build_local_release_preflight.py"
        ),
    }.items():
        raw = (ROOT / path).read_bytes()
        bindings[label] = {
            "path": str(path),
            "sha256": hashlib.sha256(raw).hexdigest(),
        }
    return bindings


def _sha256_without_content_digest(value: dict) -> str:
    payload = {key: item for key, item in value.items() if key != "content_sha256"}
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _repository_temp_directory() -> tempfile.TemporaryDirectory[str]:
    return tempfile.TemporaryDirectory(
        prefix="p0-8e-preflight-test-",
        dir=ROOT / "artifacts",
    )


def _write_json_binding(
    test_root: Path,
    *,
    label: str,
    value: dict,
) -> dict[str, str]:
    path = test_root / f"{label}.json"
    raw = (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode(
        "utf-8"
    )
    path.write_bytes(raw)
    return {
        "path": str(path.relative_to(ROOT)),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def _preflight_arguments(
    output_dir: Path,
    *,
    bound_inputs: dict[str, dict[str, str]] | None = None,
) -> dict:
    return {
        "repository_root": ROOT,
        "output_dir": output_dir,
        "generated_at": GENERATED_AT,
        "expected_graph_build_id": GRAPH_BUILD_ID,
        "expected_graph_content_sha256": GRAPH_CONTENT_SHA256,
        "bound_inputs": bound_inputs or _bound_inputs(),
    }


def test_preflight_is_deterministic_and_never_activates_or_changes_public_truth(
) -> None:
    # Removing the local-only boundary, exact tool allowlist, or deterministic
    # output must break this test.
    from paper2skills_common.skill_graph_release_preflight import (
        build_local_release_preflight,
    )

    repository_temp = _repository_temp_directory()
    test_root = Path(repository_temp.name)
    first = test_root / "first"
    second = test_root / "second"
    documents = build_local_release_preflight(
        repository_root=ROOT,
        output_dir=first,
        generated_at=GENERATED_AT,
        expected_graph_build_id=GRAPH_BUILD_ID,
        expected_graph_content_sha256=GRAPH_CONTENT_SHA256,
        bound_inputs=_bound_inputs(),
    )
    build_local_release_preflight(
        repository_root=ROOT,
        output_dir=second,
        generated_at=GENERATED_AT,
        expected_graph_build_id=GRAPH_BUILD_ID,
        expected_graph_content_sha256=GRAPH_CONTENT_SHA256,
        bound_inputs=_bound_inputs(),
    )

    expected_files = {
        "skill-graph-local-registration-candidate.json",
        "capability-truth-diff.json",
        "route-matrix.json",
        "rollback-plan.json",
        "preflight-report.json",
    }
    assert {path.name for path in first.iterdir()} == expected_files
    assert {path.name for path in second.iterdir()} == expected_files
    for name in expected_files:
        assert (first / name).read_bytes() == (second / name).read_bytes()

    registration = documents["registration_candidate"]
    capability_diff = documents["capability_diff"]
    report = documents["preflight_report"]
    assert registration["activation"] == {
        "activation_allowed": False,
        "registration_performed": False,
        "required_next_gate": "P0-8E-A-local-host-activation",
    }
    assert registration["tool_allowlist"] == [
        "skill_graph_search",
        "skill_graph_neighbors",
        "skill_graph_path",
        "skill_graph_context",
    ]
    assert {
        "preflight_compiler_source",
        "preflight_cli_source",
    }.issubset(registration["pins"]["bound_inputs"])
    assert registration["server"]["transport"] == "stdio"
    assert registration["server"]["protocol_version"] == "2025-11-25"
    assert registration["server"]["inherit_host_environment"] is False
    assert capability_diff["operations"] == []
    assert capability_diff["public_capability_truth_change_required"] is False
    assert report["result"] == "PASS_L2_LOCAL_RELEASE_PREFLIGHT_ONLY"
    assert report["promotion_status"] == (
        "BLOCKED_PENDING_EXPLICIT_LOCAL_HOST_ACTIVATION_AND_RISK_ACCEPTANCE"
    )
    assert report["boundaries"]["production_unchanged"] is True
    assert report["boundaries"]["deployment_performed"] is False
    assert report["boundaries"]["external_side_effects"] is False

    for document in documents.values():
        assert document["content_sha256"] == _sha256_without_content_digest(document)
    serialized = "\n".join(
        (first / name).read_text(encoding="utf-8") for name in sorted(expected_files)
    )
    assert "/Users/" not in serialized
    assert "registration_performed\": true" not in serialized.lower()
    repository_temp.cleanup()


def test_preflight_rejects_bound_file_hash_drift_before_writing() -> None:
    # Accepting a file whose observed hash differs from its explicit pin is a bug.
    from paper2skills_common.skill_graph_release_preflight import (
        SkillGraphReleasePreflightError,
        build_local_release_preflight,
    )

    repository_temp = _repository_temp_directory()
    test_root = Path(repository_temp.name)
    output = test_root / "out"
    bindings = _bound_inputs()
    bindings["runtime_graph"]["sha256"] = "0" * 64

    with pytest.raises(
        SkillGraphReleasePreflightError,
        match="runtime_graph file SHA-256 mismatch",
    ):
        build_local_release_preflight(**_preflight_arguments(output, bound_inputs=bindings))

    assert not output.exists()
    repository_temp.cleanup()


def test_preflight_rejects_runtime_internal_content_drift_even_when_file_is_rebound(
) -> None:
    # Re-pinning a tampered file must not bypass Runtime Graph's internal digest.
    from paper2skills_common.skill_graph_release_preflight import (
        SkillGraphReleasePreflightError,
        build_local_release_preflight,
    )

    repository_temp = _repository_temp_directory()
    test_root = Path(repository_temp.name)
    output = test_root / "out"
    bindings = _bound_inputs()
    runtime = json.loads((ROOT / bindings["runtime_graph"]["path"]).read_text("utf-8"))
    runtime["nodes"][0]["title"] = "tampered-title"
    bindings["runtime_graph"] = _write_json_binding(
        test_root,
        label="runtime-graph-drift",
        value=runtime,
    )

    with pytest.raises(
        SkillGraphReleasePreflightError,
        match="runtime graph invalid",
    ):
        build_local_release_preflight(**_preflight_arguments(output, bound_inputs=bindings))

    assert not output.exists()
    repository_temp.cleanup()


def test_preflight_rejects_a_shadow_report_with_any_failed_gate_check() -> None:
    # A re-pinned report that changes a PASS check to FAIL must still be rejected.
    from paper2skills_common.skill_graph_release_preflight import (
        SkillGraphReleasePreflightError,
        build_local_release_preflight,
    )

    repository_temp = _repository_temp_directory()
    test_root = Path(repository_temp.name)
    output = test_root / "out"
    bindings = _bound_inputs()
    report = json.loads((ROOT / bindings["shadow_report"]["path"]).read_text("utf-8"))
    failed_metric = report["gate"]["checks"][0]["metric"]
    report["gate"]["checks"][0]["passed"] = False
    report["gate"]["failed_metrics"] = [failed_metric]
    report["gate"]["status"] = "NO_GO_L2_LOCAL_SHADOW"
    bindings["shadow_report"] = _write_json_binding(
        test_root,
        label="shadow-report-failed",
        value=report,
    )

    with pytest.raises(
        SkillGraphReleasePreflightError,
        match="shadow report gate checks are not all passing",
    ):
        build_local_release_preflight(**_preflight_arguments(output, bound_inputs=bindings))

    assert not output.exists()
    repository_temp.cleanup()


def test_preflight_rejects_a_rehashed_owner_queue_item_that_is_not_pending() -> None:
    # Queue-level rehashing must not hide an item that crossed the owner gate.
    from paper2skills_common.skill_graph_release_preflight import (
        SkillGraphReleasePreflightError,
        build_local_release_preflight,
    )

    repository_temp = _repository_temp_directory()
    test_root = Path(repository_temp.name)
    output = test_root / "out"
    bindings = _bound_inputs()
    queue = json.loads((ROOT / bindings["owner_queue"]["path"]).read_text("utf-8"))
    queue["items"][0]["status"] = "owner_decision_recorded"
    queue["content_sha256"] = _sha256_without_content_digest(queue)
    bindings["owner_queue"] = _write_json_binding(
        test_root,
        label="owner-queue-nonpending",
        value=queue,
    )

    with pytest.raises(
        SkillGraphReleasePreflightError,
        match="owner review item contract mismatch",
    ):
        build_local_release_preflight(**_preflight_arguments(output, bound_inputs=bindings))

    assert not output.exists()
    repository_temp.cleanup()


def test_preflight_rejects_any_public_capability_truth_drift() -> None:
    # Local MCP preflight must not silently re-pin an opened Web Agent capability.
    from paper2skills_common.skill_graph_release_preflight import (
        SkillGraphReleasePreflightError,
        build_local_release_preflight,
    )

    repository_temp = _repository_temp_directory()
    test_root = Path(repository_temp.name)
    output = test_root / "out"
    bindings = _bound_inputs()
    capabilities = json.loads(
        (ROOT / bindings["capabilities"]["path"]).read_text("utf-8")
    )
    capabilities["capabilities"]["mas_execution"]["status"] = "available"
    capabilities["capabilities"]["mas_execution"]["allowed_roles"] = ["visitor"]
    bindings["capabilities"] = _write_json_binding(
        test_root,
        label="capabilities-opened",
        value=capabilities,
    )

    with pytest.raises(
        SkillGraphReleasePreflightError,
        match="R3 capability truth binding mismatch",
    ):
        build_local_release_preflight(**_preflight_arguments(output, bound_inputs=bindings))

    assert not output.exists()
    repository_temp.cleanup()


def test_local_capability_truth_has_drifted_from_the_r3_pin() -> None:
    # The 2026-12-11 commercial teardown rewrote the public truth, so R3 evidence
    # must keep refusing rather than be silently re-pinned onto the new file.
    from paper2skills_common.skill_graph_release_preflight import (
        SkillGraphReleasePreflightError,
        build_local_release_preflight,
    )

    live_bytes = (ROOT / "paper2skills-services" / "capabilities.json").read_bytes()
    live_sha256 = hashlib.sha256(live_bytes).hexdigest()
    assert live_sha256 != _bound_inputs()["capabilities"]["sha256"]

    repository_temp = _repository_temp_directory()
    output = Path(repository_temp.name) / "out"
    bindings = _bound_inputs()
    bindings["capabilities"] = {
        "path": "paper2skills-services/capabilities.json",
        "sha256": live_sha256,
    }

    with pytest.raises(
        SkillGraphReleasePreflightError,
        match="R3 capability truth binding mismatch",
    ):
        build_local_release_preflight(**_preflight_arguments(output, bound_inputs=bindings))

    assert not output.exists()
    repository_temp.cleanup()


def test_preflight_rejects_outputs_outside_repository_and_inside_playbook(
    tmp_path: Path,
) -> None:
    # A compiler path regression must not write release evidence out of scope.
    from paper2skills_common.skill_graph_release_preflight import (
        SkillGraphReleasePreflightError,
        build_local_release_preflight,
    )

    with pytest.raises(
        SkillGraphReleasePreflightError,
        match="output directory must stay inside repository root",
    ):
        build_local_release_preflight(**_preflight_arguments(tmp_path / "outside"))
    with pytest.raises(
        SkillGraphReleasePreflightError,
        match="must not be written into generated playbook",
    ):
        build_local_release_preflight(
            **_preflight_arguments(ROOT / "playbook" / ".p0-8e-test-output")
        )

    assert not (tmp_path / "outside").exists()
    assert not (ROOT / "playbook" / ".p0-8e-test-output").exists()


def test_preflight_resolves_all_bound_inputs_from_repository_root_not_cwd(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Depending on the caller's cwd makes a host-neutral candidate non-portable.
    from paper2skills_common.skill_graph_release_preflight import (
        build_local_release_preflight,
    )

    repository_temp = _repository_temp_directory()
    test_root = Path(repository_temp.name)
    monkeypatch.chdir(tmp_path)
    documents = build_local_release_preflight(
        **_preflight_arguments(test_root.relative_to(ROOT) / "out")
    )

    assert documents["preflight_report"]["result"] == (
        "PASS_L2_LOCAL_RELEASE_PREFLIGHT_ONLY"
    )
    repository_temp.cleanup()


def test_preflight_cli_emits_only_a_redacted_local_summary_from_an_external_cwd(
    tmp_path: Path,
) -> None:
    # Removing required exact pins or printing absolute local paths is a CLI bug.
    repository_temp = _repository_temp_directory()
    test_root = Path(repository_temp.name)
    output = test_root / "cli-output"
    command = [
        sys.executable,
        str(
            ROOT
            / "paper2skills-skills/paper-skills-graph/scripts/build_local_release_preflight.py"
        ),
        "--root",
        str(ROOT),
        "--output-dir",
        str(output.relative_to(ROOT)),
        "--generated-at",
        GENERATED_AT,
        "--expected-graph-build-id",
        GRAPH_BUILD_ID,
        "--expected-graph-content-sha256",
        GRAPH_CONTENT_SHA256,
    ]
    for label, binding in sorted(_bound_inputs().items()):
        command.extend(
            ["--bind", f"{label}={binding['path']}@{binding['sha256']}"]
        )
    env = {
        "PATH": os.environ.get("PATH", ""),
        "LANG": os.environ.get("LANG", "C.UTF-8"),
        "PYTHONPATH": str(ROOT),
        "PYTHONUNBUFFERED": "1",
    }

    completed = subprocess.run(
        command,
        cwd=tmp_path,
        env=env,
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=20,
    )

    assert completed.returncode == 0, completed.stderr
    summary = json.loads(completed.stdout)
    assert summary == {
        "candidate_id": summary["candidate_id"],
        "output_dir": str(output.relative_to(ROOT)),
        "promotion_status": (
            "BLOCKED_PENDING_EXPLICIT_LOCAL_HOST_ACTIVATION_AND_RISK_ACCEPTANCE"
        ),
        "result": "PASS_L2_LOCAL_RELEASE_PREFLIGHT_ONLY",
    }
    assert summary["candidate_id"].startswith("p2s-sg-local-")
    assert completed.stderr == ""
    assert "/Users/" not in completed.stdout
    assert len(list(output.iterdir())) == 5
    repository_temp.cleanup()
