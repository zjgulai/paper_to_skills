"""Contracts for recording approved B1 owner decisions without migration."""

from __future__ import annotations

import csv
import hashlib
import io
import json
from pathlib import Path

import pytest


RECORDED_AT = "2026-08-23T21:00:00+08:00"
CONFIRMATION_TEXT_SHA256 = (
    "bfabe4e46da6c40f7e4e519a3c907b3aaba2f3562e7e0e69618c1e0315daba5e"
)
FIXTURE_SCOPE_SHA256 = (
    "e083b195cc32c6fa56e7410cd64b9169eb62317d23e3d578738ec4d5610e5797"
)
ALLOWED_DECISIONS = [
    "retain_current_candidate",
    "rewrite_against_canonical",
    "drop_current_candidate",
    "defer_for_evidence",
]


def _canonical_json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _sha256_json(value: object) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _item(
    *,
    rank: int,
    path: str,
    category: str,
    review_tier: str,
    recommendation: str,
) -> dict:
    return {
        "rank": rank,
        "review_id": f"p2s-git-b1-review-{rank:016x}",
        "path": path,
        "category": category,
        "subsystem": "fixture",
        "source_status": "current_only",
        "source_action": (
            "forward_port_candidate" if category == "tests" else "owner_review"
        ),
        "canonical_sha256": None,
        "current_sha256": f"{rank:064x}",
        "diff": {
            "added_lines": rank,
            "canonical_bytes": 0,
            "canonical_lines": 0,
            "current_bytes": rank * 10,
            "current_lines": rank,
            "deleted_lines": 0,
            "replacement_blocks": 0,
        },
        "risk_signals": ["fixture_signal"],
        "review_tier": review_tier,
        "recommendation": recommendation,
        "recommendation_reason_codes": [f"fixture_reason_{rank}"],
        "allowed_decisions": list(ALLOWED_DECISIONS),
        "owner_decision": {
            "decision": None,
            "owner": None,
            "owner_note": None,
        },
        "confirmed_issue_severity": "none",
        "status": "pending_owner_decision",
        "auto_mutation_allowed": False,
        "unexpected_text": "TOP_SECRET_DO_NOT_EMIT",
    }


def _review_queue() -> dict:
    items = [
        _item(
            rank=1,
            path=".github/workflows/ci.yml",
            category="configuration",
            review_tier="high_review",
            recommendation="rewrite_against_canonical",
        ),
        _item(
            rank=2,
            path="@danger.yaml",
            category="configuration",
            review_tier="medium_review",
            recommendation="retain_current_candidate",
        ),
        _item(
            rank=3,
            path="tests/test_contract.py",
            category="tests",
            review_tier="low_review",
            recommendation="retain_current_candidate",
        ),
        _item(
            rank=4,
            path="uv.lock",
            category="configuration",
            review_tier="medium_review",
            recommendation="drop_current_candidate",
        ),
    ]
    queue = {
        "schema_version": "paper2skills.git-provenance-b1-review-queue.v1",
        "generated_at": "2026-08-23T20:00:00+08:00",
        "evidence_grade": "L2-local-read-only-review",
        "batch": "B1-governance-tests",
        "source_binding": {
            "canonical_head": "a" * 40,
            "canonical_tree": "b" * 40,
            "migration_queue_schema_version": (
                "paper2skills.git-provenance-migration-review-queue.v1"
            ),
            "migration_queue_content_sha256": "c" * 64,
            "b1_pathset_sha256": "d" * 64,
            "b1_source_ledger_sha256": "e" * 64,
        },
        "result": "owner_decisions_required",
        "mutation_policy": {
            "auto_mutation_allowed": False,
            "mutation_performed": False,
            "required_gate": (
                "explicit_owner_decision_per_item_then_separate_forward_port"
            ),
        },
        "stats": {
            "configuration_items": 3,
            "confirmed_high_items": 0,
            "different_items": 0,
            "high_review_items": 1,
            "items": 4,
            "low_review_items": 1,
            "medium_review_items": 2,
            "pending_owner_decisions": 4,
            "test_items": 1,
        },
        "recommendation_counts": {
            "drop_current_candidate": 1,
            "retain_current_candidate": 2,
            "rewrite_against_canonical": 1,
        },
        "review_tier_counts": {
            "high_review": 1,
            "low_review": 1,
            "medium_review": 2,
        },
        "items": items,
        "boundaries": {
            "branch_created": False,
            "commit_performed": False,
            "copy_performed": False,
            "external_side_effects": False,
            "host_configuration_mutated": False,
            "owner_decisions_recorded": False,
            "production_accessed": False,
            "remote_mutated": False,
            "source_files_mutated": False,
        },
        "promotion_status": "NO_GO_PENDING_B1_OWNER_DECISIONS",
        "analysis_internal_note": "TOP_SECRET_DO_NOT_EMIT",
    }
    queue["content_sha256"] = _sha256_json(queue)
    return queue


def _build(queue: dict | None = None) -> dict:
    from paper2skills_common.git_provenance_b1_owner_decisions import (
        build_b1_owner_decisions,
    )

    source = queue or _review_queue()
    return build_b1_owner_decisions(
        review_queue=source,
        review_queue_path=(
            "artifacts/p0-8e-b1-governance-tests-review-2026-08-23/"
            "candidate/b1-review-queue.json"
        ),
        review_queue_file_sha256="f" * 64,
        expected_review_content_sha256=source["content_sha256"],
        expected_item_count=4,
        recorded_at=RECORDED_AT,
        confirmation_text_sha256=CONFIRMATION_TEXT_SHA256,
        authorized_scope_sha256=FIXTURE_SCOPE_SHA256,
        owner_route="project_owner",
    )


def test_records_each_recommendation_as_an_owner_decision_without_mutation() -> None:
    # Any skipped item, changed recommendation, or execution authorization must fail.
    source = _review_queue()
    source_before = _canonical_json(source)

    decisions = _build(source)

    assert _canonical_json(source) == source_before
    assert decisions["result"] == "PASS_L2_LOCAL_B1_OWNER_DECISIONS_RECORDED"
    assert decisions["overall_status"] == "NO_GO_PENDING_B1_FORWARD_PORT_GATE"
    assert decisions["stats"] == {
        "decision_counts": {
            "drop_current_candidate": 1,
            "retain_current_candidate": 2,
            "rewrite_against_canonical": 1,
        },
        "owner_decisions_recorded": 4,
        "pending_owner_decisions": 0,
        "review_items": 4,
    }
    assert [
        (item["path"], item["decision"], item["owner_route"], item["status"])
        for item in decisions["decisions"]
    ] == [
        (
            ".github/workflows/ci.yml",
            "rewrite_against_canonical",
            "project_owner",
            "owner_decision_recorded",
        ),
        (
            "@danger.yaml",
            "retain_current_candidate",
            "project_owner",
            "owner_decision_recorded",
        ),
        (
            "tests/test_contract.py",
            "retain_current_candidate",
            "project_owner",
            "owner_decision_recorded",
        ),
        (
            "uv.lock",
            "drop_current_candidate",
            "project_owner",
            "owner_decision_recorded",
        ),
    ]
    assert decisions["mutation_policy"] == {
        "branch_created": False,
        "commit_performed": False,
        "copy_performed": False,
        "drop_performed": False,
        "external_side_effects": False,
        "forward_port_performed": False,
        "host_configuration_mutated": False,
        "migration_performed": False,
        "next_batch_executed": False,
        "original_review_queue_mutated": False,
        "production_accessed": False,
        "remote_mutated": False,
        "rewrite_performed": False,
        "source_files_mutated": False,
    }
    serialized = _canonical_json(decisions)
    assert "TOP_SECRET_DO_NOT_EMIT" not in serialized


def test_rejects_tampered_predecided_or_unauthorized_review_inputs() -> None:
    # Removing exact review/authorization binding or pending-only checks must fail.
    from paper2skills_common.git_provenance_b1_owner_decisions import (
        GitProvenanceB1OwnerDecisionError,
        build_b1_owner_decisions,
    )

    tampered = _review_queue()
    tampered["items"][0]["path"] = "tampered.yml"
    with pytest.raises(GitProvenanceB1OwnerDecisionError, match="content digest"):
        _build(tampered)

    predecided = _review_queue()
    predecided["items"][0]["owner_decision"]["decision"] = (
        "rewrite_against_canonical"
    )
    predecided["content_sha256"] = _sha256_json(
        {key: value for key, value in predecided.items() if key != "content_sha256"}
    )
    with pytest.raises(GitProvenanceB1OwnerDecisionError, match="must be pending"):
        _build(predecided)

    source = _review_queue()
    common = {
        "review_queue": source,
        "review_queue_path": "artifacts/review.json",
        "review_queue_file_sha256": "f" * 64,
        "expected_review_content_sha256": source["content_sha256"],
        "expected_item_count": 4,
        "recorded_at": RECORDED_AT,
        "owner_route": "project_owner",
    }
    with pytest.raises(GitProvenanceB1OwnerDecisionError, match="confirmation"):
        build_b1_owner_decisions(
            **common,
            confirmation_text_sha256="0" * 64,
            authorized_scope_sha256=FIXTURE_SCOPE_SHA256,
        )
    with pytest.raises(GitProvenanceB1OwnerDecisionError, match="scope"):
        build_b1_owner_decisions(
            **common,
            confirmation_text_sha256=CONFIRMATION_TEXT_SHA256,
            authorized_scope_sha256="0" * 64,
        )
    with pytest.raises(GitProvenanceB1OwnerDecisionError, match="item count"):
        build_b1_owner_decisions(
            **{**common, "expected_item_count": 5},
            confirmation_text_sha256=CONFIRMATION_TEXT_SHA256,
            authorized_scope_sha256=FIXTURE_SCOPE_SHA256,
        )


def test_decision_outputs_are_deterministic_and_spreadsheet_safe(
    tmp_path: Path,
) -> None:
    # Non-deterministic output, CSV formula injection, or out-of-root writes must fail.
    from paper2skills_common.git_provenance_b1_owner_decisions import (
        GitProvenanceB1OwnerDecisionError,
        verify_b1_owner_decisions_hash,
        write_b1_owner_decision_artifacts,
    )

    decisions = _build()
    assert decisions == _build()
    assert verify_b1_owner_decisions_hash(decisions) is True

    repository = tmp_path / "repository"
    repository.mkdir()
    first = write_b1_owner_decision_artifacts(
        decisions=decisions,
        output_dir=repository / "artifacts" / "candidate",
        repository_root=repository,
    )
    second = write_b1_owner_decision_artifacts(
        decisions=decisions,
        output_dir=repository / "artifacts" / "determinism-verify",
        repository_root=repository,
    )
    assert set(first) == {"decisions_json", "decisions_csv"}
    for label in first:
        assert first[label].read_bytes() == second[label].read_bytes()

    rows = list(csv.DictReader(io.StringIO(first["decisions_csv"].read_text())))
    formula_path = next(row for row in rows if row["path"] == "'@danger.yaml")
    assert formula_path["decision"] == "retain_current_candidate"
    assert formula_path["owner_route"] == "project_owner"
    assert formula_path["status"] == "owner_decision_recorded"

    with pytest.raises(GitProvenanceB1OwnerDecisionError, match="outside playbook"):
        write_b1_owner_decision_artifacts(
            decisions=decisions,
            output_dir=repository / "playbook" / "owner-decisions",
            repository_root=repository,
        )


def test_cli_rejects_symlinked_source_and_rendered_hash_drift(tmp_path: Path) -> None:
    # Following a symlink or trusting only the internal digest must fail closed.
    from paper2skills_common.git_provenance_b1_owner_decisions import (
        GitProvenanceB1OwnerDecisionError,
        main,
    )

    repository = tmp_path / "repository"
    repository.mkdir()
    rendered = json.dumps(_review_queue(), ensure_ascii=False, indent=2, sort_keys=True)
    target = repository / "review-target.json"
    target.write_text(rendered, encoding="utf-8")
    source = repository / "review.json"
    source.symlink_to(target.name)
    rendered_sha256 = hashlib.sha256(target.read_bytes()).hexdigest()
    arguments = [
        "--repository-root",
        str(repository),
        "--review-queue",
        str(source),
        "--expected-review-file-sha256",
        rendered_sha256,
        "--expected-review-content-sha256",
        _review_queue()["content_sha256"],
        "--expected-item-count",
        "4",
        "--recorded-at",
        RECORDED_AT,
        "--confirmation-text-sha256",
        CONFIRMATION_TEXT_SHA256,
        "--authorized-scope-sha256",
        FIXTURE_SCOPE_SHA256,
        "--owner-route",
        "project_owner",
        "--output-dir",
        str(repository / "candidate"),
        "--output-dir",
        str(repository / "verify"),
    ]
    with pytest.raises(GitProvenanceB1OwnerDecisionError, match="non-symlink"):
        main(arguments)

    source.unlink()
    source.write_text(rendered, encoding="utf-8")
    wrong_hash_arguments = list(arguments)
    wrong_hash_arguments[wrong_hash_arguments.index(rendered_sha256)] = "0" * 64
    with pytest.raises(GitProvenanceB1OwnerDecisionError, match="file SHA-256"):
        main(wrong_hash_arguments)


def _migration_entry_from_decision(item: dict) -> dict:
    return {
        "action": (
            "forward_port_candidate"
            if item["category"] == "tests"
            else "owner_review"
        ),
        "batch": "B1-governance-tests",
        "canonical_git_oid": None,
        "canonical_sha256": item["canonical_sha256"],
        "category": item["category"],
        "current_sha256": item["current_sha256"],
        "path": item["path"],
        "reason": (
            "test_requires_diff_review"
            if item["category"] == "tests"
            else "configuration_requires_owner_review"
        ),
        "status": item["source_status"],
        "subsystem": item["subsystem"],
    }


def _migration_queue(*, include_delta: bool) -> dict:
    decisions = _build()
    entries = [
        _migration_entry_from_decision(item) for item in decisions["decisions"]
    ]
    if include_delta:
        entries.extend(
            [
                {
                    "action": "forward_port_candidate",
                    "batch": "B1-governance-tests",
                    "canonical_git_oid": None,
                    "canonical_sha256": None,
                    "category": "tests",
                    "current_sha256": "a" * 64,
                    "path": "mas/tests/test_new_governance.py",
                    "reason": "test_requires_diff_review",
                    "status": "current_only",
                    "subsystem": "mas_runtime",
                },
                {
                    "action": "forward_port_candidate",
                    "batch": "B2-runtime-foundation",
                    "canonical_git_oid": None,
                    "canonical_sha256": None,
                    "category": "runtime_code",
                    "current_sha256": "b" * 64,
                    "path": "paper2skills_common/new_governance.py",
                    "reason": "runtime_source_requires_forward_port",
                    "status": "current_only",
                    "subsystem": "common_runtime",
                },
            ]
        )
    entries.sort(key=lambda item: (item["batch"], item["subsystem"], item["path"]))
    batch_counts: dict[str, int] = {}
    for entry in entries:
        batch = entry["batch"]
        batch_counts[batch] = batch_counts.get(batch, 0) + 1
    queue = {
        "schema_version": "paper2skills.git-provenance-migration-review-queue.v1",
        "ruleset_version": "paper2skills.git-provenance-rules.v1",
        "generated_at": "2026-08-23T20:00:00+08:00",
        "canonical_head": "a" * 40,
        "batch_counts": dict(sorted(batch_counts.items())),
        "entries": entries,
        "next_gate": "owner_review_before_any_forward_port",
    }
    queue["content_sha256"] = _sha256_json(queue)
    return queue


def _build_forward_port_plan(
    *, include_delta: bool = True, include_unrelated_evidence: bool = False
) -> dict:
    from paper2skills_common.git_provenance_b1_owner_decisions import (
        build_b1_forward_port_plan,
    )

    decisions = _build()
    frozen = _migration_queue(include_delta=False)
    current = _migration_queue(include_delta=include_delta)
    if include_unrelated_evidence:
        current["entries"].append(
            {
                "action": "preserve_evidence",
                "batch": "B5-evidence-review",
                "canonical_git_oid": None,
                "canonical_sha256": None,
                "category": "generated_artifact",
                "current_sha256": "c" * 64,
                "path": "artifacts/unrelated-receipt.json",
                "reason": "evidence_requires_retention_review",
                "status": "current_only",
                "subsystem": "evidence_artifacts",
            }
        )
        current["entries"].sort(
            key=lambda item: (item["batch"], item["subsystem"], item["path"])
        )
        current["batch_counts"]["B5-evidence-review"] = 1
        current["batch_counts"] = dict(sorted(current["batch_counts"].items()))
        current["content_sha256"] = _sha256_json(
            {
                key: value
                for key, value in current.items()
                if key != "content_sha256"
            }
        )
    return build_b1_forward_port_plan(
        owner_decisions=decisions,
        owner_decisions_path="artifacts/owner-decisions.json",
        owner_decisions_file_sha256="1" * 64,
        expected_owner_decisions_content_sha256=decisions["content_sha256"],
        frozen_migration_queue=frozen,
        frozen_migration_queue_path="artifacts/migration-review-queue.json",
        frozen_migration_queue_file_sha256="2" * 64,
        expected_frozen_queue_content_sha256=frozen["content_sha256"],
        current_migration_queue=current,
        expected_current_queue_content_sha256=current["content_sha256"],
        expected_canonical_head="a" * 40,
        expected_item_count=4,
        generated_at="2026-08-23T22:00:00+08:00",
        target_git_context_status="not_established",
    )


def test_forward_port_plan_fails_closed_on_current_source_universe_delta() -> None:
    # Frozen decisions must not become execution-ready when B1/B2 gained paths.
    from paper2skills_common.git_provenance_b1_owner_decisions import (
        verify_b1_forward_port_plan_hash,
    )

    plan = _build_forward_port_plan()

    assert verify_b1_forward_port_plan_hash(plan) is True
    assert plan["result"] == "PASS_L2_LOCAL_B1_FORWARD_PORT_PLAN_COMPILED"
    assert plan["overall_status"] == (
        "NO_GO_PENDING_B1_B2_DELTA_PROVENANCE_GATE"
    )
    assert plan["stats"] == {
        "blocked_items": 4,
        "current_execution_ready_items": 0,
        "planned_items": 4,
        "source_universe_delta_items": 2,
    }
    assert plan["source_universe"]["status"] == "drift_detected"
    assert plan["source_universe"]["delta_items"] == [
        {
            "batch": "B1-governance-tests",
            "change_type": "added",
            "path": "mas/tests/test_new_governance.py",
        },
        {
            "batch": "B2-runtime-foundation",
            "change_type": "added",
            "path": "paper2skills_common/new_governance.py",
        },
    ]
    assert plan["global_blocking_reason_codes"] == [
        "CURRENT_B1_B2_B3_SOURCE_UNIVERSE_DRIFT",
        "TARGET_GIT_CONTEXT_NOT_ESTABLISHED",
        "SELECTIVE_FORWARD_PORT_NOT_AUTHORIZED",
    ]
    by_path = {item["path"]: item for item in plan["items"]}
    assert by_path[".github/workflows/ci.yml"]["execution_operation"] == (
        "manual_three_way_reconcile_against_canonical"
    )
    assert by_path["@danger.yaml"]["execution_operation"] == (
        "apply_exact_sha_bound_candidate"
    )
    assert by_path["uv.lock"]["execution_operation"] == (
        "omit_candidate_then_regenerate_after_authorization"
    )
    assert all(item["execution_authorized"] is False for item in plan["items"])
    assert all(item["readiness_state"] == "blocked" for item in plan["items"])
    assert all(item["verification_commands"] for item in plan["items"])
    assert all(item["rollback_unit"] for item in plan["items"])


def test_forward_port_plan_rejects_tampering_and_incomplete_frozen_binding() -> None:
    # A valid-looking current queue cannot replace exact frozen decision coverage.
    from paper2skills_common.git_provenance_b1_owner_decisions import (
        GitProvenanceB1OwnerDecisionError,
        build_b1_forward_port_plan,
    )

    decisions = _build()
    frozen = _migration_queue(include_delta=False)
    current = _migration_queue(include_delta=True)
    common = {
        "owner_decisions": decisions,
        "owner_decisions_path": "artifacts/owner-decisions.json",
        "owner_decisions_file_sha256": "1" * 64,
        "expected_owner_decisions_content_sha256": decisions["content_sha256"],
        "frozen_migration_queue": frozen,
        "frozen_migration_queue_path": "artifacts/migration-review-queue.json",
        "frozen_migration_queue_file_sha256": "2" * 64,
        "expected_frozen_queue_content_sha256": frozen["content_sha256"],
        "current_migration_queue": current,
        "expected_current_queue_content_sha256": current["content_sha256"],
        "expected_canonical_head": "a" * 40,
        "expected_item_count": 4,
        "generated_at": "2026-08-23T22:00:00+08:00",
        "target_git_context_status": "not_established",
    }

    tampered = json.loads(json.dumps(current))
    tampered["entries"][0]["path"] = "tampered.py"
    with pytest.raises(GitProvenanceB1OwnerDecisionError, match="current queue digest"):
        build_b1_forward_port_plan(**{**common, "current_migration_queue": tampered})

    missing = json.loads(json.dumps(frozen))
    missing["entries"] = missing["entries"][1:]
    missing["batch_counts"] = {"B1-governance-tests": 3}
    missing["content_sha256"] = _sha256_json(
        {key: value for key, value in missing.items() if key != "content_sha256"}
    )
    with pytest.raises(GitProvenanceB1OwnerDecisionError, match="decision paths"):
        build_b1_forward_port_plan(
            **{
                **common,
                "frozen_migration_queue": missing,
                "expected_frozen_queue_content_sha256": missing["content_sha256"],
            }
        )


def test_forward_port_plan_remains_no_go_without_delta_until_target_gate() -> None:
    # A clean source universe closes only the delta blocker, not execution authority.
    plan = _build_forward_port_plan(include_delta=False)

    assert plan["source_universe"]["status"] == "matches_frozen_batches"
    assert plan["source_universe"]["delta_items"] == []
    assert plan["overall_status"] == (
        "NO_GO_PENDING_TARGET_GIT_CONTEXT_AND_EXECUTION_AUTHORIZATION"
    )
    assert plan["global_blocking_reason_codes"] == [
        "TARGET_GIT_CONTEXT_NOT_ESTABLISHED",
        "SELECTIVE_FORWARD_PORT_NOT_AUTHORIZED",
    ]
    assert plan["stats"]["current_execution_ready_items"] == 0


def test_forward_port_plan_is_stable_when_unrelated_evidence_is_generated() -> None:
    # B5 receipts emitted by this gate must not invalidate the B1-B3 plan itself.
    before_evidence = _build_forward_port_plan(include_unrelated_evidence=False)
    after_evidence = _build_forward_port_plan(include_unrelated_evidence=True)

    assert before_evidence == after_evidence
    assert "current_tracked_batches_sha256" in before_evidence["source_binding"]
    assert "current_migration_queue_content_sha256" not in before_evidence[
        "source_binding"
    ]


def test_forward_port_plan_outputs_are_deterministic_and_content_free(
    tmp_path: Path,
) -> None:
    from paper2skills_common.git_provenance_b1_owner_decisions import (
        GitProvenanceB1OwnerDecisionError,
        write_b1_forward_port_plan_artifacts,
    )

    plan = _build_forward_port_plan()
    repository = tmp_path / "repository"
    repository.mkdir()
    first = write_b1_forward_port_plan_artifacts(
        plan=plan,
        output_dir=repository / "candidate",
        repository_root=repository,
    )
    second = write_b1_forward_port_plan_artifacts(
        plan=plan,
        output_dir=repository / "verify",
        repository_root=repository,
    )

    assert set(first) == {"plan_json", "summary_markdown", "todo_csv"}
    for label in first:
        assert first[label].read_bytes() == second[label].read_bytes()
    rows = list(csv.DictReader(io.StringIO(first["todo_csv"].read_text())))
    assert next(row for row in rows if row["path"] == "'@danger.yaml")
    rendered = "\n".join(path.read_text() for path in first.values())
    assert "TOP_SECRET_DO_NOT_EMIT" not in rendered
    assert "/Users/pray/" not in rendered

    with pytest.raises(GitProvenanceB1OwnerDecisionError, match="outside playbook"):
        write_b1_forward_port_plan_artifacts(
            plan=plan,
            output_dir=repository / "playbook" / "plan",
            repository_root=repository,
        )


DELTA_CONFIRMATION_TEXT_SHA256 = (
    "8efd2bd13c9b52b40e98facb0c63c7f1104e5ab0acb52c8fa43015dc841a398b"
)
DELTA_PATHS = [
    "mas/tests/test_git_provenance_b1_owner_decisions.py",
    "mas/tests/test_git_provenance_b1_review.py",
    "paper2skills_common/git_provenance_b1_owner_decisions.py",
    "paper2skills_common/git_provenance_b1_review.py",
]


def _rehash_queue(queue: dict) -> None:
    queue["batch_counts"] = {}
    for entry in queue["entries"]:
        batch = entry["batch"]
        queue["batch_counts"][batch] = queue["batch_counts"].get(batch, 0) + 1
    queue["batch_counts"] = dict(sorted(queue["batch_counts"].items()))
    queue["content_sha256"] = _sha256_json(
        {key: value for key, value in queue.items() if key != "content_sha256"}
    )


def _delta_gate_fixture(tmp_path: Path) -> tuple[dict, Path, dict]:
    repository = tmp_path / "repository"
    repository.mkdir(parents=True)
    frozen = _migration_queue(include_delta=False)
    frozen_path = repository / "artifacts" / "frozen-queue.json"
    frozen_path.parent.mkdir()
    frozen_path.write_text(
        json.dumps(frozen, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    current = json.loads(json.dumps(frozen))
    delta_entries = []
    for index, relative in enumerate(DELTA_PATHS, start=1):
        path = repository / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            f"fixture-{index}\nTOP_SECRET_DO_NOT_EMIT\n",
            encoding="utf-8",
        )
        is_test = relative.startswith("mas/tests/")
        delta_entries.append(
            {
                "action": "forward_port_candidate",
                "batch": (
                    "B1-governance-tests" if is_test else "B2-runtime-foundation"
                ),
                "canonical_git_oid": None,
                "canonical_sha256": None,
                "category": "tests" if is_test else "runtime_code",
                "current_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "path": relative,
                "reason": (
                    "test_requires_diff_review"
                    if is_test
                    else "runtime_source_requires_forward_port"
                ),
                "status": "current_only",
                "subsystem": "mas_runtime" if is_test else "common_runtime",
            }
        )
    current["entries"].extend(delta_entries)
    current["entries"].sort(
        key=lambda item: (item["batch"], item["subsystem"], item["path"])
    )
    _rehash_queue(current)

    batch_deltas = {
        "B1-governance-tests": {
            "added_paths": DELTA_PATHS[:2],
            "changed_paths": [],
            "current_count": 6,
            "frozen_count": 4,
            "removed_paths": [],
        },
        "B2-runtime-foundation": {
            "added_paths": DELTA_PATHS[2:],
            "changed_paths": [],
            "current_count": 2,
            "frozen_count": 0,
            "removed_paths": [],
        },
        "B3-skill-pipeline": {
            "added_paths": [],
            "changed_paths": [],
            "current_count": 0,
            "frozen_count": 0,
            "removed_paths": [],
        },
    }
    forward_plan = {
        "schema_version": "paper2skills.git-provenance-b1-forward-port-plan.v1",
        "generated_at": "2026-08-23T22:00:00+08:00",
        "result": "PASS_L2_LOCAL_B1_FORWARD_PORT_PLAN_COMPILED",
        "overall_status": "NO_GO_PENDING_B1_B2_DELTA_PROVENANCE_GATE",
        "source_binding": {"canonical_head": "a" * 40},
        "source_universe": {
            "status": "drift_detected",
            "tracked_batches": [
                "B1-governance-tests",
                "B2-runtime-foundation",
                "B3-skill-pipeline",
            ],
            "batch_deltas": batch_deltas,
            "delta_items": [
                {
                    "batch": delta_entries[index]["batch"],
                    "change_type": "added",
                    "path": relative,
                }
                for index, relative in enumerate(DELTA_PATHS)
            ],
        },
        "stats": {"source_universe_delta_items": 4},
        "mutation_policy": {
            "branch_created": False,
            "copy_performed": False,
            "forward_port_performed": False,
            "migration_performed": False,
            "source_files_mutated": False,
        },
        "next_gate": {
            "name": "B1-B2 delta provenance review and owner decisions",
            "status": "not_executed_not_authorized",
            "requires_separate_authorization": True,
        },
    }
    forward_plan["content_sha256"] = _sha256_json(forward_plan)
    plan_path = repository / "artifacts" / "forward-port-plan.json"
    plan_path.write_text(
        json.dumps(forward_plan, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    kwargs = {
        "repository_root": repository,
        "frozen_migration_queue": frozen,
        "frozen_migration_queue_path": "artifacts/frozen-queue.json",
        "frozen_migration_queue_file_sha256": hashlib.sha256(
            frozen_path.read_bytes()
        ).hexdigest(),
        "expected_frozen_queue_content_sha256": frozen["content_sha256"],
        "current_migration_queue": current,
        "expected_current_queue_content_sha256": current["content_sha256"],
        "forward_port_plan": forward_plan,
        "forward_port_plan_path": "artifacts/forward-port-plan.json",
        "forward_port_plan_file_sha256": hashlib.sha256(
            plan_path.read_bytes()
        ).hexdigest(),
        "expected_forward_port_plan_content_sha256": forward_plan[
            "content_sha256"
        ],
        "expected_canonical_head": "a" * 40,
        "expected_frozen_batch_counts": {
            "B1-governance-tests": 4,
            "B2-runtime-foundation": 0,
            "B3-skill-pipeline": 0,
        },
        "recorded_at": "2026-08-23T22:30:00+08:00",
        "confirmation_text_sha256": DELTA_CONFIRMATION_TEXT_SHA256,
        "owner_route": "project_owner",
    }
    return kwargs, repository, current


def test_delta_gate_records_exact_four_owner_decisions_without_execution(
    tmp_path: Path,
) -> None:
    from paper2skills_common.git_provenance_b1_owner_decisions import (
        build_b1_b2_delta_owner_decisions,
        verify_b1_b2_delta_owner_decisions_hash,
    )

    kwargs, _, _ = _delta_gate_fixture(tmp_path)
    decisions = build_b1_b2_delta_owner_decisions(**kwargs)

    assert verify_b1_b2_delta_owner_decisions_hash(decisions) is True
    assert decisions["result"] == (
        "PASS_L2_LOCAL_B1_B2_DELTA_OWNER_DECISIONS_RECORDED"
    )
    assert decisions["overall_status"] == "NO_GO_PENDING_ISOLATED_GIT_TARGET_GATE"
    assert decisions["stats"] == {
        "confirmed_high_issues": 0,
        "delta_items": 4,
        "owner_decisions_recorded": 4,
        "pending_owner_decisions": 0,
    }
    assert [item["path"] for item in decisions["decisions"]] == DELTA_PATHS
    assert all(
        item["decision"] == "retain_current_candidate"
        and item["recommendation"] == "retain_current_candidate"
        and item["confirmed_issue_severity"] == "none"
        and item["execution_authorized"] is False
        for item in decisions["decisions"]
    )
    assert decisions["dependency_units"] == {
        "owner-decision-compiler-contract": [DELTA_PATHS[0], DELTA_PATHS[2]],
        "review-compiler-contract": [DELTA_PATHS[1], DELTA_PATHS[3]],
    }
    by_path = {item["path"]: item for item in decisions["decisions"]}
    assert "atomic_artifact_writer" in by_path[DELTA_PATHS[2]]["risk_signals"]
    assert "git_subprocess_wrapper" not in by_path[DELTA_PATHS[2]]["risk_signals"]
    assert "atomic_artifact_writer" in by_path[DELTA_PATHS[3]]["risk_signals"]
    assert "git_subprocess_wrapper" in by_path[DELTA_PATHS[3]]["risk_signals"]
    assert all(value is False for value in decisions["mutation_policy"].values())
    assert "current_migration_queue_content_sha256" not in decisions[
        "source_binding"
    ]


def test_delta_gate_rejects_fifth_path_hash_drift_symlink_and_plan_tampering(
    tmp_path: Path,
) -> None:
    from paper2skills_common.git_provenance_b1_owner_decisions import (
        GitProvenanceB1OwnerDecisionError,
        build_b1_b2_delta_owner_decisions,
    )

    fifth_kwargs, _, current = _delta_gate_fixture(tmp_path / "fifth")
    fifth = json.loads(json.dumps(current))
    fifth["entries"].append(
        {
            "action": "forward_port_candidate",
            "batch": "B2-runtime-foundation",
            "canonical_git_oid": None,
            "canonical_sha256": None,
            "category": "runtime_code",
            "current_sha256": "e" * 64,
            "path": "paper2skills_common/extra_delta.py",
            "reason": "runtime_source_requires_forward_port",
            "status": "current_only",
            "subsystem": "common_runtime",
        }
    )
    fifth["entries"].sort(
        key=lambda item: (item["batch"], item["subsystem"], item["path"])
    )
    _rehash_queue(fifth)
    with pytest.raises(GitProvenanceB1OwnerDecisionError, match="exact four paths"):
        build_b1_b2_delta_owner_decisions(
            **{
                **fifth_kwargs,
                "current_migration_queue": fifth,
                "expected_current_queue_content_sha256": fifth["content_sha256"],
            }
        )

    drift_kwargs, drift_root, _ = _delta_gate_fixture(tmp_path / "drift")
    (drift_root / DELTA_PATHS[0]).write_text("changed\n", encoding="utf-8")
    with pytest.raises(GitProvenanceB1OwnerDecisionError, match="file SHA-256"):
        build_b1_b2_delta_owner_decisions(**drift_kwargs)

    link_kwargs, link_root, _ = _delta_gate_fixture(tmp_path / "link")
    link_path = link_root / DELTA_PATHS[1]
    link_path.unlink()
    outside = tmp_path / "outside.py"
    outside.write_text("outside\n", encoding="utf-8")
    link_path.symlink_to(outside)
    with pytest.raises(GitProvenanceB1OwnerDecisionError, match="non-symlink"):
        build_b1_b2_delta_owner_decisions(**link_kwargs)

    plan_kwargs, _, _ = _delta_gate_fixture(tmp_path / "plan")
    tampered_plan = json.loads(json.dumps(plan_kwargs["forward_port_plan"]))
    tampered_plan["overall_status"] = "PASS"
    with pytest.raises(GitProvenanceB1OwnerDecisionError, match="plan digest"):
        build_b1_b2_delta_owner_decisions(
            **{**plan_kwargs, "forward_port_plan": tampered_plan}
        )


def test_delta_gate_outputs_are_deterministic_content_free_and_self_stable(
    tmp_path: Path,
) -> None:
    from paper2skills_common.git_provenance_b1_owner_decisions import (
        GitProvenanceB1OwnerDecisionError,
        build_b1_b2_delta_owner_decisions,
        write_b1_b2_delta_owner_decision_artifacts,
    )

    kwargs, repository, current = _delta_gate_fixture(tmp_path)
    before = build_b1_b2_delta_owner_decisions(**kwargs)
    with_b5 = json.loads(json.dumps(current))
    with_b5["entries"].append(
        {
            "action": "preserve_evidence",
            "batch": "B5-evidence-review",
            "canonical_git_oid": None,
            "canonical_sha256": None,
            "category": "generated_artifact",
            "current_sha256": "f" * 64,
            "path": "artifacts/new-receipt.json",
            "reason": "evidence_requires_retention_review",
            "status": "current_only",
            "subsystem": "audit_evidence",
        }
    )
    with_b5["entries"].sort(
        key=lambda item: (item["batch"], item["subsystem"], item["path"])
    )
    _rehash_queue(with_b5)
    after = build_b1_b2_delta_owner_decisions(
        **{
            **kwargs,
            "current_migration_queue": with_b5,
            "expected_current_queue_content_sha256": with_b5["content_sha256"],
        }
    )
    assert before == after

    first = write_b1_b2_delta_owner_decision_artifacts(
        decisions=before,
        output_dir=repository / "candidate",
        repository_root=repository,
    )
    second = write_b1_b2_delta_owner_decision_artifacts(
        decisions=before,
        output_dir=repository / "verify",
        repository_root=repository,
    )
    assert set(first) == {"decisions_csv", "decisions_json", "summary_markdown"}
    assert all(first[label].read_bytes() == second[label].read_bytes() for label in first)
    rows = list(csv.DictReader(io.StringIO(first["decisions_csv"].read_text())))
    assert len(rows) == 4
    assert {row["decision"] for row in rows} == {"retain_current_candidate"}
    rendered = "\n".join(path.read_text() for path in first.values())
    assert "TOP_SECRET_DO_NOT_EMIT" not in rendered
    assert str(tmp_path) not in rendered
    assert "/Users/pray/" not in rendered
    assert "diff_hunk" not in rendered

    with pytest.raises(GitProvenanceB1OwnerDecisionError, match="outside playbook"):
        write_b1_b2_delta_owner_decision_artifacts(
            decisions=before,
            output_dir=repository / "playbook" / "delta",
            repository_root=repository,
        )
