"""Record approved B1 owner decisions without performing migration actions."""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Mapping, Sequence
import csv
from datetime import datetime
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sys
import tempfile
from typing import Any

from paper2skills_common.git_provenance_b1_review import (
    verify_b1_review_queue_hash,
)


SCHEMA_VERSION = "paper2skills.git-provenance-b1-owner-decisions.v1"
PLAN_SCHEMA_VERSION = "paper2skills.git-provenance-b1-forward-port-plan.v1"
REVIEW_SCHEMA_VERSION = "paper2skills.git-provenance-b1-review-queue.v1"
MIGRATION_QUEUE_SCHEMA_VERSION = (
    "paper2skills.git-provenance-migration-review-queue.v1"
)
BATCH_NAME = "B1-governance-tests"
OWNER_ROUTE = "project_owner"
EXPECTED_CONFIRMATION_TEXT_SHA256 = (
    "bfabe4e46da6c40f7e4e519a3c907b3aaba2f3562e7e0e69618c1e0315daba5e"
)
ALLOWED_DECISIONS = (
    "retain_current_candidate",
    "rewrite_against_canonical",
    "drop_current_candidate",
    "defer_for_evidence",
)
OUTPUT_FILENAMES = {
    "decisions_json": "b1-owner-decisions.json",
    "decisions_csv": "b1-owner-decisions.csv",
}
PLAN_OUTPUT_FILENAMES = {
    "plan_json": "b1-forward-port-plan.json",
    "todo_csv": "b1-forward-port-todo.csv",
    "summary_markdown": "b1-forward-port-summary.md",
}
DELTA_SCHEMA_VERSION = (
    "paper2skills.git-provenance-b1-b2-delta-owner-decisions.v1"
)
DELTA_OUTPUT_FILENAMES = {
    "decisions_json": "b1-b2-delta-owner-decisions.json",
    "decisions_csv": "b1-b2-delta-owner-decisions.csv",
    "summary_markdown": "b1-b2-delta-review-summary.md",
}
DELTA_CONFIRMATION_TEXT_SHA256 = (
    "8efd2bd13c9b52b40e98facb0c63c7f1104e5ab0acb52c8fa43015dc841a398b"
)
TRACKED_FORWARD_PORT_BATCHES = (
    "B1-governance-tests",
    "B2-runtime-foundation",
    "B3-skill-pipeline",
)
DELTA_PATHS = (
    "mas/tests/test_git_provenance_b1_owner_decisions.py",
    "mas/tests/test_git_provenance_b1_review.py",
    "paper2skills_common/git_provenance_b1_owner_decisions.py",
    "paper2skills_common/git_provenance_b1_review.py",
)
DELTA_DEPENDENCY_UNITS = {
    "owner-decision-compiler-contract": (DELTA_PATHS[0], DELTA_PATHS[2]),
    "review-compiler-contract": (DELTA_PATHS[1], DELTA_PATHS[3]),
}


class GitProvenanceB1OwnerDecisionError(ValueError):
    """Raised when the B1 owner-decision evidence is unsafe or inconsistent."""


def _canonical_json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_json(value: object) -> str:
    return _sha256_bytes(_canonical_json(value).encode("utf-8"))


def _validate_timestamp(value: str) -> str:
    try:
        parsed = datetime.fromisoformat(value)
    except (TypeError, ValueError):
        raise GitProvenanceB1OwnerDecisionError(
            "recorded_at must be an ISO-8601 timestamp with timezone"
        ) from None
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise GitProvenanceB1OwnerDecisionError(
            "recorded_at must include a timezone"
        )
    return value


def _sha256(value: object, *, label: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise GitProvenanceB1OwnerDecisionError(
            f"{label} must be a lowercase SHA-256"
        )
    return value


def _string(value: object, *, label: str, limit: int = 1000) -> str:
    if not isinstance(value, str):
        raise GitProvenanceB1OwnerDecisionError(f"{label} must be a string")
    normalized = value.strip()
    if not normalized or len(normalized) > limit:
        raise GitProvenanceB1OwnerDecisionError(
            f"{label} is outside the allowed length"
        )
    return normalized


def _mapping(value: object, *, label: str) -> dict[str, Any]:
    if not isinstance(value, Mapping) or not all(isinstance(key, str) for key in value):
        raise GitProvenanceB1OwnerDecisionError(f"{label} must be an object")
    return dict(value)


def _safe_relative_path(value: object, *, label: str) -> str:
    relative = _string(value, label=label)
    path = Path(relative)
    if path.is_absolute() or not path.parts or ".." in path.parts:
        raise GitProvenanceB1OwnerDecisionError(
            f"{label} must be repository-relative"
        )
    return path.as_posix()


def _safe_file(root: Path, relative: str, *, label: str) -> Path:
    component = root
    for part in Path(relative).parts:
        component /= part
        if component.is_symlink():
            raise GitProvenanceB1OwnerDecisionError(
                f"{label} must be a regular non-symlink file: {relative}"
            )
    try:
        path = (root / relative).resolve(strict=True)
        path.relative_to(root)
    except (FileNotFoundError, OSError, ValueError):
        raise GitProvenanceB1OwnerDecisionError(
            f"{label} is unavailable inside repository root: {relative}"
        ) from None
    if not path.is_file():
        raise GitProvenanceB1OwnerDecisionError(
            f"{label} must be a regular non-symlink file: {relative}"
        )
    return path


def _decisions_digest(decisions: Mapping[str, Any]) -> str:
    payload = {
        key: value for key, value in decisions.items() if key != "content_sha256"
    }
    return _sha256_json(payload)


def verify_b1_owner_decisions_hash(decisions: Mapping[str, Any]) -> bool:
    expected = decisions.get("content_sha256")
    return (
        decisions.get("schema_version") == SCHEMA_VERSION
        and isinstance(expected, str)
        and expected == _decisions_digest(decisions)
    )


def _authorized_scope(
    *,
    recommendation_counts: Mapping[str, int],
    expected_items: int,
    owner_route: str,
) -> dict[str, Any]:
    return {
        "decision_policy": "accept_each_review_recommendation",
        "expected_decision_counts": dict(sorted(recommendation_counts.items())),
        "expected_items": expected_items,
        "forward_port_authorized": False,
        "migration_authorized": False,
        "next_batch_authorized": False,
        "output_scope": ["decision_json", "decision_csv", "decision_receipt"],
        "owner_route": owner_route,
    }


def _validate_pending_item(raw_item: object, *, expected_rank: int) -> dict[str, Any]:
    item = _mapping(raw_item, label=f"review item {expected_rank}")
    if item.get("rank") != expected_rank:
        raise GitProvenanceB1OwnerDecisionError("review item ranks must be contiguous")
    review_id = _string(item.get("review_id"), label="review_id", limit=100)
    if not re.fullmatch(r"p2s-git-b1-review-[0-9a-f]{16}", review_id):
        raise GitProvenanceB1OwnerDecisionError("review_id is invalid")
    item["path"] = _safe_relative_path(item.get("path"), label="review path")
    if item.get("category") not in {"tests", "configuration"}:
        raise GitProvenanceB1OwnerDecisionError("review category is invalid")
    if item.get("review_tier") not in {
        "high_review",
        "medium_review",
        "low_review",
    }:
        raise GitProvenanceB1OwnerDecisionError("review tier is invalid")
    recommendation = item.get("recommendation")
    if recommendation not in ALLOWED_DECISIONS:
        raise GitProvenanceB1OwnerDecisionError("review recommendation is invalid")
    allowed = item.get("allowed_decisions")
    if not isinstance(allowed, list) or set(allowed) != set(ALLOWED_DECISIONS):
        raise GitProvenanceB1OwnerDecisionError("allowed decisions are invalid")
    if recommendation not in allowed:
        raise GitProvenanceB1OwnerDecisionError(
            "review recommendation is not an allowed decision"
        )
    owner_decision = _mapping(
        item.get("owner_decision"), label="pending owner decision"
    )
    if owner_decision != {
        "decision": None,
        "owner": None,
        "owner_note": None,
    }:
        raise GitProvenanceB1OwnerDecisionError(
            "source owner decision must be pending"
        )
    if item.get("status") != "pending_owner_decision":
        raise GitProvenanceB1OwnerDecisionError(
            "source owner decision must be pending"
        )
    if item.get("auto_mutation_allowed") is not False:
        raise GitProvenanceB1OwnerDecisionError(
            "source review must prohibit automatic mutation"
        )
    current_sha256 = _sha256(item.get("current_sha256"), label="current SHA-256")
    canonical_sha256 = item.get("canonical_sha256")
    if canonical_sha256 is not None:
        canonical_sha256 = _sha256(canonical_sha256, label="canonical SHA-256")
    reasons = item.get("recommendation_reason_codes")
    if not isinstance(reasons, list) or not reasons:
        raise GitProvenanceB1OwnerDecisionError(
            "recommendation reason codes must be a non-empty list"
        )
    normalized_reasons = [
        _string(reason, label="recommendation reason code", limit=200)
        for reason in reasons
    ]
    return {
        "rank": expected_rank,
        "review_id": review_id,
        "path": item["path"],
        "category": item["category"],
        "subsystem": _string(item.get("subsystem"), label="subsystem", limit=200),
        "source_status": _string(
            item.get("source_status"), label="source status", limit=100
        ),
        "review_tier": item["review_tier"],
        "current_sha256": current_sha256,
        "canonical_sha256": canonical_sha256,
        "recommendation": recommendation,
        "recommendation_reason_codes": normalized_reasons,
    }


def build_b1_owner_decisions(
    *,
    review_queue: Mapping[str, Any],
    review_queue_path: str,
    review_queue_file_sha256: str,
    expected_review_content_sha256: str,
    expected_item_count: int,
    recorded_at: str,
    confirmation_text_sha256: str,
    authorized_scope_sha256: str,
    owner_route: str,
) -> dict[str, Any]:
    """Build an immutable owner-decision overlay for the approved B1 queue."""

    recorded_at = _validate_timestamp(recorded_at)
    review_queue_path = _safe_relative_path(
        review_queue_path, label="review queue path"
    )
    review_queue_file_sha256 = _sha256(
        review_queue_file_sha256, label="review queue file SHA-256"
    )
    expected_review_content_sha256 = _sha256(
        expected_review_content_sha256,
        label="expected review content SHA-256",
    )
    confirmation_text_sha256 = _sha256(
        confirmation_text_sha256, label="confirmation text SHA-256"
    )
    authorized_scope_sha256 = _sha256(
        authorized_scope_sha256, label="authorized scope SHA-256"
    )
    if confirmation_text_sha256 != EXPECTED_CONFIRMATION_TEXT_SHA256:
        raise GitProvenanceB1OwnerDecisionError("confirmation hash mismatch")
    if owner_route != OWNER_ROUTE:
        raise GitProvenanceB1OwnerDecisionError(
            "owner route must be project_owner"
        )
    if expected_item_count <= 0:
        raise GitProvenanceB1OwnerDecisionError("expected item count must be positive")

    source = _mapping(review_queue, label="review queue")
    if not verify_b1_review_queue_hash(source):
        raise GitProvenanceB1OwnerDecisionError(
            "review queue content digest is invalid"
        )
    if source.get("schema_version") != REVIEW_SCHEMA_VERSION:
        raise GitProvenanceB1OwnerDecisionError("review queue schema mismatch")
    if source.get("content_sha256") != expected_review_content_sha256:
        raise GitProvenanceB1OwnerDecisionError(
            "review queue content digest mismatch"
        )
    if source.get("batch") != BATCH_NAME:
        raise GitProvenanceB1OwnerDecisionError("review queue batch mismatch")
    if source.get("result") != "owner_decisions_required":
        raise GitProvenanceB1OwnerDecisionError(
            "review queue is not awaiting owner decisions"
        )
    if source.get("promotion_status") != "NO_GO_PENDING_B1_OWNER_DECISIONS":
        raise GitProvenanceB1OwnerDecisionError("review queue status mismatch")

    raw_items = source.get("items")
    if not isinstance(raw_items, list) or len(raw_items) != expected_item_count:
        raise GitProvenanceB1OwnerDecisionError("review item count mismatch")
    stats = _mapping(source.get("stats"), label="review stats")
    if (
        stats.get("items") != expected_item_count
        or stats.get("pending_owner_decisions") != expected_item_count
    ):
        raise GitProvenanceB1OwnerDecisionError("review item count mismatch")
    boundaries = _mapping(source.get("boundaries"), label="review boundaries")
    if boundaries.get("owner_decisions_recorded") is not False or any(
        value is not False for value in boundaries.values()
    ):
        raise GitProvenanceB1OwnerDecisionError(
            "source review boundaries must all be false"
        )
    mutation_policy = _mapping(
        source.get("mutation_policy"), label="review mutation policy"
    )
    if (
        mutation_policy.get("auto_mutation_allowed") is not False
        or mutation_policy.get("mutation_performed") is not False
    ):
        raise GitProvenanceB1OwnerDecisionError(
            "source review mutation policy is invalid"
        )

    normalized = [
        _validate_pending_item(raw_item, expected_rank=rank)
        for rank, raw_item in enumerate(raw_items, start=1)
    ]
    review_ids = [item["review_id"] for item in normalized]
    paths = [item["path"] for item in normalized]
    if len(set(review_ids)) != expected_item_count:
        raise GitProvenanceB1OwnerDecisionError("duplicate review_id")
    if len(set(paths)) != expected_item_count:
        raise GitProvenanceB1OwnerDecisionError("duplicate review path")

    recommendation_counts = Counter(item["recommendation"] for item in normalized)
    source_counts = source.get("recommendation_counts")
    if not isinstance(source_counts, Mapping) or dict(sorted(source_counts.items())) != dict(
        sorted(recommendation_counts.items())
    ):
        raise GitProvenanceB1OwnerDecisionError(
            "review recommendation counts mismatch"
        )
    scope = _authorized_scope(
        recommendation_counts=recommendation_counts,
        expected_items=expected_item_count,
        owner_route=owner_route,
    )
    if _sha256_json(scope) != authorized_scope_sha256:
        raise GitProvenanceB1OwnerDecisionError("authorized scope hash mismatch")

    decisions = [
        {
            **item,
            "decision": item["recommendation"],
            "recommendation_alignment": "accepted_as_owner_decision",
            "owner_route": owner_route,
            "status": "owner_decision_recorded",
            "execution_authorized": False,
        }
        for item in normalized
    ]
    decision_set_digest = _sha256_json(
        {
            "authorized_scope_sha256": authorized_scope_sha256,
            "confirmation_text_sha256": confirmation_text_sha256,
            "decisions": [
                {
                    "decision": item["decision"],
                    "review_id": item["review_id"],
                }
                for item in decisions
            ],
            "owner_route": owner_route,
            "review_content_sha256": expected_review_content_sha256,
        }
    )
    source_binding = _mapping(source.get("source_binding"), label="source binding")
    document: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "decision_set_id": f"p2s-git-b1-decisions-{decision_set_digest[:16]}",
        "recorded_at": recorded_at,
        "result": "PASS_L2_LOCAL_B1_OWNER_DECISIONS_RECORDED",
        "overall_status": "NO_GO_PENDING_B1_FORWARD_PORT_GATE",
        "evidence_grade": "L2-local-governance-record",
        "batch": BATCH_NAME,
        "evidence_binding": {
            "review_queue_path": review_queue_path,
            "review_queue_file_sha256": review_queue_file_sha256,
            "review_queue_content_sha256": expected_review_content_sha256,
            "canonical_head": source_binding.get("canonical_head"),
            "canonical_tree": source_binding.get("canonical_tree"),
            "b1_pathset_sha256": source_binding.get("b1_pathset_sha256"),
            "b1_source_ledger_sha256": source_binding.get(
                "b1_source_ledger_sha256"
            ),
        },
        "owner_confirmation": {
            "status": "confirmed",
            "source": "current_codex_task_user_message",
            "approver_role": OWNER_ROUTE,
            "owner_route": owner_route,
            "personal_identity_recorded": False,
            "confirmation_text_sha256": confirmation_text_sha256,
            "authorized_scope_sha256": authorized_scope_sha256,
            "authorized_scope": scope,
        },
        "decisions": decisions,
        "stats": {
            "decision_counts": dict(sorted(recommendation_counts.items())),
            "owner_decisions_recorded": len(decisions),
            "pending_owner_decisions": 0,
            "review_items": len(decisions),
        },
        "mutation_policy": {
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
        },
        "next_gate": {
            "name": "B1-governance-tests selective forward-port gate",
            "status": "not_executed_not_authorized",
            "requires_separate_authorization": True,
        },
    }
    document["content_sha256"] = _decisions_digest(document)
    return document


def _spreadsheet_safe(value: object) -> str:
    text = str(value or "")
    return "'" + text if text.startswith(("=", "+", "-", "@")) else text


def _render_csv(decisions: Mapping[str, Any]) -> str:
    if not verify_b1_owner_decisions_hash(decisions):
        raise GitProvenanceB1OwnerDecisionError(
            "owner decisions content digest is invalid"
        )
    fields = [
        "rank",
        "review_id",
        "path",
        "category",
        "subsystem",
        "source_status",
        "review_tier",
        "current_sha256",
        "canonical_sha256",
        "recommendation",
        "decision",
        "recommendation_reason_codes",
        "owner_route",
        "status",
        "execution_authorized",
    ]
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    for item in decisions["decisions"]:
        writer.writerow(
            {
                "rank": item["rank"],
                "review_id": _spreadsheet_safe(item["review_id"]),
                "path": _spreadsheet_safe(item["path"]),
                "category": _spreadsheet_safe(item["category"]),
                "subsystem": _spreadsheet_safe(item["subsystem"]),
                "source_status": _spreadsheet_safe(item["source_status"]),
                "review_tier": _spreadsheet_safe(item["review_tier"]),
                "current_sha256": _spreadsheet_safe(item["current_sha256"]),
                "canonical_sha256": _spreadsheet_safe(item["canonical_sha256"]),
                "recommendation": _spreadsheet_safe(item["recommendation"]),
                "decision": _spreadsheet_safe(item["decision"]),
                "recommendation_reason_codes": _spreadsheet_safe(
                    ";".join(item["recommendation_reason_codes"])
                ),
                "owner_route": _spreadsheet_safe(item["owner_route"]),
                "status": _spreadsheet_safe(item["status"]),
                "execution_authorized": str(item["execution_authorized"]).lower(),
            }
        )
    return buffer.getvalue()


def _atomic_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(content)
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def _normalize_output(
    *, repository_root: Path, output_dir: Path, require_empty: bool = True
) -> Path:
    root = repository_root.resolve(strict=True)
    output = output_dir if output_dir.is_absolute() else root / output_dir
    output = output.resolve(strict=False)
    try:
        relative = output.relative_to(root)
    except ValueError:
        raise GitProvenanceB1OwnerDecisionError(
            "output directory must stay inside repository root"
        ) from None
    if not relative.parts or relative.parts[0] == "playbook":
        raise GitProvenanceB1OwnerDecisionError(
            "output directory must stay outside playbook"
        )
    if require_empty and output.exists() and (
        not output.is_dir() or any(output.iterdir())
    ):
        raise GitProvenanceB1OwnerDecisionError("output directory must be empty")
    return output


def write_b1_owner_decision_artifacts(
    *, decisions: Mapping[str, Any], output_dir: Path, repository_root: Path
) -> dict[str, Path]:
    """Write one deterministic JSON/CSV owner-decision artifact pair."""

    if not verify_b1_owner_decisions_hash(decisions):
        raise GitProvenanceB1OwnerDecisionError(
            "owner decisions content digest is invalid"
        )
    output = _normalize_output(
        repository_root=repository_root,
        output_dir=output_dir,
    )
    paths = {
        label: output / filename for label, filename in OUTPUT_FILENAMES.items()
    }
    _atomic_write(
        paths["decisions_json"],
        json.dumps(decisions, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
    )
    _atomic_write(paths["decisions_csv"], _render_csv(decisions))
    return paths


_FORWARD_PORT_OPERATIONS = {
    "retain_current_candidate": "apply_exact_sha_bound_candidate",
    "rewrite_against_canonical": "manual_three_way_reconcile_against_canonical",
    "drop_current_candidate": "omit_candidate_then_regenerate_after_authorization",
    "defer_for_evidence": "defer_without_source_mutation",
}
_FORWARD_PORT_WAVE_ORDER = {
    "W1-independent-governance": 1,
    "W2-dependency-manifests": 2,
    "W3-runtime-contracts": 3,
    "W4-skill-pipeline-contracts": 4,
    "W5-release-governance": 5,
}
_MAS_B3_TESTS = {
    "mas/tests/test_governance_regressions.py",
    "mas/tests/test_incremental_workflow.py",
    "mas/tests/test_playbook_reference_integrity.py",
    "mas/tests/test_skill_graph_decode_errors.py",
    "mas/tests/test_skill_graph_relation_remediation.py",
    "mas/tests/test_skill_graph_relation_review.py",
    "mas/tests/test_skill_graph_release_preflight.py",
    "mas/tests/test_skill_graph_runtime.py",
    "mas/tests/test_skill_graph_shadow_evaluation.py",
}
_SERVICE_B3_TESTS = {
    "paper2skills-services/tests/test_capability_surface_contract.py",
    "paper2skills-services/tests/test_capability_truth.py",
    "paper2skills-services/tests/test_commercial_home_diagnosis_contract.py",
}
_PRIMARY_DEPENDENCY_PATHS: dict[str, tuple[str, ...]] = {
    ".codex/config.toml": (
        "mas/skills/mcp_servers/skill_graph_mcp_stdio.py",
        "paper2skills_common/skill_graph.py",
    ),
    ".github/workflows/build-check.yml": (
        "pyproject.toml",
        "paper2skills-services/requirements-test.txt",
    ),
    ".github/workflows/deploy.yml": (
        "pyproject.toml",
        "paper2skills-services/requirements-test.txt",
    ),
    "Makefile": ("pyproject.toml",),
    "mas/tests/test_darwin_evolution.py": (
        "paper2skills_common/evolution.py",
    ),
    "mas/tests/test_evidence_ledger.py": (
        "paper2skills_common/evidence.py",
        "paper2skills_common/extraction.py",
    ),
    "mas/tests/test_git_provenance_manifest.py": (
        "paper2skills_common/git_provenance_manifest.py",
    ),
    "mas/tests/test_governance_regressions.py": (
        "paper2skills-skills/paper-skills-graph/scripts/skills_graph_analyzer.py",
    ),
    "mas/tests/test_incremental_workflow.py": (
        "paper2skills_common/extraction.py",
        "paper2skills_common/workflow.py",
        "paper2skills-skills/paper-skills-graph/scripts/skills_graph_analyzer.py",
    ),
    "mas/tests/test_playbook_reference_integrity.py": (
        "paper2skills-skills/playbook-generator/scripts/builders/reference_integrity.py",
        "paper2skills-skills/playbook-generator/scripts/check_internal_links.py",
    ),
    "mas/tests/test_skill_graph_decode_errors.py": (
        "paper2skills-skills/paper-skills-graph/scripts/skills_graph_analyzer.py",
    ),
    "mas/tests/test_skill_graph_governance.py": (
        "paper2skills_common/skill_graph.py",
        "paper2skills_common/skill_graph_governance.py",
    ),
    "mas/tests/test_skill_graph_mcp_stdio.py": (
        "mas/skills/mcp_servers/skill_graph_adapter.py",
        "mas/skills/mcp_servers/skill_graph_mcp_stdio.py",
        "paper2skills_common/skill_graph.py",
    ),
    "mas/tests/test_skill_graph_relation_remediation.py": (
        "mas/skills/skill_graph_shadow_evaluation.py",
        "paper2skills_common/skill_graph.py",
        "paper2skills-skills/paper-skills-graph/scripts/build_relation_review_queue.py",
    ),
    "mas/tests/test_skill_graph_relation_review.py": (
        "mas/skills/skill_graph_shadow_evaluation.py",
        "paper2skills_common/skill_graph.py",
        "paper2skills-skills/paper-skills-graph/scripts/build_relation_review_queue.py",
    ),
    "mas/tests/test_skill_graph_release_preflight.py": (
        "paper2skills_common/skill_graph_release_preflight.py",
        "paper2skills-skills/paper-skills-graph/scripts/build_local_release_preflight.py",
    ),
    "mas/tests/test_skill_graph_runtime.py": (
        "paper2skills_common/skill_graph.py",
        "paper2skills-skills/paper-skills-graph/scripts/skills_graph_analyzer.py",
    ),
    "mas/tests/test_skill_graph_shadow_evaluation.py": (
        "mas/skills/skill_graph_shadow_evaluation.py",
        "paper2skills_common/skill_graph.py",
        "paper2skills-skills/paper-skills-graph/scripts/run_shadow_evaluation.py",
    ),
    "mas/tests/test_skill_graph_tool_adapter.py": (
        "mas/skills/mcp_servers/skill_graph_adapter.py",
        "paper2skills_common/skill_graph.py",
    ),
    "paper2skills-code/llm_agent_engineering/verifiable_diagnosis_dag/test_model.py": (
        "paper2skills-code/llm_agent_engineering/verifiable_diagnosis_dag/model.py",
    ),
    "paper2skills-services/config/role_directory.candidate.json": (
        "paper2skills-services/portal_identity_v2.py",
    ),
    "paper2skills-services/deploy/p0_6i_b5_live/portal-compose.override.yml": (
        "paper2skills-services/portal_identity.py",
        "paper2skills-services/portal_identity_v2.py",
    ),
    "paper2skills-services/requirements-test.txt": (
        "paper2skills-services/requirements.txt",
    ),
    "paper2skills-services/tests/test_b4_release_candidate.py": (
        "paper2skills-services/deploy/build_portal_image_candidate.py",
        "paper2skills-services/deploy/p0_6i_b4_stage/run_stage_gate.sh",
    ),
    "paper2skills-services/tests/test_capability_surface_contract.py": (
        "paper2skills-skills/playbook-generator/scripts/build_playbook.py",
    ),
    "paper2skills-services/tests/test_capability_truth.py": (
        "paper2skills-services/app.py",
        "paper2skills-services/feishu_oauth.py",
        "paper2skills-skills/playbook-generator/scripts/config/agents_data.py",
    ),
    "paper2skills-services/tests/test_commercial_home_diagnosis_contract.py": (
        "paper2skills-skills/playbook-generator/scripts/preview_commercial_home.py",
    ),
    "paper2skills-services/tests/test_diagnosis_contract.py": (
        "paper2skills-services/app.py",
    ),
    "paper2skills-services/tests/test_nginx_route_contract.py": (
        "paper2skills-services/deploy/build_skills_conf_candidate.py",
    ),
    "paper2skills-services/tests/test_portal_app_candidate.py": (
        "paper2skills-services/deploy/build_portal_app_candidate.py",
    ),
    "paper2skills-services/tests/test_portal_identity_bridge_contract.py": (
        "paper2skills-services/app.py",
        "paper2skills-services/deploy/build_portal_identity_bridge_candidate.py",
        "paper2skills-services/portal_identity.py",
        "paper2skills-services/portal_identity_issuer.py",
        "paper2skills-services/portal_identity_v2.py",
    ),
    "paper2skills-services/tests/test_portal_identity_contract.py": (
        "paper2skills-services/portal_identity.py",
    ),
    "paper2skills-services/tests/test_portal_identity_http_contract.py": (
        "paper2skills-services/portal_identity.py",
        "paper2skills-services/portal_identity_http.py",
    ),
    "paper2skills-services/tests/test_privacy_contract.py": (
        "paper2skills-services/app.py",
    ),
    "paper2skills-services/tests/test_public_surface_candidate.py": (
        "paper2skills-services/deploy/build_public_surface_candidate.py",
    ),
    "paper2skills-services/tests/test_release_guard_contract.py": (
        ".github/workflows/build-check.yml",
        ".github/workflows/deploy.yml",
        "paper2skills-services/requirements-test.txt",
    ),
    "paper2skills-skills/playbook-generator/scripts/config/agents_data.py": (
        "paper2skills-skills/playbook-generator/scripts/build_playbook.py",
    ),
    "paper2skills-skills/playbook-generator/scripts/config/commercial_claim_evidence.json": (
        "paper2skills-skills/playbook-generator/scripts/build_playbook.py",
    ),
    "paper2skills-skills/playbook-generator/scripts/config/skill_handbook_map.yaml": (
        "paper2skills-skills/playbook-generator/scripts/build_playbook.py",
    ),
    "paper2skills-skills/playbook-generator/scripts/config/skill_ps_override.yaml": (
        "paper2skills-skills/playbook-generator/scripts/build_playbook.py",
    ),
    "pyproject.toml": (
        "paper2skills-services/requirements-test.txt",
    ),
    "uv.lock": ("pyproject.toml",),
}


def _plan_digest(plan: Mapping[str, Any]) -> str:
    payload = {key: value for key, value in plan.items() if key != "content_sha256"}
    return _sha256_json(payload)


def verify_b1_forward_port_plan_hash(plan: Mapping[str, Any]) -> bool:
    expected = plan.get("content_sha256")
    return (
        plan.get("schema_version") == PLAN_SCHEMA_VERSION
        and isinstance(expected, str)
        and expected == _plan_digest(plan)
    )


def _git_sha(value: object, *, label: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{40}", value):
        raise GitProvenanceB1OwnerDecisionError(
            f"{label} must be a lowercase Git SHA-1"
        )
    return value


def _optional_sha256(value: object, *, label: str) -> str | None:
    return None if value is None else _sha256(value, label=label)


def _migration_queue_digest(queue: Mapping[str, Any]) -> str:
    payload = {key: value for key, value in queue.items() if key != "content_sha256"}
    return _sha256_json(payload)


def _validate_migration_queue(
    queue: Mapping[str, Any],
    *,
    expected_content_sha256: str,
    expected_canonical_head: str,
    label: str,
) -> list[dict[str, Any]]:
    source = _mapping(queue, label=label)
    expected_content_sha256 = _sha256(
        expected_content_sha256, label=f"expected {label} content SHA-256"
    )
    if source.get("schema_version") != MIGRATION_QUEUE_SCHEMA_VERSION:
        raise GitProvenanceB1OwnerDecisionError(f"{label} schema mismatch")
    if (
        source.get("content_sha256") != expected_content_sha256
        or _migration_queue_digest(source) != expected_content_sha256
    ):
        raise GitProvenanceB1OwnerDecisionError(f"{label} digest mismatch")
    if source.get("canonical_head") != expected_canonical_head:
        raise GitProvenanceB1OwnerDecisionError(f"{label} canonical HEAD mismatch")
    raw_entries = source.get("entries")
    if not isinstance(raw_entries, list):
        raise GitProvenanceB1OwnerDecisionError(f"{label} entries must be a list")
    entries: list[dict[str, Any]] = []
    seen: set[str] = set()
    counts: Counter[str] = Counter()
    for index, raw in enumerate(raw_entries, start=1):
        entry = _mapping(raw, label=f"{label} entry {index}")
        path = _safe_relative_path(entry.get("path"), label=f"{label} path")
        if path in seen:
            raise GitProvenanceB1OwnerDecisionError(f"{label} has duplicate paths")
        seen.add(path)
        batch = _string(entry.get("batch"), label=f"{label} batch", limit=100)
        normalized = {
            "action": _string(
                entry.get("action"), label=f"{label} action", limit=100
            ),
            "batch": batch,
            "canonical_git_oid": entry.get("canonical_git_oid"),
            "canonical_sha256": _optional_sha256(
                entry.get("canonical_sha256"), label=f"{label} canonical SHA-256"
            ),
            "category": _string(
                entry.get("category"), label=f"{label} category", limit=100
            ),
            "current_sha256": _optional_sha256(
                entry.get("current_sha256"), label=f"{label} current SHA-256"
            ),
            "path": path,
            "reason": _string(
                entry.get("reason"), label=f"{label} reason", limit=200
            ),
            "status": _string(
                entry.get("status"), label=f"{label} status", limit=100
            ),
            "subsystem": _string(
                entry.get("subsystem"), label=f"{label} subsystem", limit=100
            ),
        }
        oid = normalized["canonical_git_oid"]
        if oid is not None:
            normalized["canonical_git_oid"] = _git_sha(
                oid, label=f"{label} canonical Git object"
            )
        entries.append(normalized)
        counts[batch] += 1
    batch_counts = source.get("batch_counts")
    if not isinstance(batch_counts, Mapping) or dict(sorted(counts.items())) != dict(
        sorted(batch_counts.items())
    ):
        raise GitProvenanceB1OwnerDecisionError(f"{label} batch counts mismatch")
    return entries


def _tracked_batches_digest(entries: Sequence[Mapping[str, Any]]) -> str:
    tracked = [
        dict(entry)
        for entry in entries
        if entry.get("batch") in TRACKED_FORWARD_PORT_BATCHES
    ]
    tracked.sort(
        key=lambda entry: (
            str(entry["batch"]),
            str(entry["subsystem"]),
            str(entry["path"]),
        )
    )
    return _sha256_json(tracked)


def _dependency_batches(item: Mapping[str, Any]) -> list[str]:
    path = str(item["path"])
    category = str(item["category"])
    batches: set[str] = set()
    if path.startswith("mas/tests/"):
        batches.add("B2-runtime-foundation")
        if path in _MAS_B3_TESTS:
            batches.add("B3-skill-pipeline")
    elif path.startswith("paper2skills-services/"):
        batches.add("B2-runtime-foundation")
        if path in _SERVICE_B3_TESTS:
            batches.add("B3-skill-pipeline")
    elif path.startswith(("paper2skills-code/", "paper2skills-skills/")):
        batches.add("B3-skill-pipeline")
        if path.endswith("test_skill_graph_runtime_contract.py"):
            batches.add("B2-runtime-foundation")
    elif path in {".codex/config.toml"}:
        batches.add("B2-runtime-foundation")
    elif path.startswith(".github/workflows/") or path in {
        "Makefile",
        "pyproject.toml",
        "uv.lock",
    }:
        batches.update({"B2-runtime-foundation", "B3-skill-pipeline"})
    elif category == "tests":
        batches.add("B2-runtime-foundation")
    return [batch for batch in TRACKED_FORWARD_PORT_BATCHES[1:] if batch in batches]


def _execution_wave(item: Mapping[str, Any], dependency_batches: Sequence[str]) -> str:
    path = str(item["path"])
    if path in {".gitignore", ".graphifyignore"} or (
        item.get("subsystem") == "fixture" and item.get("category") == "configuration"
    ):
        return "W1-independent-governance"
    if path == "uv.lock" or path == "pyproject.toml" or "requirements" in Path(path).name:
        return "W2-dependency-manifests"
    if (
        path.startswith(".github/workflows/")
        or path == ".codex/config.toml"
        or path == "Makefile"
        or path.endswith("portal-compose.override.yml")
    ):
        return "W5-release-governance"
    if "B3-skill-pipeline" in dependency_batches:
        return "W4-skill-pipeline-contracts"
    return "W3-runtime-contracts"


def _verification_commands(item: Mapping[str, Any]) -> list[str]:
    path = str(item["path"])
    if item.get("category") == "tests" and path.endswith(".py"):
        return [f"python -m pytest -o addopts='' -q {path}"]
    if path.endswith("test_prompt_input.md"):
        return [
            "python -m pytest -o addopts='' -q mas/tests/test_incremental_workflow.py"
        ]
    if path.startswith(".github/workflows/"):
        return [
            "python -m pytest -o addopts='' -q paper2skills-services/tests/test_release_guard_contract.py"
        ]
    if path == ".codex/config.toml":
        return [
            "python -m pytest -o addopts='' -q mas/tests/test_skill_graph_mcp_stdio.py"
        ]
    if path in {".gitignore", ".graphifyignore"}:
        return ["git status --short --untracked-files=all"]
    if path == "uv.lock":
        return ["uv lock --check"]
    if path == "pyproject.toml" or "requirements" in Path(path).name:
        return [
            "python -m pytest -o addopts='' -q mas/tests/test_governance_regressions.py paper2skills-services/tests/test_release_guard_contract.py"
        ]
    if path.startswith("paper2skills-services/config/") or path.endswith(
        "portal-compose.override.yml"
    ):
        return [
            "python -m pytest -o addopts='' -q paper2skills-services/tests/test_portal_identity_bridge_contract.py"
        ]
    if path.startswith("paper2skills-skills/playbook-generator/scripts/config/"):
        return [
            "python -m pytest -o addopts='' -q paper2skills-skills/playbook-generator/tests"
        ]
    if path == "Makefile":
        return [
            "python -m pytest -o addopts='' -q mas/tests/test_governance_regressions.py"
        ]
    return ["python -m pytest -o addopts='' -q mas/tests"]


def _conflict_strategy(decision: str) -> str:
    return {
        "retain_current_candidate": (
            "require_exact_current_sha_then_apply_one_path_on_isolated_target"
        ),
        "rewrite_against_canonical": (
            "manual_three_way_reconcile_preserving_canonical_defaults_and_contracts"
        ),
        "drop_current_candidate": (
            "retain_canonical_state_and_regenerate_only_after_manifest_approval"
        ),
        "defer_for_evidence": "make_no_change_until_owner_evidence_closes",
    }[decision]


def _rollback_unit(path: str, decision: str) -> str:
    if decision == "drop_current_candidate":
        return "restore_pre_gate_lockfile_and_remove_unapproved_regeneration"
    if decision == "rewrite_against_canonical":
        return f"restore_canonical_blob:{path}"
    return f"revert_single_path:{path}"


def build_b1_forward_port_plan(
    *,
    owner_decisions: Mapping[str, Any],
    owner_decisions_path: str,
    owner_decisions_file_sha256: str,
    expected_owner_decisions_content_sha256: str,
    frozen_migration_queue: Mapping[str, Any],
    frozen_migration_queue_path: str,
    frozen_migration_queue_file_sha256: str,
    expected_frozen_queue_content_sha256: str,
    current_migration_queue: Mapping[str, Any],
    expected_current_queue_content_sha256: str,
    expected_canonical_head: str,
    expected_item_count: int,
    generated_at: str,
    target_git_context_status: str,
) -> dict[str, Any]:
    """Compile a metadata-only B1 execution plan; never authorize execution."""

    generated_at = _validate_timestamp(generated_at)
    expected_canonical_head = _git_sha(
        expected_canonical_head, label="expected canonical HEAD"
    )
    if target_git_context_status != "not_established":
        raise GitProvenanceB1OwnerDecisionError(
            "target Git context status must be not_established for this gate"
        )
    if expected_item_count <= 0:
        raise GitProvenanceB1OwnerDecisionError("expected item count must be positive")
    owner_decisions_path = _safe_relative_path(
        owner_decisions_path, label="owner decisions path"
    )
    frozen_migration_queue_path = _safe_relative_path(
        frozen_migration_queue_path, label="frozen migration queue path"
    )
    owner_decisions_file_sha256 = _sha256(
        owner_decisions_file_sha256, label="owner decisions file SHA-256"
    )
    frozen_migration_queue_file_sha256 = _sha256(
        frozen_migration_queue_file_sha256,
        label="frozen migration queue file SHA-256",
    )
    expected_owner_decisions_content_sha256 = _sha256(
        expected_owner_decisions_content_sha256,
        label="expected owner decisions content SHA-256",
    )
    expected_frozen_queue_content_sha256 = _sha256(
        expected_frozen_queue_content_sha256,
        label="expected frozen queue content SHA-256",
    )
    expected_current_queue_content_sha256 = _sha256(
        expected_current_queue_content_sha256,
        label="expected current queue content SHA-256",
    )

    decisions_doc = _mapping(owner_decisions, label="owner decisions")
    if (
        not verify_b1_owner_decisions_hash(decisions_doc)
        or decisions_doc.get("content_sha256")
        != expected_owner_decisions_content_sha256
    ):
        raise GitProvenanceB1OwnerDecisionError("owner decisions digest mismatch")
    if decisions_doc.get("batch") != BATCH_NAME:
        raise GitProvenanceB1OwnerDecisionError("owner decisions batch mismatch")
    if decisions_doc.get("overall_status") != "NO_GO_PENDING_B1_FORWARD_PORT_GATE":
        raise GitProvenanceB1OwnerDecisionError("owner decisions status mismatch")
    evidence = _mapping(
        decisions_doc.get("evidence_binding"), label="owner decision evidence"
    )
    if evidence.get("canonical_head") != expected_canonical_head:
        raise GitProvenanceB1OwnerDecisionError(
            "owner decisions canonical HEAD mismatch"
        )
    stats = _mapping(decisions_doc.get("stats"), label="owner decision stats")
    raw_decisions = decisions_doc.get("decisions")
    if (
        not isinstance(raw_decisions, list)
        or len(raw_decisions) != expected_item_count
        or stats.get("owner_decisions_recorded") != expected_item_count
        or stats.get("pending_owner_decisions") != 0
    ):
        raise GitProvenanceB1OwnerDecisionError("owner decision item count mismatch")
    mutation_policy = _mapping(
        decisions_doc.get("mutation_policy"), label="owner mutation policy"
    )
    if any(value is not False for value in mutation_policy.values()):
        raise GitProvenanceB1OwnerDecisionError(
            "owner decisions must not contain performed mutations"
        )

    normalized_decisions: list[dict[str, Any]] = []
    for rank, raw in enumerate(raw_decisions, start=1):
        item = _mapping(raw, label=f"owner decision {rank}")
        if item.get("rank") != rank:
            raise GitProvenanceB1OwnerDecisionError(
                "owner decision ranks must be contiguous"
            )
        decision = item.get("decision")
        if decision not in _FORWARD_PORT_OPERATIONS:
            raise GitProvenanceB1OwnerDecisionError("owner decision is invalid")
        if item.get("execution_authorized") is not False:
            raise GitProvenanceB1OwnerDecisionError(
                "owner decision must not authorize execution"
            )
        normalized_decisions.append(
            {
                "rank": rank,
                "review_id": _string(
                    item.get("review_id"), label="review ID", limit=100
                ),
                "path": _safe_relative_path(
                    item.get("path"), label="owner decision path"
                ),
                "category": _string(
                    item.get("category"), label="owner decision category", limit=100
                ),
                "subsystem": _string(
                    item.get("subsystem"), label="owner decision subsystem", limit=100
                ),
                "source_status": _string(
                    item.get("source_status"),
                    label="owner decision source status",
                    limit=100,
                ),
                "current_sha256": _sha256(
                    item.get("current_sha256"), label="owner current SHA-256"
                ),
                "canonical_sha256": _optional_sha256(
                    item.get("canonical_sha256"),
                    label="owner canonical SHA-256",
                ),
                "decision": decision,
                "owner_route": _string(
                    item.get("owner_route"), label="owner route", limit=100
                ),
            }
        )
    decision_paths = [item["path"] for item in normalized_decisions]
    if len(set(decision_paths)) != expected_item_count:
        raise GitProvenanceB1OwnerDecisionError("duplicate owner decision paths")

    frozen_entries = _validate_migration_queue(
        frozen_migration_queue,
        expected_content_sha256=expected_frozen_queue_content_sha256,
        expected_canonical_head=expected_canonical_head,
        label="frozen queue",
    )
    current_entries = _validate_migration_queue(
        current_migration_queue,
        expected_content_sha256=expected_current_queue_content_sha256,
        expected_canonical_head=expected_canonical_head,
        label="current queue",
    )
    frozen_b1 = {
        entry["path"]: entry
        for entry in frozen_entries
        if entry["batch"] == BATCH_NAME
    }
    if set(frozen_b1) != set(decision_paths):
        raise GitProvenanceB1OwnerDecisionError(
            "frozen B1 decision paths do not reconcile"
        )
    for item in normalized_decisions:
        frozen = frozen_b1[item["path"]]
        if (
            frozen["category"] != item["category"]
            or frozen["subsystem"] != item["subsystem"]
            or frozen["status"] != item["source_status"]
            or frozen["current_sha256"] != item["current_sha256"]
            or frozen["canonical_sha256"] != item["canonical_sha256"]
        ):
            raise GitProvenanceB1OwnerDecisionError(
                f"frozen B1 evidence mismatch: {item['path']}"
            )

    batch_deltas: dict[str, dict[str, Any]] = {}
    delta_items: list[dict[str, str]] = []
    for batch in TRACKED_FORWARD_PORT_BATCHES:
        frozen_map = {
            entry["path"]: entry
            for entry in frozen_entries
            if entry["batch"] == batch
        }
        current_map = {
            entry["path"]: entry
            for entry in current_entries
            if entry["batch"] == batch
        }
        added = sorted(set(current_map) - set(frozen_map))
        removed = sorted(set(frozen_map) - set(current_map))
        changed = sorted(
            path
            for path in set(frozen_map) & set(current_map)
            if frozen_map[path] != current_map[path]
        )
        batch_deltas[batch] = {
            "added_paths": added,
            "changed_paths": changed,
            "current_count": len(current_map),
            "frozen_count": len(frozen_map),
            "removed_paths": removed,
        }
        for change_type, paths in (
            ("added", added),
            ("changed", changed),
            ("removed", removed),
        ):
            delta_items.extend(
                {
                    "batch": batch,
                    "change_type": change_type,
                    "path": path,
                }
                for path in paths
            )

    global_blockers: list[str] = []
    if delta_items:
        global_blockers.append("CURRENT_B1_B2_B3_SOURCE_UNIVERSE_DRIFT")
    global_blockers.extend(
        [
            "TARGET_GIT_CONTEXT_NOT_ESTABLISHED",
            "SELECTIVE_FORWARD_PORT_NOT_AUTHORIZED",
        ]
    )
    planned_items: list[dict[str, Any]] = []
    for item in normalized_decisions:
        dependency_batches = _dependency_batches(item)
        wave = _execution_wave(item, dependency_batches)
        prerequisite_gates = [
            "G0-current-source-universe-delta-reviewed",
            "G1-isolated-git-target-established",
            "G2-selective-forward-port-authorized",
        ]
        item_blockers = list(global_blockers)
        if "B2-runtime-foundation" in dependency_batches:
            prerequisite_gates.append("B2-runtime-foundation-reviewed-and-ported")
            item_blockers.append("B2_RUNTIME_FOUNDATION_NOT_AUTHORIZED")
        if "B3-skill-pipeline" in dependency_batches:
            prerequisite_gates.append("B3-skill-pipeline-reviewed-and-ported")
            item_blockers.append("B3_SKILL_PIPELINE_NOT_AUTHORIZED")
        if item["decision"] == "rewrite_against_canonical":
            prerequisite_gates.append("manual-path-reconciliation-approved")
        if item["decision"] == "drop_current_candidate":
            prerequisite_gates.extend(
                [
                    "dependency-manifests-reconciled",
                    "lock-regeneration-authorized",
                ]
            )
            item_blockers.append("LOCK_REGENERATION_NOT_AUTHORIZED")
        planned_items.append(
            {
                "source_rank": item["rank"],
                "review_id": item["review_id"],
                "path": item["path"],
                "category": item["category"],
                "subsystem": item["subsystem"],
                "source_status": item["source_status"],
                "decision": item["decision"],
                "owner_route": item["owner_route"],
                "execution_operation": _FORWARD_PORT_OPERATIONS[item["decision"]],
                "execution_wave": wave,
                "dependency_batches": dependency_batches,
                "primary_dependency_paths": list(
                    _PRIMARY_DEPENDENCY_PATHS.get(item["path"], ())
                ),
                "prerequisite_gates": prerequisite_gates,
                "conflict_strategy": _conflict_strategy(item["decision"]),
                "rollback_unit": _rollback_unit(
                    item["path"], item["decision"]
                ),
                "verification_commands": _verification_commands(item),
                "blocking_reason_codes": item_blockers,
                "readiness_state": "blocked",
                "execution_authorized": False,
            }
        )
    planned_items.sort(
        key=lambda item: (
            _FORWARD_PORT_WAVE_ORDER[item["execution_wave"]],
            item["source_rank"],
        )
    )
    for plan_rank, item in enumerate(planned_items, start=1):
        item["plan_rank"] = plan_rank

    wave_counts = Counter(item["execution_wave"] for item in planned_items)
    dependency_counts = Counter(
        batch for item in planned_items for batch in item["dependency_batches"]
    )
    overall_status = (
        "NO_GO_PENDING_B1_B2_DELTA_PROVENANCE_GATE"
        if delta_items
        else "NO_GO_PENDING_TARGET_GIT_CONTEXT_AND_EXECUTION_AUTHORIZATION"
    )
    document: dict[str, Any] = {
        "schema_version": PLAN_SCHEMA_VERSION,
        "generated_at": generated_at,
        "result": "PASS_L2_LOCAL_B1_FORWARD_PORT_PLAN_COMPILED",
        "overall_status": overall_status,
        "evidence_grade": "L2-local-planning-readiness",
        "batch": BATCH_NAME,
        "source_binding": {
            "canonical_head": expected_canonical_head,
            "decision_set_id": decisions_doc.get("decision_set_id"),
            "owner_decisions_path": owner_decisions_path,
            "owner_decisions_file_sha256": owner_decisions_file_sha256,
            "owner_decisions_content_sha256": (
                expected_owner_decisions_content_sha256
            ),
            "frozen_migration_queue_path": frozen_migration_queue_path,
            "frozen_migration_queue_file_sha256": (
                frozen_migration_queue_file_sha256
            ),
            "frozen_migration_queue_content_sha256": (
                expected_frozen_queue_content_sha256
            ),
            "current_tracked_batches_sha256": _tracked_batches_digest(
                current_entries
            ),
            "frozen_b1_pathset_sha256": evidence.get("b1_pathset_sha256"),
        },
        "source_universe": {
            "status": "drift_detected" if delta_items else "matches_frozen_batches",
            "tracked_batches": list(TRACKED_FORWARD_PORT_BATCHES),
            "batch_deltas": batch_deltas,
            "delta_items": delta_items,
        },
        "global_blocking_reason_codes": global_blockers,
        "execution_wave_order": list(_FORWARD_PORT_WAVE_ORDER),
        "items": planned_items,
        "stats": {
            "blocked_items": len(planned_items),
            "current_execution_ready_items": 0,
            "planned_items": len(planned_items),
            "source_universe_delta_items": len(delta_items),
        },
        "decision_counts": dict(
            sorted(Counter(item["decision"] for item in planned_items).items())
        ),
        "wave_counts": dict(sorted(wave_counts.items())),
        "dependency_batch_item_counts": dict(sorted(dependency_counts.items())),
        "mutation_policy": {
            "branch_created": False,
            "commit_performed": False,
            "copy_performed": False,
            "dependency_installed": False,
            "drop_performed": False,
            "external_side_effects": False,
            "forward_port_performed": False,
            "host_configuration_mutated": False,
            "lockfile_regenerated": False,
            "migration_performed": False,
            "production_accessed": False,
            "remote_mutated": False,
            "rewrite_performed": False,
            "source_files_mutated": False,
        },
        "next_gate": {
            "name": (
                "B1-B2 delta provenance review and owner decisions"
                if delta_items
                else "isolated Git target establishment"
            ),
            "status": "not_executed_not_authorized",
            "requires_separate_authorization": True,
        },
    }
    document["content_sha256"] = _plan_digest(document)
    return document


def _render_forward_port_todo_csv(plan: Mapping[str, Any]) -> str:
    if not verify_b1_forward_port_plan_hash(plan):
        raise GitProvenanceB1OwnerDecisionError("forward-port plan digest is invalid")
    fields = [
        "plan_rank",
        "source_rank",
        "review_id",
        "path",
        "decision",
        "execution_operation",
        "execution_wave",
        "dependency_batches",
        "primary_dependency_paths",
        "prerequisite_gates",
        "conflict_strategy",
        "rollback_unit",
        "verification_commands",
        "blocking_reason_codes",
        "readiness_state",
        "execution_authorized",
    ]
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    for item in plan["items"]:
        writer.writerow(
            {
                "plan_rank": item["plan_rank"],
                "source_rank": item["source_rank"],
                "review_id": _spreadsheet_safe(item["review_id"]),
                "path": _spreadsheet_safe(item["path"]),
                "decision": item["decision"],
                "execution_operation": item["execution_operation"],
                "execution_wave": item["execution_wave"],
                "dependency_batches": ";".join(item["dependency_batches"]),
                "primary_dependency_paths": ";".join(
                    item["primary_dependency_paths"]
                ),
                "prerequisite_gates": ";".join(item["prerequisite_gates"]),
                "conflict_strategy": item["conflict_strategy"],
                "rollback_unit": _spreadsheet_safe(item["rollback_unit"]),
                "verification_commands": ";".join(
                    item["verification_commands"]
                ),
                "blocking_reason_codes": ";".join(
                    item["blocking_reason_codes"]
                ),
                "readiness_state": item["readiness_state"],
                "execution_authorized": str(item["execution_authorized"]).lower(),
            }
        )
    return buffer.getvalue()


def _render_forward_port_summary(plan: Mapping[str, Any]) -> str:
    if not verify_b1_forward_port_plan_hash(plan):
        raise GitProvenanceB1OwnerDecisionError("forward-port plan digest is invalid")
    stats = plan["stats"]
    lines = [
        "# B1 Selective Forward-Port Readiness Summary",
        "",
        f"- Result: `{plan['result']}`",
        f"- Overall status: `{plan['overall_status']}`",
        f"- Planned items: `{stats['planned_items']}`",
        f"- Current execution-ready items: `{stats['current_execution_ready_items']}`",
        f"- Source-universe delta items: `{stats['source_universe_delta_items']}`",
        f"- Plan content SHA-256: `{plan['content_sha256']}`",
        "",
        "## Source-universe delta",
        "",
    ]
    delta_items = plan["source_universe"]["delta_items"]
    if delta_items:
        lines.extend(
            f"- `{item['batch']}` / `{item['change_type']}` / `{item['path']}`"
            for item in delta_items
        )
    else:
        lines.append("- No B1-B3 delta detected.")
    lines.extend(["", "## Execution waves", ""])
    for wave in plan["execution_wave_order"]:
        lines.append(f"- `{wave}`: `{plan['wave_counts'].get(wave, 0)}` items")
    lines.extend(
        [
            "",
            "## Boundary",
            "",
            "This artifact is planning evidence only. No source copy, rewrite, drop, lock regeneration, Git branch, deployment, Host mutation, remote mutation, or production access was authorized or performed.",
            "",
            f"Next gate: `{plan['next_gate']['name']}` (separate authorization required).",
            "",
        ]
    )
    return "\n".join(lines)


def write_b1_forward_port_plan_artifacts(
    *, plan: Mapping[str, Any], output_dir: Path, repository_root: Path
) -> dict[str, Path]:
    """Write one deterministic, metadata-only B1 readiness artifact set."""

    if not verify_b1_forward_port_plan_hash(plan):
        raise GitProvenanceB1OwnerDecisionError("forward-port plan digest is invalid")
    output = _normalize_output(
        repository_root=repository_root,
        output_dir=output_dir,
    )
    paths = {
        label: output / filename
        for label, filename in PLAN_OUTPUT_FILENAMES.items()
    }
    _atomic_write(
        paths["plan_json"],
        json.dumps(plan, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
    )
    _atomic_write(paths["todo_csv"], _render_forward_port_todo_csv(plan))
    _atomic_write(paths["summary_markdown"], _render_forward_port_summary(plan))
    return paths


def _delta_decisions_digest(decisions: Mapping[str, Any]) -> str:
    payload = {
        key: value for key, value in decisions.items() if key != "content_sha256"
    }
    return _sha256_json(payload)


def verify_b1_b2_delta_owner_decisions_hash(
    decisions: Mapping[str, Any],
) -> bool:
    expected = decisions.get("content_sha256")
    return (
        decisions.get("schema_version") == DELTA_SCHEMA_VERSION
        and isinstance(expected, str)
        and expected == _delta_decisions_digest(decisions)
    )


def _validate_json_binding(
    *,
    repository_root: Path,
    relative_path: str,
    expected_file_sha256: str,
    expected_document: Mapping[str, Any],
    label: str,
) -> str:
    relative = _safe_relative_path(relative_path, label=f"{label} path")
    source = _safe_file(repository_root, relative, label=label)
    rendered = source.read_bytes()
    expected_file_sha256 = _sha256(
        expected_file_sha256, label=f"{label} file SHA-256"
    )
    if _sha256_bytes(rendered) != expected_file_sha256:
        raise GitProvenanceB1OwnerDecisionError(
            f"{label} file SHA-256 mismatch"
        )
    try:
        parsed = json.loads(rendered.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise GitProvenanceB1OwnerDecisionError(
            f"{label} must be strict UTF-8 JSON"
        ) from None
    if parsed != dict(expected_document):
        raise GitProvenanceB1OwnerDecisionError(
            f"{label} rendered document mismatch"
        )
    return relative


def _expected_delta_metadata(path: str) -> dict[str, Any]:
    is_test = path.startswith("mas/tests/")
    owner_contract = "owner_decisions" in Path(path).name
    return {
        "action": "forward_port_candidate",
        "batch": "B1-governance-tests" if is_test else "B2-runtime-foundation",
        "canonical_git_oid": None,
        "canonical_sha256": None,
        "category": "tests" if is_test else "runtime_code",
        "reason": (
            "test_requires_diff_review"
            if is_test
            else "runtime_source_requires_forward_port"
        ),
        "status": "current_only",
        "subsystem": "mas_runtime" if is_test else "common_runtime",
        "dependency_unit": (
            "owner-decision-compiler-contract"
            if owner_contract
            else "review-compiler-contract"
        ),
    }


def _validate_frozen_batch_counts(
    value: Mapping[str, int], entries: Sequence[Mapping[str, Any]]
) -> dict[str, int]:
    if not isinstance(value, Mapping) or set(value) != set(TRACKED_FORWARD_PORT_BATCHES):
        raise GitProvenanceB1OwnerDecisionError(
            "expected frozen batch counts must cover B1-B3 exactly"
        )
    expected: dict[str, int] = {}
    for batch in TRACKED_FORWARD_PORT_BATCHES:
        count = value.get(batch)
        if not isinstance(count, int) or isinstance(count, bool) or count < 0:
            raise GitProvenanceB1OwnerDecisionError(
                "expected frozen batch counts must be non-negative integers"
            )
        expected[batch] = count
    observed = Counter(
        str(entry["batch"])
        for entry in entries
        if entry.get("batch") in TRACKED_FORWARD_PORT_BATCHES
    )
    if expected != {
        batch: observed.get(batch, 0) for batch in TRACKED_FORWARD_PORT_BATCHES
    }:
        raise GitProvenanceB1OwnerDecisionError(
            "frozen tracked batch counts mismatch"
        )
    return expected


def _tracked_delta(
    *,
    frozen_entries: Sequence[Mapping[str, Any]],
    current_entries: Sequence[Mapping[str, Any]],
    expected_frozen_counts: Mapping[str, int],
) -> tuple[dict[str, dict[str, Any]], list[dict[str, str]]]:
    frozen = {
        str(entry["path"]): dict(entry)
        for entry in frozen_entries
        if entry.get("batch") in TRACKED_FORWARD_PORT_BATCHES
    }
    current = {
        str(entry["path"]): dict(entry)
        for entry in current_entries
        if entry.get("batch") in TRACKED_FORWARD_PORT_BATCHES
    }
    added = sorted(set(current) - set(frozen))
    removed = sorted(set(frozen) - set(current))
    changed = sorted(
        path for path in set(frozen) & set(current) if frozen[path] != current[path]
    )
    if added != list(DELTA_PATHS) or removed or changed:
        raise GitProvenanceB1OwnerDecisionError(
            "tracked delta must contain the exact four paths with no removal or change"
        )

    batch_deltas: dict[str, dict[str, Any]] = {}
    delta_items: list[dict[str, str]] = []
    for batch in TRACKED_FORWARD_PORT_BATCHES:
        added_paths = [path for path in added if current[path]["batch"] == batch]
        removed_paths = [path for path in removed if frozen[path]["batch"] == batch]
        changed_paths = [path for path in changed if current[path]["batch"] == batch]
        current_count = sum(1 for entry in current.values() if entry["batch"] == batch)
        frozen_count = expected_frozen_counts[batch]
        batch_deltas[batch] = {
            "added_paths": added_paths,
            "changed_paths": changed_paths,
            "current_count": current_count,
            "frozen_count": frozen_count,
            "removed_paths": removed_paths,
        }
        for path in added_paths:
            delta_items.append(
                {"batch": batch, "change_type": "added", "path": path}
            )
    return batch_deltas, delta_items


def _validate_forward_port_delta_plan(
    *,
    plan: Mapping[str, Any],
    expected_content_sha256: str,
    expected_canonical_head: str,
    batch_deltas: Mapping[str, Any],
    delta_items: Sequence[Mapping[str, str]],
) -> None:
    expected_content_sha256 = _sha256(
        expected_content_sha256,
        label="expected forward-port plan content SHA-256",
    )
    if (
        not verify_b1_forward_port_plan_hash(plan)
        or plan.get("content_sha256") != expected_content_sha256
    ):
        raise GitProvenanceB1OwnerDecisionError("forward-port plan digest mismatch")
    if plan.get("overall_status") != "NO_GO_PENDING_B1_B2_DELTA_PROVENANCE_GATE":
        raise GitProvenanceB1OwnerDecisionError(
            "forward-port plan must be stopped at the delta gate"
        )
    binding = _mapping(plan.get("source_binding"), label="forward-port source binding")
    if binding.get("canonical_head") != expected_canonical_head:
        raise GitProvenanceB1OwnerDecisionError(
            "forward-port plan canonical HEAD mismatch"
        )
    universe = _mapping(plan.get("source_universe"), label="forward-port universe")
    if (
        universe.get("tracked_batches") != list(TRACKED_FORWARD_PORT_BATCHES)
        or universe.get("batch_deltas") != dict(batch_deltas)
        or universe.get("delta_items") != list(delta_items)
    ):
        raise GitProvenanceB1OwnerDecisionError(
            "forward-port plan exact delta mismatch"
        )
    mutation = _mapping(plan.get("mutation_policy"), label="forward-port mutation policy")
    if not mutation or any(value is not False for value in mutation.values()):
        raise GitProvenanceB1OwnerDecisionError(
            "forward-port plan must not authorize mutation"
        )
    next_gate = _mapping(plan.get("next_gate"), label="forward-port next gate")
    if next_gate != {
        "name": "B1-B2 delta provenance review and owner decisions",
        "requires_separate_authorization": True,
        "status": "not_executed_not_authorized",
    }:
        raise GitProvenanceB1OwnerDecisionError(
            "forward-port plan next gate mismatch"
        )


def build_b1_b2_delta_owner_decisions(
    *,
    repository_root: Path,
    frozen_migration_queue: Mapping[str, Any],
    frozen_migration_queue_path: str,
    frozen_migration_queue_file_sha256: str,
    expected_frozen_queue_content_sha256: str,
    current_migration_queue: Mapping[str, Any],
    expected_current_queue_content_sha256: str,
    forward_port_plan: Mapping[str, Any],
    forward_port_plan_path: str,
    forward_port_plan_file_sha256: str,
    expected_forward_port_plan_content_sha256: str,
    expected_canonical_head: str,
    expected_frozen_batch_counts: Mapping[str, int],
    recorded_at: str,
    confirmation_text_sha256: str,
    owner_route: str,
) -> dict[str, Any]:
    """Record the exact four B1/B2 delta decisions without migration."""

    try:
        repository_root = repository_root.resolve(strict=True)
    except OSError:
        raise GitProvenanceB1OwnerDecisionError(
            "repository root is unavailable"
        ) from None
    if not repository_root.is_dir():
        raise GitProvenanceB1OwnerDecisionError(
            "repository root must be a directory"
        )
    recorded_at = _validate_timestamp(recorded_at)
    expected_canonical_head = _git_sha(
        expected_canonical_head, label="expected canonical HEAD"
    )
    confirmation_text_sha256 = _sha256(
        confirmation_text_sha256, label="confirmation text SHA-256"
    )
    if confirmation_text_sha256 != DELTA_CONFIRMATION_TEXT_SHA256:
        raise GitProvenanceB1OwnerDecisionError(
            "confirmation text SHA-256 mismatch"
        )
    if owner_route != OWNER_ROUTE:
        raise GitProvenanceB1OwnerDecisionError("owner route mismatch")

    frozen_entries = _validate_migration_queue(
        frozen_migration_queue,
        expected_content_sha256=expected_frozen_queue_content_sha256,
        expected_canonical_head=expected_canonical_head,
        label="frozen migration queue",
    )
    current_entries = _validate_migration_queue(
        current_migration_queue,
        expected_content_sha256=expected_current_queue_content_sha256,
        expected_canonical_head=expected_canonical_head,
        label="current migration queue",
    )
    frozen_counts = _validate_frozen_batch_counts(
        expected_frozen_batch_counts, frozen_entries
    )
    batch_deltas, delta_items = _tracked_delta(
        frozen_entries=frozen_entries,
        current_entries=current_entries,
        expected_frozen_counts=frozen_counts,
    )
    plan_doc = _mapping(forward_port_plan, label="forward-port plan")
    _validate_forward_port_delta_plan(
        plan=plan_doc,
        expected_content_sha256=expected_forward_port_plan_content_sha256,
        expected_canonical_head=expected_canonical_head,
        batch_deltas=batch_deltas,
        delta_items=delta_items,
    )
    frozen_relative = _validate_json_binding(
        repository_root=repository_root,
        relative_path=frozen_migration_queue_path,
        expected_file_sha256=frozen_migration_queue_file_sha256,
        expected_document=frozen_migration_queue,
        label="frozen migration queue",
    )
    plan_relative = _validate_json_binding(
        repository_root=repository_root,
        relative_path=forward_port_plan_path,
        expected_file_sha256=forward_port_plan_file_sha256,
        expected_document=plan_doc,
        label="forward-port plan",
    )

    current_by_path = {str(entry["path"]): entry for entry in current_entries}
    decisions: list[dict[str, Any]] = []
    for rank, path in enumerate(DELTA_PATHS, start=1):
        entry = current_by_path[path]
        expected_metadata = _expected_delta_metadata(path)
        for key in (
            "action",
            "batch",
            "canonical_git_oid",
            "canonical_sha256",
            "category",
            "reason",
            "status",
            "subsystem",
        ):
            if entry.get(key) != expected_metadata[key]:
                raise GitProvenanceB1OwnerDecisionError(
                    f"delta metadata mismatch: {path}"
                )
        source = _safe_file(repository_root, path, label="delta file")
        content = source.read_bytes()
        observed_sha256 = _sha256_bytes(content)
        if observed_sha256 != entry.get("current_sha256"):
            raise GitProvenanceB1OwnerDecisionError(
                f"delta file SHA-256 mismatch: {path}"
            )
        dependency_unit = str(expected_metadata["dependency_unit"])
        unit_paths = DELTA_DEPENDENCY_UNITS[dependency_unit]
        counterpart = next(unit_path for unit_path in unit_paths if unit_path != path)
        is_test = entry["category"] == "tests"
        risk_signals = [
            "governance_contract_test" if is_test else "governance_evidence_compiler",
            "large_module_surface",
        ]
        if not is_test:
            risk_signals.append("atomic_artifact_writer")
            if path.endswith("git_provenance_b1_review.py"):
                risk_signals.append("git_subprocess_wrapper")
        review_id = "p2s-git-b1-b2-delta-" + _sha256_json(
            {"current_sha256": observed_sha256, "path": path}
        )[:16]
        decisions.append(
            {
                "rank": rank,
                "review_id": review_id,
                "path": path,
                "batch": entry["batch"],
                "category": entry["category"],
                "subsystem": entry["subsystem"],
                "source_status": "current_only",
                "canonical_sha256": None,
                "current_sha256": observed_sha256,
                "current_bytes": len(content),
                "current_lines": len(content.splitlines()),
                "dependency_unit": dependency_unit,
                "counterpart_path": counterpart,
                "risk_signals": risk_signals,
                "review_tier": "medium_review",
                "confirmed_issue_severity": "none",
                "recommendation": "retain_current_candidate",
                "recommendation_reason_codes": [
                    "current_only_governance_pair_is_contract_verified",
                    "retain_as_atomic_pair_for_future_isolated_target",
                ],
                "decision": "retain_current_candidate",
                "owner_route": owner_route,
                "status": "owner_decision_recorded",
                "execution_authorized": False,
            }
        )

    scope = {
        "decision_policy": "accept_exact_review_recommendations",
        "expected_decision_counts": {"retain_current_candidate": 4},
        "expected_paths": list(DELTA_PATHS),
        "forward_port_authorized": False,
        "git_target_authorized": False,
        "migration_authorized": False,
        "output_scope": ["decision_json", "decision_csv", "review_summary"],
        "owner_route": owner_route,
    }
    decision_seed = {
        "confirmation_text_sha256": confirmation_text_sha256,
        "decisions": [
            {
                "current_sha256": item["current_sha256"],
                "decision": item["decision"],
                "path": item["path"],
            }
            for item in decisions
        ],
    }
    mutation_policy = {
        "branch_created": False,
        "commit_performed": False,
        "copy_performed": False,
        "dependency_installed": False,
        "drop_performed": False,
        "external_side_effects": False,
        "forward_port_performed": False,
        "git_metadata_injected": False,
        "host_configuration_mutated": False,
        "lockfile_regenerated": False,
        "migration_performed": False,
        "production_accessed": False,
        "remote_mutated": False,
        "rewrite_performed": False,
        "source_files_mutated": False,
        "worktree_created": False,
    }
    document: dict[str, Any] = {
        "schema_version": DELTA_SCHEMA_VERSION,
        "recorded_at": recorded_at,
        "result": "PASS_L2_LOCAL_B1_B2_DELTA_OWNER_DECISIONS_RECORDED",
        "overall_status": "NO_GO_PENDING_ISOLATED_GIT_TARGET_GATE",
        "evidence_grade": "L2-local-content-free-review-and-owner-decisions",
        "decision_set_id": (
            "p2s-git-b1-b2-delta-decisions-" + _sha256_json(decision_seed)[:16]
        ),
        "authorization": {
            "confirmation_text_sha256": confirmation_text_sha256,
            "authorized_scope": scope,
            "authorized_scope_sha256": _sha256_json(scope),
        },
        "source_binding": {
            "canonical_head": expected_canonical_head,
            "frozen_migration_queue_path": frozen_relative,
            "frozen_migration_queue_file_sha256": _sha256(
                frozen_migration_queue_file_sha256,
                label="frozen migration queue file SHA-256",
            ),
            "frozen_migration_queue_content_sha256": _sha256(
                expected_frozen_queue_content_sha256,
                label="frozen migration queue content SHA-256",
            ),
            "forward_port_plan_path": plan_relative,
            "forward_port_plan_file_sha256": _sha256(
                forward_port_plan_file_sha256,
                label="forward-port plan file SHA-256",
            ),
            "forward_port_plan_content_sha256": _sha256(
                expected_forward_port_plan_content_sha256,
                label="forward-port plan content SHA-256",
            ),
            "frozen_tracked_batches_sha256": _tracked_batches_digest(
                frozen_entries
            ),
            "current_tracked_batches_sha256": _tracked_batches_digest(
                current_entries
            ),
        },
        "source_universe": {
            "status": "exact_four_path_delta_reconciled",
            "tracked_batches": list(TRACKED_FORWARD_PORT_BATCHES),
            "batch_deltas": batch_deltas,
            "delta_items": delta_items,
        },
        "dependency_units": {
            key: list(value) for key, value in DELTA_DEPENDENCY_UNITS.items()
        },
        "decisions": decisions,
        "decision_counts": {"retain_current_candidate": 4},
        "stats": {
            "confirmed_high_issues": 0,
            "delta_items": 4,
            "owner_decisions_recorded": 4,
            "pending_owner_decisions": 0,
        },
        "mutation_policy": mutation_policy,
        "next_gate": {
            "name": "isolated Git target planning/readiness",
            "status": "not_executed_not_authorized",
            "requires_separate_authorization": True,
        },
    }
    document["content_sha256"] = _delta_decisions_digest(document)
    return document


def _render_delta_decisions_csv(decisions: Mapping[str, Any]) -> str:
    if not verify_b1_b2_delta_owner_decisions_hash(decisions):
        raise GitProvenanceB1OwnerDecisionError(
            "delta owner decisions content digest is invalid"
        )
    fields = [
        "rank",
        "review_id",
        "path",
        "batch",
        "category",
        "subsystem",
        "current_sha256",
        "current_bytes",
        "current_lines",
        "dependency_unit",
        "counterpart_path",
        "risk_signals",
        "review_tier",
        "confirmed_issue_severity",
        "recommendation",
        "decision",
        "owner_route",
        "status",
        "execution_authorized",
    ]
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    for item in decisions["decisions"]:
        writer.writerow(
            {
                key: (
                    ";".join(item[key])
                    if key == "risk_signals"
                    else str(item[key]).lower()
                    if key == "execution_authorized"
                    else _spreadsheet_safe(item[key])
                )
                for key in fields
            }
        )
    return buffer.getvalue()


def _render_delta_summary(decisions: Mapping[str, Any]) -> str:
    if not verify_b1_b2_delta_owner_decisions_hash(decisions):
        raise GitProvenanceB1OwnerDecisionError(
            "delta owner decisions content digest is invalid"
        )
    lines = [
        "# B1-B2 Delta Provenance Review and Owner Decisions",
        "",
        f"- Result: `{decisions['result']}`",
        f"- Overall status: `{decisions['overall_status']}`",
        f"- Decision set: `{decisions['decision_set_id']}`",
        "- Exact delta coverage: `4/4`",
        "- Confirmed High issues: `0`",
        "- Pending owner decisions: `0`",
        f"- Content SHA-256: `{decisions['content_sha256']}`",
        "",
        "## Decisions",
        "",
    ]
    lines.extend(
        f"- `{item['path']}` → `{item['decision']}`; future atomic unit `{item['dependency_unit']}`"
        for item in decisions["decisions"]
    )
    lines.extend(
        [
            "",
            "## Boundary",
            "",
            "This L2 local receipt records content-free review and owner decisions only. No Git target, source copy, rewrite, drop, forward-port, dependency change, build, deployment, Host mutation, remote mutation, or production access was authorized or performed.",
            "",
            f"Next gate: `{decisions['next_gate']['name']}` (separate authorization required).",
            "",
        ]
    )
    return "\n".join(lines)


def write_b1_b2_delta_owner_decision_artifacts(
    *, decisions: Mapping[str, Any], output_dir: Path, repository_root: Path
) -> dict[str, Path]:
    """Write deterministic, metadata-only B1/B2 delta decision artifacts."""

    if not verify_b1_b2_delta_owner_decisions_hash(decisions):
        raise GitProvenanceB1OwnerDecisionError(
            "delta owner decisions content digest is invalid"
        )
    output = _normalize_output(
        repository_root=repository_root,
        output_dir=output_dir,
    )
    paths = {
        label: output / filename
        for label, filename in DELTA_OUTPUT_FILENAMES.items()
    }
    _atomic_write(
        paths["decisions_json"],
        json.dumps(decisions, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
    )
    _atomic_write(paths["decisions_csv"], _render_delta_decisions_csv(decisions))
    _atomic_write(paths["summary_markdown"], _render_delta_summary(decisions))
    return paths


def _load_json(path: Path, *, label: str, max_bytes: int = 10_000_000) -> dict[str, Any]:
    try:
        size = path.stat().st_size
        if size <= 0 or size > max_bytes:
            raise GitProvenanceB1OwnerDecisionError(
                f"{label} size is outside the allowed range"
            )
        value = json.loads(path.read_bytes().decode("utf-8"))
    except GitProvenanceB1OwnerDecisionError:
        raise
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        raise GitProvenanceB1OwnerDecisionError(
            f"{label} must be strict UTF-8 JSON"
        ) from None
    return _mapping(value, label=label)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Record exact B1 owner decisions without migration"
    )
    parser.add_argument("--repository-root", required=True)
    parser.add_argument("--review-queue", required=True)
    parser.add_argument("--expected-review-file-sha256", required=True)
    parser.add_argument("--expected-review-content-sha256", required=True)
    parser.add_argument("--expected-item-count", required=True, type=int)
    parser.add_argument("--recorded-at", required=True)
    parser.add_argument("--confirmation-text-sha256", required=True)
    parser.add_argument("--authorized-scope-sha256", required=True)
    parser.add_argument("--owner-route", required=True)
    parser.add_argument("--output-dir", action="append", default=[], required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        repository_root = Path(args.repository_root).resolve(strict=True)
    except OSError:
        raise GitProvenanceB1OwnerDecisionError(
            "repository root is unavailable"
        ) from None
    if not repository_root.is_dir():
        raise GitProvenanceB1OwnerDecisionError(
            "repository root must be a directory"
        )
    source = Path(args.review_queue)
    if not source.is_absolute():
        source = repository_root / source
    try:
        relative_source = source.relative_to(repository_root).as_posix()
    except ValueError:
        raise GitProvenanceB1OwnerDecisionError(
            "review queue must stay inside repository root"
        ) from None
    source = _safe_file(
        repository_root,
        relative_source,
        label="review queue",
    )
    source_bytes = source.read_bytes()
    expected_file_sha256 = _sha256(
        args.expected_review_file_sha256,
        label="expected review file SHA-256",
    )
    if _sha256_bytes(source_bytes) != expected_file_sha256:
        raise GitProvenanceB1OwnerDecisionError(
            "review queue file SHA-256 mismatch"
        )
    review_queue = _load_json(source, label="review queue")
    build_args = {
        "review_queue": review_queue,
        "review_queue_path": relative_source,
        "review_queue_file_sha256": expected_file_sha256,
        "expected_review_content_sha256": args.expected_review_content_sha256,
        "expected_item_count": args.expected_item_count,
        "recorded_at": args.recorded_at,
        "confirmation_text_sha256": args.confirmation_text_sha256,
        "authorized_scope_sha256": args.authorized_scope_sha256,
        "owner_route": args.owner_route,
    }
    decisions = build_b1_owner_decisions(**build_args)
    second = build_b1_owner_decisions(**build_args)
    if decisions != second:
        raise GitProvenanceB1OwnerDecisionError(
            "in-memory owner decisions are not deterministic"
        )
    raw_outputs = [Path(value) for value in args.output_dir]
    if len(raw_outputs) != 2:
        raise GitProvenanceB1OwnerDecisionError(
            "exactly two output directories are required"
        )
    outputs = [
        _normalize_output(repository_root=repository_root, output_dir=path)
        for path in raw_outputs
    ]
    if outputs[0] == outputs[1]:
        raise GitProvenanceB1OwnerDecisionError(
            "output directories must be distinct"
        )
    written = [
        write_b1_owner_decision_artifacts(
            decisions=decisions,
            output_dir=path,
            repository_root=repository_root,
        )
        for path in outputs
    ]
    for label in OUTPUT_FILENAMES:
        if written[0][label].read_bytes() != written[1][label].read_bytes():
            raise GitProvenanceB1OwnerDecisionError(
                f"determinism output mismatch: {OUTPUT_FILENAMES[label]}"
            )
    summary = {
        "decision_counts": decisions["stats"]["decision_counts"],
        "decision_set_id": decisions["decision_set_id"],
        "owner_decisions_recorded": decisions["stats"][
            "owner_decisions_recorded"
        ],
        "overall_status": decisions["overall_status"],
        "pending_owner_decisions": decisions["stats"]["pending_owner_decisions"],
    }
    print(_canonical_json(summary))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except GitProvenanceB1OwnerDecisionError as error:
        print(f"b1_owner_decisions_failed:{error}", file=sys.stderr)
        raise SystemExit(2) from error
