"""Fail-closed local release preflight for the Skill Graph MCP candidate.

The compiler validates exact-bound L2 evidence and emits review-only host
registration artifacts.  It never edits a host configuration, public
capability truth, generated Playbook, or production state.
"""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any

from paper2skills_common.skill_graph import SkillGraphContractError, SkillGraphIndex
from paper2skills_common.skill_graph_governance import verify_owner_review_queue_hash


PREFLIGHT_SCHEMA_VERSION = "paper2skills.skill-graph-local-release-preflight.v1"
REGISTRATION_SCHEMA_VERSION = "paper2skills.skill-graph-local-registration-candidate.v1"
CAPABILITY_DIFF_SCHEMA_VERSION = "paper2skills.capability-truth-diff.v1"
ROUTE_MATRIX_SCHEMA_VERSION = "paper2skills.skill-graph-route-matrix.v1"
ROLLBACK_SCHEMA_VERSION = "paper2skills.skill-graph-local-registration-rollback.v1"
MCP_PROTOCOL_VERSION = "2025-11-25"
TOOL_CONTRACT_VERSION = "paper2skills.skill-graph-tools.v1"
TOOL_ALLOWLIST = [
    "skill_graph_search",
    "skill_graph_neighbors",
    "skill_graph_path",
    "skill_graph_context",
]
REQUIRED_BOUND_INPUTS = {
    "runtime_graph",
    "runtime_audit",
    "candidate_build_report",
    "graph_data",
    "r3_gate_report",
    "shadow_report",
    "owner_queue",
    "capabilities",
    "adapter_source",
    "mcp_server_source",
    "preflight_compiler_source",
    "preflight_cli_source",
    "base_shadow_suite",
    "relation_label_overlay",
    "owner_decisions",
}
OUTPUT_FILENAMES = {
    "registration_candidate": "skill-graph-local-registration-candidate.json",
    "capability_diff": "capability-truth-diff.json",
    "route_matrix": "route-matrix.json",
    "rollback_plan": "rollback-plan.json",
    "preflight_report": "preflight-report.json",
}


class SkillGraphReleasePreflightError(ValueError):
    """Raised when exact pins or a fail-closed preflight contract do not hold."""


def _canonical_json(value: object) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_json(value: object) -> str:
    return _sha256_bytes(_canonical_json(value).encode("utf-8"))


def _with_content_digest(value: Mapping[str, Any]) -> dict[str, Any]:
    document = deepcopy(dict(value))
    document["content_sha256"] = _sha256_json(document)
    return document


def _render_json(value: Mapping[str, Any]) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")


def _validate_generated_at(value: object) -> str:
    if not isinstance(value, str):
        raise SkillGraphReleasePreflightError(
            "generated_at must be an ISO-8601 timestamp with timezone"
        )
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        raise SkillGraphReleasePreflightError(
            "generated_at must be an ISO-8601 timestamp with timezone"
        ) from None
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise SkillGraphReleasePreflightError("generated_at must include a timezone")
    return value


def _require_sha256(value: object, *, label: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise SkillGraphReleasePreflightError(f"{label} must be a lowercase SHA-256")
    return value


def _require_mapping(value: object, *, label: str) -> dict[str, Any]:
    if not isinstance(value, Mapping) or not all(isinstance(key, str) for key in value):
        raise SkillGraphReleasePreflightError(f"{label} must be an object")
    return dict(value)


def _require_int(value: object, *, label: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise SkillGraphReleasePreflightError(f"{label} must be an integer >= {minimum}")
    return value


def _safe_repository_path(root: Path, value: object, *, label: str) -> Path:
    if not isinstance(value, str) or not value or "\\" in value:
        raise SkillGraphReleasePreflightError(f"{label} must be a repository-relative path")
    relative = Path(value)
    if relative.is_absolute() or ".." in relative.parts:
        raise SkillGraphReleasePreflightError(f"{label} must stay inside the repository")
    try:
        resolved = (root / relative).resolve(strict=True)
        resolved.relative_to(root)
    except (FileNotFoundError, OSError, ValueError):
        raise SkillGraphReleasePreflightError(
            f"{label} is unavailable inside the repository"
        ) from None
    if not resolved.is_file():
        raise SkillGraphReleasePreflightError(f"{label} must be a regular file")
    return resolved


def _load_bound_inputs(
    *,
    repository_root: Path,
    bound_inputs: Mapping[str, object],
) -> tuple[dict[str, dict[str, str]], dict[str, bytes]]:
    if set(bound_inputs) != REQUIRED_BOUND_INPUTS:
        missing = sorted(REQUIRED_BOUND_INPUTS - set(bound_inputs))
        extra = sorted(set(bound_inputs) - REQUIRED_BOUND_INPUTS)
        raise SkillGraphReleasePreflightError(
            f"bound input labels mismatch; missing={missing}; extra={extra}"
        )
    normalized: dict[str, dict[str, str]] = {}
    raw_files: dict[str, bytes] = {}
    for label in sorted(REQUIRED_BOUND_INPUTS):
        binding = _require_mapping(bound_inputs[label], label=f"bound input {label}")
        if set(binding) != {"path", "sha256"}:
            raise SkillGraphReleasePreflightError(
                f"bound input {label} fields must be path and sha256"
            )
        path = _safe_repository_path(repository_root, binding.get("path"), label=label)
        expected_hash = _require_sha256(binding.get("sha256"), label=f"{label} sha256")
        try:
            raw = path.read_bytes()
        except OSError:
            raise SkillGraphReleasePreflightError(f"{label} could not be read") from None
        observed_hash = _sha256_bytes(raw)
        if observed_hash != expected_hash:
            raise SkillGraphReleasePreflightError(f"{label} file SHA-256 mismatch")
        normalized[label] = {
            "path": str(path.relative_to(repository_root)),
            "sha256": expected_hash,
        }
        raw_files[label] = raw
    return normalized, raw_files


def _load_json_object(raw: bytes, *, label: str) -> dict[str, Any]:
    try:
        value = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise SkillGraphReleasePreflightError(
            f"{label} must be strict UTF-8 JSON"
        ) from None
    return _require_mapping(value, label=label)


def _verify_shadow_functional_digest(report: Mapping[str, Any]) -> None:
    metrics = _require_mapping(report.get("metrics"), label="shadow metrics")
    latency = _require_mapping(metrics.get("latency"), label="shadow latency")
    by_tool = _require_mapping(latency.get("by_tool"), label="shadow latency by_tool")
    latency_pass: dict[str, bool] = {}
    for tool_name, raw_values in sorted(by_tool.items()):
        values = _require_mapping(raw_values, label=f"shadow latency {tool_name}")
        if not isinstance(values.get("passed"), bool):
            raise SkillGraphReleasePreflightError(
                f"shadow latency {tool_name} passed must be boolean"
            )
        latency_pass[tool_name] = values["passed"]
    if set(latency_pass) != set(TOOL_ALLOWLIST):
        raise SkillGraphReleasePreflightError("shadow latency tools do not match allowlist")
    gate = _require_mapping(report.get("gate"), label="shadow gate")
    failed_metrics = gate.get("failed_metrics")
    if not isinstance(failed_metrics, list) or not all(
        isinstance(item, str) for item in failed_metrics
    ):
        raise SkillGraphReleasePreflightError(
            "shadow failed_metrics must be a string list"
        )
    functional_payload = {
        "suite_content_sha256": report.get("suite_content_sha256"),
        "graph_build_id": report.get("graph_build_id"),
        "case_results": report.get("case_results"),
        "non_latency_metrics": {
            key: value for key, value in metrics.items() if key != "latency"
        },
        "latency_pass": latency_pass,
        "failed_metrics": failed_metrics,
    }
    digest = _sha256_json(functional_payload)
    if report.get("functional_digest_sha256") != digest:
        raise SkillGraphReleasePreflightError("shadow functional digest mismatch")
    if report.get("evaluation_id") != f"p2s-sge-{digest[:16]}":
        raise SkillGraphReleasePreflightError("shadow evaluation_id mismatch")


def _verify_runtime_candidate(
    *,
    documents: Mapping[str, dict[str, Any]],
    bindings: Mapping[str, dict[str, str]],
    expected_graph_build_id: str,
    expected_graph_content_sha256: str,
) -> tuple[SkillGraphIndex, dict[str, int]]:
    runtime = documents["runtime_graph"]
    try:
        index = SkillGraphIndex(runtime)
    except (SkillGraphContractError, KeyError, TypeError, ValueError) as error:
        raise SkillGraphReleasePreflightError(f"runtime graph invalid: {error}") from error
    if index.graph_build_id != expected_graph_build_id:
        raise SkillGraphReleasePreflightError("runtime graph build pin mismatch")
    if runtime.get("content_sha256") != expected_graph_content_sha256:
        raise SkillGraphReleasePreflightError("runtime graph content pin mismatch")

    nodes = runtime.get("nodes")
    edges = runtime.get("edges")
    if not isinstance(nodes, list) or not isinstance(edges, list):
        raise SkillGraphReleasePreflightError("runtime graph nodes and edges must be lists")
    node_count = len(nodes)
    edge_count = len(edges)

    audit = documents["runtime_audit"]
    if audit.get("schema_version") != "paper2skills.skill-graph-runtime-audit.v1":
        raise SkillGraphReleasePreflightError("runtime audit schema_version mismatch")
    if audit.get("graph_build_id") != index.graph_build_id:
        raise SkillGraphReleasePreflightError("runtime audit graph build mismatch")
    if audit.get("result") != "pass_with_quarantine":
        raise SkillGraphReleasePreflightError(
            "runtime audit must remain pass_with_quarantine for this candidate"
        )
    quality = _require_mapping(audit.get("quality"), label="runtime audit quality")
    quality_values = {
        key: _require_int(quality.get(key), label=f"runtime audit {key}")
        for key in (
            "input_edge_rows",
            "exposed_edge_count",
            "duplicate_edge_rows",
            "self_loop_rows",
            "dangling_edge_rows",
            "unknown_relation_rows",
        )
    }
    if quality_values["unknown_relation_rows"] != 0:
        raise SkillGraphReleasePreflightError("unknown relation rows must be zero")
    if quality_values["exposed_edge_count"] != edge_count:
        raise SkillGraphReleasePreflightError("audit exposed edges do not match runtime graph")
    accounted_rows = sum(
        quality_values[key]
        for key in (
            "exposed_edge_count",
            "duplicate_edge_rows",
            "self_loop_rows",
            "dangling_edge_rows",
        )
    )
    if accounted_rows != quality_values["input_edge_rows"]:
        raise SkillGraphReleasePreflightError("runtime audit row accounting mismatch")
    quarantined = audit.get("quarantined_edges")
    if not isinstance(quarantined, list) or len(quarantined) != (
        quality_values["self_loop_rows"] + quality_values["dangling_edge_rows"]
    ):
        raise SkillGraphReleasePreflightError("runtime audit quarantine count mismatch")
    source_diagnostics = _require_mapping(
        audit.get("source_diagnostics"), label="runtime audit source diagnostics"
    )
    if source_diagnostics.get("canonical_skill_files") != node_count:
        raise SkillGraphReleasePreflightError("runtime audit node accounting mismatch")

    build_report = documents["candidate_build_report"]
    graph_summary = _require_mapping(
        build_report.get("skill_graph_runtime"), label="candidate build graph summary"
    )
    if graph_summary != {
        "schema_version": runtime.get("schema_version"),
        "graph_build_id": index.graph_build_id,
        "nodes": node_count,
        "edges": edge_count,
        "audit_result": audit.get("result"),
        "quality": quality_values,
    }:
        raise SkillGraphReleasePreflightError("candidate build graph summary mismatch")
    graph_data = documents["graph_data"]
    if not isinstance(graph_data.get("nodes"), list) or len(graph_data["nodes"]) != node_count:
        raise SkillGraphReleasePreflightError("graph-data node count mismatch")
    if not isinstance(graph_data.get("links"), list) or len(graph_data["links"]) != build_report.get("edges"):
        raise SkillGraphReleasePreflightError("graph-data link count mismatch")

    r3 = documents["r3_gate_report"]
    if r3.get("schema_version") != "paper2skills.skill-graph-shadow-r3-gate.v1":
        raise SkillGraphReleasePreflightError("R3 gate report schema_version mismatch")
    if r3.get("result") != "PASS_L2_LOCAL_SHADOW":
        raise SkillGraphReleasePreflightError("R3 gate is not PASS_L2_LOCAL_SHADOW")
    candidate = _require_mapping(r3.get("candidate_graph"), label="R3 candidate graph")
    if candidate.get("graph_build_id") != index.graph_build_id or candidate.get(
        "graph_content_sha256"
    ) != runtime.get("content_sha256"):
        raise SkillGraphReleasePreflightError("R3 candidate graph binding mismatch")
    r3_quality = {
        key: value
        for key, value in quality_values.items()
        if key != "exposed_edge_count"
    }
    r3_quality["quarantined_edge_rows"] = len(quarantined)
    if (
        candidate.get("audit_result") != audit.get("result")
        or candidate.get("quality") != r3_quality
        or candidate.get("runtime_exposed_edges") != quality_values["exposed_edge_count"]
    ):
        raise SkillGraphReleasePreflightError("R3 candidate audit binding mismatch")
    determinism = _require_mapping(
        candidate.get("determinism"), label="R3 candidate determinism"
    )
    expected_determinism = {
        "build_report_file_sha256": bindings["candidate_build_report"]["sha256"],
        "runtime_file_sha256": bindings["runtime_graph"]["sha256"],
        "runtime_audit_file_sha256": bindings["runtime_audit"]["sha256"],
        "graph_data_file_sha256": bindings["graph_data"]["sha256"],
    }
    if any(determinism.get(key) != value for key, value in expected_determinism.items()):
        raise SkillGraphReleasePreflightError("R3 deterministic asset hashes mismatch")
    if determinism.get("fresh_runs") != 2 or determinism.get(
        "four_bound_files_byte_equal"
    ) is not True:
        raise SkillGraphReleasePreflightError("R3 deterministic build evidence is incomplete")
    return index, quality_values


def _verify_shadow_and_governance(
    *,
    repository_root: Path,
    documents: Mapping[str, dict[str, Any]],
    bindings: Mapping[str, dict[str, str]],
    graph_build_id: str,
    graph_content_sha256: str,
    quality: Mapping[str, int],
) -> tuple[int, str]:
    from mas.skills.skill_graph_shadow_evaluation import (
        ShadowEvaluationContractError,
        load_shadow_suite_with_relation_overlay,
    )

    try:
        _effective_suite, overlay_binding = load_shadow_suite_with_relation_overlay(
            repository_root / bindings["base_shadow_suite"]["path"],
            repository_root / bindings["relation_label_overlay"]["path"],
            repository_root / bindings["owner_decisions"]["path"],
        )
    except ShadowEvaluationContractError as error:
        raise SkillGraphReleasePreflightError(
            f"shadow suite overlay binding invalid: {error}"
        ) from error

    report = documents["shadow_report"]
    if report.get("schema_version") != "paper2skills.skill-graph-shadow-evaluation.v1":
        raise SkillGraphReleasePreflightError("shadow report schema_version mismatch")
    if report.get("graph_build_id") != graph_build_id or report.get(
        "graph_content_sha256"
    ) != graph_content_sha256:
        raise SkillGraphReleasePreflightError("shadow report graph binding mismatch")
    if report.get("relation_label_overlay_binding") != overlay_binding:
        raise SkillGraphReleasePreflightError("shadow report overlay binding mismatch")
    if report.get("suite_content_sha256") != overlay_binding.get(
        "effective_suite_content_sha256"
    ):
        raise SkillGraphReleasePreflightError("shadow report suite binding mismatch")
    gate = _require_mapping(report.get("gate"), label="shadow gate")
    checks = gate.get("checks")
    if (
        gate.get("status") != "PASS_L2_LOCAL_SHADOW"
        or gate.get("failed_metrics") != []
        or not isinstance(checks, list)
        or not checks
        or any(not isinstance(item, Mapping) or item.get("passed") is not True for item in checks)
    ):
        raise SkillGraphReleasePreflightError("shadow report gate checks are not all passing")
    if report.get("evidence_grade") != "L2-fixture-or-dry-run":
        raise SkillGraphReleasePreflightError("shadow report evidence grade mismatch")
    for key, expected in (
        ("external_side_effects", False),
        ("promotion_authorized", False),
        ("candidate_skills_enabled", False),
        ("production_unchanged", True),
    ):
        if report.get(key) is not expected:
            raise SkillGraphReleasePreflightError(f"shadow report boundary {key} mismatch")
    provenance = _require_mapping(
        report.get("dataset_provenance"), label="shadow dataset provenance"
    )
    if provenance.get("customer_data_used") is not False or provenance.get(
        "customer_logs_used"
    ) is not False:
        raise SkillGraphReleasePreflightError("customer evidence is outside this gate")
    _verify_shadow_functional_digest(report)

    r3 = documents["r3_gate_report"]
    frozen = _require_mapping(r3.get("frozen_inputs"), label="R3 frozen inputs")
    expected_frozen = {
        "base_suite_file_sha256": bindings["base_shadow_suite"]["sha256"],
        "effective_suite_content_sha256": overlay_binding["effective_suite_content_sha256"],
        "relation_label_overlay_file_sha256": bindings["relation_label_overlay"]["sha256"],
        "relation_label_overlay_content_sha256": overlay_binding["overlay_content_sha256"],
        "owner_decisions_file_sha256": bindings["owner_decisions"]["sha256"],
        "owner_decision_set_id": overlay_binding["owner_decision_set_id"],
    }
    if any(frozen.get(key) != value for key, value in expected_frozen.items()):
        raise SkillGraphReleasePreflightError("R3 frozen input hashes mismatch")
    evaluation = _require_mapping(r3.get("evaluation"), label="R3 evaluation")
    if (
        evaluation.get("report_file_sha256") != bindings["shadow_report"]["sha256"]
        or evaluation.get("gate_status") != gate.get("status")
        or evaluation.get("functional_digest_sha256")
        != report.get("functional_digest_sha256")
        or evaluation.get("checks_failed") != 0
    ):
        raise SkillGraphReleasePreflightError("R3 evaluation binding mismatch")
    protected_state = _require_mapping(
        r3.get("protected_state"), label="R3 protected state"
    )
    if protected_state.get("capabilities_sha256") != bindings["capabilities"]["sha256"]:
        raise SkillGraphReleasePreflightError("R3 capability truth binding mismatch")
    boundaries = _require_mapping(r3.get("boundaries"), label="R3 boundaries")
    for key, expected in (
        ("current_playbook_mutated", False),
        ("capability_truth_mutated", False),
        ("deployment_performed", False),
        ("production_accessed", False),
        ("external_side_effects", False),
        ("promotion_authorized", False),
        ("candidate_skills_enabled", False),
        ("production_unchanged", True),
    ):
        if boundaries.get(key) is not expected:
            raise SkillGraphReleasePreflightError(f"R3 boundary {key} mismatch")

    queue = documents["owner_queue"]
    if not verify_owner_review_queue_hash(queue):
        raise SkillGraphReleasePreflightError("owner review queue content hash mismatch")
    if queue.get("graph_build_id") != graph_build_id:
        raise SkillGraphReleasePreflightError("owner review queue graph build mismatch")
    if queue.get("result") != "owner_review_required" or queue.get(
        "evidence_grade"
    ) != "L2-fixture-or-dry-run":
        raise SkillGraphReleasePreflightError("owner review queue gate state mismatch")
    mutation_policy = _require_mapping(
        queue.get("mutation_policy"), label="owner review mutation policy"
    )
    if mutation_policy != {
        "auto_mutation_allowed": False,
        "mutation_performed": False,
        "required_gate": "explicit_owner_decision_per_item",
    }:
        raise SkillGraphReleasePreflightError("owner review mutation policy mismatch")
    items = queue.get("items")
    if not isinstance(items, list) or not items:
        raise SkillGraphReleasePreflightError("owner review queue must contain items")
    review_ids: set[str] = set()
    for expected_rank, raw_item in enumerate(items, start=1):
        item = _require_mapping(raw_item, label="owner review item")
        review_id = item.get("review_id")
        evidence = _require_mapping(item.get("evidence"), label="owner item evidence")
        if (
            item.get("rank") != expected_rank
            or not isinstance(review_id, str)
            or review_id in review_ids
            or item.get("status") != "pending_owner_review"
            or item.get("auto_mutation_allowed") is not False
            or evidence.get("graph_build_id") != graph_build_id
        ):
            raise SkillGraphReleasePreflightError("owner review item contract mismatch")
        review_ids.add(review_id)
    stats = _require_mapping(queue.get("stats"), label="owner review stats")
    if stats.get("review_items") != len(items):
        raise SkillGraphReleasePreflightError("owner review item count mismatch")
    for queue_key, quality_key in (
        ("input_edge_rows", "input_edge_rows"),
        ("exposed_edge_count", "exposed_edge_count"),
        ("duplicate_edge_rows", "duplicate_edge_rows"),
        ("self_loop_rows", "self_loop_rows"),
        ("dangling_edge_rows", "dangling_edge_rows"),
    ):
        if stats.get(queue_key) != quality[quality_key]:
            raise SkillGraphReleasePreflightError("owner review queue audit binding mismatch")
    return len(items), str(queue.get("content_sha256"))


def _verify_capabilities(capabilities: Mapping[str, Any]) -> None:
    if capabilities.get("default_role") != "visitor":
        raise SkillGraphReleasePreflightError("capability truth default role mismatch")
    entries = _require_mapping(capabilities.get("capabilities"), label="capabilities")
    known_statuses = {"available", "pilot_only", "unavailable"}
    for name, raw_entry in entries.items():
        entry = _require_mapping(raw_entry, label=f"capability {name}")
        if entry.get("status") not in known_statuses:
            raise SkillGraphReleasePreflightError(f"capability {name} status is unknown")
    for name in ("chat_analysis", "agent_analysis", "mas_execution"):
        entry = _require_mapping(entries.get(name), label=f"capability {name}")
        if entry.get("status") != "unavailable" or entry.get("allowed_roles") != []:
            raise SkillGraphReleasePreflightError(
                f"capability {name} must remain unavailable for local-only preflight"
            )


def _build_documents(
    *,
    generated_at: str,
    bindings: Mapping[str, dict[str, str]],
    graph_build_id: str,
    graph_content_sha256: str,
    node_count: int,
    edge_count: int,
    quality: Mapping[str, int],
    pending_owner_reviews: int,
    owner_queue_content_sha256: str,
    shadow_report: Mapping[str, Any],
) -> dict[str, dict[str, Any]]:
    seed = {
        "graph_build_id": graph_build_id,
        "graph_content_sha256": graph_content_sha256,
        "bound_input_sha256": {
            key: value["sha256"] for key, value in sorted(bindings.items())
        },
    }
    candidate_id = f"p2s-sg-local-{_sha256_json(seed)[:16]}"
    runtime_path = Path(bindings["runtime_graph"]["path"])
    asset_root = str(runtime_path.parent)
    graph_relative_path = runtime_path.name

    registration = _with_content_digest(
        {
            "schema_version": REGISTRATION_SCHEMA_VERSION,
            "generated_at": generated_at,
            "candidate_id": candidate_id,
            "scope": "local_agent_host_stdio_only",
            "state": "review_only",
            "activation": {
                "activation_allowed": False,
                "registration_performed": False,
                "required_next_gate": "P0-8E-A-local-host-activation",
            },
            "server": {
                "name": "paper2skills-skill-graph",
                "version": "1.0.0",
                "transport": "stdio",
                "protocol_version": MCP_PROTOCOL_VERSION,
                "command": "python3",
                "cwd": "${P2S_REPOSITORY_ROOT}",
                "args": [
                    "-m",
                    "mas.skills.mcp_servers.skill_graph_mcp_stdio",
                    "--capability-mode",
                    "local_readonly",
                    "--asset-root",
                    asset_root,
                    "--graph",
                    graph_relative_path,
                    "--expected-graph-build-id",
                    graph_build_id,
                    "--max-calls",
                    "50",
                    "--timeout-ms",
                    "1000",
                ],
                "environment": {
                    "PYTHONPATH": "${P2S_REPOSITORY_ROOT}",
                    "PYTHONUNBUFFERED": "1",
                },
                "environment_allowlist": [
                    "PATH",
                    "LANG",
                    "PYTHONPATH",
                    "PYTHONUNBUFFERED",
                ],
                "inherit_host_environment": False,
                "host_target": None,
                "requires_target_specific_rendering": True,
            },
            "tool_contract_version": TOOL_CONTRACT_VERSION,
            "tool_allowlist": TOOL_ALLOWLIST,
            "pins": {
                "graph_build_id": graph_build_id,
                "graph_content_sha256": graph_content_sha256,
                "bound_inputs": deepcopy(dict(bindings)),
            },
            "quality_risk": {
                "audit_result": "pass_with_quarantine",
                "quality": dict(quality),
                "pending_owner_review_count": pending_owner_reviews,
                "owner_queue_content_sha256": owner_queue_content_sha256,
                "risk_acceptance_required": True,
                "public_or_production_publish_allowed": False,
            },
        }
    )
    capability_diff = _with_content_digest(
        {
            "schema_version": CAPABILITY_DIFF_SCHEMA_VERSION,
            "generated_at": generated_at,
            "candidate_id": candidate_id,
            "scope": "local_agent_host_registration_only",
            "current_truth": deepcopy(bindings["capabilities"]),
            "public_capability_truth_change_required": False,
            "operations": [],
            "unchanged_fail_closed_capabilities": {
                "chat_analysis": "unavailable",
                "agent_analysis": "unavailable",
                "mas_execution": "unavailable",
            },
            "reason": (
                "A local stdio host registration does not expose an HTTP, Web, MAS, "
                "model, message, or production capability."
            ),
            "future_public_activation_required_gate": "P0-8E-B-public-service-release",
        }
    )
    route_matrix = _with_content_digest(
        {
            "schema_version": ROUTE_MATRIX_SCHEMA_VERSION,
            "generated_at": generated_at,
            "candidate_id": candidate_id,
            "routes": [
                {
                    "surface": "python_internal_adapter",
                    "current_evidence": "implemented_and_locally_tested",
                    "preflight_action": "none",
                    "post_preflight_state": "unchanged",
                },
                {
                    "surface": "stdio_mcp_server",
                    "current_evidence": "implemented_and_locally_tested",
                    "preflight_action": "emit_review_only_registration_candidate",
                    "post_preflight_state": "not_registered_by_this_gate",
                },
                {
                    "surface": "agent_host",
                    "current_evidence": "external_host_state_not_inspected",
                    "preflight_action": "host_target_not_selected",
                    "post_preflight_state": "activation_blocked",
                },
                {
                    "surface": "web_agent_api",
                    "current_evidence": "agent_analysis_unavailable",
                    "preflight_action": "none",
                    "post_preflight_state": "unavailable",
                },
                {
                    "surface": "mas_api",
                    "current_evidence": "mas_execution_unavailable",
                    "preflight_action": "none",
                    "post_preflight_state": "unavailable",
                },
                {
                    "surface": "production",
                    "current_evidence": "not_accessed_by_this_gate",
                    "preflight_action": "none",
                    "post_preflight_state": "unchanged",
                },
            ],
            "interpretation": (
                "Repository-local implementation evidence does not prove registration "
                "in any external Agent host."
            ),
        }
    )
    rollback = _with_content_digest(
        {
            "schema_version": ROLLBACK_SCHEMA_VERSION,
            "generated_at": generated_at,
            "candidate_id": candidate_id,
            "current_gate": {
                "mutation_performed": False,
                "rollback_required": False,
                "recoverable_action": "discard_unregistered_review_artifacts",
            },
            "future_activation_template": {
                "prerequisites": [
                    "select one local Agent host",
                    "capture a redacted exact pre-activation host config hash",
                    "accept pass_with_quarantine and pending owner-review risk",
                    "render and validate a host-specific config without secrets",
                ],
                "rollback_steps": [
                    "remove only the exact Skill Graph registration entry created by the activation gate",
                    "restore the exact pre-activation host config backup",
                    "start a fresh host session and verify the four Skill Graph tools are absent",
                    "recheck public capability truth SHA-256 remains unchanged",
                ],
                "automatic_rollback_performed": False,
                "destructive_commands_included": False,
            },
        }
    )
    documents = {
        "registration_candidate": registration,
        "capability_diff": capability_diff,
        "route_matrix": route_matrix,
        "rollback_plan": rollback,
    }
    artifact_hashes = {
        key: {
            "filename": OUTPUT_FILENAMES[key],
            "sha256": _sha256_bytes(_render_json(value)),
        }
        for key, value in documents.items()
    }
    report = _with_content_digest(
        {
            "schema_version": PREFLIGHT_SCHEMA_VERSION,
            "generated_at": generated_at,
            "gate": "P0-8E-local-release-preflight",
            "result": "PASS_L2_LOCAL_RELEASE_PREFLIGHT_ONLY",
            "evidence_grade": "L2-local-preflight",
            "promotion_status": (
                "BLOCKED_PENDING_EXPLICIT_LOCAL_HOST_ACTIVATION_AND_RISK_ACCEPTANCE"
            ),
            "candidate_id": candidate_id,
            "candidate": {
                "graph_build_id": graph_build_id,
                "graph_content_sha256": graph_content_sha256,
                "nodes": node_count,
                "runtime_edges": edge_count,
                "audit_result": "pass_with_quarantine",
                "pending_owner_reviews": pending_owner_reviews,
                "shadow_gate": shadow_report.get("gate", {}).get("status"),
                "shadow_functional_digest_sha256": shadow_report.get(
                    "functional_digest_sha256"
                ),
            },
            "checks": [
                "all bound input file hashes match",
                "runtime schema, content digest, and build pin match",
                "runtime audit accounting and candidate build summary match",
                "R3 frozen inputs, report digest, and L2 boundaries match",
                "candidate owner queue is exact-bound and mutation-disabled",
                "public capability truth remains fail-closed for Agent and MAS",
                "registration candidate is local stdio, exact-tool allowlisted, and inactive",
            ],
            "artifacts": artifact_hashes,
            "boundaries": {
                "registration_performed": False,
                "host_config_mutated": False,
                "capability_truth_mutated": False,
                "current_playbook_mutated": False,
                "deployment_performed": False,
                "production_accessed": False,
                "customer_data_used": False,
                "secrets_read": False,
                "external_side_effects": False,
                "production_unchanged": True,
            },
            "remaining_blockers": [
                "local Agent host and config format are not selected",
                "explicit local-host activation authorization is absent",
                "pass_with_quarantine risk acceptance is absent",
                "3174 broad owner-review items remain pending",
                "MCP protocol compatibility beyond 2025-11-25 is unverified",
                "public Web, MAS, model, and production release remain separate gates",
            ],
        }
    )
    documents["preflight_report"] = report
    return documents


def _validate_output_directory(repository_root: Path, output_dir: Path) -> Path:
    try:
        output = output_dir.resolve()
        output.relative_to(repository_root)
    except (OSError, ValueError):
        raise SkillGraphReleasePreflightError(
            "output directory must stay inside repository root"
        ) from None
    playbook = (repository_root / "playbook").resolve()
    if output == playbook or output.is_relative_to(playbook):
        raise SkillGraphReleasePreflightError(
            "preflight artifacts must not be written into generated playbook"
        )
    if output.exists() and any(output.iterdir()):
        raise SkillGraphReleasePreflightError("output directory must be empty")
    return output


def _atomic_write(path: Path, content: bytes) -> None:
    descriptor, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(content)
        os.replace(temp_name, path)
    except BaseException:
        try:
            os.unlink(temp_name)
        except FileNotFoundError:
            pass
        raise


def build_local_release_preflight(
    *,
    repository_root: str | Path,
    output_dir: str | Path,
    generated_at: str,
    expected_graph_build_id: str,
    expected_graph_content_sha256: str,
    bound_inputs: Mapping[str, object],
) -> dict[str, dict[str, Any]]:
    """Validate one exact local candidate and emit inactive review artifacts."""

    generated_at = _validate_generated_at(generated_at)
    graph_content_sha256 = _require_sha256(
        expected_graph_content_sha256,
        label="expected graph content sha256",
    )
    if (
        not isinstance(expected_graph_build_id, str)
        or not expected_graph_build_id.startswith("p2s-sg-")
        or len(expected_graph_build_id) > 80
    ):
        raise SkillGraphReleasePreflightError("expected graph build id is invalid")
    try:
        root = Path(repository_root).resolve(strict=True)
    except (FileNotFoundError, OSError):
        raise SkillGraphReleasePreflightError("repository root is unavailable") from None
    if not root.is_dir():
        raise SkillGraphReleasePreflightError("repository root must be a directory")
    requested_output = Path(output_dir)
    if not requested_output.is_absolute():
        requested_output = root / requested_output
    output = _validate_output_directory(root, requested_output)
    bindings, raw_files = _load_bound_inputs(
        repository_root=root,
        bound_inputs=bound_inputs,
    )
    json_labels = REQUIRED_BOUND_INPUTS - {
        "adapter_source",
        "mcp_server_source",
        "preflight_compiler_source",
        "preflight_cli_source",
    }
    source_documents = {
        label: _load_json_object(raw_files[label], label=label)
        for label in json_labels
    }
    index, quality = _verify_runtime_candidate(
        documents=source_documents,
        bindings=bindings,
        expected_graph_build_id=expected_graph_build_id,
        expected_graph_content_sha256=graph_content_sha256,
    )
    pending_reviews, owner_queue_digest = _verify_shadow_and_governance(
        repository_root=root,
        documents=source_documents,
        bindings=bindings,
        graph_build_id=index.graph_build_id,
        graph_content_sha256=graph_content_sha256,
        quality=quality,
    )
    _verify_capabilities(source_documents["capabilities"])
    runtime = source_documents["runtime_graph"]
    documents = _build_documents(
        generated_at=generated_at,
        bindings=bindings,
        graph_build_id=index.graph_build_id,
        graph_content_sha256=graph_content_sha256,
        node_count=len(runtime["nodes"]),
        edge_count=len(runtime["edges"]),
        quality=quality,
        pending_owner_reviews=pending_reviews,
        owner_queue_content_sha256=owner_queue_digest,
        shadow_report=source_documents["shadow_report"],
    )
    output.mkdir(parents=True, exist_ok=True)
    for key, filename in OUTPUT_FILENAMES.items():
        _atomic_write(output / filename, _render_json(documents[key]))
    return deepcopy(documents)


__all__ = [
    "SkillGraphReleasePreflightError",
    "build_local_release_preflight",
]
