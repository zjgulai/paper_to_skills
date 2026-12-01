"""Read-only governance queue for quarantined Skill Graph source issues.

The queue is an evidence and routing artifact.  It never edits graph sources,
Skill cards, generated Playbook assets, or capability configuration.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import re
import tempfile
from collections import defaultdict
from collections.abc import Iterable, Mapping
from datetime import datetime
from pathlib import Path
from typing import Any

from paper2skills_common.skill_graph import (
    ALLOWED_RELATION_TYPES,
    RUNTIME_GRAPH_AUDIT_SCHEMA_VERSION,
    SkillGraphContractError,
    SkillGraphIndex,
)


OWNER_REVIEW_QUEUE_SCHEMA_VERSION = "paper2skills.skill-graph-owner-review-queue.v1"
OWNER_REVIEW_EVIDENCE_GRADE = "L2-fixture-or-dry-run"

_PRIORITY_ORDER = {"P0": 0, "P1": 1, "P2": 2}
_ISSUE_ORDER = {
    "dangling_endpoint": 0,
    "self_loop": 1,
    "legacy_content_conflict": 2,
    "duplicate_edge": 3,
}
_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")


class SkillGraphGovernanceError(ValueError):
    """Raised when governance inputs cannot be bound to one verified graph."""


def _safe_identifier(value: object, *, field_name: str) -> str:
    if not isinstance(value, str):
        raise SkillGraphGovernanceError(f"{field_name} must be a string")
    normalized = re.sub(r"\s+", " ", value).strip()
    if not normalized or len(normalized) > 200:
        raise SkillGraphGovernanceError(
            f"{field_name} must be a non-empty string of at most 200 characters"
        )
    if any(ord(character) < 32 or ord(character) == 127 for character in normalized):
        raise SkillGraphGovernanceError(f"{field_name} contains control characters")
    return normalized


def _safe_repository_path(value: object, *, field_name: str) -> str:
    if not isinstance(value, str):
        raise SkillGraphGovernanceError(f"{field_name} must be repository-relative")
    normalized = value.replace("\\", "/").strip()
    parts = normalized.split("/")
    if (
        not normalized
        or normalized.startswith("/")
        or re.match(r"^[A-Za-z]:/", normalized)
        or ".." in parts
        or any(part in {"", "."} for part in parts)
    ):
        raise SkillGraphGovernanceError(
            f"{field_name} must be repository-relative without traversal"
        )
    return normalized


def _require_sha256(value: object, *, field_name: str) -> str:
    if not isinstance(value, str) or not _SHA256_PATTERN.fullmatch(value):
        raise SkillGraphGovernanceError(f"{field_name} must be lowercase SHA-256")
    return value


def _validate_generated_at(value: object) -> str:
    if not isinstance(value, str):
        raise SkillGraphGovernanceError("generated_at must be an ISO-8601 string")
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as error:
        raise SkillGraphGovernanceError(
            "generated_at must be a valid ISO-8601 timestamp"
        ) from error
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise SkillGraphGovernanceError("generated_at must include a UTC offset")
    return value


def _queue_digest(queue: Mapping[str, Any]) -> str:
    payload = {key: value for key, value in queue.items() if key != "content_sha256"}
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def verify_owner_review_queue_hash(queue: Mapping[str, Any]) -> bool:
    """Return whether a queue carries a valid v1 content digest."""

    expected = queue.get("content_sha256")
    return (
        queue.get("schema_version") == OWNER_REVIEW_QUEUE_SCHEMA_VERSION
        and isinstance(expected, str)
        and expected == _queue_digest(queue)
    )


def _normalized_edge_row(raw: Mapping[str, Any]) -> dict[str, str]:
    source = _safe_identifier(raw.get("source"), field_name="edge source")
    target = _safe_identifier(raw.get("target"), field_name="edge target")
    relation_type = _safe_identifier(
        raw.get("type") or raw.get("relation_type"),
        field_name="edge relation_type",
    )
    if relation_type not in ALLOWED_RELATION_TYPES:
        raise SkillGraphGovernanceError(
            f"unknown relation type is outside the P0-8C queue contract: {relation_type}"
        )
    declared_by_raw = raw.get("declared_by") or source
    declared_by = _safe_identifier(declared_by_raw, field_name="edge declared_by")
    return {
        "source": source,
        "target": target,
        "relation_type": relation_type,
        "declared_by": declared_by,
    }


def _canonical_edge_key(row: Mapping[str, str]) -> tuple[str, str, str]:
    source = row["source"]
    target = row["target"]
    relation_type = row["relation_type"]
    if relation_type == "combinable":
        source, target = sorted((source, target))
    return source, target, relation_type


def _group_edge_rows(
    edge_rows: Iterable[Mapping[str, Any]],
    node_ids: set[str],
) -> tuple[
    dict[tuple[str, str, str], list[dict[str, str]]],
    dict[tuple[str, str, str], list[dict[str, str]]],
    dict[tuple[str, str, str], list[dict[str, str]]],
    dict[str, int],
]:
    valid: dict[tuple[str, str, str], list[dict[str, str]]] = defaultdict(list)
    self_loops: dict[tuple[str, str, str], list[dict[str, str]]] = defaultdict(list)
    dangling: dict[tuple[str, str, str], list[dict[str, str]]] = defaultdict(list)
    input_rows = 0

    for raw in edge_rows:
        if not isinstance(raw, Mapping):
            raise SkillGraphGovernanceError("edge row must be an object")
        input_rows += 1
        row = _normalized_edge_row(raw)
        key = _canonical_edge_key(row)
        if row["source"] == row["target"]:
            self_loops[key].append(row)
        elif row["source"] not in node_ids or row["target"] not in node_ids:
            dangling[key].append(row)
        else:
            valid[key].append(row)

    quality = {
        "input_edge_rows": input_rows,
        "exposed_edge_count": len(valid),
        "duplicate_edge_rows": sum(len(rows) - 1 for rows in valid.values()),
        "self_loop_rows": sum(len(rows) for rows in self_loops.values()),
        "dangling_edge_rows": sum(len(rows) for rows in dangling.values()),
        "unknown_relation_rows": 0,
    }
    return dict(valid), dict(self_loops), dict(dangling), quality


def _validate_snapshot_and_audit(
    snapshot: Mapping[str, Any],
    audit: Mapping[str, Any],
    valid_edges: Mapping[tuple[str, str, str], list[dict[str, str]]],
    quality: Mapping[str, int],
) -> None:
    try:
        SkillGraphIndex(snapshot)
    except SkillGraphContractError as error:
        raise SkillGraphGovernanceError(f"runtime snapshot invalid: {error}") from error

    if audit.get("schema_version") != RUNTIME_GRAPH_AUDIT_SCHEMA_VERSION:
        raise SkillGraphGovernanceError("runtime audit schema_version mismatch")
    if audit.get("graph_build_id") != snapshot.get("graph_build_id"):
        raise SkillGraphGovernanceError("snapshot and audit graph_build_id mismatch")
    if audit.get("quality") != dict(quality):
        raise SkillGraphGovernanceError("audit quality mismatch for supplied raw edges")

    snapshot_edges: dict[tuple[str, str, str], list[str]] = {}
    for edge in snapshot.get("edges", []):
        key = (
            str(edge["source"]),
            str(edge["target"]),
            str(edge["relation_type"]),
        )
        declared_by = edge.get("declared_by")
        if not isinstance(declared_by, list) or not all(
            isinstance(skill_id, str) for skill_id in declared_by
        ):
            raise SkillGraphGovernanceError(
                "runtime snapshot edge declared_by must be a string list"
            )
        snapshot_edges[key] = sorted(set(declared_by))
    if set(snapshot_edges) != set(valid_edges):
        raise SkillGraphGovernanceError(
            "runtime snapshot exposed edges do not match supplied raw edges"
        )
    raw_declarations = {
        key: sorted({row["declared_by"] for row in rows})
        for key, rows in valid_edges.items()
    }
    if snapshot_edges != raw_declarations:
        raise SkillGraphGovernanceError(
            "runtime snapshot edge declaration mismatch for supplied raw edges"
        )


def _agent_references(
    agent_catalog: Iterable[Mapping[str, Any]],
) -> dict[str, set[str]]:
    references: dict[str, set[str]] = defaultdict(set)
    seen_agent_ids: set[str] = set()
    for raw_agent in agent_catalog:
        if not isinstance(raw_agent, Mapping):
            raise SkillGraphGovernanceError("agent catalog entry must be an object")
        agent_id = _safe_identifier(raw_agent.get("id"), field_name="agent id")
        if agent_id in seen_agent_ids:
            raise SkillGraphGovernanceError(f"duplicate agent id: {agent_id}")
        seen_agent_ids.add(agent_id)
        linked_skills = raw_agent.get("linked_skills", [])
        if not isinstance(linked_skills, (list, tuple)):
            raise SkillGraphGovernanceError(
                f"agent {agent_id} linked_skills must be a list"
            )
        for raw_skill_id in linked_skills:
            skill_id = _safe_identifier(
                raw_skill_id,
                field_name=f"agent {agent_id} linked skill",
            )
            references[skill_id].add(agent_id)
    return dict(references)


def _runtime_degrees(snapshot: Mapping[str, Any]) -> dict[str, int]:
    neighbors: dict[str, set[str]] = defaultdict(set)
    for edge in snapshot.get("edges", []):
        source = str(edge["source"])
        target = str(edge["target"])
        neighbors[source].add(target)
        neighbors[target].add(source)
    return {skill_id: len(values) for skill_id, values in neighbors.items()}


def _validate_legacy_copies(
    legacy_copies: Iterable[Mapping[str, Any]],
    nodes: Mapping[str, Mapping[str, Any]],
) -> list[dict[str, str]]:
    records: list[dict[str, str]] = []
    seen_paths: set[str] = set()
    for raw in legacy_copies:
        if not isinstance(raw, Mapping):
            raise SkillGraphGovernanceError("legacy copy record must be an object")
        skill_id = _safe_identifier(raw.get("skill_id"), field_name="legacy skill_id")
        if skill_id not in nodes:
            raise SkillGraphGovernanceError(
                f"legacy copy has no canonical runtime Skill: {skill_id}"
            )
        canonical_path = _safe_repository_path(
            raw.get("canonical_source_path"),
            field_name="canonical_source_path",
        )
        legacy_path = _safe_repository_path(
            raw.get("legacy_source_path"),
            field_name="legacy_source_path",
        )
        if canonical_path != nodes[skill_id].get("source_path"):
            raise SkillGraphGovernanceError(
                f"legacy canonical path does not match runtime node: {skill_id}"
            )
        if legacy_path == canonical_path:
            raise SkillGraphGovernanceError("legacy source path equals canonical path")
        if legacy_path in seen_paths:
            raise SkillGraphGovernanceError(f"duplicate legacy source path: {legacy_path}")
        seen_paths.add(legacy_path)
        canonical_hash = _require_sha256(
            raw.get("canonical_content_sha256"),
            field_name="canonical_content_sha256",
        )
        legacy_hash = _require_sha256(
            raw.get("legacy_content_sha256"),
            field_name="legacy_content_sha256",
        )
        expected_classification = (
            "byte_identical" if canonical_hash == legacy_hash else "content_conflict"
        )
        if raw.get("classification") != expected_classification:
            raise SkillGraphGovernanceError(
                f"legacy classification/hash mismatch: {legacy_path}"
            )
        records.append(
            {
                "skill_id": skill_id,
                "canonical_source_path": canonical_path,
                "legacy_source_path": legacy_path,
                "canonical_content_sha256": canonical_hash,
                "legacy_content_sha256": legacy_hash,
                "classification": expected_classification,
            }
        )
    return sorted(records, key=lambda record: record["legacy_source_path"])


def _validate_legacy_source_diagnostics(
    audit: Mapping[str, Any],
    legacy_records: list[dict[str, str]],
    nodes: Mapping[str, Mapping[str, Any]],
) -> None:
    diagnostics = audit.get("source_diagnostics")
    if not isinstance(diagnostics, Mapping):
        raise SkillGraphGovernanceError(
            "legacy source diagnostics mismatch: source_diagnostics must be an object"
        )
    ignored_count = diagnostics.get("ignored_nested_skill_files")
    if isinstance(ignored_count, bool) or not isinstance(ignored_count, int):
        raise SkillGraphGovernanceError(
            "legacy source diagnostics mismatch: ignored count must be an integer"
        )
    if ignored_count != len(legacy_records):
        raise SkillGraphGovernanceError(
            "legacy source diagnostics mismatch: ignored count differs from records"
        )

    raw_paths = diagnostics.get("ignored_nested_paths")
    if raw_paths is None:
        return
    if not isinstance(raw_paths, list):
        raise SkillGraphGovernanceError(
            "legacy source diagnostics mismatch: ignored paths must be a list"
        )
    audit_paths = sorted(
        _safe_repository_path(path, field_name="audit ignored nested path")
        for path in raw_paths
    )
    record_paths: list[str] = []
    for record in legacy_records:
        node = nodes[record["skill_id"]]
        domain_dir = _safe_identifier(
            node.get("domain_dir"),
            field_name="runtime node domain_dir",
        )
        canonical = record["canonical_source_path"]
        marker = f"/{domain_dir}/"
        if marker not in f"/{canonical}":
            raise SkillGraphGovernanceError(
                "legacy source diagnostics mismatch: canonical domain path is invalid"
            )
        prefix, _ = canonical.split(f"{domain_dir}/", 1)
        legacy_path = record["legacy_source_path"]
        if not legacy_path.startswith(prefix):
            raise SkillGraphGovernanceError(
                "legacy source diagnostics mismatch: legacy vault prefix differs"
            )
        record_paths.append(legacy_path[len(prefix) :])
    if audit_paths != sorted(record_paths):
        raise SkillGraphGovernanceError(
            "legacy source diagnostics mismatch: ignored paths differ from records"
        )


def _owner_route(
    skill_ids: Iterable[str],
    declared_by: Iterable[str],
    nodes: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    declaring = sorted({skill_id for skill_id in declared_by if skill_id in nodes})
    involved = sorted({skill_id for skill_id in skill_ids if skill_id in nodes})
    routed = declaring or involved
    domains = sorted(
        {
            str(nodes[skill_id].get("domain_key") or "unknown")
            for skill_id in routed
        }
    )
    paths = sorted(
        {
            _safe_repository_path(
                nodes[skill_id].get("source_path"),
                field_name="runtime node source_path",
            )
            for skill_id in routed
        }
    )
    if not domains:
        owner_key = "graph-governance"
    elif len(domains) == 1:
        owner_key = f"domain:{domains[0]}"
    else:
        owner_key = "cross-domain:" + "+".join(domains)
    return {
        "owner_key": owner_key,
        "domain_keys": domains,
        "declaring_skills": declaring,
        "source_paths": paths,
    }


def _triage_basis(
    skill_ids: Iterable[str],
    agent_refs: Mapping[str, set[str]],
    degrees: Mapping[str, int],
) -> tuple[str, dict[str, Any]]:
    relevant = sorted(set(skill_ids))
    agent_skills = sorted(skill_id for skill_id in relevant if agent_refs.get(skill_id))
    agent_ids = sorted(
        {
            agent_id
            for skill_id in agent_skills
            for agent_id in agent_refs.get(skill_id, set())
        }
    )
    runtime_degrees = {
        skill_id: int(degrees.get(skill_id, 0))
        for skill_id in relevant
        if skill_id in degrees
    }
    max_degree = max(runtime_degrees.values(), default=0)
    priority = "P0" if agent_ids else ("P1" if max_degree > 0 else "P2")
    return priority, {
        "agent_ids": agent_ids,
        "agent_referenced_skills": agent_skills,
        "runtime_degrees": runtime_degrees,
        "max_runtime_degree": max_degree,
        "interpretation": "triage_signal_not_correctness_evidence",
    }


def _review_id(graph_build_id: str, identity: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        {"graph_build_id": graph_build_id, **dict(identity)},
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return "p2s-sg-review-" + hashlib.sha256(encoded).hexdigest()[:16]


def _base_item(
    *,
    graph_build_id: str,
    issue_type: str,
    identity: Mapping[str, Any],
    skill_ids: Iterable[str],
    declared_by: Iterable[str],
    nodes: Mapping[str, Mapping[str, Any]],
    agent_refs: Mapping[str, set[str]],
    degrees: Mapping[str, int],
) -> dict[str, Any]:
    involved = sorted(set(skill_ids) | set(declared_by))
    priority, basis = _triage_basis(involved, agent_refs, degrees)
    return {
        "review_id": _review_id(graph_build_id, identity),
        "issue_type": issue_type,
        "status": "pending_owner_review",
        "triage_priority": priority,
        "triage_basis": basis,
        "owner_route": _owner_route(skill_ids, declared_by, nodes),
        "auto_mutation_allowed": False,
        "evidence": {
            "graph_build_id": graph_build_id,
            "evidence_grade": OWNER_REVIEW_EVIDENCE_GRADE,
        },
    }


def build_owner_review_queue(
    *,
    snapshot: Mapping[str, Any],
    audit: Mapping[str, Any],
    edge_rows: Iterable[Mapping[str, Any]],
    legacy_copies: Iterable[Mapping[str, Any]],
    agent_catalog: Iterable[Mapping[str, Any]],
    generated_at: str,
) -> dict[str, Any]:
    """Build a deterministic, non-mutating owner review queue.

    Runtime snapshot, audit, and raw source edges must describe the exact same
    graph. Unknown relation types fail closed because P0-8C has no approved
    remediation contract for them.
    """

    generated_at = _validate_generated_at(generated_at)
    try:
        SkillGraphIndex(snapshot)
    except SkillGraphContractError as error:
        raise SkillGraphGovernanceError(f"runtime snapshot invalid: {error}") from error
    nodes = {
        str(node["skill_id"]): node
        for node in snapshot.get("nodes", [])
        if isinstance(node, Mapping)
    }
    valid, self_loops, dangling, quality = _group_edge_rows(
        list(edge_rows),
        set(nodes),
    )
    _validate_snapshot_and_audit(snapshot, audit, valid, quality)
    legacy_records = _validate_legacy_copies(list(legacy_copies), nodes)
    _validate_legacy_source_diagnostics(audit, legacy_records, nodes)
    agent_refs = _agent_references(agent_catalog)
    degrees = _runtime_degrees(snapshot)
    graph_build_id = str(snapshot["graph_build_id"])
    items: list[dict[str, Any]] = []

    for (source, target, relation_type), rows in sorted(valid.items()):
        if len(rows) < 2:
            continue
        declared_by = sorted({row["declared_by"] for row in rows})
        edge = {
            "source": source,
            "target": target,
            "relation_type": relation_type,
            "directed": relation_type != "combinable",
        }
        item = _base_item(
            graph_build_id=graph_build_id,
            issue_type="duplicate_edge",
            identity={"issue_type": "duplicate_edge", "edge": edge},
            skill_ids=(source, target),
            declared_by=declared_by,
            nodes=nodes,
            agent_refs=agent_refs,
            degrees=degrees,
        )
        item.update(
            {
                "edge": edge,
                "declared_by": declared_by,
                "occurrence_count": len(rows),
                "duplicate_row_count": len(rows) - 1,
                "allowed_decisions": [
                    "retain_one_declaration",
                    "document_intentional_duplicate",
                    "correct_relation_or_endpoint",
                    "defer_with_owner_note",
                ],
            }
        )
        items.append(item)

    for (source, target, relation_type), rows in sorted(self_loops.items()):
        declared_by = sorted({row["declared_by"] for row in rows})
        edge = {
            "source": source,
            "target": target,
            "relation_type": relation_type,
            "directed": relation_type != "combinable",
        }
        item = _base_item(
            graph_build_id=graph_build_id,
            issue_type="self_loop",
            identity={"issue_type": "self_loop", "edge": edge},
            skill_ids=(source,),
            declared_by=declared_by,
            nodes=nodes,
            agent_refs=agent_refs,
            degrees=degrees,
        )
        item.update(
            {
                "edge": edge,
                "declared_by": declared_by,
                "occurrence_count": len(rows),
                "allowed_decisions": [
                    "remove_self_reference",
                    "replace_with_intended_skill",
                    "document_exception_and_defer",
                ],
            }
        )
        items.append(item)

    for (source, target, relation_type), rows in sorted(dangling.items()):
        declared_by = sorted({row["declared_by"] for row in rows})
        missing = sorted({skill_id for skill_id in (source, target) if skill_id not in nodes})
        edge = {
            "source": source,
            "target": target,
            "relation_type": relation_type,
            "directed": relation_type != "combinable",
        }
        item = _base_item(
            graph_build_id=graph_build_id,
            issue_type="dangling_endpoint",
            identity={"issue_type": "dangling_endpoint", "edge": edge},
            skill_ids=(source, target),
            declared_by=declared_by,
            nodes=nodes,
            agent_refs=agent_refs,
            degrees=degrees,
        )
        item.update(
            {
                "edge": edge,
                "declared_by": declared_by,
                "missing_endpoints": missing,
                "occurrence_count": len(rows),
                "allowed_decisions": [
                    "correct_endpoint_id",
                    "create_missing_skill_in_separate_gate",
                    "remove_stale_reference",
                    "defer_with_owner_note",
                ],
            }
        )
        items.append(item)

    conflicts = [
        record
        for record in legacy_records
        if record["classification"] == "content_conflict"
    ]
    for record in conflicts:
        skill_id = record["skill_id"]
        item = _base_item(
            graph_build_id=graph_build_id,
            issue_type="legacy_content_conflict",
            identity={
                "issue_type": "legacy_content_conflict",
                "legacy_source_path": record["legacy_source_path"],
            },
            skill_ids=(skill_id,),
            declared_by=(skill_id,),
            nodes=nodes,
            agent_refs=agent_refs,
            degrees=degrees,
        )
        item.update(
            {
                "legacy": dict(record),
                "allowed_decisions": [
                    "keep_canonical_and_archive_legacy_in_separate_gate",
                    "reconcile_selected_content_into_canonical_in_separate_gate",
                    "document_intentional_divergence",
                    "defer_with_owner_note",
                ],
            }
        )
        items.append(item)

    items.sort(
        key=lambda item: (
            _PRIORITY_ORDER[item["triage_priority"]],
            -len(item["triage_basis"]["agent_ids"]),
            -int(item["triage_basis"]["max_runtime_degree"]),
            _ISSUE_ORDER[item["issue_type"]],
            item["review_id"],
        )
    )
    seen_review_ids: set[str] = set()
    ranked_items: list[dict[str, Any]] = []
    for rank, item in enumerate(items, start=1):
        if item["review_id"] in seen_review_ids:
            raise SkillGraphGovernanceError(
                f"duplicate review id: {item['review_id']}"
            )
        seen_review_ids.add(item["review_id"])
        ranked_items.append({"rank": rank, **item})

    duplicate_items = sum(
        1 for item in ranked_items if item["issue_type"] == "duplicate_edge"
    )
    self_loop_items = sum(
        1 for item in ranked_items if item["issue_type"] == "self_loop"
    )
    dangling_items = sum(
        1 for item in ranked_items if item["issue_type"] == "dangling_endpoint"
    )
    used_reference_pairs = sorted(
        {
            (skill_id, agent_id)
            for item in ranked_items
            for skill_id in item["triage_basis"]["agent_referenced_skills"]
            for agent_id in agent_refs.get(skill_id, set())
        }
    )
    reference_payload = json.dumps(
        used_reference_pairs,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    queue: dict[str, Any] = {
        "schema_version": OWNER_REVIEW_QUEUE_SCHEMA_VERSION,
        "graph_build_id": graph_build_id,
        "generated_at": generated_at,
        "result": "owner_review_required" if ranked_items else "no_review_items",
        "evidence_grade": OWNER_REVIEW_EVIDENCE_GRADE,
        "mutation_policy": {
            "auto_mutation_allowed": False,
            "mutation_performed": False,
            "required_gate": "explicit_owner_decision_per_item",
        },
        "triage_provenance": {
            "strategy_version": "agent-reference-then-runtime-degree.v1",
            "agent_reference_sha256": hashlib.sha256(reference_payload).hexdigest(),
            "referenced_agent_count": len(
                {agent_id for _, agent_id in used_reference_pairs}
            ),
            "referenced_skill_count": len(
                {skill_id for skill_id, _ in used_reference_pairs}
            ),
            "runtime_degree_graph_build_id": graph_build_id,
            "interpretation": "triage_signal_not_correctness_evidence",
        },
        "stats": {
            "input_edge_rows": quality["input_edge_rows"],
            "exposed_edge_count": quality["exposed_edge_count"],
            "duplicate_edge_rows": quality["duplicate_edge_rows"],
            "duplicate_review_items": duplicate_items,
            "self_loop_rows": quality["self_loop_rows"],
            "self_loop_review_items": self_loop_items,
            "dangling_edge_rows": quality["dangling_edge_rows"],
            "dangling_review_items": dangling_items,
            "legacy_copy_files": len(legacy_records),
            "legacy_conflict_files": len(conflicts),
            "legacy_identical_files": len(legacy_records) - len(conflicts),
            "legacy_conflict_review_items": len(conflicts),
            "review_items": len(ranked_items),
        },
        "items": ranked_items,
    }
    queue["content_sha256"] = _queue_digest(queue)
    return queue


def collect_legacy_copy_records(
    *,
    repository_root: Path,
    vault_relative_path: str,
    snapshot: Mapping[str, Any],
    ignored_nested_paths: Iterable[str],
) -> list[dict[str, str]]:
    """Hash canonical and ignored nested Skill files without exposing content."""

    try:
        SkillGraphIndex(snapshot)
    except SkillGraphContractError as error:
        raise SkillGraphGovernanceError(f"runtime snapshot invalid: {error}") from error
    root = repository_root.resolve()
    vault_relative = _safe_repository_path(
        vault_relative_path,
        field_name="vault_relative_path",
    )
    vault = (root / vault_relative).resolve()
    if not vault.is_relative_to(root):
        raise SkillGraphGovernanceError("vault path escapes repository root")
    nodes = {
        str(node["skill_id"]): node
        for node in snapshot.get("nodes", [])
        if isinstance(node, Mapping)
    }
    records: list[dict[str, str]] = []
    for raw_nested_path in ignored_nested_paths:
        nested_relative = _safe_repository_path(
            raw_nested_path,
            field_name="ignored nested path",
        )
        nested_path = vault / nested_relative
        skill_id = Path(nested_relative).stem
        node = nodes.get(skill_id)
        if node is None:
            raise SkillGraphGovernanceError(
                f"legacy copy has no canonical runtime Skill: {skill_id}"
            )
        canonical_relative = _safe_repository_path(
            node.get("source_path"),
            field_name="canonical runtime source_path",
        )
        canonical_path = root / canonical_relative
        for label, candidate in (
            ("canonical", canonical_path),
            ("legacy", nested_path),
        ):
            if candidate.is_symlink():
                raise SkillGraphGovernanceError(f"{label} Skill source must not be a symlink")
            try:
                resolved = candidate.resolve(strict=True)
            except FileNotFoundError as error:
                raise SkillGraphGovernanceError(
                    f"{label} Skill source is missing: "
                    f"{candidate.relative_to(root).as_posix()}"
                ) from error
            if not resolved.is_relative_to(root):
                raise SkillGraphGovernanceError(
                    f"{label} Skill source escapes repository root"
                )
            if not resolved.is_relative_to(vault):
                raise SkillGraphGovernanceError(
                    f"{label} Skill source must stay inside vault"
                )
            if not resolved.is_file():
                raise SkillGraphGovernanceError(f"{label} Skill source is not a file")
        canonical_hash = hashlib.sha256(canonical_path.read_bytes()).hexdigest()
        legacy_hash = hashlib.sha256(nested_path.read_bytes()).hexdigest()
        records.append(
            {
                "skill_id": skill_id,
                "canonical_source_path": canonical_relative,
                "legacy_source_path": (
                    Path(vault_relative) / Path(nested_relative)
                ).as_posix(),
                "canonical_content_sha256": canonical_hash,
                "legacy_content_sha256": legacy_hash,
                "classification": (
                    "byte_identical"
                    if canonical_hash == legacy_hash
                    else "content_conflict"
                ),
            }
        )
    return _validate_legacy_copies(records, nodes)


def render_owner_review_summary(queue: Mapping[str, Any]) -> str:
    """Render a bounded human summary; the JSON remains the complete queue."""

    if not verify_owner_review_queue_hash(queue):
        raise SkillGraphGovernanceError("owner review queue hash is invalid")
    stats = queue["stats"]
    items = queue["items"]
    owner_counts: dict[str, int] = defaultdict(int)
    priority_counts: dict[str, int] = defaultdict(int)
    for item in items:
        owner_counts[str(item["owner_route"]["owner_key"])] += 1
        priority_counts[str(item["triage_priority"])] += 1

    lines = [
        "# P0-8C Skill Graph owner 审阅队列",
        "",
        f"- Graph build：`{queue['graph_build_id']}`",
        f"- Evidence：`{queue['evidence_grade']}`",
        f"- Queue SHA-256：`{queue['content_sha256']}`",
        f"- 待审阅项：{stats['review_items']}",
        "- 边界：只读候选；不授权自动删除、合并或修改 Skill，逐项决定后仍需独立执行门禁。",
        "",
        "## 问题汇总",
        "",
        "| 类别 | 原始行/文件 | 审阅项 |",
        "|---|---:|---:|",
        (
            f"| duplicate edge | {stats['duplicate_edge_rows']} | "
            f"{stats['duplicate_review_items']} |"
        ),
        (
            f"| self-loop | {stats['self_loop_rows']} | "
            f"{stats['self_loop_review_items']} |"
        ),
        (
            f"| dangling endpoint | {stats['dangling_edge_rows']} | "
            f"{stats['dangling_review_items']} |"
        ),
        (
            f"| legacy content conflict | {stats['legacy_conflict_files']} | "
            f"{stats['legacy_conflict_review_items']} |"
        ),
        "",
        "## 优先级",
        "",
        "P0 仅表示被 Agent 定义引用；P1 表示未被 Agent 引用但在 Runtime Graph 中有连接；P2 表示两者均无。中心性只用于排队，不证明关系正确。",
        "",
        "| Priority | 数量 |",
        "|---|---:|",
    ]
    for priority in ("P0", "P1", "P2"):
        lines.append(f"| {priority} | {priority_counts.get(priority, 0)} |")

    lines.extend(["", "## Owner 路由", "", "| Owner | 数量 |", "|---|---:|"])
    for owner, count in sorted(owner_counts.items(), key=lambda item: (-item[1], item[0])):
        lines.append(f"| `{owner}` | {count} |")

    lines.extend(
        [
            "",
            "## 前 50 项",
            "",
            "完整队列以同目录 JSON 为准；本表仅用于首轮分派。",
            "",
            "| Rank | Priority | Issue | Owner | Agent | Degree | Review ID |",
            "|---:|---|---|---|---|---:|---|",
        ]
    )
    for item in items[:50]:
        agent_ids = ", ".join(item["triage_basis"]["agent_ids"]) or "-"
        lines.append(
            "| {rank} | {priority} | {issue} | `{owner}` | {agents} | "
            "{degree} | `{review_id}` |".format(
                rank=item["rank"],
                priority=item["triage_priority"],
                issue=item["issue_type"],
                owner=item["owner_route"]["owner_key"],
                agents=agent_ids,
                degree=item["triage_basis"]["max_runtime_degree"],
                review_id=item["review_id"],
            )
        )
    lines.append("")
    return "\n".join(lines)


def _spreadsheet_safe(value: object) -> str:
    text = str(value or "")
    return "'" + text if text.startswith(("=", "+", "-", "@")) else text


def render_owner_review_csv(queue: Mapping[str, Any]) -> str:
    """Render a flat, spreadsheet-safe owner worksheet for all review items."""

    if not verify_owner_review_queue_hash(queue):
        raise SkillGraphGovernanceError("owner review queue hash is invalid")
    fields = [
        "rank",
        "review_id",
        "priority",
        "issue_type",
        "owner_key",
        "agent_ids",
        "max_runtime_degree",
        "source_skill",
        "target_skill",
        "relation_type",
        "missing_endpoints",
        "legacy_source_path",
        "allowed_decisions",
        "decision",
        "owner_note",
        "status",
    ]
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    for item in queue["items"]:
        edge = item.get("edge", {})
        legacy = item.get("legacy", {})
        writer.writerow(
            {
                "rank": item["rank"],
                "review_id": _spreadsheet_safe(item["review_id"]),
                "priority": item["triage_priority"],
                "issue_type": item["issue_type"],
                "owner_key": _spreadsheet_safe(item["owner_route"]["owner_key"]),
                "agent_ids": ";".join(item["triage_basis"]["agent_ids"]),
                "max_runtime_degree": item["triage_basis"]["max_runtime_degree"],
                "source_skill": _spreadsheet_safe(edge.get("source", "")),
                "target_skill": _spreadsheet_safe(edge.get("target", "")),
                "relation_type": edge.get("relation_type", ""),
                "missing_endpoints": ";".join(item.get("missing_endpoints", [])),
                "legacy_source_path": _spreadsheet_safe(
                    legacy.get("legacy_source_path", "")
                ),
                "allowed_decisions": ";".join(item["allowed_decisions"]),
                "decision": "",
                "owner_note": "",
                "status": item["status"],
            }
        )
    return buffer.getvalue()


def _atomic_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
        os.replace(temp_name, path)
    except BaseException:
        try:
            os.unlink(temp_name)
        except FileNotFoundError:
            pass
        raise


def write_owner_review_artifacts(
    *,
    queue: Mapping[str, Any],
    output_dir: Path,
    repository_root: Path,
) -> dict[str, Path]:
    """Write the complete JSON queue and bounded owner summary outside Playbook."""

    if not verify_owner_review_queue_hash(queue):
        raise SkillGraphGovernanceError("owner review queue hash is invalid")
    root = repository_root.resolve()
    output = output_dir.resolve()
    if not output.is_relative_to(root):
        raise SkillGraphGovernanceError("output directory must stay inside repository root")
    playbook = (root / "playbook").resolve()
    if output == playbook or output.is_relative_to(playbook):
        raise SkillGraphGovernanceError(
            "owner review artifacts must not be written into generated playbook"
        )
    queue_path = output / "skill-graph-owner-review-queue.json"
    csv_path = output / "skill-graph-owner-review.csv"
    summary_path = output / "skill-graph-owner-review-summary.md"
    _atomic_write(
        queue_path,
        json.dumps(queue, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
    )
    _atomic_write(csv_path, render_owner_review_csv(queue))
    _atomic_write(summary_path, render_owner_review_summary(queue))
    return {
        "queue_json": queue_path,
        "owner_review_csv": csv_path,
        "owner_summary_markdown": summary_path,
    }
