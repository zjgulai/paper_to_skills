"""Read-only P0-8D-R2 owner review supplement for relation failures.

The compiler binds a frozen shadow suite and its untampered evaluation report
to one verified Runtime Graph.  It creates owner-fillable evidence only; it
never edits graph sources, Skill cards, generated assets, or capability state.
"""

from __future__ import annotations

import csv
from copy import deepcopy
from datetime import datetime
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
from collections.abc import Mapping
from typing import Any

from paper2skills_common.skill_graph import (
    ALLOWED_RELATION_TYPES,
    SkillGraphContractError,
    SkillGraphIndex,
)


RELATION_REVIEW_QUEUE_SCHEMA_VERSION = (
    "paper2skills.skill-graph-relation-owner-review-queue.v1"
)
RELATION_REVIEW_EVIDENCE_GRADE = "L2-fixture-or-dry-run"
SHADOW_SUITE_SCHEMA_VERSION = "paper2skills.skill-graph-shadow-suite.v1"
SHADOW_REPORT_SCHEMA_VERSION = "paper2skills.skill-graph-shadow-evaluation.v1"


class SkillGraphRelationReviewError(ValueError):
    """Raised when relation review evidence is incomplete or has drifted."""


def _canonical_json(value: object) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def _sha256_json(value: object) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _validate_generated_at(value: object) -> str:
    if not isinstance(value, str):
        raise SkillGraphRelationReviewError(
            "generated_at must be an ISO-8601 timestamp with timezone"
        )
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        raise SkillGraphRelationReviewError(
            "generated_at must be an ISO-8601 timestamp with timezone"
        ) from None
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise SkillGraphRelationReviewError("generated_at must include a timezone")
    return value


def _require_mapping(value: object, *, label: str) -> dict[str, Any]:
    if not isinstance(value, Mapping) or not all(isinstance(key, str) for key in value):
        raise SkillGraphRelationReviewError(f"{label} must be an object")
    return dict(value)


def _require_string(value: object, *, label: str, limit: int = 300) -> str:
    if not isinstance(value, str):
        raise SkillGraphRelationReviewError(f"{label} must be a string")
    normalized = value.strip()
    if not normalized or len(normalized) > limit:
        raise SkillGraphRelationReviewError(f"{label} is outside the allowed length")
    return normalized


def _unique_strings(value: object, *, label: str) -> list[str]:
    if not isinstance(value, list) or not value:
        raise SkillGraphRelationReviewError(f"{label} must be a non-empty list")
    normalized = [_require_string(item, label=f"{label} item") for item in value]
    if len(normalized) != len(set(normalized)):
        raise SkillGraphRelationReviewError(f"{label} must contain unique values")
    return normalized


def _verify_report_functional_digest(report: Mapping[str, Any]) -> None:
    metrics = _require_mapping(report.get("metrics"), label="shadow report metrics")
    latency = _require_mapping(metrics.get("latency"), label="shadow report latency")
    by_tool = _require_mapping(latency.get("by_tool"), label="shadow latency by_tool")
    latency_pass: dict[str, bool] = {}
    for tool_name, raw_values in sorted(by_tool.items()):
        values = _require_mapping(raw_values, label=f"latency result {tool_name}")
        if not isinstance(values.get("passed"), bool):
            raise SkillGraphRelationReviewError(
                f"latency result {tool_name} passed must be boolean"
            )
        latency_pass[tool_name] = values["passed"]

    gate = _require_mapping(report.get("gate"), label="shadow report gate")
    failed_metrics = gate.get("failed_metrics")
    if not isinstance(failed_metrics, list) or not all(
        isinstance(item, str) for item in failed_metrics
    ):
        raise SkillGraphRelationReviewError(
            "shadow report failed_metrics must be a string list"
        )
    expected_gate_status = (
        "PASS_L2_LOCAL_SHADOW" if not failed_metrics else "NO_GO_L2_LOCAL_SHADOW"
    )
    if gate.get("status") != expected_gate_status:
        raise SkillGraphRelationReviewError(
            "shadow report gate status contradicts failed_metrics"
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
        raise SkillGraphRelationReviewError(
            "shadow report functional digest does not match its contents"
        )
    if report.get("evaluation_id") != f"p2s-sge-{digest[:16]}":
        raise SkillGraphRelationReviewError(
            "shadow report evaluation_id does not match its functional digest"
        )


def _validate_evidence_binding(
    *,
    snapshot: Mapping[str, Any],
    suite: Mapping[str, Any],
    report: Mapping[str, Any],
) -> SkillGraphIndex:
    try:
        index = SkillGraphIndex(snapshot)
    except (SkillGraphContractError, KeyError, TypeError, ValueError) as error:
        raise SkillGraphRelationReviewError(
            f"runtime snapshot invalid: {error}"
        ) from error

    if suite.get("schema_version") != SHADOW_SUITE_SCHEMA_VERSION:
        raise SkillGraphRelationReviewError("shadow suite schema_version mismatch")
    if report.get("schema_version") != SHADOW_REPORT_SCHEMA_VERSION:
        raise SkillGraphRelationReviewError("shadow report schema_version mismatch")
    suite_id = _require_string(suite.get("suite_id"), label="suite_id", limit=120)
    if report.get("suite_id") != suite_id:
        raise SkillGraphRelationReviewError("suite_id does not match shadow report")
    suite_hash = _sha256_json(dict(suite))
    if report.get("suite_content_sha256") != suite_hash:
        raise SkillGraphRelationReviewError(
            "suite content SHA-256 does not match shadow report"
        )
    if report.get("graph_build_id") != index.graph_build_id:
        raise SkillGraphRelationReviewError(
            "runtime graph build does not match shadow report"
        )
    if report.get("graph_content_sha256") != snapshot.get("content_sha256"):
        raise SkillGraphRelationReviewError(
            "runtime graph content does not match shadow report"
        )

    provenance = _require_mapping(suite.get("provenance"), label="suite provenance")
    if provenance.get("evidence_grade") != RELATION_REVIEW_EVIDENCE_GRADE:
        raise SkillGraphRelationReviewError("relation review evidence must remain L2")
    for flag in ("customer_data_used", "customer_logs_used"):
        if provenance.get(flag) is not False:
            raise SkillGraphRelationReviewError(
                "customer data and logs are outside the R2 local review gate"
            )
    if provenance.get("business_owner_validated") is not False:
        raise SkillGraphRelationReviewError(
            "R2 supplement only accepts labels still pending owner validation"
        )
    if report.get("dataset_provenance") != provenance:
        raise SkillGraphRelationReviewError(
            "suite provenance does not match shadow report"
        )
    if report.get("pre_registration") != suite.get("pre_registration"):
        raise SkillGraphRelationReviewError(
            "suite pre-registration does not match shadow report"
        )
    if report.get("evidence_grade") != RELATION_REVIEW_EVIDENCE_GRADE:
        raise SkillGraphRelationReviewError("shadow report evidence grade is not L2")
    if any(
        report.get(key) is not expected
        for key, expected in (
            ("external_side_effects", False),
            ("promotion_authorized", False),
            ("candidate_skills_enabled", False),
            ("production_unchanged", True),
        )
    ):
        raise SkillGraphRelationReviewError(
            "shadow report side-effect boundaries do not match the R2 contract"
        )
    _verify_report_functional_digest(report)
    return index


def _candidate_edges(
    snapshot: Mapping[str, Any],
    source_skill_id: str,
    target_skill_id: str,
) -> list[dict[str, Any]]:
    endpoint_set = {source_skill_id, target_skill_id}
    candidates = [
        deepcopy(dict(edge))
        for edge in snapshot.get("edges", [])
        if isinstance(edge, Mapping)
        and {str(edge.get("source")), str(edge.get("target"))} == endpoint_set
    ]
    return sorted(
        candidates,
        key=lambda edge: (
            str(edge["source"]),
            str(edge["target"]),
            str(edge["relation_type"]),
        ),
    )


def _review_id(
    *,
    graph_build_id: str,
    suite_content_sha256: str,
    case_id: str,
) -> str:
    digest = _sha256_json(
        {
            "graph_build_id": graph_build_id,
            "suite_content_sha256": suite_content_sha256,
            "case_id": case_id,
        }
    )
    return f"p2s-sg-relation-review-{digest[:16]}"


def build_relation_review_queue(
    *,
    snapshot: Mapping[str, Any],
    suite: Mapping[str, Any],
    report: Mapping[str, Any],
    generated_at: str,
) -> dict[str, Any]:
    """Compile failed one-hop semantic labels into a non-mutating owner queue."""

    generated_at = _validate_generated_at(generated_at)
    index = _validate_evidence_binding(
        snapshot=snapshot,
        suite=suite,
        report=report,
    )
    raw_path_cases = suite.get("path_cases")
    if not isinstance(raw_path_cases, list) or not raw_path_cases:
        raise SkillGraphRelationReviewError("shadow suite path_cases must be non-empty")
    case_results = _require_mapping(
        report.get("case_results"), label="shadow report case_results"
    )
    raw_path_results = case_results.get("path")
    if not isinstance(raw_path_results, list):
        raise SkillGraphRelationReviewError("shadow report path results must be a list")

    labels: dict[str, dict[str, Any]] = {}
    case_order: list[str] = []
    for raw_case in raw_path_cases:
        case = _require_mapping(raw_case, label="path case")
        case_id = _require_string(case.get("case_id"), label="path case_id", limit=120)
        if case_id in labels:
            raise SkillGraphRelationReviewError(f"duplicate path case_id: {case_id}")
        source = _require_string(
            case.get("source_skill_id"), label="path source_skill_id", limit=160
        )
        target = _require_string(
            case.get("target_skill_id"), label="path target_skill_id", limit=160
        )
        accepted = _unique_strings(
            case.get("accepted_relation_types"), label="accepted_relation_types"
        )
        if not set(accepted).issubset(ALLOWED_RELATION_TYPES):
            raise SkillGraphRelationReviewError("path label has unsupported relation type")
        if case.get("expected_hop_count") != 1 or case.get("max_depth") != 1:
            raise SkillGraphRelationReviewError(
                "R2 relation review only accepts frozen one-hop path labels"
            )
        labels[case_id] = {
            **case,
            "source_skill_id": source,
            "target_skill_id": target,
            "accepted_relation_types": accepted,
            "rationale": _require_string(
                case.get("rationale"), label="path rationale", limit=300
            ),
        }
        case_order.append(case_id)

    results: dict[str, dict[str, Any]] = {}
    for raw_result in raw_path_results:
        result = _require_mapping(raw_result, label="path result")
        case_id = _require_string(result.get("case_id"), label="path result case_id")
        if case_id in results:
            raise SkillGraphRelationReviewError(f"duplicate path result: {case_id}")
        results[case_id] = result
    if set(results) != set(labels):
        raise SkillGraphRelationReviewError(
            "shadow path results do not exactly match frozen path cases"
        )

    nodes = {
        str(node["skill_id"]): node
        for node in snapshot.get("nodes", [])
        if isinstance(node, Mapping)
    }
    suite_hash = str(report["suite_content_sha256"])
    items: list[dict[str, Any]] = []
    for case_id in case_order:
        label = labels[case_id]
        result = results[case_id]
        if result.get("source_skill_id") != label["source_skill_id"] or result.get(
            "target_skill_id"
        ) != label["target_skill_id"]:
            raise SkillGraphRelationReviewError(
                f"path endpoints drifted for case: {case_id}"
            )
        if result.get("accepted_relation_types") != label["accepted_relation_types"]:
            raise SkillGraphRelationReviewError(
                f"accepted relations drifted for case: {case_id}"
            )
        if result.get("semantic_relation_ok") is True:
            continue
        if result.get("found") is not True or result.get("explanation_integrity") is not True:
            raise SkillGraphRelationReviewError(
                f"failed semantic case is not an intact found path: {case_id}"
            )
        expected_path = [label["source_skill_id"], label["target_skill_id"]]
        if result.get("skill_path") != expected_path:
            raise SkillGraphRelationReviewError(
                f"failed semantic case path does not match its endpoints: {case_id}"
            )
        selected_relations = _unique_strings(
            result.get("relation_types"), label="selected relation_types"
        )
        if len(selected_relations) != 1:
            raise SkillGraphRelationReviewError(
                f"R2 relation review expects one selected hop: {case_id}"
            )
        if not set(selected_relations).issubset(ALLOWED_RELATION_TYPES):
            raise SkillGraphRelationReviewError(
                f"selected relation is outside the graph contract: {case_id}"
            )
        if set(selected_relations).intersection(label["accepted_relation_types"]):
            raise SkillGraphRelationReviewError(
                f"semantic failure contradicts accepted relations: {case_id}"
            )
        candidates = _candidate_edges(
            snapshot,
            label["source_skill_id"],
            label["target_skill_id"],
        )
        if not candidates or selected_relations[0] not in {
            str(edge["relation_type"]) for edge in candidates
        }:
            raise SkillGraphRelationReviewError(
                f"selected relation has no exact graph evidence: {case_id}"
            )
        issue_type = (
            "multi_relation_ambiguity"
            if len(candidates) > 1
            else "semantic_label_mismatch"
        )
        source_node = nodes[label["source_skill_id"]]
        target_node = nodes[label["target_skill_id"]]
        owner_keys = list(
            dict.fromkeys(
                [str(source_node["domain_dir"]), str(target_node["domain_dir"])]
            )
        )
        items.append(
            {
                "rank": len(items) + 1,
                "review_id": _review_id(
                    graph_build_id=index.graph_build_id,
                    suite_content_sha256=suite_hash,
                    case_id=case_id,
                ),
                "case_id": case_id,
                "issue_type": issue_type,
                "status": "pending_owner_review",
                "source_skill_id": label["source_skill_id"],
                "target_skill_id": label["target_skill_id"],
                "candidate_edge_count": len(candidates),
                "candidate_relation_types": sorted(
                    {str(edge["relation_type"]) for edge in candidates}
                ),
                "candidate_edges": candidates,
                "selected_runtime_relation_types": selected_relations,
                "selected_runtime_relation_authoritative": False,
                "frozen_label": {
                    "accepted_relation_types": list(
                        label["accepted_relation_types"]
                    ),
                    "rationale": label["rationale"],
                    "business_owner_validated": False,
                },
                "owner_route": {
                    "primary_owner_key": owner_keys[0],
                    "co_review_owner_keys": owner_keys[1:],
                    "basis": "source_domain_primary_target_domain_co_review",
                },
                "source_evidence": {
                    "source_path": source_node["source_path"],
                    "target_path": target_node["source_path"],
                    "graph_build_id": index.graph_build_id,
                    "evaluation_id": report["evaluation_id"],
                    "evidence_grade": RELATION_REVIEW_EVIDENCE_GRADE,
                },
                "allowed_decisions": [
                    "confirm_existing_relation_and_correct_label",
                    "select_canonical_relation_in_separate_remediation_gate",
                    "correct_direction_in_separate_remediation_gate",
                    "remove_invalid_claim_in_separate_remediation_gate",
                    "defer_with_owner_note",
                ],
                "owner_decision": {
                    "decision": None,
                    "canonical_relation_type": None,
                    "canonical_direction": None,
                    "owner": None,
                    "owner_note": None,
                },
                "auto_mutation_allowed": False,
            }
        )

    queue: dict[str, Any] = {
        "schema_version": RELATION_REVIEW_QUEUE_SCHEMA_VERSION,
        "generated_at": generated_at,
        "evidence_grade": RELATION_REVIEW_EVIDENCE_GRADE,
        "graph_build_id": index.graph_build_id,
        "graph_content_sha256": snapshot["content_sha256"],
        "suite_id": suite["suite_id"],
        "suite_content_sha256": suite_hash,
        "evaluation_id": report["evaluation_id"],
        "evaluation_functional_digest_sha256": report[
            "functional_digest_sha256"
        ],
        "source_gate_status": report["gate"]["status"],
        "result": "owner_review_required" if items else "no_relation_review_items",
        "mutation_policy": {
            "auto_mutation_allowed": False,
            "mutation_performed": False,
            "required_gate": "explicit_owner_decision_per_item_then_separate_remediation",
        },
        "stats": {
            "failed_semantic_path_cases": len(items),
            "semantic_label_mismatch_items": sum(
                item["issue_type"] == "semantic_label_mismatch" for item in items
            ),
            "multi_relation_ambiguity_items": sum(
                item["issue_type"] == "multi_relation_ambiguity" for item in items
            ),
            "pending_owner_review_items": len(items),
            "review_items": len(items),
        },
        "items": items,
    }
    queue["content_sha256"] = _queue_digest(queue)
    return queue


def _queue_digest(queue: Mapping[str, Any]) -> str:
    payload = {key: value for key, value in queue.items() if key != "content_sha256"}
    return _sha256_json(payload)


def verify_relation_review_queue_hash(queue: Mapping[str, Any]) -> bool:
    expected = queue.get("content_sha256")
    return (
        queue.get("schema_version") == RELATION_REVIEW_QUEUE_SCHEMA_VERSION
        and isinstance(expected, str)
        and expected == _queue_digest(queue)
    )


def _spreadsheet_safe(value: object) -> str:
    text = str(value or "")
    return "'" + text if text.startswith(("=", "+", "-", "@")) else text


def render_relation_review_csv(queue: Mapping[str, Any]) -> str:
    if not verify_relation_review_queue_hash(queue):
        raise SkillGraphRelationReviewError("relation review queue hash is invalid")
    fields = [
        "rank",
        "review_id",
        "case_id",
        "issue_type",
        "primary_owner_key",
        "co_review_owner_keys",
        "source_skill_id",
        "target_skill_id",
        "candidate_relation_types",
        "candidate_edges_json",
        "selected_runtime_relation_types",
        "accepted_relation_types",
        "label_rationale",
        "allowed_decisions",
        "decision",
        "canonical_relation_type",
        "canonical_direction",
        "owner",
        "owner_note",
        "status",
    ]
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    for item in queue["items"]:
        writer.writerow(
            {
                "rank": item["rank"],
                "review_id": _spreadsheet_safe(item["review_id"]),
                "case_id": _spreadsheet_safe(item["case_id"]),
                "issue_type": item["issue_type"],
                "primary_owner_key": _spreadsheet_safe(
                    item["owner_route"]["primary_owner_key"]
                ),
                "co_review_owner_keys": ";".join(
                    item["owner_route"]["co_review_owner_keys"]
                ),
                "source_skill_id": _spreadsheet_safe(item["source_skill_id"]),
                "target_skill_id": _spreadsheet_safe(item["target_skill_id"]),
                "candidate_relation_types": ";".join(
                    item["candidate_relation_types"]
                ),
                "candidate_edges_json": _spreadsheet_safe(
                    _canonical_json(item["candidate_edges"])
                ),
                "selected_runtime_relation_types": ";".join(
                    item["selected_runtime_relation_types"]
                ),
                "accepted_relation_types": ";".join(
                    item["frozen_label"]["accepted_relation_types"]
                ),
                "label_rationale": _spreadsheet_safe(
                    item["frozen_label"]["rationale"]
                ),
                "allowed_decisions": ";".join(item["allowed_decisions"]),
                "decision": "",
                "canonical_relation_type": "",
                "canonical_direction": "",
                "owner": "",
                "owner_note": "",
                "status": item["status"],
            }
        )
    return buffer.getvalue()


def render_relation_review_summary(queue: Mapping[str, Any]) -> str:
    if not verify_relation_review_queue_hash(queue):
        raise SkillGraphRelationReviewError("relation review queue hash is invalid")
    stats = queue["stats"]
    lines = [
        "# P0-8D-R2 Skill Graph 关系 owner 审阅补充队列",
        "",
        f"- Graph build：`{queue['graph_build_id']}`",
        f"- Shadow evaluation：`{queue['evaluation_id']}`",
        f"- Evidence：`{queue['evidence_grade']}`",
        f"- Queue SHA-256：`{queue['content_sha256']}`",
        f"- 待 owner 裁决：{stats['review_items']} 项",
        "- 边界：本队列不选择正确关系、不改边、不改 Skill；任何决定仍需独立 remediation 门禁。",
        "",
        "## 汇总",
        "",
        "| 类别 | 数量 |",
        "|---|---:|",
        f"| 单关系与冻结标签不一致 | {stats['semantic_label_mismatch_items']} |",
        f"| 同端点多关系/双向歧义 | {stats['multi_relation_ambiguity_items']} |",
        "",
        "## 待裁决项",
        "",
        "| Rank | Case | Issue | 端点 | 候选关系 | 冻结标签 | Owner route | Status |",
        "|---:|---|---|---|---|---|---|---|",
    ]
    for item in queue["items"]:
        endpoints = f"`{item['source_skill_id']}` → `{item['target_skill_id']}`"
        candidates = ", ".join(item["candidate_relation_types"])
        accepted = ", ".join(item["frozen_label"]["accepted_relation_types"])
        lines.append(
            f"| {item['rank']} | `{item['case_id']}` | {item['issue_type']} | "
            f"{endpoints} | {candidates} | {accepted} | "
            f"`{item['owner_route']['primary_owner_key']}` | {item['status']} |"
        )
    lines.extend(
        [
            "",
            "完整候选边、provenance、允许决策及空白 owner 字段以同目录 JSON/CSV 为准。",
            "",
        ]
    )
    return "\n".join(lines)


def _atomic_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def write_relation_review_artifacts(
    *,
    queue: Mapping[str, Any],
    output_dir: Path,
    repository_root: Path,
) -> dict[str, Path]:
    if not verify_relation_review_queue_hash(queue):
        raise SkillGraphRelationReviewError("relation review queue hash is invalid")
    root = repository_root.resolve()
    output = output_dir.resolve()
    if not output.is_relative_to(root):
        raise SkillGraphRelationReviewError(
            "output directory must stay inside repository root"
        )
    playbook = (root / "playbook").resolve()
    if output == playbook or output.is_relative_to(playbook):
        raise SkillGraphRelationReviewError(
            "relation review artifacts cannot be written into generated playbook"
        )
    queue_path = output / "skill-graph-relation-owner-review-queue.json"
    csv_path = output / "skill-graph-relation-owner-review.csv"
    summary_path = output / "skill-graph-relation-owner-review-summary.md"
    _atomic_write(
        queue_path,
        json.dumps(queue, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
    )
    _atomic_write(csv_path, render_relation_review_csv(queue))
    _atomic_write(summary_path, render_relation_review_summary(queue))
    return {
        "queue_json": queue_path,
        "owner_review_csv": csv_path,
        "owner_summary_markdown": summary_path,
    }
