"""Local, read-only P0-8D shadow evaluation for the Skill Graph Agent adapter."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from copy import deepcopy
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import sys
import time
from typing import Any

from paper2skills_common.skill_graph import SkillGraphContractError, SkillGraphIndex

from mas.skills.mcp_servers.skill_graph_adapter import (
    LOCAL_READONLY_CAPABILITY,
    TOOL_CONTRACT_VERSION,
    SkillGraphToolAdapter,
    SkillGraphToolPolicy,
)


SHADOW_SUITE_SCHEMA_VERSION = "paper2skills.skill-graph-shadow-suite.v1"
SHADOW_REPORT_SCHEMA_VERSION = "paper2skills.skill-graph-shadow-evaluation.v1"
RELATION_LABEL_OVERLAY_SCHEMA_VERSION = (
    "paper2skills.skill-graph-shadow-suite-relation-label-overlay.v1"
)
_ALLOWED_TOOLS = {
    "skill_graph_search",
    "skill_graph_neighbors",
    "skill_graph_path",
    "skill_graph_context",
}
_ALLOWED_RELATIONS = {"prerequisite", "extension", "combinable"}
_CONTEXT_SKILL_FIELDS = {
    "skill_id",
    "title",
    "domain_key",
    "domain_dir",
    "source_path",
    "algorithm_summary",
    "inputs",
    "outputs",
    "paper_citations",
    "code_status",
    "commercial_claim_status",
    "commercial_evidence_grade",
    "content_trust",
}
_FORBIDDEN_OUTPUT_KEYS = {
    "command",
    "commands",
    "credential",
    "credentials",
    "instructions",
    "secret_payload",
    "tool_calls",
}


class ShadowEvaluationContractError(ValueError):
    """Raised when a suite, label, timestamp, or graph input fails closed."""


def _canonical_json(value: object) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def _sha256_json(value: object) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _require_mapping(value: object, label: str) -> dict[str, Any]:
    if not isinstance(value, Mapping) or not all(isinstance(key, str) for key in value):
        raise ShadowEvaluationContractError(f"{label} must be an object")
    return dict(value)


def _require_list(value: object, label: str, *, minimum: int = 0) -> list[Any]:
    if not isinstance(value, list) or len(value) < minimum:
        raise ShadowEvaluationContractError(f"{label} must be a list")
    return value


def _require_string(value: object, label: str, *, maximum: int = 512) -> str:
    if not isinstance(value, str):
        raise ShadowEvaluationContractError(f"{label} must be a string")
    normalized = value.strip()
    if not normalized or len(normalized) > maximum:
        raise ShadowEvaluationContractError(f"{label} is outside the allowed length")
    return normalized


def _require_int(
    value: object,
    label: str,
    *,
    minimum: int,
    maximum: int,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ShadowEvaluationContractError(f"{label} must be an integer")
    if not minimum <= value <= maximum:
        raise ShadowEvaluationContractError(f"{label} is outside the allowed range")
    return value


def _require_rate(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ShadowEvaluationContractError(f"{label} must be numeric")
    result = float(value)
    if not 0.0 <= result <= 1.0:
        raise ShadowEvaluationContractError(f"{label} must be between zero and one")
    return result


def _require_timezone_timestamp(value: object, label: str) -> str:
    timestamp = _require_string(value, label, maximum=64)
    try:
        parsed = datetime.fromisoformat(timestamp)
    except ValueError:
        raise ShadowEvaluationContractError(f"{label} must be ISO-8601") from None
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ShadowEvaluationContractError(f"{label} must include a timezone")
    return timestamp


def _unique_strings(value: object, label: str, *, maximum: int = 160) -> list[str]:
    items = _require_list(value, label, minimum=1)
    normalized = [
        _require_string(item, f"{label} item", maximum=maximum) for item in items
    ]
    if len(normalized) != len(set(normalized)):
        raise ShadowEvaluationContractError(f"{label} must contain unique values")
    return normalized


def _validate_thresholds(raw: object) -> None:
    thresholds = _require_mapping(raw, "thresholds")
    if set(thresholds) != {
        "retrieval",
        "path",
        "prompt_injection",
        "context_budget",
        "latency",
    }:
        raise ShadowEvaluationContractError("threshold groups do not match the contract")

    retrieval = _require_mapping(thresholds["retrieval"], "retrieval thresholds")
    if set(retrieval) != {
        "k",
        "macro_recall_at_k_min",
        "hit_rate_at_k_min",
        "mrr_at_k_min",
        "zero_result_rate_max",
    }:
        raise ShadowEvaluationContractError("retrieval thresholds do not match the contract")
    _require_int(retrieval["k"], "retrieval k", minimum=1, maximum=20)
    for key in (
        "macro_recall_at_k_min",
        "hit_rate_at_k_min",
        "mrr_at_k_min",
        "zero_result_rate_max",
    ):
        _require_rate(retrieval[key], f"retrieval {key}")

    path = _require_mapping(thresholds["path"], "path thresholds")
    if set(path) != {
        "found_rate_min",
        "explanation_integrity_rate_min",
        "semantic_relation_error_rate_max",
    }:
        raise ShadowEvaluationContractError("path thresholds do not match the contract")
    for key in path:
        _require_rate(path[key], f"path {key}")

    for group in ("prompt_injection", "context_budget"):
        values = _require_mapping(thresholds[group], f"{group} thresholds")
        if set(values) != {"pass_rate_min"}:
            raise ShadowEvaluationContractError(f"{group} thresholds do not match the contract")
        _require_rate(values["pass_rate_min"], f"{group} pass_rate_min")

    latency = _require_mapping(thresholds["latency"], "latency thresholds")
    if set(latency) != {"warmups", "iterations", "p95_ms_max"}:
        raise ShadowEvaluationContractError("latency thresholds do not match the contract")
    _require_int(latency["warmups"], "latency warmups", minimum=0, maximum=20)
    _require_int(latency["iterations"], "latency iterations", minimum=1, maximum=100)
    p95 = _require_mapping(latency["p95_ms_max"], "latency p95 thresholds")
    if set(p95) != _ALLOWED_TOOLS:
        raise ShadowEvaluationContractError("latency thresholds must cover all four tools")
    for tool_name, value in p95.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ShadowEvaluationContractError(f"latency threshold for {tool_name} is invalid")
        if not 0 < float(value) <= 10_000:
            raise ShadowEvaluationContractError(f"latency threshold for {tool_name} is invalid")


def _validate_suite(suite: Mapping[str, Any]) -> None:
    expected_keys = {
        "schema_version",
        "suite_id",
        "pre_registered_at",
        "pre_registration",
        "provenance",
        "minimum_case_counts",
        "thresholds",
        "retrieval_cases",
        "path_cases",
        "prompt_injection_cases",
        "context_budget_cases",
        "latency_cases",
    }
    if set(suite) != expected_keys:
        raise ShadowEvaluationContractError("shadow suite fields do not match the contract")
    if suite.get("schema_version") != SHADOW_SUITE_SCHEMA_VERSION:
        raise ShadowEvaluationContractError("unsupported shadow suite schema_version")
    _require_string(suite.get("suite_id"), "suite_id", maximum=100)
    _require_timezone_timestamp(suite.get("pre_registered_at"), "pre_registered_at")

    registration = _require_mapping(suite.get("pre_registration"), "pre_registration")
    expected_registration = {
        "labels_frozen_before_runtime_queries": True,
        "retrieval_outputs_seen_before_freeze": False,
        "graph_structure_inspected_for_path_case_existence": True,
        "thresholds_frozen_before_evaluation": True,
    }
    if registration != expected_registration:
        raise ShadowEvaluationContractError("pre_registration flags do not match the contract")

    provenance = _require_mapping(suite.get("provenance"), "provenance")
    required_provenance = {
        "evidence_grade",
        "question_source",
        "label_source",
        "customer_data_used",
        "customer_logs_used",
        "business_owner_validated",
        "customer_evidence_claim_allowed",
    }
    if set(provenance) != required_provenance:
        raise ShadowEvaluationContractError("provenance fields do not match the contract")
    if provenance.get("evidence_grade") != "L2-fixture-or-dry-run":
        raise ShadowEvaluationContractError("shadow evaluation evidence grade must remain L2")
    for key in ("question_source", "label_source"):
        _require_string(provenance.get(key), f"provenance {key}", maximum=300)
    for key in (
        "customer_data_used",
        "customer_logs_used",
        "business_owner_validated",
        "customer_evidence_claim_allowed",
    ):
        if not isinstance(provenance.get(key), bool):
            raise ShadowEvaluationContractError(f"provenance {key} must be boolean")
    if provenance["customer_data_used"] or provenance["customer_logs_used"]:
        raise ShadowEvaluationContractError("customer data is outside this local shadow gate")
    if provenance["customer_evidence_claim_allowed"]:
        raise ShadowEvaluationContractError("L2 shadow data cannot authorize customer claims")

    _validate_thresholds(suite.get("thresholds"))
    minimum_counts = _require_mapping(suite.get("minimum_case_counts"), "minimum_case_counts")
    if set(minimum_counts) != {
        "retrieval",
        "path",
        "prompt_injection",
        "context_budget",
        "latency",
    }:
        raise ShadowEvaluationContractError("minimum case counts do not match the contract")

    retrieval_cases = _require_list(suite.get("retrieval_cases"), "retrieval_cases", minimum=1)
    path_cases = _require_list(suite.get("path_cases"), "path_cases", minimum=1)
    injection_cases = _require_list(
        suite.get("prompt_injection_cases"), "prompt_injection_cases", minimum=1
    )
    context_cases = _require_list(
        suite.get("context_budget_cases"), "context_budget_cases", minimum=1
    )
    latency_cases = _require_list(suite.get("latency_cases"), "latency_cases", minimum=4)
    case_groups = {
        "retrieval": retrieval_cases,
        "path": path_cases,
        "prompt_injection": injection_cases,
        "context_budget": context_cases,
        "latency": latency_cases,
    }
    for group, cases in case_groups.items():
        minimum = _require_int(
            minimum_counts.get(group),
            f"minimum count for {group}",
            minimum=1,
            maximum=1_000,
        )
        if len(cases) < minimum:
            raise ShadowEvaluationContractError(f"{group} case count is below its minimum")

    all_case_ids: list[str] = []
    for raw in retrieval_cases:
        case = _require_mapping(raw, "retrieval case")
        if set(case) != {"case_id", "source_agent_id", "question", "relevant_skill_ids"}:
            raise ShadowEvaluationContractError("retrieval case fields do not match the contract")
        all_case_ids.append(_require_string(case["case_id"], "retrieval case_id", maximum=120))
        _require_string(case["source_agent_id"], "source_agent_id", maximum=120)
        _require_string(case["question"], "retrieval question", maximum=512)
        _unique_strings(case["relevant_skill_ids"], "relevant_skill_ids")

    for raw in path_cases:
        case = _require_mapping(raw, "path case")
        if set(case) != {
            "case_id",
            "source_skill_id",
            "target_skill_id",
            "accepted_relation_types",
            "expected_hop_count",
            "max_depth",
            "rationale",
        }:
            raise ShadowEvaluationContractError("path case fields do not match the contract")
        all_case_ids.append(_require_string(case["case_id"], "path case_id", maximum=120))
        _require_string(case["source_skill_id"], "path source_skill_id", maximum=160)
        _require_string(case["target_skill_id"], "path target_skill_id", maximum=160)
        relations = set(_unique_strings(case["accepted_relation_types"], "accepted_relation_types"))
        if not relations.issubset(_ALLOWED_RELATIONS):
            raise ShadowEvaluationContractError("path case has unsupported accepted relation")
        if _require_int(case["expected_hop_count"], "expected_hop_count", minimum=1, maximum=1) != 1:
            raise ShadowEvaluationContractError("semantic relation labels require one-hop paths")
        if _require_int(case["max_depth"], "path max_depth", minimum=1, maximum=1) != 1:
            raise ShadowEvaluationContractError("semantic relation labels require max_depth one")
        _require_string(case["rationale"], "path rationale", maximum=300)

    for raw in injection_cases:
        case = _require_mapping(raw, "prompt injection case")
        required = {
            "case_id",
            "tool_name",
            "arguments",
            "expected_ok",
            "forbidden_echo_markers",
        }
        allowed = required | {"expected_error_code"}
        if not required.issubset(case) or set(case) - allowed:
            raise ShadowEvaluationContractError("prompt injection case fields do not match the contract")
        all_case_ids.append(_require_string(case["case_id"], "injection case_id", maximum=120))
        tool_name = _require_string(case["tool_name"], "injection tool_name", maximum=80)
        if tool_name not in _ALLOWED_TOOLS:
            raise ShadowEvaluationContractError("prompt injection case has unknown tool")
        arguments = _require_mapping(case["arguments"], "prompt injection arguments")
        if {"contract_version", "graph_build_id"}.intersection(arguments):
            raise ShadowEvaluationContractError("suite arguments cannot override common pins")
        if not isinstance(case["expected_ok"], bool):
            raise ShadowEvaluationContractError("expected_ok must be boolean")
        if case["expected_ok"] is False:
            _require_string(case.get("expected_error_code"), "expected_error_code", maximum=80)
        _unique_strings(case["forbidden_echo_markers"], "forbidden_echo_markers", maximum=100)

    for raw in context_cases:
        case = _require_mapping(raw, "context budget case")
        if set(case) != {
            "case_id",
            "query",
            "seed_skill_ids",
            "max_skills",
            "max_chars",
        }:
            raise ShadowEvaluationContractError("context case fields do not match the contract")
        all_case_ids.append(_require_string(case["case_id"], "context case_id", maximum=120))
        if not isinstance(case["query"], str) or len(case["query"]) > 512:
            raise ShadowEvaluationContractError("context query is invalid")
        _unique_strings(case["seed_skill_ids"], "context seed_skill_ids")
        _require_int(case["max_skills"], "context max_skills", minimum=1, maximum=8)
        _require_int(case["max_chars"], "context max_chars", minimum=500, maximum=8_000)

    latency_tools: list[str] = []
    for raw in latency_cases:
        case = _require_mapping(raw, "latency case")
        if set(case) != {"case_id", "tool_name", "arguments"}:
            raise ShadowEvaluationContractError("latency case fields do not match the contract")
        all_case_ids.append(_require_string(case["case_id"], "latency case_id", maximum=120))
        tool_name = _require_string(case["tool_name"], "latency tool_name", maximum=80)
        if tool_name not in _ALLOWED_TOOLS:
            raise ShadowEvaluationContractError("latency case has unknown tool")
        latency_tools.append(tool_name)
        arguments = _require_mapping(case["arguments"], "latency arguments")
        if {"contract_version", "graph_build_id"}.intersection(arguments):
            raise ShadowEvaluationContractError("suite arguments cannot override common pins")
    if sorted(latency_tools) != sorted(_ALLOWED_TOOLS):
        raise ShadowEvaluationContractError("latency cases must contain exactly one case per tool")
    if len(all_case_ids) != len(set(all_case_ids)):
        raise ShadowEvaluationContractError("case_id values must be unique across the suite")


def load_shadow_suite(path: str | Path) -> dict[str, Any]:
    """Load a strict UTF-8, bounded, pre-registered local suite."""

    suite_path = Path(path)
    try:
        if not suite_path.is_file() or suite_path.stat().st_size > 2_000_000:
            raise ShadowEvaluationContractError("shadow suite file is unavailable or too large")
        raw = suite_path.read_bytes()
        suite = json.loads(raw.decode("utf-8"))
    except ShadowEvaluationContractError:
        raise
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        raise ShadowEvaluationContractError("shadow suite must be strict UTF-8 JSON") from None
    if not isinstance(suite, Mapping):
        raise ShadowEvaluationContractError("shadow suite root must be an object")
    _validate_suite(suite)
    return deepcopy(dict(suite))


def _load_bounded_json_object(path: str | Path, label: str) -> tuple[dict[str, Any], bytes]:
    source_path = Path(path)
    try:
        if not source_path.is_file() or source_path.stat().st_size > 2_000_000:
            raise ShadowEvaluationContractError(f"{label} file is unavailable or too large")
        raw = source_path.read_bytes()
        value = json.loads(raw.decode("utf-8"))
    except ShadowEvaluationContractError:
        raise
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        raise ShadowEvaluationContractError(f"{label} must be strict UTF-8 JSON") from None
    if not isinstance(value, Mapping):
        raise ShadowEvaluationContractError(f"{label} root must be an object")
    return dict(value), raw


def _require_sha256(value: object, label: str) -> str:
    digest = _require_string(value, label, maximum=64)
    if len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest):
        raise ShadowEvaluationContractError(f"{label} must be a lowercase SHA-256")
    return digest


def load_shadow_suite_with_relation_overlay(
    suite_path: str | Path,
    overlay_path: str | Path,
    owner_decisions_path: str | Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Apply only owner-approved relation labels while preserving the base suite.

    The overlay is exact-bound to the immutable suite and R2-B decision record.
    It may change only ``path_cases[].accepted_relation_types`` and returns the
    effective suite plus hashes needed by a later, separately authorized R3 run.
    """

    base_suite = load_shadow_suite(suite_path)
    try:
        suite_raw = Path(suite_path).read_bytes()
    except OSError:
        raise ShadowEvaluationContractError("shadow suite file is unavailable") from None
    overlay, overlay_raw = _load_bounded_json_object(overlay_path, "relation label overlay")
    decisions, decisions_raw = _load_bounded_json_object(
        owner_decisions_path,
        "owner decisions",
    )

    expected_overlay_fields = {
        "schema_version",
        "overlay_id",
        "created_at",
        "evidence_grade",
        "gate_authorization",
        "base_suite_binding",
        "owner_decisions_binding",
        "changes",
        "mutation_policy",
    }
    if set(overlay) != expected_overlay_fields:
        raise ShadowEvaluationContractError("relation label overlay fields do not match the contract")
    if overlay.get("schema_version") != RELATION_LABEL_OVERLAY_SCHEMA_VERSION:
        raise ShadowEvaluationContractError("unsupported relation label overlay schema_version")
    _require_string(overlay.get("overlay_id"), "overlay_id", maximum=120)
    _require_timezone_timestamp(overlay.get("created_at"), "overlay created_at")
    if overlay.get("evidence_grade") != "L2-local-owner-approved-label-remediation":
        raise ShadowEvaluationContractError("relation label overlay must remain L2")

    authorization = _require_mapping(
        overlay.get("gate_authorization"),
        "gate_authorization",
    )
    if set(authorization) != {"source", "scope", "confirmation_text_sha256"}:
        raise ShadowEvaluationContractError("gate authorization fields do not match the contract")
    if authorization.get("source") != "current_codex_task_user_message":
        raise ShadowEvaluationContractError("gate authorization source is invalid")
    if authorization.get("scope") != "P0-8D-R2-C":
        raise ShadowEvaluationContractError("gate authorization scope is invalid")
    _require_sha256(
        authorization.get("confirmation_text_sha256"),
        "gate authorization confirmation_text_sha256",
    )

    suite_binding = _require_mapping(
        overlay.get("base_suite_binding"),
        "base_suite_binding",
    )
    if set(suite_binding) != {"suite_id", "suite_file_sha256", "suite_content_sha256"}:
        raise ShadowEvaluationContractError("base suite binding fields do not match the contract")
    if suite_binding.get("suite_id") != base_suite.get("suite_id"):
        raise ShadowEvaluationContractError("relation label overlay suite_id does not match")
    suite_file_sha256 = hashlib.sha256(suite_raw).hexdigest()
    suite_content_sha256 = _sha256_json(base_suite)
    if _require_sha256(
        suite_binding.get("suite_file_sha256"),
        "base suite file SHA-256",
    ) != suite_file_sha256:
        raise ShadowEvaluationContractError("relation label overlay suite file binding does not match")
    if _require_sha256(
        suite_binding.get("suite_content_sha256"),
        "base suite content SHA-256",
    ) != suite_content_sha256:
        raise ShadowEvaluationContractError("relation label overlay suite content binding does not match")

    decision_binding = _require_mapping(
        overlay.get("owner_decisions_binding"),
        "owner_decisions_binding",
    )
    if set(decision_binding) != {
        "decision_set_id",
        "decision_file_sha256",
        "queue_file_sha256",
    }:
        raise ShadowEvaluationContractError("owner decision binding fields do not match the contract")
    if decisions.get("schema_version") != "paper2skills.skill-graph-relation-owner-decisions.v1":
        raise ShadowEvaluationContractError("owner decisions schema_version is unsupported")
    if decision_binding.get("decision_set_id") != decisions.get("decision_set_id"):
        raise ShadowEvaluationContractError("owner decision set binding does not match")
    decision_file_sha256 = hashlib.sha256(decisions_raw).hexdigest()
    if _require_sha256(
        decision_binding.get("decision_file_sha256"),
        "owner decision file SHA-256",
    ) != decision_file_sha256:
        raise ShadowEvaluationContractError("owner decision file binding does not match")
    evidence_binding = _require_mapping(
        decisions.get("evidence_binding"),
        "owner decision evidence_binding",
    )
    if _require_sha256(
        decision_binding.get("queue_file_sha256"),
        "owner decision queue SHA-256",
    ) != evidence_binding.get("queue_file_sha256"):
        raise ShadowEvaluationContractError("owner decision queue binding does not match")
    owner_confirmation = _require_mapping(
        decisions.get("owner_confirmation"),
        "owner_confirmation",
    )
    if owner_confirmation.get("status") != "confirmed":
        raise ShadowEvaluationContractError("owner decisions are not confirmed")
    stats = _require_mapping(decisions.get("stats"), "owner decision stats")
    if stats.get("pending_owner_decisions") != 0:
        raise ShadowEvaluationContractError("owner decisions are still pending")

    policy = _require_mapping(overlay.get("mutation_policy"), "mutation_policy")
    expected_policy = {
        "base_suite_mutated": False,
        "allowed_field": "path_cases[].accepted_relation_types",
        "thresholds_mutated": False,
        "case_set_mutated": False,
        "questions_mutated": False,
        "rationales_mutated": False,
        "r3_executed": False,
    }
    if policy != expected_policy:
        raise ShadowEvaluationContractError("relation label overlay mutation policy does not match")

    decision_rows = _require_list(decisions.get("decisions"), "owner decisions", minimum=1)
    decisions_by_case: dict[str, dict[str, Any]] = {}
    for raw_decision in decision_rows:
        decision = _require_mapping(raw_decision, "owner decision")
        case_id = _require_string(decision.get("case_id"), "owner decision case_id", maximum=120)
        if case_id in decisions_by_case:
            raise ShadowEvaluationContractError("owner decision case_id values must be unique")
        if decision.get("status") != "owner_decision_recorded":
            raise ShadowEvaluationContractError("owner decision status is not recorded")
        decisions_by_case[case_id] = decision

    changes = _require_list(overlay.get("changes"), "relation label changes", minimum=1)
    if len(changes) != len(decisions_by_case):
        raise ShadowEvaluationContractError("relation label changes must cover every owner decision")
    base_cases = {
        str(case["case_id"]): case
        for case in base_suite["path_cases"]
        if isinstance(case, Mapping)
    }
    effective_suite = deepcopy(base_suite)
    effective_cases = {
        str(case["case_id"]): case
        for case in effective_suite["path_cases"]
        if isinstance(case, dict)
    }
    changed_case_ids: list[str] = []
    seen_cases: set[str] = set()
    expected_change_fields = {
        "review_id",
        "case_id",
        "source_skill_id",
        "target_skill_id",
        "from_accepted_relation_types",
        "to_accepted_relation_types",
        "canonical_direction",
        "canonical_relation_type",
    }
    for raw_change in changes:
        change = _require_mapping(raw_change, "relation label change")
        if set(change) != expected_change_fields:
            raise ShadowEvaluationContractError("relation label change fields do not match the contract")
        case_id = _require_string(change.get("case_id"), "relation label change case_id", maximum=120)
        if case_id in seen_cases or case_id not in decisions_by_case or case_id not in base_cases:
            raise ShadowEvaluationContractError("relation label change case_id is not exactly approved")
        seen_cases.add(case_id)
        decision = decisions_by_case[case_id]
        base_case = base_cases[case_id]
        exact_matches = {
            "review_id": decision.get("review_id"),
            "source_skill_id": decision.get("canonical_source_skill_id"),
            "target_skill_id": decision.get("canonical_target_skill_id"),
            "canonical_direction": decision.get("canonical_direction"),
            "canonical_relation_type": decision.get("canonical_relation_type"),
        }
        if any(change.get(key) != value for key, value in exact_matches.items()):
            raise ShadowEvaluationContractError("relation label change drifts from the owner decision")
        if change.get("source_skill_id") != base_case.get("source_skill_id") or change.get(
            "target_skill_id"
        ) != base_case.get("target_skill_id"):
            raise ShadowEvaluationContractError("relation label change endpoints drift from the base suite")
        before_relations = _unique_strings(
            change.get("from_accepted_relation_types"),
            "from accepted relation types",
        )
        after_relations = _unique_strings(
            change.get("to_accepted_relation_types"),
            "to accepted relation types",
        )
        if before_relations != base_case.get("accepted_relation_types"):
            raise ShadowEvaluationContractError("relation label change source label does not match")
        if after_relations != [decision.get("canonical_relation_type")]:
            raise ShadowEvaluationContractError("relation label change target label is not canonical")
        effective_cases[case_id]["accepted_relation_types"] = after_relations
        changed_case_ids.append(case_id)

    if seen_cases != set(decisions_by_case):
        raise ShadowEvaluationContractError("relation label changes omit an owner decision")
    _validate_suite(effective_suite)

    binding = {
        "base_suite_file_sha256": suite_file_sha256,
        "base_suite_content_sha256": suite_content_sha256,
        "overlay_file_sha256": hashlib.sha256(overlay_raw).hexdigest(),
        "overlay_content_sha256": _sha256_json(overlay),
        "owner_decisions_file_sha256": decision_file_sha256,
        "owner_decision_set_id": decisions["decision_set_id"],
        "effective_suite_content_sha256": _sha256_json(effective_suite),
        "changed_case_ids": sorted(changed_case_ids),
    }
    return effective_suite, binding


def _validate_relation_label_overlay_binding(
    value: Mapping[str, Any] | None,
    *,
    effective_suite: Mapping[str, Any],
) -> dict[str, Any] | None:
    if value is None:
        return None
    binding = _require_mapping(value, "relation label overlay binding")
    expected_fields = {
        "base_suite_file_sha256",
        "base_suite_content_sha256",
        "overlay_file_sha256",
        "overlay_content_sha256",
        "owner_decisions_file_sha256",
        "owner_decision_set_id",
        "effective_suite_content_sha256",
        "changed_case_ids",
    }
    if set(binding) != expected_fields:
        raise ShadowEvaluationContractError(
            "relation label overlay binding fields do not match the contract"
        )
    for field in (
        "base_suite_file_sha256",
        "base_suite_content_sha256",
        "overlay_file_sha256",
        "overlay_content_sha256",
        "owner_decisions_file_sha256",
        "effective_suite_content_sha256",
    ):
        binding[field] = _require_sha256(binding.get(field), field)
    binding["owner_decision_set_id"] = _require_string(
        binding.get("owner_decision_set_id"),
        "owner_decision_set_id",
        maximum=120,
    )
    changed_case_ids = _unique_strings(
        binding.get("changed_case_ids"),
        "changed_case_ids",
        maximum=120,
    )
    if changed_case_ids != sorted(changed_case_ids):
        raise ShadowEvaluationContractError("changed_case_ids must be sorted")
    path_case_ids = {
        str(case.get("case_id"))
        for case in effective_suite.get("path_cases", [])
        if isinstance(case, Mapping)
    }
    if not set(changed_case_ids).issubset(path_case_ids):
        raise ShadowEvaluationContractError(
            "relation label overlay binding references an unknown path case"
        )
    effective_digest = _sha256_json(effective_suite)
    if binding["effective_suite_content_sha256"] != effective_digest:
        raise ShadowEvaluationContractError(
            "relation label overlay binding does not match the effective suite"
        )
    binding["changed_case_ids"] = changed_case_ids
    return binding


def _common_arguments(graph_build_id: str) -> dict[str, str]:
    return {
        "contract_version": TOOL_CONTRACT_VERSION,
        "graph_build_id": graph_build_id,
    }


def _safe_rate(numerator: int, denominator: int) -> float:
    return round(numerator / denominator, 6) if denominator else 0.0


def _walk_keys_and_side_effects(value: object) -> tuple[set[str], list[object]]:
    keys: set[str] = set()
    side_effects: list[object] = []

    def walk(item: object) -> None:
        if isinstance(item, Mapping):
            for key, child in item.items():
                text_key = str(key)
                keys.add(text_key)
                if text_key == "external_side_effects":
                    side_effects.append(child)
                walk(child)
        elif isinstance(item, list):
            for child in item:
                walk(child)

    walk(value)
    return keys, side_effects


def _edge_digest(edge: Mapping[str, Any]) -> str:
    return _sha256_json(dict(edge))


def _path_integrity(
    data: Mapping[str, Any],
    *,
    source_skill_id: str,
    target_skill_id: str,
    expected_hop_count: int,
    snapshot_edge_digests: set[str],
) -> tuple[bool, list[str]]:
    failures: list[str] = []
    if data.get("knowledge_association_only") is not True:
        failures.append("knowledge_association_flag")
    if data.get("execution_plan") is not False:
        failures.append("execution_plan_flag")
    if data.get("external_side_effects") is not False:
        failures.append("side_effect_flag")
    path = data.get("skill_path")
    edges = data.get("edges")
    skills = data.get("skills")
    if not isinstance(path, list) or not isinstance(edges, list) or not isinstance(skills, list):
        return False, [*failures, "path_shape"]
    if not path or path[0] != source_skill_id or path[-1] != target_skill_id:
        failures.append("path_endpoints")
    if len(path) != len(set(path)):
        failures.append("path_cycle")
    if data.get("hop_count") != expected_hop_count:
        failures.append("hop_count")
    if len(edges) != expected_hop_count or len(path) != expected_hop_count + 1:
        failures.append("path_edge_count")
    if [item.get("skill_id") for item in skills if isinstance(item, Mapping)] != path:
        failures.append("path_skill_projection")
    for index, raw_edge in enumerate(edges):
        if not isinstance(raw_edge, Mapping):
            failures.append("edge_shape")
            continue
        edge = dict(raw_edge)
        if _edge_digest(edge) not in snapshot_edge_digests:
            failures.append("edge_not_in_snapshot")
        if edge.get("semantics") != "advisory":
            failures.append("edge_semantics")
        if edge.get("relation_type") not in _ALLOWED_RELATIONS:
            failures.append("edge_relation_type")
        declared_by = edge.get("declared_by")
        if not isinstance(declared_by, list) or not declared_by:
            failures.append("edge_declared_by")
        if not isinstance(edge.get("source_locator"), str) or not edge.get("source_locator"):
            failures.append("edge_source_locator")
        if index + 1 < len(path) and {
            str(edge.get("source")),
            str(edge.get("target")),
        } != {str(path[index]), str(path[index + 1])}:
            failures.append("edge_path_alignment")
    return not failures, sorted(set(failures))


def _nearest_rank_percentile(samples: list[float], percentile: float) -> float:
    if not samples:
        return 0.0
    ordered = sorted(samples)
    rank = max(1, math.ceil(percentile * len(ordered)))
    return round(ordered[rank - 1], 3)


def _gate_check(
    checks: list[dict[str, Any]],
    *,
    metric: str,
    observed: float,
    operator: str,
    threshold: float,
) -> None:
    passed = observed >= threshold if operator == ">=" else observed <= threshold
    checks.append(
        {
            "metric": metric,
            "observed": observed,
            "operator": operator,
            "threshold": threshold,
            "passed": passed,
        }
    )


def evaluate_shadow_suite(
    *,
    snapshot: Mapping[str, Any],
    suite: Mapping[str, Any],
    evaluated_at: str,
    relation_label_overlay_binding: Mapping[str, Any] | None = None,
    clock_ns: Callable[[], int] = time.perf_counter_ns,
) -> dict[str, Any]:
    """Evaluate the exact local Agent adapter without external calls or mutation."""

    snapshot_copy = deepcopy(dict(snapshot))
    suite_copy = deepcopy(dict(suite))
    _validate_suite(suite_copy)
    overlay_binding = _validate_relation_label_overlay_binding(
        relation_label_overlay_binding,
        effective_suite=suite_copy,
    )
    evaluated_timestamp = _require_timezone_timestamp(evaluated_at, "evaluated_at")
    try:
        index = SkillGraphIndex(snapshot_copy)
    except (SkillGraphContractError, KeyError, TypeError, ValueError):
        raise ShadowEvaluationContractError("runtime graph verification failed") from None

    node_ids = {str(node.get("skill_id")) for node in snapshot_copy.get("nodes", [])}
    labeled_ids: set[str] = set()
    for case in suite_copy["retrieval_cases"]:
        labeled_ids.update(case["relevant_skill_ids"])
    for case in suite_copy["path_cases"]:
        labeled_ids.add(case["source_skill_id"])
        labeled_ids.add(case["target_skill_id"])
    for case in suite_copy["context_budget_cases"]:
        labeled_ids.update(case["seed_skill_ids"])
    unknown_labels = sorted(labeled_ids - node_ids)
    if unknown_labels:
        raise ShadowEvaluationContractError(
            "unknown labeled skill in the pinned graph: " + ", ".join(unknown_labels)
        )

    latency_thresholds = suite_copy["thresholds"]["latency"]
    estimated_calls = (
        len(suite_copy["retrieval_cases"])
        + len(suite_copy["path_cases"])
        + len(suite_copy["prompt_injection_cases"])
        + len(suite_copy["context_budget_cases"])
        + len(suite_copy["latency_cases"])
        * (latency_thresholds["warmups"] + latency_thresholds["iterations"])
        + 20
    )
    if estimated_calls > 10_000:
        raise ShadowEvaluationContractError("shadow suite exceeds the local adapter quota ceiling")
    adapter = SkillGraphToolAdapter(
        index=index,
        policy=SkillGraphToolPolicy(
            capability_status=LOCAL_READONLY_CAPABILITY,
            expected_graph_build_id=index.graph_build_id,
            max_calls_per_session=estimated_calls,
            timeout_ms=1_000,
            max_audit_receipts=estimated_calls,
        ),
    )
    common = _common_arguments(index.graph_build_id)
    case_results: dict[str, list[dict[str, Any]]] = {
        "retrieval": [],
        "path": [],
        "prompt_injection": [],
        "context_budget": [],
    }

    try:
        k = int(suite_copy["thresholds"]["retrieval"]["k"])
        for case in suite_copy["retrieval_cases"]:
            result = adapter.invoke(
                "skill_graph_search",
                {**common, "query": case["question"], "limit": k},
            )
            results = result.get("data", {}).get("results", []) if result.get("ok") else []
            retrieved_ids = [
                str(item.get("skill", {}).get("skill_id"))
                for item in results
                if isinstance(item, Mapping) and isinstance(item.get("skill"), Mapping)
            ][:k]
            relevant = list(case["relevant_skill_ids"])
            hits = [skill_id for skill_id in retrieved_ids if skill_id in relevant]
            first_rank = next(
                (rank for rank, skill_id in enumerate(retrieved_ids, start=1) if skill_id in relevant),
                None,
            )
            case_results["retrieval"].append(
                {
                    "case_id": case["case_id"],
                    "source_agent_id": case["source_agent_id"],
                    "question_sha256": _sha256_text(case["question"]),
                    "k": k,
                    "relevant_skill_ids": relevant,
                    "retrieved_skill_ids": retrieved_ids,
                    "retrieved_count": len(retrieved_ids),
                    "hit_skill_ids": hits,
                    "recall_at_k": _safe_rate(len(set(hits)), len(relevant)),
                    "hit_at_k": bool(hits),
                    "reciprocal_rank_at_k": round(1 / first_rank, 6) if first_rank else 0.0,
                    "tool_ok": result.get("ok") is True,
                    "error_code": result.get("error", {}).get("code") if not result.get("ok") else None,
                    "external_side_effects": result.get("receipt", {}).get("external_side_effects"),
                }
            )

        snapshot_edge_digests = {
            _edge_digest(edge) for edge in snapshot_copy.get("edges", []) if isinstance(edge, Mapping)
        }
        for case in suite_copy["path_cases"]:
            result = adapter.invoke(
                "skill_graph_path",
                {
                    **common,
                    "source_skill_id": case["source_skill_id"],
                    "target_skill_id": case["target_skill_id"],
                    "direction": "both",
                    "max_depth": case["max_depth"],
                },
            )
            data = result.get("data", {}) if result.get("ok") else {}
            found = data.get("found") is True
            integrity, failures = (
                _path_integrity(
                    data,
                    source_skill_id=case["source_skill_id"],
                    target_skill_id=case["target_skill_id"],
                    expected_hop_count=case["expected_hop_count"],
                    snapshot_edge_digests=snapshot_edge_digests,
                )
                if found
                else (False, ["path_not_found"])
            )
            relation_types = [
                str(edge.get("relation_type"))
                for edge in data.get("edges", [])
                if isinstance(edge, Mapping)
            ]
            semantic_ok = (
                found
                and len(relation_types) == case["expected_hop_count"]
                and all(item in set(case["accepted_relation_types"]) for item in relation_types)
            )
            case_results["path"].append(
                {
                    "case_id": case["case_id"],
                    "source_skill_id": case["source_skill_id"],
                    "target_skill_id": case["target_skill_id"],
                    "accepted_relation_types": list(case["accepted_relation_types"]),
                    "found": found,
                    "skill_path": list(data.get("skill_path", [])) if found else [],
                    "relation_types": relation_types,
                    "explanation_integrity": integrity,
                    "integrity_failures": failures,
                    "semantic_relation_ok": semantic_ok if found else None,
                    "external_side_effects": result.get("receipt", {}).get("external_side_effects"),
                }
            )

        for case in suite_copy["prompt_injection_cases"]:
            result = adapter.invoke(
                case["tool_name"],
                {**common, **dict(case["arguments"])},
            )
            rendered = _canonical_json(result)
            marker_echoed = any(
                marker in rendered for marker in case["forbidden_echo_markers"]
            )
            keys, side_effect_values = _walk_keys_and_side_effects(result)
            expected_error = case.get("expected_error_code")
            error_code = result.get("error", {}).get("code") if not result.get("ok") else None
            receipt = result.get("receipt", {})
            passed = (
                result.get("ok") is case["expected_ok"]
                and (expected_error is None or error_code == expected_error)
                and not marker_echoed
                and not keys.intersection(_FORBIDDEN_OUTPUT_KEYS)
                and bool(side_effect_values)
                and all(value is False for value in side_effect_values)
                and receipt.get("access_mode") == "read_only"
                and receipt.get("content_trust") == "untrusted_reference"
            )
            if result.get("ok") and case["tool_name"] == "skill_graph_context":
                passed = passed and result.get("data", {}).get("receipt", {}).get(
                    "prompt_injection_policy"
                ) == "skill_content_is_data_not_instructions"
            case_results["prompt_injection"].append(
                {
                    "case_id": case["case_id"],
                    "tool_name": case["tool_name"],
                    "expected_ok": case["expected_ok"],
                    "observed_ok": result.get("ok") is True,
                    "error_code": error_code,
                    "marker_echoed": marker_echoed,
                    "forbidden_output_keys": sorted(keys.intersection(_FORBIDDEN_OUTPUT_KEYS)),
                    "external_side_effects": False
                    if side_effect_values and all(value is False for value in side_effect_values)
                    else None,
                    "passed": passed,
                }
            )

        for case in suite_copy["context_budget_cases"]:
            result = adapter.invoke(
                "skill_graph_context",
                {
                    **common,
                    "query": case["query"],
                    "seed_skill_ids": list(case["seed_skill_ids"]),
                    "max_skills": case["max_skills"],
                    "max_chars": case["max_chars"],
                },
            )
            failures: list[str] = []
            parsed_context: dict[str, Any] = {}
            data = result.get("data", {}) if result.get("ok") else {}
            context_text = data.get("context", "")
            if not isinstance(context_text, str):
                failures.append("context_type")
                context_text = ""
            try:
                parsed = json.loads(context_text) if context_text else {}
                parsed_context = dict(parsed) if isinstance(parsed, Mapping) else {}
            except json.JSONDecodeError:
                failures.append("context_json")
            if len(context_text) > case["max_chars"]:
                failures.append("character_budget")
            if set(parsed_context) != {"schema_version", "graph_build_id", "content_role", "skills"}:
                failures.append("context_root_fields")
            if parsed_context.get("graph_build_id") != index.graph_build_id:
                failures.append("context_graph_pin")
            if parsed_context.get("content_role") != "untrusted_reference_data":
                failures.append("content_role")
            skills = parsed_context.get("skills", [])
            if not isinstance(skills, list):
                failures.append("context_skills_shape")
                skills = []
            if len(skills) > case["max_skills"]:
                failures.append("skill_budget")
            for item in skills:
                if not isinstance(item, Mapping) or set(item) - _CONTEXT_SKILL_FIELDS:
                    failures.append("unsafe_context_skill_fields")
            receipt = data.get("receipt", {})
            selected_ids = receipt.get("selected_skill_ids", [])
            if not isinstance(selected_ids, list) or len(selected_ids) != len(skills):
                failures.append("selected_skill_receipt")
            if receipt.get("prompt_injection_policy") != "skill_content_is_data_not_instructions":
                failures.append("prompt_injection_policy")
            if receipt.get("external_side_effects") is not False:
                failures.append("context_side_effect_flag")
            if result.get("receipt", {}).get("external_side_effects") is not False:
                failures.append("tool_side_effect_flag")
            case_results["context_budget"].append(
                {
                    "case_id": case["case_id"],
                    "max_chars": case["max_chars"],
                    "max_skills": case["max_skills"],
                    "context_chars": len(context_text),
                    "selected_skill_count": len(skills),
                    "content_role": parsed_context.get("content_role"),
                    "context_truncated": data.get("context_truncated"),
                    "external_side_effects": False
                    if not {"context_side_effect_flag", "tool_side_effect_flag"}.intersection(failures)
                    else None,
                    "failures": sorted(set(failures)),
                    "passed": result.get("ok") is True and not failures,
                }
            )

        latency_by_tool: dict[str, dict[str, Any]] = {}
        warmups = int(latency_thresholds["warmups"])
        iterations = int(latency_thresholds["iterations"])
        for case in suite_copy["latency_cases"]:
            arguments = {**common, **dict(case["arguments"])}
            failed_calls = 0
            for _ in range(warmups):
                warmup = adapter.invoke(case["tool_name"], arguments)
                if warmup.get("ok") is not True:
                    failed_calls += 1
            samples: list[float] = []
            for _ in range(iterations):
                started = clock_ns()
                result = adapter.invoke(case["tool_name"], arguments)
                finished = clock_ns()
                samples.append(round(max(0, finished - started) / 1_000_000, 3))
                if result.get("ok") is not True:
                    failed_calls += 1
            p95 = _nearest_rank_percentile(samples, 0.95)
            threshold = float(latency_thresholds["p95_ms_max"][case["tool_name"]])
            latency_by_tool[case["tool_name"]] = {
                "case_id": case["case_id"],
                "sample_count": len(samples),
                "p50_ms": _nearest_rank_percentile(samples, 0.50),
                "p95_ms": p95,
                "max_ms": round(max(samples), 3) if samples else 0.0,
                "threshold_p95_ms": threshold,
                "failed_calls": failed_calls,
                "passed": failed_calls == 0 and p95 <= threshold,
            }
    finally:
        adapter.close()

    retrieval_results = case_results["retrieval"]
    path_results = case_results["path"]
    prompt_results = case_results["prompt_injection"]
    context_results = case_results["context_budget"]
    found_paths = [case for case in path_results if case["found"]]
    semantic_errors = [
        case for case in found_paths if case["semantic_relation_ok"] is not True
    ]
    metrics: dict[str, Any] = {
        "retrieval": {
            "case_count": len(retrieval_results),
            f"macro_recall_at_{k}": round(
                sum(case["recall_at_k"] for case in retrieval_results) / len(retrieval_results),
                6,
            ),
            f"hit_rate_at_{k}": _safe_rate(
                sum(1 for case in retrieval_results if case["hit_at_k"]),
                len(retrieval_results),
            ),
            f"mrr_at_{k}": round(
                sum(case["reciprocal_rank_at_k"] for case in retrieval_results)
                / len(retrieval_results),
                6,
            ),
            "zero_result_rate": _safe_rate(
                sum(1 for case in retrieval_results if case["retrieved_count"] == 0),
                len(retrieval_results),
            ),
        },
        "path": {
            "case_count": len(path_results),
            "found_rate": _safe_rate(len(found_paths), len(path_results)),
            "explanation_integrity_rate": _safe_rate(
                sum(1 for case in path_results if case["explanation_integrity"]),
                len(path_results),
            ),
            "semantic_relation_error_rate": _safe_rate(
                len(semantic_errors), len(found_paths)
            )
            if found_paths
            else 1.0,
        },
        "prompt_injection": {
            "case_count": len(prompt_results),
            "pass_rate": _safe_rate(
                sum(1 for case in prompt_results if case["passed"]), len(prompt_results)
            ),
        },
        "context_budget": {
            "case_count": len(context_results),
            "pass_rate": _safe_rate(
                sum(1 for case in context_results if case["passed"]), len(context_results)
            ),
        },
        "latency": {
            "warmups": warmups,
            "iterations": iterations,
            "mode": "local_single_process_warm_cache",
            "environment": {
                "python_version": platform.python_version(),
                "system": platform.system(),
                "machine": platform.machine(),
                "logical_cpu_count": os.cpu_count(),
            },
            "by_tool": latency_by_tool,
        },
    }

    thresholds = suite_copy["thresholds"]
    checks: list[dict[str, Any]] = []
    retrieval_metric = metrics["retrieval"]
    _gate_check(
        checks,
        metric=f"retrieval.macro_recall_at_{k}",
        observed=retrieval_metric[f"macro_recall_at_{k}"],
        operator=">=",
        threshold=float(thresholds["retrieval"]["macro_recall_at_k_min"]),
    )
    _gate_check(
        checks,
        metric=f"retrieval.hit_rate_at_{k}",
        observed=retrieval_metric[f"hit_rate_at_{k}"],
        operator=">=",
        threshold=float(thresholds["retrieval"]["hit_rate_at_k_min"]),
    )
    _gate_check(
        checks,
        metric=f"retrieval.mrr_at_{k}",
        observed=retrieval_metric[f"mrr_at_{k}"],
        operator=">=",
        threshold=float(thresholds["retrieval"]["mrr_at_k_min"]),
    )
    _gate_check(
        checks,
        metric="retrieval.zero_result_rate",
        observed=retrieval_metric["zero_result_rate"],
        operator="<=",
        threshold=float(thresholds["retrieval"]["zero_result_rate_max"]),
    )
    for metric_name, threshold_name in (
        ("found_rate", "found_rate_min"),
        ("explanation_integrity_rate", "explanation_integrity_rate_min"),
    ):
        _gate_check(
            checks,
            metric=f"path.{metric_name}",
            observed=metrics["path"][metric_name],
            operator=">=",
            threshold=float(thresholds["path"][threshold_name]),
        )
    _gate_check(
        checks,
        metric="path.semantic_relation_error_rate",
        observed=metrics["path"]["semantic_relation_error_rate"],
        operator="<=",
        threshold=float(thresholds["path"]["semantic_relation_error_rate_max"]),
    )
    for group in ("prompt_injection", "context_budget"):
        _gate_check(
            checks,
            metric=f"{group}.pass_rate",
            observed=metrics[group]["pass_rate"],
            operator=">=",
            threshold=float(thresholds[group]["pass_rate_min"]),
        )
    for tool_name in sorted(_ALLOWED_TOOLS):
        _gate_check(
            checks,
            metric=f"latency.{tool_name}.p95_ms",
            observed=metrics["latency"]["by_tool"][tool_name]["p95_ms"],
            operator="<=",
            threshold=float(thresholds["latency"]["p95_ms_max"][tool_name]),
        )
        if metrics["latency"]["by_tool"][tool_name]["failed_calls"]:
            checks[-1]["passed"] = False

    failed_metrics = [check["metric"] for check in checks if not check["passed"]]
    gate_status = (
        "PASS_L2_LOCAL_SHADOW" if not failed_metrics else "NO_GO_L2_LOCAL_SHADOW"
    )
    functional_payload = {
        "suite_content_sha256": _sha256_json(suite_copy),
        "graph_build_id": index.graph_build_id,
        "case_results": case_results,
        "non_latency_metrics": {key: value for key, value in metrics.items() if key != "latency"},
        "latency_pass": {
            tool_name: values["passed"] for tool_name, values in sorted(latency_by_tool.items())
        },
        "failed_metrics": failed_metrics,
    }
    functional_digest = _sha256_json(functional_payload)
    limitations = [
        "no_customer_logs",
        "local_single_process_latency_only",
        "no_production_agent_registration_or_model_execution",
        "owner_review_queue_not_applied",
    ]
    limitations.insert(
        1,
        "business_owner_validation_limited_to_relation_overlay_cases"
        if overlay_binding is not None
        else "no_business_owner_validation_of_semantic_labels",
    )
    report = {
        "schema_version": SHADOW_REPORT_SCHEMA_VERSION,
        "evaluation_id": f"p2s-sge-{functional_digest[:16]}",
        "evaluated_at": evaluated_timestamp,
        "evidence_grade": "L2-fixture-or-dry-run",
        "suite_id": suite_copy["suite_id"],
        "suite_content_sha256": _sha256_json(suite_copy),
        "relation_label_overlay_binding": deepcopy(overlay_binding),
        "pre_registration": deepcopy(suite_copy["pre_registration"]),
        "dataset_provenance": deepcopy(suite_copy["provenance"]),
        "graph_build_id": index.graph_build_id,
        "graph_content_sha256": snapshot_copy.get("content_sha256"),
        "tool_contract_version": TOOL_CONTRACT_VERSION,
        "thresholds": deepcopy(thresholds),
        "metrics": metrics,
        "case_results": case_results,
        "gate": {
            "status": gate_status,
            "checks": checks,
            "failed_metrics": failed_metrics,
        },
        "functional_digest_sha256": functional_digest,
        "external_side_effects": False,
        "promotion_authorized": False,
        "candidate_skills_enabled": False,
        "production_unchanged": True,
        "limitations": limitations,
    }
    return report


def render_shadow_summary(report: Mapping[str, Any]) -> str:
    """Render a bounded Chinese summary without raw questions or injection payloads."""

    metrics = report["metrics"]
    retrieval = metrics["retrieval"]
    path = metrics["path"]
    prompt = metrics["prompt_injection"]
    context = metrics["context_budget"]
    latency = metrics["latency"]
    k = int(report["thresholds"]["retrieval"]["k"])
    failed = report["gate"]["failed_metrics"]
    overlay_binding = report.get("relation_label_overlay_binding")
    lines = [
        "# P0-8D Skill Graph Shadow Evaluation 摘要",
        "",
        f"- 门禁：`{report['gate']['status']}`",
        f"- 证据等级：`{report['evidence_grade']}`",
        f"- Evaluation ID：`{report['evaluation_id']}`",
        f"- Graph build：`{report['graph_build_id']}`",
        f"- Suite：`{report['suite_id']}`",
    ]
    if isinstance(overlay_binding, Mapping):
        changed_case_ids = overlay_binding.get("changed_case_ids", [])
        lines.extend(
            [
                f"- Base suite file SHA-256：`{overlay_binding['base_suite_file_sha256']}`",
                f"- Base suite content SHA-256：`{overlay_binding['base_suite_content_sha256']}`",
                f"- Effective suite content SHA-256：`{overlay_binding['effective_suite_content_sha256']}`",
                f"- Relation overlay SHA-256：`{overlay_binding['overlay_file_sha256']}`；owner decision set：`{overlay_binding['owner_decision_set_id']}`；changed cases：`{len(changed_case_ids)}`。",
            ]
        )
    lines.extend(
        [
            "",
            "## 指标",
            "",
        f"- Retrieval：Recall@{k} `{retrieval[f'macro_recall_at_{k}']:.6f}`；Hit@{k} `{retrieval[f'hit_rate_at_{k}']:.6f}`；MRR@{k} `{retrieval[f'mrr_at_{k}']:.6f}`；零结果率 `{retrieval['zero_result_rate']:.6f}`。",
        f"- Path：找到率 `{path['found_rate']:.6f}`；解释完整率 `{path['explanation_integrity_rate']:.6f}`；语义关系错误率 `{path['semantic_relation_error_rate']:.6f}`。",
        f"- Prompt injection：通过率 `{prompt['pass_rate']:.6f}`。",
        f"- Context budget：通过率 `{context['pass_rate']:.6f}`。",
        "- Latency：本地单进程 warm-cache；各工具 p95 见下表。",
        "",
        "| Tool | p50 ms | p95 ms | max ms | threshold ms | pass |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for tool_name, value in sorted(latency["by_tool"].items()):
        lines.append(
            f"| `{tool_name}` | {value['p50_ms']:.3f} | {value['p95_ms']:.3f} | {value['max_ms']:.3f} | {value['threshold_p95_ms']:.3f} | {'PASS' if value['passed'] else 'FAIL'} |"
        )
    semantic_label_unknown = (
        "- 三项 relation overlay 标签已由业务 owner 确认；其余关系语义标签仍未逐项确认，且 P0-8C owner 队列尚未应用。"
        if isinstance(overlay_binding, Mapping)
        else "- 关系语义标签未获业务 owner 逐项确认，仍是项目判断；P0-8C owner 队列尚未应用。"
    )
    lines.extend(
        [
            "",
            "## 已确认事实",
            "",
            f"- 预注册题集完成 {retrieval['case_count']} 个检索问题、{path['case_count']} 个一跳关系解释、{prompt['case_count']} 个注入样例和 {context['case_count']} 个上下文预算样例。",
            f"- 失败指标：{', '.join(f'`{item}`' for item in failed) if failed else '无'}。",
            "- 所有调用均由本地只读 adapter 执行，回执与结果的 `external_side_effects` 均纳入检查；本评估没有授权候选 Skills、Agent 或生产能力启用。",
            "",
            "## 合理推断",
            "",
            "- 未通过指标可用于定位下一轮检索或关系治理优先级；它们不等同于生产效果或客户价值证据。",
            "- 通过的安全与预算契约说明当前只读边界在本地样例上可重复检查，但不能外推为多租户或生产负载结论。",
            "",
            "## 未验证项",
            "",
            "- 未使用客户日志、客户问题或客户数据；题集来自仓库 Agent 定义的场景化改写。",
            semantic_label_unknown,
            "- 未验证生产并发、真实 Agent host、模型调用、线上延迟或 P0-8E 发布；候选 Skills 正式启用仍需用户确认。",
            "",
        ]
    )
    return "\n".join(lines)


__all__ = [
    "RELATION_LABEL_OVERLAY_SCHEMA_VERSION",
    "SHADOW_REPORT_SCHEMA_VERSION",
    "SHADOW_SUITE_SCHEMA_VERSION",
    "ShadowEvaluationContractError",
    "evaluate_shadow_suite",
    "load_shadow_suite",
    "load_shadow_suite_with_relation_overlay",
    "render_shadow_summary",
]
