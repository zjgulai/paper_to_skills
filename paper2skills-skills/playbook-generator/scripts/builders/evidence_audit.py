#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import html
import json
import os
import re
import sys
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import lru_cache
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
BASE_DIR = SCRIPTS_DIR.parents[2]
for _p in (str(BASE_DIR), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from builders.site_config import (
    AGENT_CATALOG,
    BASE_DIR,
    PlaybookSkill,
    SCRIPTS_DIR,
    SOLUTIONS_CATALOG,
    STOCKOUT_L4_CLAIM_ID,
    STOCKOUT_L4_PASS_RESULT,
    TOB_PLAYBOOKS,
    WORKFLOW_RULES,
    validate_stockout_evidence_file,
    write_file,
)

EVIDENCE_TYPE_LABELS = {
    "fact": "事实",
    "inference": "推断",
    "hypothesis": "假设",
    "example": "示例",
}
EVIDENCE_STATUS_LABELS = {
    "verified": "已核验",
    "review_required": "待复核",
    "awaiting_enterprise_validation": "待企业数据验证",
}
COMMERCIAL_REQUIRED_METADATA = (
    "sample",
    "baseline",
    "time_window",
    "currency",
    "method",
    "evidence_source",
)
COMMERCIAL_METADATA_LABELS = {
    "sample": "样本",
    "baseline": "基线",
    "time_window": "时间窗",
    "currency": "币种",
    "method": "计算方法",
    "evidence_source": "证据来源",
}
COMMERCIAL_REQUIRED_ADMISSION_FIELDS = (
    "owner_role",
    "owner_approved_at",
    "owner_approval_reference",
    "sanitized_no_secrets_no_customer_pii",
    "evidence_grade",
    "evidence_sha256",
)
COMMERCIAL_ALLOWED_OWNER_ROLES = {"content_owner", "business_owner"}
COMMERCIAL_ALLOWED_EVIDENCE_GRADES = {
    "L1-public-or-runtime",
    "LO-S-synthetic",
    "L2-fixture-or-dry-run",
    "L3-production-read-only",
    "L4-authorized-live",
}
COMMERCIAL_PROMOTION_EVIDENCE_GRADE = "L4-authorized-live"
COMMERCIAL_SOURCE_INTEGRITY_MARKER = "_source_integrity_verified"
COMMERCIAL_EVIDENCE_SCHEMA_VERSION = "paper2skills.commercial-claim-evidence.v2"
COMMERCIAL_EVIDENCE_REGISTRY_PATH = (
    SCRIPTS_DIR / "config" / "commercial_claim_evidence.json"
)


def _has_evidence_value(value: object) -> bool:
    normalized = str(value or "").strip().lower()
    return normalized not in {"", "unknown", "n/a", "none", "待补充", "未知"}


def _normalize_commercial_evidence_entries(
    claims: object, *, source: str, allow_source_integrity_marker: bool = False
) -> dict[str, dict[str, Any]]:
    """Validate evidence-only metadata without accepting status/type overrides."""
    if not isinstance(claims, dict):
        raise ValueError(f"commercial evidence claims must be an object: {source}")
    allowed_fields: set[str] = set(COMMERCIAL_REQUIRED_METADATA) | set(
        COMMERCIAL_REQUIRED_ADMISSION_FIELDS
    )
    if allow_source_integrity_marker:
        allowed_fields.add(COMMERCIAL_SOURCE_INTEGRITY_MARKER)
    normalized: dict[str, dict[str, Any]] = {}
    for raw_claim_id, raw_metadata in claims.items():
        claim_id = str(raw_claim_id).strip()
        if not claim_id or not isinstance(raw_metadata, dict):
            raise ValueError(f"invalid commercial evidence entry: {source}")
        unsupported = sorted(set(raw_metadata) - allowed_fields)
        if unsupported:
            raise ValueError(
                "unsupported commercial evidence fields for "
                f"{claim_id}: {', '.join(unsupported)}"
            )
        metadata: dict[str, Any] = {}
        for field_name, value in raw_metadata.items():
            if field_name in {
                "sanitized_no_secrets_no_customer_pii",
                COMMERCIAL_SOURCE_INTEGRITY_MARKER,
            }:
                if not isinstance(value, bool):
                    raise ValueError(
                        "commercial evidence field must be boolean: "
                        f"{claim_id}.{field_name}"
                    )
                metadata[field_name] = value
                continue
            if value is not None and not isinstance(value, str):
                raise ValueError(
                    f"commercial evidence field must be text: {claim_id}.{field_name}"
                )
            metadata[field_name] = str(value or "").strip()
        owner_role = str(metadata.get("owner_role", ""))
        if owner_role and owner_role not in COMMERCIAL_ALLOWED_OWNER_ROLES:
            raise ValueError(f"unsupported commercial evidence owner role: {claim_id}")
        evidence_grade = str(metadata.get("evidence_grade", ""))
        if evidence_grade and evidence_grade not in COMMERCIAL_ALLOWED_EVIDENCE_GRADES:
            raise ValueError(f"unsupported commercial evidence grade: {claim_id}")
        approved_at = str(metadata.get("owner_approved_at", ""))
        if approved_at:
            try:
                approved_instant = datetime.fromisoformat(
                    approved_at.replace("Z", "+00:00")
                )
            except ValueError as exc:
                raise ValueError(
                    f"invalid commercial evidence approval timestamp: {claim_id}"
                ) from exc
            if approved_instant.tzinfo is None or approved_instant.utcoffset() is None:
                raise ValueError(
                    f"commercial evidence approval timestamp requires timezone: {claim_id}"
                )
        evidence_sha256 = str(metadata.get("evidence_sha256", ""))
        if evidence_sha256:
            if not re.fullmatch(r"[0-9a-fA-F]{64}", evidence_sha256):
                raise ValueError(f"invalid commercial evidence sha256: {claim_id}")
            metadata["evidence_sha256"] = evidence_sha256.lower()
        normalized[claim_id] = metadata
    return normalized


def _verify_commercial_evidence_source(
    *, claim_id: str, entry: dict[str, Any], evidence_root: Path
) -> None:
    source_reference = str(entry.get("evidence_source", "")).strip()
    source_path_text = source_reference.split("#", 1)[0].strip()
    source_path = Path(source_path_text)
    if not source_path_text or source_path.is_absolute() or "://" in source_path_text:
        raise ValueError(f"commercial evidence source must be repository-relative: {claim_id}")

    root = evidence_root.resolve()
    try:
        resolved_source = (root / source_path).resolve(strict=True)
    except OSError as exc:
        raise ValueError(f"commercial evidence source unavailable: {claim_id}") from exc
    try:
        resolved_source.relative_to(root)
    except ValueError as exc:
        raise ValueError(
            f"commercial evidence source must stay within repository root: {claim_id}"
        ) from exc
    if not resolved_source.is_file():
        raise ValueError(f"commercial evidence source is not a file: {claim_id}")

    digest = hashlib.sha256()
    try:
        with resolved_source.open("rb") as source_file:
            for chunk in iter(lambda: source_file.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as exc:
        raise ValueError(f"commercial evidence source unreadable: {claim_id}") from exc
    if digest.hexdigest() != entry.get("evidence_sha256"):
        raise ValueError(f"commercial evidence sha256 mismatch: {claim_id}")
    if (
        claim_id == STOCKOUT_L4_CLAIM_ID
        and entry.get("evidence_grade") == COMMERCIAL_PROMOTION_EVIDENCE_GRADE
    ):
        report = validate_stockout_evidence_file(resolved_source, mode="evidence")
        if report.get("result") != STOCKOUT_L4_PASS_RESULT:
            errors = report.get("errors")
            detail = (
                "; ".join(str(item) for item in errors[:3])
                if isinstance(errors, list)
                else "invalid report"
            )
            raise ValueError(
                f"stockout L4 evidence validation failed: {claim_id}: {detail}"
            )
        admission_metadata = report.get("admission_metadata")
        if not isinstance(admission_metadata, dict):
            raise ValueError(f"stockout L4 evidence admission metadata missing: {claim_id}")
        for field_name in (
            "owner_role",
            "owner_approved_at",
            "owner_approval_reference",
            "sanitized_no_secrets_no_customer_pii",
            "evidence_grade",
        ):
            if entry.get(field_name) != admission_metadata.get(field_name):
                raise ValueError(
                    "stockout L4 owner metadata mismatch: "
                    f"{claim_id}.{field_name}"
                )
    entry[COMMERCIAL_SOURCE_INTEGRITY_MARKER] = True


def load_commercial_evidence_registry(
    path: Path = COMMERCIAL_EVIDENCE_REGISTRY_PATH,
    *,
    evidence_root: Path = BASE_DIR,
) -> dict[str, dict[str, Any]]:
    """Load the governed evidence registry; absence or schema drift fails closed."""
    if not path.is_file():
        raise ValueError(f"commercial evidence registry unavailable: {path.name}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid commercial evidence registry: {path.name}") from exc
    if not isinstance(payload, dict) or payload.get("schema_version") != (
        COMMERCIAL_EVIDENCE_SCHEMA_VERSION
    ):
        raise ValueError(f"unsupported commercial evidence registry schema: {path.name}")
    if set(payload) != {"schema_version", "claims"}:
        raise ValueError(f"unsupported commercial evidence registry keys: {path.name}")
    normalized = _normalize_commercial_evidence_entries(
        payload.get("claims"), source=path.name
    )
    for claim_id, entry in normalized.items():
        missing_fields = [
            field_name
            for field_name in (
                *COMMERCIAL_REQUIRED_METADATA,
                *COMMERCIAL_REQUIRED_ADMISSION_FIELDS,
            )
            if (
                entry.get(field_name) is not True
                if field_name == "sanitized_no_secrets_no_customer_pii"
                else not _has_evidence_value(entry.get(field_name))
            )
        ]
        if missing_fields:
            raise ValueError(
                "missing commercial evidence admission fields for "
                f"{claim_id}: {', '.join(missing_fields)}"
            )
        _verify_commercial_evidence_source(
            claim_id=claim_id, entry=entry, evidence_root=evidence_root
        )
    return normalized


def render_evidence_statement(
    *,
    statement_id: str,
    statement_type: str,
    text: str,
    source: str,
    status: str,
    boundary: str,
    surface: str,
    commercial: bool = False,
    metadata: dict[str, str] | None = None,
    compact: bool = False,
) -> str:
    """Render one shared, fail-closed statement evidence contract."""
    if statement_type not in EVIDENCE_TYPE_LABELS:
        raise ValueError(f"unsupported evidence statement type: {statement_type}")
    if status not in EVIDENCE_STATUS_LABELS:
        raise ValueError(f"unsupported evidence status: {status}")
    for field_name, value in {
        "statement_id": statement_id,
        "text": text,
        "source": source,
        "boundary": boundary,
        "surface": surface,
    }.items():
        if not _has_evidence_value(value):
            raise ValueError(f"evidence statement requires {field_name}")

    supplied_metadata = metadata or {}
    missing_fields = [
        field_name
        for field_name in COMMERCIAL_REQUIRED_METADATA
        if commercial and not _has_evidence_value(supplied_metadata.get(field_name))
    ]
    effective_status = "awaiting_enterprise_validation" if missing_fields else status
    completeness = "incomplete" if missing_fields else "complete"
    missing_html = ""
    if missing_fields:
        labels = "、".join(COMMERCIAL_METADATA_LABELS[field_name] for field_name in missing_fields)
        missing_html = (
            "<p class=\"evidence-statement-missing\">"
            f"待企业数据验证 · 缺失：{html.escape(labels)}"
            "</p>"
        )
    meta_list = (
        "<dl class=\"evidence-statement-meta\">"
        f"<div><dt>来源</dt><dd>{html.escape(source)}</dd></div>"
        f"<div><dt>适用边界</dt><dd>{html.escape(boundary)}</dd></div>"
        "</dl>"
    )
    meta_html = (
        "<details class=\"evidence-statement-details\">"
        "<summary>查看来源与边界</summary>"
        f"{meta_list}"
        "</details>"
        if compact
        else meta_list
    )

    return (
        "<article class=\"evidence-statement\" "
        "data-evidence-contract=\"paper2skills.statement.v1\" "
        f"data-statement-id=\"{html.escape(statement_id, quote=True)}\" "
        f"data-evidence-type=\"{html.escape(statement_type, quote=True)}\" "
        f"data-evidence-status=\"{html.escape(effective_status, quote=True)}\" "
        f"data-evidence-surface=\"{html.escape(surface, quote=True)}\" "
        f"data-evidence-variant=\"{'compact' if compact else 'standard'}\" "
        f"data-evidence-completeness=\"{completeness}\">"
        "<div class=\"evidence-statement-head\">"
        f"<span><small>声明类型</small>{EVIDENCE_TYPE_LABELS[statement_type]}</span>"
        f"<span><small>验证状态</small>{EVIDENCE_STATUS_LABELS[effective_status]}</span>"
        "</div>"
        f"<p class=\"evidence-statement-text\">{html.escape(text)}</p>"
        f"{meta_html}"
        f"{missing_html}"
        "</article>"
    )


def _commercial_audit_claim(
    *, claim_id: str, surface: str, text: str, source: str, boundary: str
) -> dict[str, Any]:
    return {
        "claim_id": claim_id,
        "surface": surface,
        "text": text,
        "type": "example",
        "source": source,
        "status": "awaiting_enterprise_validation",
        "applicable_boundary": boundary,
        "commercial_metadata": {field_name: None for field_name in COMMERCIAL_REQUIRED_METADATA},
        "missing_required_fields": list(COMMERCIAL_REQUIRED_METADATA),
    }


def build_commercial_claim_audit(
    skills: list[PlaybookSkill], agents: list[dict[str, Any]], *, sample_size: int = 30
) -> dict[str, Any]:
    """Build a deterministic, stratified traceability audit for commercial claims."""
    if sample_size < 30:
        raise ValueError("commercial claim audit requires at least 30 commercial claims")

    agent_claims = sorted(
        (
            _commercial_audit_claim(
                claim_id=f"{agent.get('id', '')}:roi",
                surface="agent",
                text=str(agent.get("roi", "")).strip(),
                source=f"config/agents_data.py#{agent.get('id', '')}",
                boundary="Agent capability example; not a customer result or live execution receipt.",
            )
            for agent in agents
            if _has_evidence_value(agent.get("id")) and _has_evidence_value(agent.get("roi"))
        ),
        key=lambda item: item["claim_id"],
    )
    skill_claims = sorted(
        (
            _commercial_audit_claim(
                claim_id=f"{skill.skill_id}:roi",
                surface="skill",
                text=skill.roi_figure or skill.biz_outcome,
                source=f"{skill.path}#business-value",
                boundary="Method-to-business example; not a verified customer outcome.",
            )
            for skill in skills
            if _has_evidence_value(skill.skill_id)
            and (_has_evidence_value(skill.roi_figure) or _has_evidence_value(skill.biz_outcome))
        ),
        key=lambda item: item["claim_id"],
    )

    agent_quota = min(len(agent_claims), sample_size // 3)
    selected = agent_claims[:agent_quota]
    selected.extend(skill_claims[: sample_size - len(selected)])
    if len(selected) < sample_size:
        selected.extend(agent_claims[agent_quota : agent_quota + sample_size - len(selected)])
    if len(selected) < sample_size:
        raise ValueError("commercial claim audit requires at least 30 commercial claims")

    traceable_count = sum(
        all(
            _has_evidence_value(item.get(field_name))
            for field_name in ("claim_id", "type", "source", "status", "applicable_boundary")
        )
        for item in selected
    )
    complete_count = sum(not item["missing_required_fields"] for item in selected)
    awaiting_count = sum(
        item["status"] == "awaiting_enterprise_validation" for item in selected
    )
    return {
        "schema_version": "paper2skills.commercial-claim-audit.v2",
        "sample_size": sample_size,
        "selection_method": "deterministic_stratified_agent_then_skill_by_claim_id",
        "claims": selected,
        "summary": {
            "sampled": sample_size,
            "traceability_pass_count": traceable_count,
            "commercial_metadata_complete_count": complete_count,
            "awaiting_enterprise_validation_count": awaiting_count,
            "result": (
                "pass_with_pending_validation"
                if traceable_count == sample_size
                else "fail_traceability"
            ),
        },
    }


def write_commercial_claim_audit(
    out: Path,
    skills: list[PlaybookSkill],
    agents: list[dict[str, Any]],
    *,
    sample_size: int = 30,
) -> dict[str, Any]:
    audit = build_commercial_claim_audit(skills, agents, sample_size=sample_size)
    write_file(
        out / "assets" / "evidence-audit.json",
        json.dumps(audit, ensure_ascii=False, indent=2),
    )
    return audit


COMMERCIAL_METRIC_PATTERN = re.compile(
    r"(?i)(?:ROI|ROAS|GMV|ACoS)|"
    r"[¥￥$]\s*\d|"
    r"\d(?:[\d,.]*\d)?\s*(?:%|万元|万|元|倍|天|周|月|小时|分钟|h\b)|"
    r"(?:提升|降低|减少|增长|节省|节约|年化)[^。；\n]{0,24}\d"
)


def _contains_commercial_metric(text: str) -> bool:
    return bool(COMMERCIAL_METRIC_PATTERN.search(str(text or "")))


def _missing_commercial_admission_fields(entry: dict[str, Any]) -> list[str]:
    missing: list[str] = []
    for field_name in COMMERCIAL_REQUIRED_ADMISSION_FIELDS:
        if field_name == "sanitized_no_secrets_no_customer_pii":
            if entry.get(field_name) is not True:
                missing.append(field_name)
        elif field_name == "evidence_grade":
            if entry.get(field_name) not in COMMERCIAL_ALLOWED_EVIDENCE_GRADES:
                missing.append(field_name)
        elif not _has_evidence_value(entry.get(field_name)):
            missing.append(field_name)
    if entry.get(COMMERCIAL_SOURCE_INTEGRITY_MARKER) is not True:
        missing.append("evidence_source_integrity")
    return missing


def _commercial_metric_evidence_decision(
    *,
    missing_metadata: list[str],
    missing_admission: list[str],
    evidence_grade: str,
) -> tuple[str, str, str, list[str]]:
    if missing_metadata:
        return (
            "awaiting_enterprise_validation",
            "retain_pending_validation",
            "missing_required_commercial_evidence",
            list(missing_metadata),
        )
    if missing_admission:
        return (
            "awaiting_enterprise_validation",
            "retain_pending_validation",
            "missing_commercial_evidence_admission",
            list(missing_admission),
        )
    if evidence_grade != COMMERCIAL_PROMOTION_EVIDENCE_GRADE:
        return (
            "awaiting_enterprise_validation",
            "retain_pending_validation",
            "insufficient_commercial_evidence_grade",
            [f"evidence_grade:{COMMERCIAL_PROMOTION_EVIDENCE_GRADE}"],
        )
    return (
        "verified",
        "verified_with_metadata",
        "owner_approved_reproducible_commercial_evidence",
        [],
    )


def _full_evidence_claim(
    *,
    claim_id: str,
    surface: str,
    text: str,
    statement_type: str,
    source: str,
    boundary: str,
    statement_ids: list[str],
    commercial_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Create one deterministic full-site claim record with fail-closed metadata."""
    commercial_metric = _contains_commercial_metric(text)
    supplied_metadata = commercial_metadata or {}
    normalized_metadata = {
        field_name: supplied_metadata.get(field_name) or None
        for field_name in COMMERCIAL_REQUIRED_METADATA
    }
    missing_fields = (
        [
            field_name
            for field_name in COMMERCIAL_REQUIRED_METADATA
            if not _has_evidence_value(normalized_metadata.get(field_name))
        ]
        if commercial_metric
        else []
    )
    owner_approval = {
        "owner_role": supplied_metadata.get("owner_role") or None,
        "owner_approved_at": supplied_metadata.get("owner_approved_at") or None,
        "owner_approval_reference": supplied_metadata.get("owner_approval_reference")
        or None,
        "sanitized_no_secrets_no_customer_pii": (
            supplied_metadata.get("sanitized_no_secrets_no_customer_pii") is True
        ),
    }
    evidence_grade = str(supplied_metadata.get("evidence_grade") or "L0-unverified")
    evidence_sha256 = supplied_metadata.get("evidence_sha256") or None
    source_integrity = (
        "verified"
        if supplied_metadata.get(COMMERCIAL_SOURCE_INTEGRITY_MARKER) is True
        else "unverified"
    )
    missing_admission = (
        _missing_commercial_admission_fields(supplied_metadata)
        if commercial_metric
        else []
    )
    if commercial_metric:
        status, disposition, disposition_reason, next_required = (
            _commercial_metric_evidence_decision(
                missing_metadata=missing_fields,
                missing_admission=missing_admission,
                evidence_grade=evidence_grade,
            )
        )
    else:
        status = "verified" if statement_type == "fact" else "review_required"
        disposition = "not_applicable"
        disposition_reason = "no_commercial_metric_detected"
        next_required = []
    return {
        "claim_id": claim_id,
        "surface": surface,
        "text": str(text).strip(),
        "type": statement_type,
        "source": source,
        "status": status,
        "applicable_boundary": boundary,
        "statement_ids": sorted(set(statement_ids)),
        "commercial_metric": commercial_metric,
        "commercial_metadata": normalized_metadata,
        "missing_required_fields": missing_fields,
        "commercial_owner_approval": owner_approval,
        "commercial_evidence_grade": evidence_grade,
        "commercial_evidence_sha256": evidence_sha256,
        "commercial_source_integrity": source_integrity,
        "missing_admission_fields": missing_admission,
        "commercial_disposition": disposition,
        "disposition_reason": disposition_reason,
        "next_required_evidence": next_required,
    }


def validate_commercial_claim_dispositions(
    claims: list[dict[str, Any]],
) -> dict[str, int | str]:
    """Fail closed on undisposed metrics or evidence/status contradictions."""
    errors: list[str] = []
    metric_claim_count = 0
    disposition_count = 0
    retain_pending_count = 0
    verified_with_metadata_count = 0
    for claim in claims:
        claim_id = str(claim.get("claim_id", "")).strip() or "<missing-claim-id>"
        commercial_metric = bool(claim.get("commercial_metric"))
        metadata = claim.get("commercial_metadata")
        if not isinstance(metadata, dict):
            errors.append(f"{claim_id}: commercial metadata is not an object")
            metadata = {}
        recomputed_missing = [
            field_name
            for field_name in COMMERCIAL_REQUIRED_METADATA
            if not _has_evidence_value(metadata.get(field_name))
        ]
        recorded_missing = claim.get("missing_required_fields")
        owner_approval = claim.get("commercial_owner_approval")
        if not isinstance(owner_approval, dict):
            errors.append(f"{claim_id}: commercial owner approval is not an object")
            owner_approval = {}
        evidence_grade = str(claim.get("commercial_evidence_grade") or "L0-unverified")
        admission_entry: dict[str, Any] = {
            **owner_approval,
            "evidence_grade": evidence_grade,
            "evidence_sha256": claim.get("commercial_evidence_sha256"),
            COMMERCIAL_SOURCE_INTEGRITY_MARKER: (
                claim.get("commercial_source_integrity") == "verified"
            ),
        }
        recomputed_missing_admission = (
            _missing_commercial_admission_fields(admission_entry)
            if commercial_metric
            else []
        )
        recorded_missing_admission = claim.get("missing_admission_fields")
        next_required = claim.get("next_required_evidence")
        if commercial_metric:
            metric_claim_count += 1
            if recorded_missing != recomputed_missing:
                errors.append(f"{claim_id}: missing evidence fields are inconsistent")
            if recorded_missing_admission != recomputed_missing_admission:
                errors.append(f"{claim_id}: missing admission fields are inconsistent")
            expected_status, expected_disposition, expected_reason, expected_next = (
                _commercial_metric_evidence_decision(
                    missing_metadata=recomputed_missing,
                    missing_admission=recomputed_missing_admission,
                    evidence_grade=evidence_grade,
                )
            )
            if next_required != expected_next:
                errors.append(f"{claim_id}: next required evidence is inconsistent")
            if (
                claim.get("status") != expected_status
                or claim.get("commercial_disposition") != expected_disposition
            ):
                if recomputed_missing:
                    errors.append(
                        f"{claim_id}: missing evidence cannot be promoted to verified"
                    )
                elif recomputed_missing_admission:
                    errors.append(
                        f"{claim_id}: missing admission cannot be promoted to verified"
                    )
                elif evidence_grade != COMMERCIAL_PROMOTION_EVIDENCE_GRADE:
                    errors.append(
                        f"{claim_id}: insufficient evidence grade cannot be promoted"
                    )
                else:
                    errors.append(
                        f"{claim_id}: admitted evidence requires verified disposition"
                    )
            else:
                disposition_count += 1
                if expected_disposition == "retain_pending_validation":
                    retain_pending_count += 1
                else:
                    verified_with_metadata_count += 1
            if claim.get("disposition_reason") != expected_reason:
                errors.append(f"{claim_id}: commercial disposition reason is invalid")
        else:
            has_owner_evidence = any(
                _has_evidence_value(owner_approval.get(field_name))
                for field_name in (
                    "owner_role",
                    "owner_approved_at",
                    "owner_approval_reference",
                )
            ) or owner_approval.get("sanitized_no_secrets_no_customer_pii") is True
            has_admission_evidence = (
                evidence_grade != "L0-unverified"
                or _has_evidence_value(claim.get("commercial_evidence_sha256"))
                or claim.get("commercial_source_integrity") == "verified"
            )
            if any(
                _has_evidence_value(metadata.get(field_name)) for field_name in metadata
            ) or has_owner_evidence or has_admission_evidence:
                errors.append(f"{claim_id}: evidence supplied for a non-metric claim")
            if recorded_missing or recorded_missing_admission or next_required:
                errors.append(f"{claim_id}: non-metric claim requests commercial evidence")
            if claim.get("commercial_disposition") != "not_applicable":
                errors.append(f"{claim_id}: non-metric disposition is invalid")
            if claim.get("disposition_reason") != "no_commercial_metric_detected":
                errors.append(f"{claim_id}: non-metric disposition reason is invalid")
    if errors:
        preview = "; ".join(errors[:8])
        suffix = f" (+{len(errors) - 8} more)" if len(errors) > 8 else ""
        raise ValueError(f"invalid commercial claim disposition: {preview}{suffix}")
    return {
        "commercial_metric_disposition_count": disposition_count,
        "undisposed_commercial_metric_count": metric_claim_count - disposition_count,
        "retain_pending_validation_count": retain_pending_count,
        "verified_with_metadata_count": verified_with_metadata_count,
        "commercial_disposition_result": "pass",
    }


def build_full_commercial_claim_audit(
    skills: list[PlaybookSkill],
    agents: list[dict[str, Any]],
    playbooks: list[dict[str, Any]],
    solutions: list[dict[str, Any]],
    workflows: dict[str, Any] | None = None,
    *,
    commercial_evidence: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Inventory every declared decision claim in the P0-7 governed source set."""
    claims: list[dict[str, Any]] = []
    evidence_registry = _normalize_commercial_evidence_entries(
        commercial_evidence or {},
        source="commercial_evidence",
        allow_source_integrity_marker=True,
    )

    def add_claim(**kwargs: Any) -> None:
        if _has_evidence_value(kwargs.get("text")):
            claim_id = str(kwargs.get("claim_id", ""))
            claims.append(
                _full_evidence_claim(
                    **kwargs,
                    commercial_metadata=evidence_registry.get(claim_id),
                )
            )

    for skill in sorted(skills, key=lambda item: item.skill_id):
        base_source = str(skill.path)
        card_scope = f"skill:{skill.skill_id}:card-scope"
        for field_name, statement_type, statement_id, boundary in (
            (
                "problem_solved",
                "inference",
                f"{skill.skill_id}:problem",
                "论文方法到业务问题的项目侧映射，不自动证明客户根因。",
            ),
            (
                "biz_trigger",
                "inference",
                f"{skill.skill_id}:problem",
                "业务触发条件是项目侧场景映射，需以企业数据复核。",
            ),
            (
                "roi_figure",
                "example",
                f"{skill.skill_id}:commercial-example",
                "方法估算或场景示例，不等于客户结果或收益承诺。",
            ),
            (
                "biz_outcome",
                "example",
                f"{skill.skill_id}:commercial-example",
                "示例目标缺少企业样本、基线与计算回执。",
            ),
        ):
            add_claim(
                claim_id=f"skill:{skill.skill_id}:{field_name}",
                surface="skill",
                text=getattr(skill, field_name, ""),
                statement_type=statement_type,
                source=f"{base_source}#{field_name}",
                boundary=boundary,
                statement_ids=[statement_id, card_scope],
            )

    for agent in sorted(agents, key=lambda item: str(item.get("id", ""))):
        agent_id = str(agent.get("id", "")).strip()
        if not agent_id:
            continue
        for field_name, statement_type in (("desc", "inference"), ("roi", "example")):
            add_claim(
                claim_id=f"agent:{agent_id}:{field_name}",
                surface="agent",
                text=agent.get(field_name, ""),
                statement_type=statement_type,
                source=f"config/agents_data.py#{agent_id}.{field_name}",
                boundary="能力定义不构成在线执行结果、客户案例或收益承诺。",
                statement_ids=[f"{agent_id}:commercial-example"],
            )

    for playbook in sorted(playbooks, key=lambda item: str(item.get("id", ""))):
        playbook_id = str(playbook.get("id", "")).strip()
        if not playbook_id:
            continue
        statement_id = f"playbook:{playbook_id}:commercial-scope"
        source_prefix = f"config/playbooks_data.py#{playbook_id}"
        boundary = "手册中的问题、步骤、时效与收益均为配置侧示例，需企业数据复核。"
        for field_name in ("desc", "intro"):
            add_claim(
                claim_id=f"playbook:{playbook_id}:{field_name}",
                surface="playbook",
                text=playbook.get(field_name, ""),
                statement_type="example",
                source=f"{source_prefix}.{field_name}",
                boundary=boundary,
                statement_ids=[statement_id],
            )
        for index, callout in enumerate(playbook.get("roi_callout", [])):
            label = str(callout.get("label", "")).strip()
            value = str(callout.get("value", "")).strip()
            add_claim(
                claim_id=f"playbook:{playbook_id}:roi_callout:{index}",
                surface="playbook",
                text=f"{label}：{value}" if label else value,
                statement_type="example",
                source=f"{source_prefix}.roi_callout[{index}]",
                boundary=boundary,
                statement_ids=[statement_id],
            )
        for index, outcome in enumerate(playbook.get("outcomes", [])):
            add_claim(
                claim_id=f"playbook:{playbook_id}:outcomes:{index}",
                surface="playbook",
                text=outcome,
                statement_type="example",
                source=f"{source_prefix}.outcomes[{index}]",
                boundary=boundary,
                statement_ids=[statement_id],
            )
        for step_index, step in enumerate(playbook.get("steps", [])):
            for field_name in ("step", "problem", "data", "output"):
                add_claim(
                    claim_id=f"playbook:{playbook_id}:steps:{step_index}:{field_name}",
                    surface="playbook",
                    text=step.get(field_name, ""),
                    statement_type="example",
                    source=f"{source_prefix}.steps[{step_index}].{field_name}",
                    boundary=boundary,
                    statement_ids=[statement_id],
                )
            for skill_index, skill_ref in enumerate(step.get("skills", [])):
                add_claim(
                    claim_id=(
                        f"playbook:{playbook_id}:steps:{step_index}:"
                        f"skills:{skill_index}:why"
                    ),
                    surface="playbook",
                    text=skill_ref.get("why", ""),
                    statement_type="example",
                    source=(
                        f"{source_prefix}.steps[{step_index}]."
                        f"skills[{skill_index}].why"
                    ),
                    boundary=boundary,
                    statement_ids=[statement_id],
                )

    for workflow in sorted(
        (workflows or {}).values(), key=lambda item: str(item.get("id", ""))
    ):
        workflow_id = str(workflow.get("id", "")).strip()
        if not workflow_id:
            continue
        statement_id = f"workflow:{workflow_id}:commercial-scope"
        source_path = str(workflow.get("_source_path", "")).strip() or (
            "paper2skills-skills/paper-workflow/definitions/"
            f"{workflow_id}.yaml"
        )
        boundary = (
            "决策路径、阈值、时效、收益与 Skill 角色均为配置候选，"
            "不是企业执行结果或客户回执。"
        )
        add_claim(
            claim_id=f"workflow:{workflow_id}:description",
            surface="workflow",
            text=workflow.get("description", ""),
            statement_type="example",
            source=f"{source_path}#description",
            boundary=boundary,
            statement_ids=[statement_id],
        )
        for outcome_index, outcome in enumerate(workflow.get("outcomes", [])):
            add_claim(
                claim_id=f"workflow:{workflow_id}:outcomes:{outcome_index}",
                surface="workflow",
                text=outcome,
                statement_type="example",
                source=f"{source_path}#outcomes[{outcome_index}]",
                boundary=boundary,
                statement_ids=[statement_id],
            )
        for step_index, step in enumerate(workflow.get("steps", [])):
            add_claim(
                claim_id=f"workflow:{workflow_id}:steps:{step_index}:context",
                surface="workflow",
                text=step.get("context", ""),
                statement_type="example",
                source=f"{source_path}#steps[{step_index}].context",
                boundary=boundary,
                statement_ids=[statement_id],
            )
            for skill_index, skill_ref in enumerate(step.get("skills", [])):
                add_claim(
                    claim_id=(
                        f"workflow:{workflow_id}:steps:{step_index}:"
                        f"skills:{skill_index}:role"
                    ),
                    surface="workflow",
                    text=skill_ref.get("role", ""),
                    statement_type="example",
                    source=(
                        f"{source_path}#steps[{step_index}]."
                        f"skills[{skill_index}].role"
                    ),
                    boundary=boundary,
                    statement_ids=[statement_id],
                )
            for branch_index, branch in enumerate(step.get("branches", [])):
                add_claim(
                    claim_id=(
                        f"workflow:{workflow_id}:steps:{step_index}:"
                        f"branches:{branch_index}:condition"
                    ),
                    surface="workflow",
                    text=branch.get("condition", ""),
                    statement_type="example",
                    source=(
                        f"{source_path}#steps[{step_index}]."
                        f"branches[{branch_index}].condition"
                    ),
                    boundary=boundary,
                    statement_ids=[statement_id],
                )
                for skill_index, skill_ref in enumerate(branch.get("skills", [])):
                    add_claim(
                        claim_id=(
                            f"workflow:{workflow_id}:steps:{step_index}:"
                            f"branches:{branch_index}:skills:{skill_index}:role"
                        ),
                        surface="workflow",
                        text=skill_ref.get("role", ""),
                        statement_type="example",
                        source=(
                            f"{source_path}#steps[{step_index}]."
                            f"branches[{branch_index}].skills[{skill_index}].role"
                        ),
                        boundary=boundary,
                        statement_ids=[statement_id],
                    )
    for solution in sorted(solutions, key=lambda item: str(item.get("id", ""))):
        solution_id = str(solution.get("id", "")).strip()
        if not solution_id:
            continue
        statement_id = f"solution:{solution_id}:commercial-scope"
        source_prefix = f"builders/solutions_data.py#{solution_id}"
        boundary = "方案架构、路线图、时效与收益均为候选设计，不是客户交付回执。"
        for field_name in ("subtitle", "summary", "roi_headline"):
            add_claim(
                claim_id=f"solution:{solution_id}:{field_name}",
                surface="solution",
                text=solution.get(field_name, ""),
                statement_type="example",
                source=f"{source_prefix}.{field_name}",
                boundary=boundary,
                statement_ids=[statement_id],
            )
        for index, layer in enumerate(solution.get("layers", [])):
            add_claim(
                claim_id=f"solution:{solution_id}:layers:{index}:desc",
                surface="solution",
                text=layer.get("desc", ""),
                statement_type="example",
                source=f"{source_prefix}.layers[{index}].desc",
                boundary=boundary,
                statement_ids=[statement_id],
            )
        for index, phase in enumerate(solution.get("phases", [])):
            for field_name in ("duration", "action", "roi"):
                add_claim(
                    claim_id=f"solution:{solution_id}:phases:{index}:{field_name}",
                    surface="solution",
                    text=phase.get(field_name, ""),
                    statement_type="example",
                    source=f"{source_prefix}.phases[{index}].{field_name}",
                    boundary=boundary,
                    statement_ids=[statement_id],
                )
        for index, trap in enumerate(solution.get("traps", [])):
            add_claim(
                claim_id=f"solution:{solution_id}:traps:{index}:desc",
                surface="solution",
                text=trap.get("desc", ""),
                statement_type="inference",
                source=f"{source_prefix}.traps[{index}].desc",
                boundary=boundary,
                statement_ids=[statement_id],
            )

    static_claims = [
        (
            "static:homepage-diagnosis-contract",
            "homepage",
            "首页只组织证据计划、数据缺口与人工确认边界；接口失败时不生成替代结论。",
            "fact",
            "paper2skills-services/app.py#DiagnosisRequest",
            "仅证明本地候选契约；生产可用性仍以能力真值为准。",
            ["homepage:diagnosis-contract"],
        ),
        (
            "static:skill-index-boundary",
            "skill-card",
            "索引卡中的业务映射和量化结果属于待验证内容。",
            "fact",
            "build_playbook.py#render_skill_card",
            "卡片用于检索，不构成客户效果证明。",
            ["skills:index:commercial-scope"],
        ),
        (
            "static:search-preview-boundary",
            "search-preview",
            "搜索预览只复述 Skill 的待验证业务映射。",
            "fact",
            "build_playbook.py#build_search_js",
            "搜索排序和预览不验证根因、ROI 或客户结果。",
            ["skills:index:commercial-scope"],
        ),
        (
            "static:playbook-index-boundary",
            "playbook",
            "场景手册索引中的预期 ROI 属于待企业数据验证示例。",
            "example",
            "config/playbooks_data.py#TOB_PLAYBOOKS",
            "索引文案不代表已经执行或取得收益。",
            ["playbook:index:commercial-scope"],
        ),
        (
            "static:solution-index-boundary",
            "solution",
            "方案库索引中的收益与路线图属于候选设计。",
            "example",
            "builders/solutions_data.py#SOLUTIONS_CATALOG",
            "方案卡不是合同、SLA 或客户交付回执。",
            ["solution:index:commercial-scope"],
        ),
        (
            "static:ai-roadmap-boundary",
            "ai-roadmap",
            "旧路线图中的量化收益、客户案例与岗位替代叙事暂停公开。",
            "example",
            "build_playbook.py#render_roadmap_page",
            "恢复发布前必须补齐样本、基线、时间窗、币种、方法与来源。",
            ["ai-roadmap:commercial-scope"],
        ),
        (
            "static:chat-capability-boundary",
            "chat",
            "对话页只展示失败关闭的产品结构。",
            "fact",
            "paper2skills-services/capabilities.json#chat_analysis",
            "只证明受控构建中的能力契约，不证明生产服务可用。",
            ["chat:capability-boundary"],
        ),
        (
            "static:domain-taxonomy-boundary",
            "domain-index",
            "领域页展示受控构建中的分类与数量。",
            "fact",
            "build-report.json#domains",
            "分类与数量不是客户覆盖率或商业效果。",
            ["domains:index:taxonomy-boundary"],
        ),
        (
            "static:topic-taxonomy-boundary",
            "topic-index",
            "专题页展示受控构建中的跨域聚合分类。",
            "fact",
            "build_playbook.py#render_topic_index_page",
            "分类与数量不是客户覆盖率或商业效果。",
            ["topics:index:taxonomy-boundary"],
        ),
        (
            "static:workflow-index-boundary",
            "workflow-index",
            "工作流索引只汇总待企业复核的配置候选。",
            "example",
            "paper2skills-skills/paper-workflow/definitions/*.yaml",
            "不构成已执行流程、客户采用或收益证明。",
            ["workflows:index:commercial-scope"],
        ),
        (
            "static:playbook-progress-boundary",
            "playbook-progress",
            "进度看板只读取当前浏览器中的本地进度。",
            "fact",
            "build_playbook.py#_render_playbook_progress_page",
            "不证明服务端执行、客户采用或业务结果。",
            ["playbook-progress:local-state-boundary"],
        ),
        (
            "static:pricing-capability-boundary",
            "pricing",
            "接入页只陈述当前公开体验和受控试点边界。",
            "fact",
            "paper2skills-services/capabilities.json",
            "不是购买合同、自动开通承诺或 SLA。",
            ["pricing:capability-boundary"],
        ),
        (
            "static:privacy-retention-contract",
            "privacy",
            "隐私页中的应用级保留规则来自受控源代码契约。",
            "fact",
            "paper2skills-services/app.py#retention-contract",
            "不覆盖尚无生产回执的代理、安全或基础设施日志。",
            ["privacy:retention-contract"],
        ),
    ]
    for claim_id, surface, text, statement_type, source, boundary, statement_ids in static_claims:
        add_claim(
            claim_id=claim_id,
            surface=surface,
            text=text,
            statement_type=statement_type,
            source=source,
            boundary=boundary,
            statement_ids=statement_ids,
        )
    for playbook in sorted(playbooks, key=lambda item: str(item.get("id", ""))):
        playbook_id = str(playbook.get("id", "")).strip()
        if playbook_id:
            add_claim(
                claim_id=f"static:playbook:{playbook_id}:lead-capture",
                surface="playbook",
                text="预约 30 分钟 ROI 测算与 24h 回复均为接洽流程文案。",
                statement_type="example",
                source="build_playbook.py#render_tob_playbook.lead-capture",
                boundary="不构成免费服务、响应时效或收益承诺。",
                statement_ids=[f"playbook:{playbook_id}:commercial-scope"],
            )
    for solution in sorted(solutions, key=lambda item: str(item.get("id", ""))):
        solution_id = str(solution.get("id", "")).strip()
        if solution_id:
            add_claim(
                claim_id=f"static:solution:{solution_id}:roadmap-boundary",
                surface="solution",
                text="实施阶段和时间线是候选路线图。",
                statement_type="example",
                source="build_playbook.py#render_solution_detail",
                boundary="不构成交付周期、SLA 或客户项目计划。",
                statement_ids=[f"solution:{solution_id}:commercial-scope"],
            )

    claims.sort(key=lambda item: item["claim_id"])
    claim_ids = [item["claim_id"] for item in claims]
    if len(claim_ids) != len(set(claim_ids)):
        raise ValueError("full commercial claim audit contains duplicate claim ids")
    unknown_evidence_ids = sorted(set(evidence_registry) - set(claim_ids))
    if unknown_evidence_ids:
        preview = ", ".join(unknown_evidence_ids[:8])
        suffix = (
            f" (+{len(unknown_evidence_ids) - 8} more)"
            if len(unknown_evidence_ids) > 8
            else ""
        )
        raise ValueError(f"unknown commercial evidence claim ids: {preview}{suffix}")
    disposition_summary = validate_commercial_claim_dispositions(claims)
    traceability_pass_count = sum(
        all(
            _has_evidence_value(item.get(field_name))
            for field_name in (
                "claim_id",
                "type",
                "source",
                "status",
                "applicable_boundary",
            )
        )
        and bool(item.get("statement_ids"))
        for item in claims
    )
    metric_claim_count = sum(bool(item["commercial_metric"]) for item in claims)
    awaiting_count = sum(
        item["status"] == "awaiting_enterprise_validation" for item in claims
    )
    complete_count = sum(
        bool(item["commercial_metric"]) and not item["missing_required_fields"]
        for item in claims
    )
    admission_complete_count = sum(
        bool(item["commercial_metric"]) and not item["missing_admission_fields"]
        for item in claims
    )
    if traceability_pass_count != len(claims):
        result = "fail_traceability"
    elif awaiting_count:
        result = "pass_with_all_metrics_disposed_pending_validation"
    else:
        result = "pass_all_metrics_verified_with_metadata"
    return {
        "schema_version": "paper2skills.commercial-claim-audit.v5",
        "audit_mode": "full_declared_claim_set",
        "declared_scope": [
            "homepage_static_contract",
            "skill_problem_roi_trigger_outcome",
            "agent_description_roi",
            "playbook_description_steps_outcomes_roi",
            "workflow_decision_assertions",
            "solution_summary_layers_phases_traps_roi",
            "ai_roadmap_evidence_hold",
            "manual_residual_page_boundaries",
            "search_preview_contract",
        ],
        "claims": claims,
        "summary": {
            "total_claim_count": len(claims),
            "traceability_pass_count": traceability_pass_count,
            "commercial_metric_claim_count": metric_claim_count,
            "commercial_metadata_complete_count": complete_count,
            "commercial_admission_complete_count": admission_complete_count,
            "awaiting_enterprise_validation_count": awaiting_count,
            "review_required_count": sum(
                item["status"] == "review_required" for item in claims
            ),
            "verified_count": sum(item["status"] == "verified" for item in claims),
            "statement_scope_count": len(
                {
                    statement_id
                    for item in claims
                    for statement_id in item["statement_ids"]
                }
            ),
            **disposition_summary,
            "result": result,
        },
    }


def validate_generated_evidence_coverage(
    out: Path, audit: dict[str, Any]
) -> dict[str, Any]:
    """Fail closed unless every declared static statement scope is rendered."""
    required = {
        str(statement_id)
        for claim in audit.get("claims", [])
        for statement_id in claim.get("statement_ids", [])
        if _has_evidence_value(statement_id)
    }
    rendered: set[str] = set()
    statement_pattern = re.compile(r"data-statement-id=(?:\"([^\"]+)\"|'([^']+)')")
    for html_path in sorted(out.rglob("*.html")):
        content = html_path.read_text(encoding="utf-8", errors="strict")
        for match in statement_pattern.finditer(content):
            rendered.add(match.group(1) or match.group(2))
    missing = sorted(required - rendered)
    if missing:
        preview = ", ".join(missing[:8])
        raise ValueError(
            f"missing evidence statement scopes: {preview}"
            + (f" (+{len(missing) - 8} more)" if len(missing) > 8 else "")
        )
    return {
        "required_statement_scope_count": len(required),
        "rendered_statement_scope_count": len(required & rendered),
        "missing_statement_scope_count": 0,
        "result": "pass",
    }


class _VisibleHTMLText(HTMLParser):
    """Extract user-visible HTML text while excluding code and vector assets."""

    _IGNORED_TAGS = {"script", "style", "template", "svg"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._ignored_depth = 0
        self.parts: list[str] = []

    def handle_starttag(
        self, tag: str, attrs: list[tuple[str, str | None]]
    ) -> None:
        del attrs
        if tag.lower() in self._IGNORED_TAGS:
            self._ignored_depth += 1

    def handle_startendtag(
        self, tag: str, attrs: list[tuple[str, str | None]]
    ) -> None:
        del tag, attrs

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in self._IGNORED_TAGS and self._ignored_depth:
            self._ignored_depth -= 1

    def handle_data(self, data: str) -> None:
        if not self._ignored_depth and data.strip():
            self.parts.append(data.strip())

    @property
    def text(self) -> str:
        return " ".join(self.parts)


def audit_generated_residual_metrics(out: Path) -> dict[str, Any]:
    """Fail closed when visible metric-bearing HTML lacks an evidence scope."""
    metric_pages: list[dict[str, Any]] = []
    html_paths = sorted(out.rglob("*.html"))
    contract_pattern = re.compile(
        r"data-evidence-contract=(?:\"paper2skills\.statement\.v1\"|"
        r"'paper2skills\.statement\.v1')"
    )
    statement_pattern = re.compile(r"data-statement-id=(?:\"([^\"]+)\"|'([^']+)')")
    for html_path in html_paths:
        content = html_path.read_text(encoding="utf-8", errors="strict")
        parser = _VisibleHTMLText()
        parser.feed(content)
        parser.close()
        matches = [
            match.group(0).strip()
            for match in COMMERCIAL_METRIC_PATTERN.finditer(parser.text)
        ]
        if not matches:
            continue
        statement_ids = sorted(
            {
                match.group(1) or match.group(2)
                for match in statement_pattern.finditer(content)
            }
        )
        metric_pages.append(
            {
                "path": html_path.relative_to(out).as_posix(),
                "metric_tokens": sorted(set(matches)),
                "evidence_contract_present": bool(contract_pattern.search(content)),
                "statement_ids": statement_ids,
            }
        )

    unscoped = [
        item for item in metric_pages if not item["evidence_contract_present"]
    ]
    result = {
        "schema_version": "paper2skills.residual-metric-audit.v1",
        "audit_mode": "all_generated_visible_html",
        "html_page_count": len(html_paths),
        "metric_page_count": len(metric_pages),
        "scoped_metric_page_count": len(metric_pages) - len(unscoped),
        "unscoped_metric_page_count": len(unscoped),
        "metric_pages": metric_pages,
        "result": "pass" if not unscoped else "fail_unscoped_metric_pages",
    }
    if unscoped:
        preview = ", ".join(item["path"] for item in unscoped[:8])
        raise ValueError(
            f"unscoped metric pages: {preview}"
            + (f" (+{len(unscoped) - 8} more)" if len(unscoped) > 8 else "")
        )
    return result


def write_full_commercial_claim_audit(out: Path, audit: dict[str, Any]) -> None:
    write_file(
        out / "assets" / "evidence-audit.json",
        json.dumps(audit, ensure_ascii=False, indent=2),
    )

