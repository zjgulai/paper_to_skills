"""Machine-checkable evidence contracts for newly generated Skill candidates.

The validator is deliberately standard-library only and fail-closed for missing
evidence, type/grade mismatches, unsafe receipt paths, and secret-like fields.
It does not fetch sources or execute any external action.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Sequence


CLAIM_LEDGER_SCHEMA_VERSION = "paper2skills.claim-ledger.v1"

EVIDENCE_GRADE_BY_TYPE: dict[str, str] = {
    "PAPER_RESULT": "L1-public-or-runtime",
    "LOCAL_REPRO": "L2-fixture-or-dry-run",
    "SIMULATION": "LO-S-synthetic",
    "BUSINESS_ASSUMPTION": "L0-unverified",
    "PRODUCTION_OBSERVED": "L3-production-read-only",
    "AUTHORIZED_LIVE": "L4-authorized-live",
    "UNKNOWN": "L0-unverified",
}

SCOPE_ENVIRONMENT_BY_TYPE: dict[str, str] = {
    "PAPER_RESULT": "paper-or-public-source",
    "LOCAL_REPRO": "local",
    "SIMULATION": "synthetic",
    "BUSINESS_ASSUMPTION": "business-hypothesis",
    "PRODUCTION_OBSERVED": "production-read-only",
    "AUTHORIZED_LIVE": "authorized-live",
    "UNKNOWN": "unknown",
}

_RECEIPT_MODE_BY_TYPE: dict[str, str] = {
    "LOCAL_REPRO": "local",
    "SIMULATION": "synthetic",
    "PRODUCTION_OBSERVED": "read-only",
    "AUTHORIZED_LIVE": "authorized-live",
}

_VERIFICATION_STATES = frozenset({"verified", "reviewed", "synced"})
_WORKFLOW_STATES = frozenset(
    {"candidate", "selected", "extracted", "code_created", "verified", "reviewed", "synced"}
)
_NON_SUBSTANTIATING_TYPES = frozenset({"BUSINESS_ASSUMPTION", "UNKNOWN"})
_SECRET_LIKE_KEYS = frozenset(
    {
        "accesstoken",
        "apikey",
        "authorizationheader",
        "bearertoken",
        "clientsecret",
        "cookie",
        "password",
        "privatekey",
        "refreshtoken",
        "secret",
        "setcookie",
    }
)


@dataclass(frozen=True)
class ValidationReport:
    """Structured validation result suitable for API and CLI consumers."""

    errors: tuple[str, ...] = ()
    claim_count: int = 0
    target_state: str | None = None

    @property
    def valid(self) -> bool:
        return not self.errors

    @property
    def gate_status(self) -> str:
        return "pass" if self.valid else "blocked"

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": CLAIM_LEDGER_SCHEMA_VERSION,
            "valid": self.valid,
            "gate_status": self.gate_status,
            "target_state": self.target_state,
            "claim_count": self.claim_count,
            "errors": list(self.errors),
        }


def _is_non_empty_string(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _append_required_string_error(errors: list[str], document: Mapping[str, Any], field: str) -> None:
    if not _is_non_empty_string(document.get(field)):
        errors.append(f"{field} must be a non-empty string")


def _validate_timezone_datetime(value: object, field: str, errors: list[str]) -> None:
    if not _is_non_empty_string(value):
        errors.append(f"{field} must be a dated ISO-8601 timestamp with timezone")
        return
    normalized = str(value).replace("Z", "+00:00")
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError:
        errors.append(f"{field} must be a dated ISO-8601 timestamp with timezone")
        return
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        errors.append(f"{field} must include a timezone offset")


def _parse_timezone_datetime(value: object) -> datetime | None:
    if not _is_non_empty_string(value):
        return None
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        return None
    return parsed


def _resolved_receipt_path(
    claim: Mapping[str, Any],
    project_root: str | Path | None,
) -> Path | None:
    if project_root is None:
        return None
    receipt = claim.get("receipt")
    if not isinstance(receipt, Mapping):
        return None
    raw_path = receipt.get("path")
    if not _is_non_empty_string(raw_path):
        return None
    relative_path = Path(str(raw_path))
    if relative_path.is_absolute() or ".." in relative_path.parts:
        return None
    root = Path(project_root).resolve()
    resolved = (root / relative_path).resolve()
    try:
        resolved.relative_to(root)
    except ValueError:
        return None
    return resolved


def _find_secret_like_fields(value: object, path: str = "claim") -> list[str]:
    errors: list[str] = []
    if isinstance(value, Mapping):
        for key, child in value.items():
            key_text = str(key)
            normalized_key = re.sub(r"[^a-z0-9]", "", key_text.casefold())
            child_path = f"{path}.{key_text}"
            if normalized_key in _SECRET_LIKE_KEYS:
                errors.append(f"{child_path} is a secret-like field and must not be retained")
            errors.extend(_find_secret_like_fields(child, child_path))
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        for index, child in enumerate(value):
            errors.extend(_find_secret_like_fields(child, f"{path}[{index}]"))
    return errors


def _validate_scope(claim: Mapping[str, Any], evidence_type: str, errors: list[str]) -> None:
    scope = claim.get("scope")
    if not isinstance(scope, Mapping):
        errors.append("scope must be an object")
        return
    expected_environment = SCOPE_ENVIRONMENT_BY_TYPE.get(evidence_type)
    if expected_environment is not None and scope.get("environment") != expected_environment:
        errors.append(
            f"scope.environment must be {expected_environment!r} for {evidence_type}"
        )
    _append_required_string_error(errors, scope, "subject")


def _validate_assumptions(claim: Mapping[str, Any], errors: list[str]) -> None:
    assumptions = claim.get("assumptions")
    if not isinstance(assumptions, list) or not assumptions:
        errors.append("assumptions must be a non-empty list")
        return
    if any(not _is_non_empty_string(item) for item in assumptions):
        errors.append("assumptions entries must be non-empty strings")


def _validate_receipt(
    claim: Mapping[str, Any],
    evidence_type: str,
    project_root: str | Path | None,
    errors: list[str],
) -> None:
    receipt = claim.get("receipt")
    if not isinstance(receipt, Mapping):
        errors.append("receipt must be an object")
        return

    raw_path = receipt.get("path")
    if not _is_non_empty_string(raw_path):
        errors.append("receipt.path must be a non-empty repository-relative path")
    else:
        receipt_path = Path(str(raw_path))
        if receipt_path.is_absolute() or ".." in receipt_path.parts:
            errors.append("receipt.path must be repository-relative and cannot traverse parents")
        elif project_root is None:
            errors.append("project_root is required to confirm an inspectable receipt.path")
        else:
            root = Path(project_root).resolve()
            resolved_receipt = (root / receipt_path).resolve()
            try:
                resolved_receipt.relative_to(root)
            except ValueError:
                errors.append("receipt.path must resolve inside the repository root")
            else:
                if not resolved_receipt.is_file():
                    errors.append("receipt.path must reference an inspectable local file")

    _validate_timezone_datetime(receipt.get("observed_at"), "receipt.observed_at", errors)
    expected_mode = _RECEIPT_MODE_BY_TYPE[evidence_type]
    if receipt.get("mode") != expected_mode:
        errors.append(f"receipt.mode must be {expected_mode!r} for {evidence_type}")


def _validate_authorization(claim: Mapping[str, Any], errors: list[str]) -> None:
    authorization = claim.get("authorization")
    if not isinstance(authorization, Mapping):
        errors.append("authorization must be an object")
        return
    _append_required_string_error(errors, authorization, "authorized_by")
    _append_required_string_error(errors, authorization, "scope")
    _validate_timezone_datetime(
        authorization.get("authorized_at"),
        "authorization.authorized_at",
        errors,
    )


def validate_claim(
    claim: object,
    *,
    project_root: str | Path | None = None,
) -> ValidationReport:
    """Validate one claim without fetching or executing its evidence."""

    if not isinstance(claim, Mapping):
        return ValidationReport(errors=("claim must be an object",), claim_count=1)

    errors = _find_secret_like_fields(claim)
    _append_required_string_error(errors, claim, "claim_id")
    _append_required_string_error(errors, claim, "statement")

    evidence_type = claim.get("evidence_type")
    if evidence_type not in EVIDENCE_GRADE_BY_TYPE:
        errors.append(f"evidence_type must be one of {sorted(EVIDENCE_GRADE_BY_TYPE)}")
        return ValidationReport(errors=tuple(errors), claim_count=1)

    expected_grade = EVIDENCE_GRADE_BY_TYPE[str(evidence_type)]
    if claim.get("evidence_grade") != expected_grade:
        errors.append(f"evidence_grade must be {expected_grade!r} for {evidence_type}")

    supports_verification = claim.get("supports_candidate_verification")
    if not isinstance(supports_verification, bool):
        errors.append("supports_candidate_verification must be a boolean")
    elif evidence_type in _NON_SUBSTANTIATING_TYPES and supports_verification:
        errors.append(
            f"supports_candidate_verification must be false for {evidence_type}"
        )

    _validate_scope(claim, str(evidence_type), errors)

    if evidence_type == "PAPER_RESULT":
        source = claim.get("source")
        if not isinstance(source, Mapping):
            errors.append("source must be an object")
        else:
            _append_required_string_error(errors, source, "citation")
            _append_required_string_error(errors, source, "locator")
    elif evidence_type == "LOCAL_REPRO":
        _validate_receipt(claim, str(evidence_type), project_root, errors)
    elif evidence_type == "SIMULATION":
        _validate_assumptions(claim, errors)
        _validate_receipt(claim, str(evidence_type), project_root, errors)
    elif evidence_type == "BUSINESS_ASSUMPTION":
        _validate_assumptions(claim, errors)
        _append_required_string_error(errors, claim, "next_evidence")
    elif evidence_type == "PRODUCTION_OBSERVED":
        _validate_receipt(claim, str(evidence_type), project_root, errors)
    elif evidence_type == "AUTHORIZED_LIVE":
        _validate_authorization(claim, errors)
        _validate_receipt(claim, str(evidence_type), project_root, errors)
    elif evidence_type == "UNKNOWN":
        _append_required_string_error(errors, claim, "blocker")
        _append_required_string_error(errors, claim, "next_evidence")

    return ValidationReport(errors=tuple(errors), claim_count=1)


def validate_ledger(
    ledger: object,
    *,
    project_root: str | Path | None = None,
    target_state: str | None = None,
    expected_candidate_id: str | None = None,
) -> ValidationReport:
    """Validate a complete claim ledger for a workflow state."""

    if not isinstance(ledger, Mapping):
        return ValidationReport(
            errors=("ledger must be an object",),
            target_state=target_state,
        )

    errors = _find_secret_like_fields(ledger, "ledger")
    if ledger.get("schema_version") != CLAIM_LEDGER_SCHEMA_VERSION:
        errors.append(f"schema_version must be {CLAIM_LEDGER_SCHEMA_VERSION!r}")
    _append_required_string_error(errors, ledger, "candidate_id")
    if expected_candidate_id is not None:
        if not _is_non_empty_string(expected_candidate_id):
            errors.append("expected_candidate_id must be a non-empty string")
        elif ledger.get("candidate_id") != expected_candidate_id:
            errors.append("ledger candidate_id must match expected_candidate_id")
    if ledger.get("material_claims_complete") is not True:
        errors.append("material_claims_complete must be true")

    claims = ledger.get("claims")
    if not isinstance(claims, list) or not claims:
        errors.append("claims must be a non-empty list")
        claim_items: list[object] = []
    else:
        claim_items = claims

    seen_claim_ids: set[str] = set()
    substantiating_claims = 0
    for index, claim in enumerate(claim_items):
        claim_report = validate_claim(claim, project_root=project_root)
        errors.extend(f"claims[{index}].{error}" for error in claim_report.errors)
        if not isinstance(claim, Mapping):
            continue
        claim_id = claim.get("claim_id")
        if _is_non_empty_string(claim_id):
            claim_id_text = str(claim_id)
            if claim_id_text in seen_claim_ids:
                errors.append(f"duplicate claim_id: {claim_id_text}")
            seen_claim_ids.add(claim_id_text)
        if (
            claim_report.valid
            and claim.get("supports_candidate_verification") is True
            and claim.get("evidence_type") not in _NON_SUBSTANTIATING_TYPES
        ):
            substantiating_claims += 1

    if target_state is not None and target_state not in _WORKFLOW_STATES:
        errors.append(f"target_state must be one of {sorted(_WORKFLOW_STATES)}")
    elif target_state in _VERIFICATION_STATES and substantiating_claims == 0:
        errors.append(
            "verified, reviewed, and synced gates require at least one valid substantiating evidence claim"
        )

    return ValidationReport(
        errors=tuple(errors),
        claim_count=len(claim_items),
        target_state=target_state,
    )


def validate_claim_transition(
    previous_claim: object,
    next_claim: object,
    *,
    project_root: str | Path | None = None,
) -> ValidationReport:
    """Validate a reclassification without silently upgrading evidence."""

    previous_report = validate_claim(previous_claim, project_root=project_root)
    next_report = validate_claim(next_claim, project_root=project_root)
    errors = [f"previous.{error}" for error in previous_report.errors]
    errors.extend(f"next.{error}" for error in next_report.errors)

    if not isinstance(previous_claim, Mapping) or not isinstance(next_claim, Mapping):
        return ValidationReport(errors=tuple(errors), claim_count=1)

    if previous_claim.get("claim_id") != next_claim.get("claim_id"):
        errors.append("claim_id must remain stable across an evidence transition")

    previous_type = previous_claim.get("evidence_type")
    next_type = next_claim.get("evidence_type")
    if previous_type == next_type:
        pass
    elif previous_type in _NON_SUBSTANTIATING_TYPES and next_type not in _NON_SUBSTANTIATING_TYPES:
        pass
    elif previous_type == "PRODUCTION_OBSERVED" and next_type == "AUTHORIZED_LIVE":
        previous_path = _resolved_receipt_path(previous_claim, project_root)
        next_path = _resolved_receipt_path(next_claim, project_root)
        if previous_path is not None and next_path is not None and previous_path == next_path:
            errors.append("AUTHORIZED_LIVE requires a distinct resolved receipt from PRODUCTION_OBSERVED")

        previous_receipt = previous_claim.get("receipt")
        authorization = next_claim.get("authorization")
        next_receipt = next_claim.get("receipt")
        if (
            isinstance(previous_receipt, Mapping)
            and isinstance(authorization, Mapping)
            and isinstance(next_receipt, Mapping)
        ):
            previous_observed_at = _parse_timezone_datetime(previous_receipt.get("observed_at"))
            authorized_at = _parse_timezone_datetime(authorization.get("authorized_at"))
            next_observed_at = _parse_timezone_datetime(next_receipt.get("observed_at"))
            if (
                previous_observed_at is not None
                and authorized_at is not None
                and next_observed_at is not None
                and not (previous_observed_at < authorized_at <= next_observed_at)
            ):
                errors.append(
                    "L3-to-L4 chronology must satisfy "
                    "previous.receipt.observed_at < authorization.authorized_at "
                    "<= next.receipt.observed_at"
                )
    else:
        errors.append(f"unsupported evidence transition: {previous_type} -> {next_type}")

    return ValidationReport(errors=tuple(errors), claim_count=1)
