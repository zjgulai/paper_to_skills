"""Fail-closed validation for the bounded WF-A stockout evidence artifact.

This module validates a sanitized aggregate artifact.  It does not establish that
the supplied business data is true, grant L4 status, or write to the commercial
evidence registry.
"""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError


SCHEMA_VERSION = "paper2skills.stockout-l4-evidence.v1"
TARGET_CLAIM_ID = "workflow:wf-a:outcomes:2"
TARGET_CLAIM_TEXT = "断货率从 8% 降至 3%，减少丢单损失"
PASS_TEMPLATE = "PASS_TEMPLATE_CONTRACT"
PASS_EVIDENCE = "PASS_READY_FOR_OWNER_REVIEW"
BLOCKED = "BLOCKED_EVIDENCE_GATE"

EXACT_STRATA = ["marketplace", "channel", "category", "lifecycle_stage"]
BALANCE_COVARIATES = [
    "baseline_sales",
    "baseline_stockout_rate",
    "replenishment_lead_time",
]
EXCLUDED_SKU_DAY_REASONS = [
    "prelaunch",
    "planned_stop_sale",
    "permanently_delisted",
    "compliance_blocked",
    "voluntarily_paused",
    "inventory_data_outage",
]

TOP_LEVEL_KEYS = {
    "schema_version",
    "evidence_state",
    "claim",
    "privacy",
    "protocol",
    "provenance",
    "sample",
    "matching",
    "outcomes",
}
CLAIM_KEYS = {
    "claim_id",
    "claim_text",
    "validated_scope",
    "owner_role",
    "owner_approved_at",
    "owner_approval_reference",
    "sanitized_no_secrets_no_customer_pii",
    "evidence_grade_requested",
    "currency",
    "currency_reason",
}
PRIVACY_KEYS = {
    "aggregation_level",
    "contains_raw_records",
    "contains_sku_identifiers",
    "contains_order_identifiers",
    "contains_customer_pii",
    "contains_secrets",
    "human_sanitization_review_reference",
}
PROTOCOL_KEYS = {"metric", "time_window", "design", "data_quality", "decision"}
METRIC_KEYS = {
    "name",
    "grain",
    "formula",
    "inventory_field",
    "stockout_threshold_operator",
    "minimum_consecutive_stockout_hours",
    "active_sku_day_rule",
    "excluded_sku_day_reasons",
}
TIME_WINDOW_KEYS = {
    "date_format",
    "rollout_date",
    "pre_start",
    "pre_end",
    "stabilization_start",
    "stabilization_end",
    "post_start",
    "post_end",
    "pre_weeks",
    "stabilization_weeks",
    "post_weeks",
    "stabilization_excluded_from_effect",
    "timezone_strategy",
    "marketplace_timezones",
}
DESIGN_KEYS = {
    "name",
    "primary_population",
    "secondary_population",
    "per_protocol_min_adoption_rate",
    "control_workflow_adoption_allowed",
    "exact_match_strata",
    "continuous_match_covariates",
    "max_abs_smd",
    "min_treatment_retention_rate",
}
DATA_QUALITY_KEYS = {
    "min_hourly_record_coverage",
    "max_arm_missing_rate_difference",
    "missing_sku_days_imputed",
    "missing_sku_days_in_denominator",
}
DECISION_KEYS = {
    "scope",
    "target_pre_rate",
    "target_post_rate",
    "display_rounding",
    "requires_negative_did",
    "on_mismatch",
    "causal_claim_allowed",
}
PROVENANCE_KEYS = {
    "source_description",
    "data_as_of_date",
    "extraction_completed_at",
    "calculation_reference",
}
SAMPLE_KEYS = {
    "description",
    "initial_treatment_sku_count",
    "matched_treatment_sku_count",
    "matched_control_sku_count",
    "per_protocol_treatment_sku_count",
}
MATCHING_KEYS = {"exact_strata_all_matched", "balance"}
BALANCE_ROW_KEYS = {
    "covariate",
    "treatment_mean",
    "treatment_sd",
    "control_mean",
    "control_sd",
    "reported_abs_smd",
}
OUTCOME_KEYS = {"primary_rollout_assignment", "secondary_per_protocol"}
OUTCOME_ROW_KEYS = {
    "market_group",
    "arm",
    "period",
    "stockout_sku_days",
    "active_sku_days",
    "eligible_sku_days_before_data_outage",
    "expected_hourly_records",
    "observed_hourly_records",
}

SENSITIVE_FLAG_KEYS = {
    "sanitized_no_secrets_no_customer_pii",
    "contains_sku_identifiers",
    "contains_order_identifiers",
    "contains_customer_pii",
    "contains_secrets",
}
FORBIDDEN_KEY_TOKENS = (
    "sku_id",
    "asin",
    "order_id",
    "customer_id",
    "customer_email",
    "email",
    "phone",
    "access_token",
    "refresh_token",
    "token",
    "secret",
    "password",
    "private_key",
    "access_key",
    "credential",
)


def _append_unique(errors: list[str], message: str) -> None:
    if message not in errors:
        errors.append(message)


def _mapping(value: object, path: str, errors: list[str]) -> dict[str, Any]:
    if not isinstance(value, dict):
        _append_unique(errors, f"{path} must be an object")
        return {}
    return value


def _exact_keys(
    value: dict[str, Any], expected: set[str], path: str, errors: list[str]
) -> None:
    missing = sorted(expected - set(value))
    unsupported = sorted(set(value) - expected)
    if missing:
        _append_unique(errors, f"{path} missing fields: {', '.join(missing)}")
    if unsupported:
        _append_unique(errors, f"{path} unsupported fields: {', '.join(unsupported)}")


def _scan_sensitive_keys(value: object, path: str, errors: list[str]) -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            normalized = str(key).lower()
            if normalized not in SENSITIVE_FLAG_KEYS and any(
                token in normalized for token in FORBIDDEN_KEY_TOKENS
            ):
                _append_unique(
                    errors, f"forbidden sensitive field at {path}.{key}"
                )
            _scan_sensitive_keys(child, f"{path}.{key}", errors)
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _scan_sensitive_keys(child, f"{path}[{index}]", errors)


def _fixed(
    value: dict[str, Any], key: str, expected: object, path: str, errors: list[str]
) -> None:
    if value.get(key) != expected:
        _append_unique(errors, f"{path}.{key} must equal {expected!r}")


def _required_text(value: object, path: str, errors: list[str]) -> str:
    if not isinstance(value, str) or not value.strip():
        _append_unique(errors, f"{path} is required")
        return ""
    return value.strip()


def _timezone_timestamp(value: object, path: str, errors: list[str]) -> datetime | None:
    text = _required_text(value, path, errors)
    if not text:
        return None
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        _append_unique(errors, f"{path} must be an ISO-8601 timestamp")
        return None
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        _append_unique(errors, f"{path} requires a timezone offset")
        return None
    return parsed


def _iso_date(value: object, path: str, errors: list[str]) -> date | None:
    text = _required_text(value, path, errors)
    if not text:
        return None
    try:
        return date.fromisoformat(text)
    except ValueError:
        _append_unique(errors, f"{path} must be an ISO-8601 date")
        return None


def _positive_int(value: object, path: str, errors: list[str]) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        _append_unique(errors, f"{path} must be a positive integer")
        return None
    return value


def _nonnegative_int(value: object, path: str, errors: list[str]) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        _append_unique(errors, f"{path} must be a non-negative integer")
        return None
    return value


def _number(value: object, path: str, errors: list[str]) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _append_unique(errors, f"{path} must be numeric")
        return None
    return float(value)


def _validate_fixed_contract(payload: dict[str, Any], errors: list[str]) -> None:
    _exact_keys(payload, TOP_LEVEL_KEYS, "root", errors)
    _fixed(payload, "schema_version", SCHEMA_VERSION, "root", errors)

    claim = _mapping(payload.get("claim"), "claim", errors)
    _exact_keys(claim, CLAIM_KEYS, "claim", errors)
    fixed_claim = {
        "claim_id": TARGET_CLAIM_ID,
        "claim_text": TARGET_CLAIM_TEXT,
        "validated_scope": "stockout_rate_only_single_historical_cohort_example",
        "owner_role": "business_owner",
        "evidence_grade_requested": "L4-authorized-live",
        "currency": "not_applicable",
        "currency_reason": "本批只验证断货率，不验证丢单金额。",
    }
    for key, expected in fixed_claim.items():
        _fixed(claim, key, expected, "claim", errors)

    privacy = _mapping(payload.get("privacy"), "privacy", errors)
    _exact_keys(privacy, PRIVACY_KEYS, "privacy", errors)
    privacy_fixed = {
        "aggregation_level": "market_group_arm_period",
        "contains_raw_records": False,
        "contains_sku_identifiers": False,
        "contains_order_identifiers": False,
        "contains_customer_pii": False,
        "contains_secrets": False,
    }
    for key, expected in privacy_fixed.items():
        _fixed(privacy, key, expected, "privacy", errors)

    protocol = _mapping(payload.get("protocol"), "protocol", errors)
    _exact_keys(protocol, PROTOCOL_KEYS, "protocol", errors)

    metric = _mapping(protocol.get("metric"), "protocol.metric", errors)
    _exact_keys(metric, METRIC_KEYS, "protocol.metric", errors)
    metric_fixed = {
        "name": "stockout_rate",
        "grain": "sku_day",
        "formula": "stockout_sku_days / active_sku_days",
        "inventory_field": "sellable_or_available_to_promise_inventory",
        "stockout_threshold_operator": "less_than_or_equal_to_zero",
        "minimum_consecutive_stockout_hours": 12,
        "active_sku_day_rule": "planned_normal_sale_and_sale_eligible",
        "excluded_sku_day_reasons": EXCLUDED_SKU_DAY_REASONS,
    }
    for key, expected in metric_fixed.items():
        _fixed(metric, key, expected, "protocol.metric", errors)

    window = _mapping(protocol.get("time_window"), "protocol.time_window", errors)
    _exact_keys(window, TIME_WINDOW_KEYS, "protocol.time_window", errors)
    window_fixed = {
        "date_format": "ISO-8601",
        "pre_weeks": 8,
        "stabilization_weeks": 2,
        "post_weeks": 8,
        "stabilization_excluded_from_effect": True,
        "timezone_strategy": "marketplace_local_iana",
    }
    for key, expected in window_fixed.items():
        _fixed(window, key, expected, "protocol.time_window", errors)

    design = _mapping(protocol.get("design"), "protocol.design", errors)
    _exact_keys(design, DESIGN_KEYS, "protocol.design", errors)
    design_fixed = {
        "name": "matched_control_pre_post",
        "primary_population": "rollout_assignment",
        "secondary_population": "per_protocol",
        "per_protocol_min_adoption_rate": 0.8,
        "control_workflow_adoption_allowed": False,
        "exact_match_strata": EXACT_STRATA,
        "continuous_match_covariates": BALANCE_COVARIATES,
        "max_abs_smd": 0.1,
        "min_treatment_retention_rate": 0.8,
    }
    for key, expected in design_fixed.items():
        _fixed(design, key, expected, "protocol.design", errors)

    quality = _mapping(protocol.get("data_quality"), "protocol.data_quality", errors)
    _exact_keys(quality, DATA_QUALITY_KEYS, "protocol.data_quality", errors)
    quality_fixed = {
        "min_hourly_record_coverage": 0.99,
        "max_arm_missing_rate_difference": 0.005,
        "missing_sku_days_imputed": False,
        "missing_sku_days_in_denominator": False,
    }
    for key, expected in quality_fixed.items():
        _fixed(quality, key, expected, "protocol.data_quality", errors)

    decision = _mapping(protocol.get("decision"), "protocol.decision", errors)
    _exact_keys(decision, DECISION_KEYS, "protocol.decision", errors)
    decision_fixed = {
        "scope": "single_historical_cohort_example",
        "target_pre_rate": 0.08,
        "target_post_rate": 0.03,
        "display_rounding": "nearest_whole_percentage_point_half_up",
        "requires_negative_did": True,
        "on_mismatch": "retain_pending_and_require_owner_reapproval_for_rewrite",
        "causal_claim_allowed": False,
    }
    for key, expected in decision_fixed.items():
        _fixed(decision, key, expected, "protocol.decision", errors)

    provenance = _mapping(payload.get("provenance"), "provenance", errors)
    _exact_keys(provenance, PROVENANCE_KEYS, "provenance", errors)
    sample = _mapping(payload.get("sample"), "sample", errors)
    _exact_keys(sample, SAMPLE_KEYS, "sample", errors)
    matching = _mapping(payload.get("matching"), "matching", errors)
    _exact_keys(matching, MATCHING_KEYS, "matching", errors)
    outcomes = _mapping(payload.get("outcomes"), "outcomes", errors)
    _exact_keys(outcomes, OUTCOME_KEYS, "outcomes", errors)


def _validate_template_blanks(payload: dict[str, Any], errors: list[str]) -> None:
    if payload.get("evidence_state") != "template_unfilled":
        _append_unique(errors, "root.evidence_state must equal 'template_unfilled'")
    claim = _mapping(payload.get("claim"), "claim", errors)
    privacy = _mapping(payload.get("privacy"), "privacy", errors)
    window = _mapping(
        _mapping(payload.get("protocol"), "protocol", errors).get("time_window"),
        "protocol.time_window",
        errors,
    )
    provenance = _mapping(payload.get("provenance"), "provenance", errors)
    sample = _mapping(payload.get("sample"), "sample", errors)
    matching = _mapping(payload.get("matching"), "matching", errors)
    outcomes = _mapping(payload.get("outcomes"), "outcomes", errors)

    null_paths = {
        "claim.owner_approved_at": claim.get("owner_approved_at"),
        "claim.owner_approval_reference": claim.get("owner_approval_reference"),
        "claim.sanitized_no_secrets_no_customer_pii": claim.get(
            "sanitized_no_secrets_no_customer_pii"
        ),
        "privacy.human_sanitization_review_reference": privacy.get(
            "human_sanitization_review_reference"
        ),
        **{
            f"protocol.time_window.{key}": window.get(key)
            for key in (
                "rollout_date",
                "pre_start",
                "pre_end",
                "stabilization_start",
                "stabilization_end",
                "post_start",
                "post_end",
            )
        },
        **{f"provenance.{key}": provenance.get(key) for key in PROVENANCE_KEYS},
        **{f"sample.{key}": sample.get(key) for key in SAMPLE_KEYS},
        "matching.exact_strata_all_matched": matching.get(
            "exact_strata_all_matched"
        ),
    }
    for path, value in null_paths.items():
        if value is not None:
            _append_unique(errors, f"{path} must remain null in the template")
    if window.get("marketplace_timezones") != []:
        _append_unique(
            errors, "protocol.time_window.marketplace_timezones must be empty in template"
        )
    balance = matching.get("balance")
    if not isinstance(balance, list):
        _append_unique(errors, "matching.balance must be a list")
    else:
        expected_rows = [
            {
                "covariate": covariate,
                "treatment_mean": None,
                "treatment_sd": None,
                "control_mean": None,
                "control_sd": None,
                "reported_abs_smd": None,
            }
            for covariate in BALANCE_COVARIATES
        ]
        if balance != expected_rows:
            _append_unique(errors, "matching.balance template rows are invalid")
    for population in sorted(OUTCOME_KEYS):
        if outcomes.get(population) != []:
            _append_unique(errors, f"outcomes.{population} must be empty in template")


def _validate_dates(
    window: dict[str, Any], provenance: dict[str, Any], errors: list[str]
) -> list[str]:
    names = (
        "rollout_date",
        "pre_start",
        "pre_end",
        "stabilization_start",
        "stabilization_end",
        "post_start",
        "post_end",
    )
    dates = {
        name: _iso_date(window.get(name), f"protocol.time_window.{name}", errors)
        for name in names
    }
    pre_start, pre_end = dates["pre_start"], dates["pre_end"]
    stable_start, stable_end = (
        dates["stabilization_start"],
        dates["stabilization_end"],
    )
    post_start, post_end = dates["post_start"], dates["post_end"]
    rollout = dates["rollout_date"]
    if pre_start and pre_end and (pre_end - pre_start).days + 1 != 56:
        _append_unique(errors, "pre window must contain exactly 56 days")
    if stable_start and stable_end and (stable_end - stable_start).days + 1 != 14:
        _append_unique(errors, "stabilization window must contain exactly 14 days")
    if post_start and post_end and (post_end - post_start).days + 1 != 56:
        _append_unique(errors, "post window must contain exactly 56 days")
    if pre_end and stable_start and pre_end + timedelta(days=1) != stable_start:
        _append_unique(errors, "pre and stabilization windows must be contiguous")
    if stable_end and post_start and stable_end + timedelta(days=1) != post_start:
        _append_unique(errors, "stabilization and post windows must be contiguous")
    if rollout and stable_start and rollout != stable_start:
        _append_unique(errors, "rollout_date must equal stabilization_start")
    data_as_of = _iso_date(
        provenance.get("data_as_of_date"), "provenance.data_as_of_date", errors
    )
    if data_as_of and post_end and data_as_of < post_end:
        _append_unique(errors, "provenance.data_as_of_date cannot precede post_end")
    return [value.isoformat() for value in dates.values() if value]


def _validate_market_timezones(window: dict[str, Any], errors: list[str]) -> list[str]:
    rows = window.get("marketplace_timezones")
    if not isinstance(rows, list) or not rows:
        _append_unique(
            errors, "protocol.time_window.marketplace_timezones requires at least one row"
        )
        return []
    groups: list[str] = []
    seen: set[str] = set()
    for index, raw_row in enumerate(rows):
        path = f"protocol.time_window.marketplace_timezones[{index}]"
        row = _mapping(raw_row, path, errors)
        _exact_keys(row, {"market_group", "iana_timezone"}, path, errors)
        group = _required_text(row.get("market_group"), f"{path}.market_group", errors)
        timezone_name = _required_text(
            row.get("iana_timezone"), f"{path}.iana_timezone", errors
        )
        if group:
            if group in seen:
                _append_unique(errors, f"duplicate market_group: {group}")
            else:
                seen.add(group)
                groups.append(group)
        if timezone_name:
            try:
                ZoneInfo(timezone_name)
            except ZoneInfoNotFoundError:
                _append_unique(errors, f"invalid IANA timezone: {timezone_name}")
    return groups


def _validate_sample_and_matching(
    payload: dict[str, Any], errors: list[str]
) -> dict[str, Any]:
    sample = _mapping(payload.get("sample"), "sample", errors)
    _required_text(sample.get("description"), "sample.description", errors)
    initial = _positive_int(
        sample.get("initial_treatment_sku_count"),
        "sample.initial_treatment_sku_count",
        errors,
    )
    matched = _positive_int(
        sample.get("matched_treatment_sku_count"),
        "sample.matched_treatment_sku_count",
        errors,
    )
    _positive_int(
        sample.get("matched_control_sku_count"),
        "sample.matched_control_sku_count",
        errors,
    )
    per_protocol = _positive_int(
        sample.get("per_protocol_treatment_sku_count"),
        "sample.per_protocol_treatment_sku_count",
        errors,
    )
    retention = 0.0
    if initial is not None and matched is not None:
        if matched > initial:
            _append_unique(
                errors, "matched treatment count cannot exceed initial treatment count"
            )
        retention = matched / initial
        if retention < 0.8:
            _append_unique(errors, "treatment sample retention is below 0.80")
    if matched is not None and per_protocol is not None and per_protocol > matched:
        _append_unique(
            errors, "per-protocol treatment count cannot exceed matched treatment count"
        )

    matching = _mapping(payload.get("matching"), "matching", errors)
    if matching.get("exact_strata_all_matched") is not True:
        _append_unique(errors, "matching.exact_strata_all_matched must be true")
    balance = matching.get("balance")
    seen_covariates: set[str] = set()
    recomputed_balance: dict[str, float] = {}
    if not isinstance(balance, list):
        _append_unique(errors, "matching.balance must be a list")
    else:
        for index, raw_row in enumerate(balance):
            path = f"matching.balance[{index}]"
            row = _mapping(raw_row, path, errors)
            _exact_keys(row, BALANCE_ROW_KEYS, path, errors)
            covariate = _required_text(
                row.get("covariate"), f"{path}.covariate", errors
            )
            treatment_mean = _number(
                row.get("treatment_mean"), f"{path}.treatment_mean", errors
            )
            treatment_sd = _number(
                row.get("treatment_sd"), f"{path}.treatment_sd", errors
            )
            control_mean = _number(
                row.get("control_mean"), f"{path}.control_mean", errors
            )
            control_sd = _number(
                row.get("control_sd"), f"{path}.control_sd", errors
            )
            reported_smd = _number(
                row.get("reported_abs_smd"), f"{path}.reported_abs_smd", errors
            )
            if covariate:
                seen_covariates.add(covariate)
            if treatment_sd is not None and treatment_sd < 0:
                _append_unique(errors, f"matching treatment_sd cannot be negative: {covariate}")
            if control_sd is not None and control_sd < 0:
                _append_unique(errors, f"matching control_sd cannot be negative: {covariate}")
            components = (
                treatment_mean,
                treatment_sd,
                control_mean,
                control_sd,
                reported_smd,
            )
            if all(item is not None for item in components):
                assert treatment_mean is not None
                assert treatment_sd is not None
                assert control_mean is not None
                assert control_sd is not None
                assert reported_smd is not None
                pooled_sd = ((treatment_sd**2 + control_sd**2) / 2) ** 0.5
                if pooled_sd == 0:
                    if treatment_mean != control_mean:
                        _append_unique(
                            errors,
                            f"matching pooled standard deviation is zero with unequal means: {covariate}",
                        )
                        recomputed_smd = float("inf")
                    else:
                        recomputed_smd = 0.0
                else:
                    recomputed_smd = abs(treatment_mean - control_mean) / pooled_sd
                recomputed_balance[covariate] = recomputed_smd
                if abs(reported_smd - recomputed_smd) > 1e-6:
                    _append_unique(
                        errors,
                        f"reported_abs_smd does not match recomputed value: {covariate}",
                    )
                if reported_smd < 0:
                    _append_unique(
                        errors, f"matching abs_smd cannot be negative: {covariate}"
                    )
                if reported_smd > 0.10 or recomputed_smd > 0.10:
                    _append_unique(
                        errors, f"matching abs_smd exceeds 0.10: {covariate}"
                    )
    if seen_covariates != set(BALANCE_COVARIATES):
        _append_unique(
            errors,
            "matching.balance must contain exactly: " + ", ".join(BALANCE_COVARIATES),
        )
    return {
        "treatment_retention_rate": retention,
        "recomputed_abs_smd": recomputed_balance,
    }


def _validate_outcome_population(
    name: str,
    raw_rows: object,
    market_groups: list[str],
    errors: list[str],
) -> dict[str, float]:
    if not isinstance(raw_rows, list):
        _append_unique(errors, f"outcomes.{name} must be a list")
        return {}
    expected_keys = {
        (market, arm, period)
        for market in market_groups
        for arm in ("treatment", "control")
        for period in ("pre", "post")
    }
    seen_keys: set[tuple[str, str, str]] = set()
    totals: dict[tuple[str, str], list[int]] = {
        (arm, period): [0, 0]
        for arm in ("treatment", "control")
        for period in ("pre", "post")
    }
    hourly: dict[str, list[int]] = {"treatment": [0, 0], "control": [0, 0]}
    for index, raw_row in enumerate(raw_rows):
        path = f"outcomes.{name}[{index}]"
        row = _mapping(raw_row, path, errors)
        _exact_keys(row, OUTCOME_ROW_KEYS, path, errors)
        market = _required_text(row.get("market_group"), f"{path}.market_group", errors)
        arm = _required_text(row.get("arm"), f"{path}.arm", errors)
        period = _required_text(row.get("period"), f"{path}.period", errors)
        key = (market, arm, period)
        if key in seen_keys:
            _append_unique(errors, f"duplicate outcome cell: {name}/{market}/{arm}/{period}")
        seen_keys.add(key)
        if key not in expected_keys:
            _append_unique(errors, f"unexpected outcome cell: {name}/{market}/{arm}/{period}")

        stockout = _nonnegative_int(
            row.get("stockout_sku_days"), f"{path}.stockout_sku_days", errors
        )
        active = _positive_int(
            row.get("active_sku_days"), f"{path}.active_sku_days", errors
        )
        eligible = _positive_int(
            row.get("eligible_sku_days_before_data_outage"),
            f"{path}.eligible_sku_days_before_data_outage",
            errors,
        )
        expected_hours = _positive_int(
            row.get("expected_hourly_records"),
            f"{path}.expected_hourly_records",
            errors,
        )
        observed_hours = _nonnegative_int(
            row.get("observed_hourly_records"),
            f"{path}.observed_hourly_records",
            errors,
        )
        if stockout is not None and active is not None:
            if stockout > active:
                _append_unique(errors, f"stockout_sku_days exceeds active_sku_days: {path}")
            if arm in {"treatment", "control"} and period in {"pre", "post"}:
                totals[(arm, period)][0] += stockout
                totals[(arm, period)][1] += active
        if active is not None and eligible is not None and active > eligible:
            _append_unique(
                errors,
                f"active_sku_days exceeds eligible_sku_days_before_data_outage: {path}",
            )
        if eligible is not None and expected_hours is not None:
            if not 23 * eligible <= expected_hours <= 25 * eligible:
                _append_unique(
                    errors,
                    f"expected hourly records must be 23-25 per eligible SKU-day: {path}",
                )
        if expected_hours is not None and observed_hours is not None:
            if observed_hours > expected_hours:
                _append_unique(errors, f"observed hourly records exceed expected: {path}")
            coverage = observed_hours / expected_hours
            if coverage < 0.99:
                _append_unique(
                    errors,
                    "hourly record coverage is below 0.99: "
                    f"{name}/{market}/{arm}/{period}",
                )
            if arm in hourly:
                hourly[arm][0] += observed_hours
                hourly[arm][1] += expected_hours
    missing = sorted(expected_keys - seen_keys)
    if missing:
        formatted = ", ".join("/".join(item) for item in missing)
        _append_unique(errors, f"missing outcome cells for {name}: {formatted}")

    rates: dict[str, float] = {}
    for arm in ("treatment", "control"):
        for period in ("pre", "post"):
            stockout, active = totals[(arm, period)]
            if active > 0:
                rates[f"{arm}_{period}_rate"] = stockout / active
    missing_rates: dict[str, float] = {}
    for arm, (observed, expected) in hourly.items():
        if expected > 0:
            missing_rates[arm] = 1 - observed / expected
    if set(missing_rates) == {"treatment", "control"}:
        difference = abs(missing_rates["treatment"] - missing_rates["control"])
        rates["arm_missing_rate_difference"] = difference
        if difference > 0.005:
            _append_unique(
                errors, f"arm missing-rate difference exceeds 0.005: {name}"
            )
    required_rate_keys = {
        "treatment_pre_rate",
        "treatment_post_rate",
        "control_pre_rate",
        "control_post_rate",
    }
    if required_rate_keys <= set(rates):
        rates["did_rate"] = (
            rates["treatment_post_rate"]
            - rates["treatment_pre_rate"]
            - rates["control_post_rate"]
            + rates["control_pre_rate"]
        )
    return rates


def _rounded_whole_percentage(rate: float) -> int:
    percentage = Decimal(str(rate)) * Decimal("100")
    return int(percentage.quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def _validate_evidence_values(
    payload: dict[str, Any], errors: list[str]
) -> dict[str, Any]:
    if payload.get("evidence_state") != "sanitized_aggregate_ready_for_review":
        _append_unique(
            errors,
            "root.evidence_state must equal 'sanitized_aggregate_ready_for_review'",
        )
    claim = _mapping(payload.get("claim"), "claim", errors)
    owner_approved_at = _timezone_timestamp(
        claim.get("owner_approved_at"), "claim.owner_approved_at", errors
    )
    _required_text(
        claim.get("owner_approval_reference"),
        "claim.owner_approval_reference",
        errors,
    )
    if claim.get("sanitized_no_secrets_no_customer_pii") is not True:
        _append_unique(
            errors, "claim.sanitized_no_secrets_no_customer_pii must be true"
        )

    privacy = _mapping(payload.get("privacy"), "privacy", errors)
    _required_text(
        privacy.get("human_sanitization_review_reference"),
        "privacy.human_sanitization_review_reference",
        errors,
    )

    protocol = _mapping(payload.get("protocol"), "protocol", errors)
    window = _mapping(protocol.get("time_window"), "protocol.time_window", errors)
    provenance = _mapping(payload.get("provenance"), "provenance", errors)
    _validate_dates(window, provenance, errors)
    market_groups = _validate_market_timezones(window, errors)

    _required_text(
        provenance.get("source_description"), "provenance.source_description", errors
    )
    extraction_completed_at = _timezone_timestamp(
        provenance.get("extraction_completed_at"),
        "provenance.extraction_completed_at",
        errors,
    )
    if (
        owner_approved_at is not None
        and extraction_completed_at is not None
        and owner_approved_at < extraction_completed_at
    ):
        _append_unique(
            errors,
            "claim.owner_approved_at cannot precede provenance.extraction_completed_at",
        )
    _required_text(
        provenance.get("calculation_reference"),
        "provenance.calculation_reference",
        errors,
    )
    computed: dict[str, Any] = _validate_sample_and_matching(payload, errors)
    outcomes = _mapping(payload.get("outcomes"), "outcomes", errors)
    primary = _validate_outcome_population(
        "primary_rollout_assignment",
        outcomes.get("primary_rollout_assignment"),
        market_groups,
        errors,
    )
    secondary = _validate_outcome_population(
        "secondary_per_protocol",
        outcomes.get("secondary_per_protocol"),
        market_groups,
        errors,
    )
    computed["primary"] = primary
    computed["secondary"] = secondary
    reproduced = False
    if {
        "treatment_pre_rate",
        "treatment_post_rate",
    } <= set(primary):
        reproduced = (
            _rounded_whole_percentage(primary["treatment_pre_rate"]) == 8
            and _rounded_whole_percentage(primary["treatment_post_rate"]) == 3
        )
        if not reproduced:
            _append_unique(
                errors,
                "primary treatment rates do not reproduce the displayed 8% to 3% claim",
            )
    if "did_rate" in primary and primary["did_rate"] >= 0:
        _append_unique(errors, "primary matched-control DiD must be negative")
    computed["claim_numbers_reproduced"] = reproduced
    computed["causal_claim_allowed"] = False
    return computed


def validate_stockout_evidence(
    payload: object, *, mode: str = "evidence"
) -> dict[str, Any]:
    """Validate one payload without mutating it or granting an evidence grade."""
    if mode not in {"template", "evidence"}:
        raise ValueError("mode must be 'template' or 'evidence'")
    errors: list[str] = []
    if not isinstance(payload, dict):
        errors.append("root must be an object")
        root: dict[str, Any] = {}
    else:
        root = payload
    _scan_sensitive_keys(root, "root", errors)
    _validate_fixed_contract(root, errors)

    computed: dict[str, Any] = {}
    if mode == "template":
        _validate_template_blanks(root, errors)
    else:
        computed = _validate_evidence_values(root, errors)

    if errors:
        result = BLOCKED
        maximum_grade = "L0-unverified"
        supported_claims: list[str] = []
        next_action = (
            "retain_pending_and_require_owner_reapproval_for_rewrite"
            if any("do not reproduce" in item for item in errors)
            else "fix_validation_errors_before_registry_admission"
        )
    elif mode == "template":
        result = PASS_TEMPLATE
        maximum_grade = "L0-unverified"
        supported_claims = ["template structure only; no business result verified"]
        next_action = "fill_with_sanitized_aggregate_evidence_then_revalidate"
    else:
        result = PASS_EVIDENCE
        maximum_grade = "L2-local-validation-only"
        supported_claims = [
            "single historical cohort example structure is ready for owner review"
        ]
        next_action = "owner_review_then_separate_registry_admission"
    raw_claim = root.get("claim")
    claim: dict[str, Any] = raw_claim if isinstance(raw_claim, dict) else {}
    admission_metadata = {
        "owner_role": claim.get("owner_role"),
        "owner_approved_at": claim.get("owner_approved_at"),
        "owner_approval_reference": claim.get("owner_approval_reference"),
        "sanitized_no_secrets_no_customer_pii": claim.get(
            "sanitized_no_secrets_no_customer_pii"
        ),
        "evidence_grade": claim.get("evidence_grade_requested"),
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "mode": mode,
        "result": result,
        "maximum_supported_grade": maximum_grade,
        "supported_claims": supported_claims,
        "forbidden_claims": [
            "universal stockout reduction",
            "causal effect",
            "lost-sales amount",
            "automatic L4 promotion",
        ],
        "errors": errors,
        "computed": computed,
        "admission_metadata": admission_metadata,
        "next_action": next_action,
    }


def validate_stockout_evidence_file(
    path: Path, *, mode: str = "evidence"
) -> dict[str, Any]:
    """Load and validate a UTF-8 JSON artifact, returning a fail-closed report."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        return {
            "schema_version": SCHEMA_VERSION,
            "mode": mode,
            "result": BLOCKED,
            "maximum_supported_grade": "L0-unverified",
            "supported_claims": [],
            "forbidden_claims": ["automatic L4 promotion"],
            "errors": [f"evidence file unavailable: {exc.__class__.__name__}"],
            "computed": {},
            "next_action": "fix_validation_errors_before_registry_admission",
        }
    except json.JSONDecodeError as exc:
        return {
            "schema_version": SCHEMA_VERSION,
            "mode": mode,
            "result": BLOCKED,
            "maximum_supported_grade": "L0-unverified",
            "supported_claims": [],
            "forbidden_claims": ["automatic L4 promotion"],
            "errors": [f"invalid evidence JSON at line {exc.lineno} column {exc.colno}"],
            "computed": {},
            "next_action": "fix_validation_errors_before_registry_admission",
        }
    return validate_stockout_evidence(payload, mode=mode)
