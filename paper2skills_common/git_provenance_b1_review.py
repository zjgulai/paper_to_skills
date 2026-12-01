"""Deterministic, non-mutating review compiler for migration batch B1.

The compiler binds one exact migration queue and one clean canonical Git
checkout.  It emits content-free diff metrics and analyst recommendations;
owner decisions remain empty and no source file is copied or modified.
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Mapping, Sequence
import csv
from datetime import datetime
import difflib
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from typing import Any


SCHEMA_VERSION = "paper2skills.git-provenance-b1-review-queue.v1"
MIGRATION_QUEUE_SCHEMA_VERSION = (
    "paper2skills.git-provenance-migration-review-queue.v1"
)
BATCH_NAME = "B1-governance-tests"
ALLOWED_DECISIONS = [
    "retain_current_candidate",
    "rewrite_against_canonical",
    "drop_current_candidate",
    "defer_for_evidence",
]
OUTPUT_FILENAMES = {
    "queue_json": "b1-review-queue.json",
    "owner_review_csv": "b1-owner-review.csv",
    "summary_markdown": "b1-review-summary.md",
}


class GitProvenanceB1ReviewError(ValueError):
    """Raised when B1 review evidence is incomplete, unsafe, or has drifted."""


def _canonical_json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_json(value: object) -> str:
    return _sha256_bytes(_canonical_json(value).encode("utf-8"))


def _validate_generated_at(value: str) -> str:
    try:
        parsed = datetime.fromisoformat(value)
    except (TypeError, ValueError):
        raise GitProvenanceB1ReviewError(
            "generated_at must be an ISO-8601 timestamp with timezone"
        ) from None
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise GitProvenanceB1ReviewError("generated_at must include a timezone")
    return value


def _validate_head(value: str) -> str:
    if not re.fullmatch(r"[0-9a-f]{40}", value):
        raise GitProvenanceB1ReviewError(
            "expected_head must be a lowercase Git SHA-1"
        )
    return value


def _run_git(repository: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(repository), *args],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise GitProvenanceB1ReviewError(
            f"git {' '.join(args)} failed: {result.stderr.strip()}"
        )
    return result.stdout.strip()


def _mapping(value: object, *, label: str) -> dict[str, Any]:
    if not isinstance(value, Mapping) or not all(isinstance(key, str) for key in value):
        raise GitProvenanceB1ReviewError(f"{label} must be an object")
    return dict(value)


def _string(value: object, *, label: str, limit: int = 500) -> str:
    if not isinstance(value, str):
        raise GitProvenanceB1ReviewError(f"{label} must be a string")
    normalized = value.strip()
    if not normalized or len(normalized) > limit:
        raise GitProvenanceB1ReviewError(f"{label} is outside the allowed length")
    return normalized


def _migration_queue_digest(queue: Mapping[str, Any]) -> str:
    payload = {key: value for key, value in queue.items() if key != "content_sha256"}
    return _sha256_json(payload)


def _review_queue_digest(queue: Mapping[str, Any]) -> str:
    payload = {key: value for key, value in queue.items() if key != "content_sha256"}
    return _sha256_json(payload)


def verify_b1_review_queue_hash(queue: Mapping[str, Any]) -> bool:
    expected = queue.get("content_sha256")
    return (
        queue.get("schema_version") == SCHEMA_VERSION
        and isinstance(expected, str)
        and expected == _review_queue_digest(queue)
    )


def _pathset_sha256(paths: Sequence[str]) -> str:
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(path.encode("utf-8") + b"\n")
    return digest.hexdigest()


def _ledger_sha256(entries: Sequence[Mapping[str, Any]]) -> str:
    digest = hashlib.sha256()
    for entry in sorted(entries, key=lambda item: str(item["path"])):
        digest.update(_canonical_json(dict(entry)).encode("utf-8") + b"\n")
    return digest.hexdigest()


def _safe_relative_path(value: object, *, label: str) -> str:
    relative = _string(value, label=label, limit=1000)
    path = Path(relative)
    if path.is_absolute() or not path.parts or ".." in path.parts:
        raise GitProvenanceB1ReviewError(f"{label} must be repository-relative")
    return path.as_posix()


def _safe_file(root: Path, relative: str, *, label: str) -> Path:
    unresolved = root / relative
    component = root
    for part in Path(relative).parts:
        component /= part
        if component.is_symlink():
            raise GitProvenanceB1ReviewError(
                f"{label} must be a regular non-symlink file: {relative}"
            )
    try:
        path = unresolved.resolve(strict=True)
        path.relative_to(root)
    except (FileNotFoundError, OSError, ValueError):
        raise GitProvenanceB1ReviewError(
            f"{label} is unavailable inside its repository root: {relative}"
        ) from None
    if not path.is_file():
        raise GitProvenanceB1ReviewError(
            f"{label} must be a regular non-symlink file: {relative}"
        )
    return path


def _looks_sensitive(relative: str) -> bool:
    path = Path(relative)
    lowered = [part.lower() for part in path.parts]
    basename = lowered[-1]
    return (
        any(part == ".env" or part.startswith(".env.") for part in lowered)
        or basename in {"credentials", "credentials.json", "id_ed25519", "id_rsa"}
        or path.suffix.lower() in {".key", ".p12", ".pem", ".pfx"}
    )


def _read_bound_text(
    *, root: Path, relative: str, expected_sha256: str, label: str
) -> tuple[bytes, str]:
    if _looks_sensitive(relative):
        raise GitProvenanceB1ReviewError(
            f"sensitive path is outside B1 content review: {relative}"
        )
    content = _safe_file(root, relative, label=label).read_bytes()
    if _sha256_bytes(content) != expected_sha256:
        raise GitProvenanceB1ReviewError(f"{label} SHA-256 drift: {relative}")
    try:
        text = content.decode("utf-8")
    except UnicodeDecodeError:
        raise GitProvenanceB1ReviewError(
            f"{label} must be strict UTF-8 text: {relative}"
        ) from None
    return content, text


def _diff_metrics(
    *, current_bytes: bytes, current_text: str, canonical_bytes: bytes, canonical_text: str
) -> dict[str, int]:
    current_lines = current_text.splitlines()
    canonical_lines = canonical_text.splitlines()
    added = 0
    deleted = 0
    replacement_blocks = 0
    matcher = difflib.SequenceMatcher(
        a=canonical_lines,
        b=current_lines,
        autojunk=False,
    )
    for tag, canonical_start, canonical_end, current_start, current_end in (
        matcher.get_opcodes()
    ):
        if tag == "insert":
            added += current_end - current_start
        elif tag == "delete":
            deleted += canonical_end - canonical_start
        elif tag == "replace":
            added += current_end - current_start
            deleted += canonical_end - canonical_start
            replacement_blocks += 1
    return {
        "added_lines": added,
        "canonical_bytes": len(canonical_bytes),
        "canonical_lines": len(canonical_lines),
        "current_bytes": len(current_bytes),
        "current_lines": len(current_lines),
        "deleted_lines": deleted,
        "replacement_blocks": replacement_blocks,
    }


def _configuration_policy(
    relative: str,
) -> tuple[list[str], str, str, list[str]]:
    if relative.startswith(".github/workflows/"):
        return (
            ["ci_execution_surface"],
            "high_review",
            "rewrite_against_canonical",
            ["ci_configuration_requires_explicit_reconciliation"],
        )
    if relative == ".codex/config.toml":
        return (
            ["project_host_registration"],
            "high_review",
            "rewrite_against_canonical",
            ["host_registration_is_machine_and_candidate_specific"],
        )
    if relative == "Makefile":
        return (
            ["production_command_surface"],
            "high_review",
            "rewrite_against_canonical",
            ["production_capable_command_requires_separate_owner_gate"],
        )
    if relative.startswith("paper2skills-services/config/role_directory"):
        return (
            ["identity_role_fixture"],
            "high_review",
            "rewrite_against_canonical",
            ["identity_role_data_must_remain_candidate_scoped"],
        )
    if relative.startswith("paper2skills-services/deploy/"):
        return (
            ["production_path_fixture"],
            "high_review",
            "rewrite_against_canonical",
            ["host_specific_deploy_configuration_is_not_portable"],
        )
    if relative == "uv.lock":
        return (
            ["generated_lockfile"],
            "medium_review",
            "drop_current_candidate",
            ["lockfile_must_be_regenerated_by_authorized_runtime_gate"],
        )
    if relative == ".gitignore":
        return (
            ["repository_boundary"],
            "medium_review",
            "rewrite_against_canonical",
            ["ignore_rules_require_union_review"],
        )
    if relative == ".graphifyignore":
        return (
            ["repository_analysis_boundary"],
            "low_review",
            "retain_current_candidate",
            ["analysis_exclusions_are_candidate_only_and_non_mutating"],
        )
    if (
        Path(relative).name.startswith("requirements")
        or relative.endswith("/requirements.txt")
    ):
        return (
            ["dependency_surface"],
            "medium_review",
            "rewrite_against_canonical",
            ["dependency_changes_require_runtime_compatibility_review"],
        )
    if relative == "pyproject.toml":
        return (
            ["test_discovery_configuration"],
            "medium_review",
            "retain_current_candidate",
            ["expanded_contract_discovery_requires_fresh_suite_evidence"],
        )
    if relative.endswith("/agents_data.py"):
        return (
            ["agent_catalog_source"],
            "medium_review",
            "retain_current_candidate",
            ["agent_links_require_generator_contract_evidence"],
        )
    if relative.endswith("/commercial_claim_evidence.json"):
        return (
            ["commercial_claim_source"],
            "medium_review",
            "retain_current_candidate",
            ["fail_closed_claim_registry_requires_contract_evidence"],
        )
    if relative.endswith("/skill_handbook_map.yaml"):
        return (
            ["handbook_mapping_source"],
            "medium_review",
            "retain_current_candidate",
            ["handbook_remaps_require_generator_contract_evidence"],
        )
    if relative.endswith("/skill_ps_override.yaml"):
        return (
            ["commercial_copy_source"],
            "medium_review",
            "rewrite_against_canonical",
            ["bulk_commercial_copy_requires_semantic_owner_review"],
        )
    return (
        ["ambiguous_configuration"],
        "medium_review",
        "defer_for_evidence",
        ["no_safe_automatic_configuration_recommendation"],
    )


def _content_risk_signals(*, category: str, relative: str, text: str) -> list[str]:
    if category != "configuration":
        return []
    signals: list[str] = []
    if "/Users/" in text or "/opt/" in text:
        signals.append("absolute_host_path")
    if re.search(r"(?i)(?:\brsync\b|\bssh\s+-|\brm\s+-rf\b)", text):
        signals.append("external_or_destructive_command")
    if re.search(r"(?im)^\s*permissions\s*:\s*(?:write|write-all)\s*$", text):
        signals.append("write_permission")
    if relative.startswith(".github/workflows/") and re.search(
        r"(?m)^\s*-?\s*uses:\s*[^\s]+@v\d+\s*$", text
    ):
        signals.append("floating_ci_action")
    return signals


def _policy(
    *, relative: str, category: str, status: str, current_text: str
) -> tuple[list[str], str, str, list[str]]:
    if category == "tests":
        tier = "medium_review" if status == "different" else "low_review"
        return (
            ["test_contract"],
            tier,
            "retain_current_candidate",
            ["test_is_candidate_guardrail", "fresh_test_execution_required"],
        )
    signals, tier, recommendation, reasons = _configuration_policy(relative)
    signals.extend(
        signal
        for signal in _content_risk_signals(
            category=category,
            relative=relative,
            text=current_text,
        )
        if signal not in signals
    )
    if any(
        signal in {"external_or_destructive_command", "write_permission"}
        for signal in signals
    ):
        tier = "high_review"
    return sorted(signals), tier, recommendation, reasons


def _review_id(
    *, queue_content_sha256: str, relative: str, current_sha256: str
) -> str:
    digest = _sha256_json(
        {
            "migration_queue_content_sha256": queue_content_sha256,
            "path": relative,
            "current_sha256": current_sha256,
        }
    )
    return f"p2s-git-b1-review-{digest[:16]}"


def build_b1_review_queue(
    *,
    current_root: Path,
    canonical_root: Path,
    migration_queue: Mapping[str, Any],
    expected_head: str,
    expected_queue_content_sha256: str,
    expected_b1_pathset_sha256: str,
    expected_b1_count: int,
    generated_at: str,
) -> dict[str, Any]:
    """Build a content-free, non-mutating review queue for exact batch B1."""

    generated_at = _validate_generated_at(generated_at)
    expected_head = _validate_head(expected_head)
    if not re.fullmatch(r"[0-9a-f]{64}", expected_queue_content_sha256):
        raise GitProvenanceB1ReviewError(
            "expected_queue_content_sha256 must be lowercase SHA-256"
        )
    if not re.fullmatch(r"[0-9a-f]{64}", expected_b1_pathset_sha256):
        raise GitProvenanceB1ReviewError(
            "expected_b1_pathset_sha256 must be lowercase SHA-256"
        )
    if expected_b1_count <= 0:
        raise GitProvenanceB1ReviewError("expected_b1_count must be positive")
    try:
        current_root = current_root.resolve(strict=True)
        canonical_root = canonical_root.resolve(strict=True)
    except OSError:
        raise GitProvenanceB1ReviewError(
            "current and canonical roots must exist"
        ) from None
    if not current_root.is_dir() or not canonical_root.is_dir():
        raise GitProvenanceB1ReviewError(
            "current and canonical roots must be directories"
        )
    if current_root == canonical_root:
        raise GitProvenanceB1ReviewError("current and canonical roots must differ")

    observed_head = _run_git(canonical_root, "rev-parse", "HEAD")
    if observed_head != expected_head:
        raise GitProvenanceB1ReviewError("canonical HEAD mismatch")
    if _run_git(canonical_root, "status", "--porcelain=v1", "-uall"):
        raise GitProvenanceB1ReviewError("canonical tree must be clean")
    canonical_tree = _run_git(canonical_root, "rev-parse", "HEAD^{tree}")

    source_queue = _mapping(migration_queue, label="migration queue")
    if source_queue.get("schema_version") != MIGRATION_QUEUE_SCHEMA_VERSION:
        raise GitProvenanceB1ReviewError("migration queue schema_version mismatch")
    observed_queue_digest = _migration_queue_digest(source_queue)
    if source_queue.get("content_sha256") != observed_queue_digest:
        raise GitProvenanceB1ReviewError("migration queue content digest is invalid")
    if observed_queue_digest != expected_queue_content_sha256:
        raise GitProvenanceB1ReviewError("migration queue content digest mismatch")
    if source_queue.get("canonical_head") != expected_head:
        raise GitProvenanceB1ReviewError("migration queue canonical HEAD mismatch")
    raw_entries = source_queue.get("entries")
    if not isinstance(raw_entries, list):
        raise GitProvenanceB1ReviewError("migration queue entries must be a list")

    source_entries: list[dict[str, Any]] = []
    paths: set[str] = set()
    for raw_entry in raw_entries:
        entry = _mapping(raw_entry, label="migration queue entry")
        if entry.get("batch") != BATCH_NAME:
            continue
        relative = _safe_relative_path(entry.get("path"), label="B1 path")
        if relative in paths:
            raise GitProvenanceB1ReviewError(f"duplicate B1 path: {relative}")
        paths.add(relative)
        category = entry.get("category")
        if category not in {"tests", "configuration"}:
            raise GitProvenanceB1ReviewError(
                f"B1 category is outside the contract: {relative}"
            )
        status = entry.get("status")
        if status not in {"current_only", "different"}:
            raise GitProvenanceB1ReviewError(
                f"B1 status is outside the contract: {relative}"
            )
        expected_action = (
            "forward_port_candidate" if category == "tests" else "owner_review"
        )
        if entry.get("action") != expected_action:
            raise GitProvenanceB1ReviewError(
                f"B1 action contradicts its category: {relative}"
            )
        entry["path"] = relative
        source_entries.append(entry)

    if len(source_entries) != expected_b1_count:
        raise GitProvenanceB1ReviewError("B1 item count mismatch")
    observed_pathset = _pathset_sha256([entry["path"] for entry in source_entries])
    if observed_pathset != expected_b1_pathset_sha256:
        raise GitProvenanceB1ReviewError("B1 path-set digest mismatch")

    items: list[dict[str, Any]] = []
    for rank, entry in enumerate(
        sorted(source_entries, key=lambda item: item["path"]),
        start=1,
    ):
        relative = entry["path"]
        current_sha256 = _string(
            entry.get("current_sha256"), label=f"current SHA-256 for {relative}", limit=64
        )
        if not re.fullmatch(r"[0-9a-f]{64}", current_sha256):
            raise GitProvenanceB1ReviewError(
                f"current SHA-256 is invalid: {relative}"
            )
        current_bytes, current_text = _read_bound_text(
            root=current_root,
            relative=relative,
            expected_sha256=current_sha256,
            label="current",
        )
        canonical_bytes = b""
        canonical_text = ""
        canonical_sha256 = entry.get("canonical_sha256")
        if entry["status"] == "different":
            canonical_sha256 = _string(
                canonical_sha256,
                label=f"canonical SHA-256 for {relative}",
                limit=64,
            )
            if not re.fullmatch(r"[0-9a-f]{64}", canonical_sha256):
                raise GitProvenanceB1ReviewError(
                    f"canonical SHA-256 is invalid: {relative}"
                )
            canonical_bytes, canonical_text = _read_bound_text(
                root=canonical_root,
                relative=relative,
                expected_sha256=canonical_sha256,
                label="canonical",
            )
        elif canonical_sha256 is not None:
            raise GitProvenanceB1ReviewError(
                f"current-only B1 item unexpectedly has canonical bytes: {relative}"
            )

        signals, tier, recommendation, reasons = _policy(
            relative=relative,
            category=entry["category"],
            status=entry["status"],
            current_text=current_text,
        )
        items.append(
            {
                "rank": rank,
                "review_id": _review_id(
                    queue_content_sha256=observed_queue_digest,
                    relative=relative,
                    current_sha256=current_sha256,
                ),
                "path": relative,
                "category": entry["category"],
                "subsystem": entry.get("subsystem"),
                "source_status": entry["status"],
                "source_action": entry["action"],
                "canonical_sha256": canonical_sha256,
                "current_sha256": current_sha256,
                "diff": _diff_metrics(
                    current_bytes=current_bytes,
                    current_text=current_text,
                    canonical_bytes=canonical_bytes,
                    canonical_text=canonical_text,
                ),
                "risk_signals": signals,
                "review_tier": tier,
                "recommendation": recommendation,
                "recommendation_reason_codes": reasons,
                "allowed_decisions": list(ALLOWED_DECISIONS),
                "owner_decision": {
                    "decision": None,
                    "owner": None,
                    "owner_note": None,
                },
                "confirmed_issue_severity": "none",
                "status": "pending_owner_decision",
                "auto_mutation_allowed": False,
            }
        )

    category_counts = Counter(item["category"] for item in items)
    status_counts = Counter(item["source_status"] for item in items)
    tier_counts = Counter(item["review_tier"] for item in items)
    recommendation_counts = Counter(item["recommendation"] for item in items)
    queue: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": generated_at,
        "evidence_grade": "L2-local-read-only-review",
        "batch": BATCH_NAME,
        "source_binding": {
            "canonical_head": expected_head,
            "canonical_tree": canonical_tree,
            "migration_queue_schema_version": MIGRATION_QUEUE_SCHEMA_VERSION,
            "migration_queue_content_sha256": observed_queue_digest,
            "b1_pathset_sha256": observed_pathset,
            "b1_source_ledger_sha256": _ledger_sha256(source_entries),
        },
        "result": "owner_decisions_required",
        "mutation_policy": {
            "auto_mutation_allowed": False,
            "mutation_performed": False,
            "required_gate": "explicit_owner_decision_per_item_then_separate_forward_port",
        },
        "stats": {
            "configuration_items": category_counts["configuration"],
            "confirmed_high_items": 0,
            "different_items": status_counts["different"],
            "high_review_items": tier_counts["high_review"],
            "items": len(items),
            "low_review_items": tier_counts["low_review"],
            "medium_review_items": tier_counts["medium_review"],
            "pending_owner_decisions": len(items),
            "test_items": category_counts["tests"],
        },
        "recommendation_counts": dict(sorted(recommendation_counts.items())),
        "review_tier_counts": dict(sorted(tier_counts.items())),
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
    }
    queue["content_sha256"] = _review_queue_digest(queue)
    return queue


def _spreadsheet_safe(value: object) -> str:
    text = str(value or "")
    return "'" + text if text.startswith(("=", "+", "-", "@")) else text


def _render_csv(queue: Mapping[str, Any]) -> str:
    if not verify_b1_review_queue_hash(queue):
        raise GitProvenanceB1ReviewError("B1 review queue content digest is invalid")
    fields = [
        "rank",
        "review_id",
        "path",
        "category",
        "subsystem",
        "source_status",
        "review_tier",
        "risk_signals",
        "added_lines",
        "deleted_lines",
        "replacement_blocks",
        "recommendation",
        "recommendation_reason_codes",
        "allowed_decisions",
        "decision",
        "owner",
        "owner_note",
        "confirmed_issue_severity",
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
                "path": _spreadsheet_safe(item["path"]),
                "category": item["category"],
                "subsystem": _spreadsheet_safe(item["subsystem"]),
                "source_status": item["source_status"],
                "review_tier": item["review_tier"],
                "risk_signals": ";".join(item["risk_signals"]),
                "added_lines": item["diff"]["added_lines"],
                "deleted_lines": item["diff"]["deleted_lines"],
                "replacement_blocks": item["diff"]["replacement_blocks"],
                "recommendation": item["recommendation"],
                "recommendation_reason_codes": ";".join(
                    item["recommendation_reason_codes"]
                ),
                "allowed_decisions": ";".join(item["allowed_decisions"]),
                "decision": "",
                "owner": "",
                "owner_note": "",
                "confirmed_issue_severity": item["confirmed_issue_severity"],
                "status": item["status"],
            }
        )
    return buffer.getvalue()


def _render_summary(queue: Mapping[str, Any]) -> str:
    if not verify_b1_review_queue_hash(queue):
        raise GitProvenanceB1ReviewError("B1 review queue content digest is invalid")
    stats = queue["stats"]
    lines = [
        "# P0-8E B1 governance/tests 只读审阅队列",
        "",
        f"- Canonical HEAD：`{queue['source_binding']['canonical_head']}`",
        f"- Queue SHA-256：`{queue['content_sha256']}`",
        f"- Items：`{stats['items']}`；pending owner decisions：`{stats['pending_owner_decisions']}`",
        f"- Review tiers：high `{stats['high_review_items']}` / medium `{stats['medium_review_items']}` / low `{stats['low_review_items']}`",
        f"- Confirmed High：`{stats['confirmed_high_items']}`",
        "- 边界：review tier 仅表示审阅优先级；recommendation 不是 owner decision。本队列不复制、不改源文件、不改 Host、不访问生产。",
        "",
        "## 推荐汇总",
        "",
        "| Recommendation | Count |",
        "|---|---:|",
    ]
    for recommendation, count in queue["recommendation_counts"].items():
        lines.append(f"| `{recommendation}` | {count} |")
    lines.extend(
        [
            "",
            "## 逐条审阅",
            "",
            "| Rank | Path | Category | Tier | Recommendation | Status |",
            "|---:|---|---|---|---|---|",
        ]
    )
    for item in queue["items"]:
        lines.append(
            f"| {item['rank']} | `{item['path']}` | {item['category']} | "
            f"{item['review_tier']} | `{item['recommendation']}` | {item['status']} |"
        )
    lines.extend(
        [
            "",
            "完整 SHA、content-free diff 指标、风险信号、允许决定及空白 owner 字段以同目录 JSON/CSV 为准。",
            "",
        ]
    )
    return "\n".join(lines)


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
        raise GitProvenanceB1ReviewError(
            "output directory must stay inside repository root"
        ) from None
    if not relative.parts or relative.parts[0] == "playbook":
        raise GitProvenanceB1ReviewError("output directory must stay outside playbook")
    if require_empty and output.exists() and (
        not output.is_dir() or any(output.iterdir())
    ):
        raise GitProvenanceB1ReviewError("output directory must be empty")
    return output


def write_b1_review_artifacts(
    *, queue: Mapping[str, Any], output_dir: Path, repository_root: Path
) -> dict[str, Path]:
    """Atomically write one repository-local B1 review artifact set."""

    if not verify_b1_review_queue_hash(queue):
        raise GitProvenanceB1ReviewError("B1 review queue content digest is invalid")
    output = _normalize_output(
        repository_root=repository_root,
        output_dir=output_dir,
    )
    paths = {
        label: output / filename for label, filename in OUTPUT_FILENAMES.items()
    }
    _atomic_write(
        paths["queue_json"],
        json.dumps(queue, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
    )
    _atomic_write(paths["owner_review_csv"], _render_csv(queue))
    _atomic_write(paths["summary_markdown"], _render_summary(queue))
    return paths


def _load_json(path: Path, *, label: str, max_bytes: int = 10_000_000) -> dict[str, Any]:
    try:
        size = path.stat().st_size
        if size <= 0 or size > max_bytes:
            raise GitProvenanceB1ReviewError(f"{label} size is outside the allowed range")
        value = json.loads(path.read_bytes().decode("utf-8"))
    except GitProvenanceB1ReviewError:
        raise
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        raise GitProvenanceB1ReviewError(f"{label} must be strict UTF-8 JSON") from None
    return _mapping(value, label=label)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build deterministic, non-mutating B1 migration review evidence"
    )
    parser.add_argument("--current-root", required=True)
    parser.add_argument("--canonical-root", required=True)
    parser.add_argument("--migration-queue", required=True)
    parser.add_argument("--expected-head", required=True)
    parser.add_argument("--expected-queue-file-sha256", required=True)
    parser.add_argument("--expected-queue-content-sha256", required=True)
    parser.add_argument("--expected-b1-pathset-sha256", required=True)
    parser.add_argument("--expected-b1-count", required=True, type=int)
    parser.add_argument("--generated-at", required=True)
    parser.add_argument("--output-dir", action="append", default=[], required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        current_root = Path(args.current_root).resolve(strict=True)
    except OSError:
        raise GitProvenanceB1ReviewError("current root is unavailable") from None
    queue_path = Path(args.migration_queue)
    if not queue_path.is_absolute():
        queue_path = current_root / queue_path
    queue_path = _safe_file(
        current_root,
        queue_path.resolve(strict=True).relative_to(current_root).as_posix(),
        label="migration queue",
    )
    queue_bytes = queue_path.read_bytes()
    if _sha256_bytes(queue_bytes) != args.expected_queue_file_sha256:
        raise GitProvenanceB1ReviewError("migration queue file SHA-256 mismatch")
    migration_queue = _load_json(queue_path, label="migration queue")
    build_args = {
        "current_root": current_root,
        "canonical_root": Path(args.canonical_root),
        "migration_queue": migration_queue,
        "expected_head": args.expected_head,
        "expected_queue_content_sha256": args.expected_queue_content_sha256,
        "expected_b1_pathset_sha256": args.expected_b1_pathset_sha256,
        "expected_b1_count": args.expected_b1_count,
        "generated_at": args.generated_at,
    }
    queue = build_b1_review_queue(**build_args)
    second = build_b1_review_queue(**build_args)
    if queue != second:
        raise GitProvenanceB1ReviewError("in-memory B1 review is not deterministic")
    raw_outputs = [Path(value) for value in args.output_dir]
    if len(raw_outputs) != 2:
        raise GitProvenanceB1ReviewError("exactly two output directories are required")
    normalized = [
        _normalize_output(repository_root=current_root, output_dir=path)
        for path in raw_outputs
    ]
    if normalized[0] == normalized[1]:
        raise GitProvenanceB1ReviewError("output directories must be distinct")
    written = [
        write_b1_review_artifacts(
            queue=queue,
            output_dir=path,
            repository_root=current_root,
        )
        for path in normalized
    ]
    for label in OUTPUT_FILENAMES:
        if written[0][label].read_bytes() != written[1][label].read_bytes():
            raise GitProvenanceB1ReviewError(
                f"determinism output mismatch: {OUTPUT_FILENAMES[label]}"
            )
    summary = {
        "content_sha256": queue["content_sha256"],
        "items": queue["stats"]["items"],
        "owner_decisions_recorded": False,
        "output_dirs": [path.relative_to(current_root).as_posix() for path in normalized],
        "promotion_status": queue["promotion_status"],
    }
    print(_canonical_json(summary))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except GitProvenanceB1ReviewError as error:
        print(f"b1_review_failed:{error}", file=sys.stderr)
        raise SystemExit(2) from error
