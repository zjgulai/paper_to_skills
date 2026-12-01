#!/usr/bin/env python3
"""Generate a metadata-only lifecycle queue for Codex session and state files.

The scanner intentionally never opens session JSONL or SQLite files for content.
It uses lstat, directory enumeration, statvfs, and lsof path occupancy only.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
import subprocess
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path.home() / ".codex"
SESSIONS = ROOT / "sessions"
STATE_DIR = ROOT / "sqlite"
OUTPUT = Path(__file__).resolve().parent
CANDIDATE = OUTPUT / "candidate"
VERIFY = OUTPUT / "determinism-verify"
PRIOR = OUTPUT.parent / "p0-8e-broader-aggregate-capacity-attribution-2026-09-01"
GUARD_BYTES = 9_320_754_996
RECENT_DAYS = 7
ARCHIVE_AGE_DAYS = 30


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def path_id(prefix: str, logical_relative_path: str) -> str:
    return f"{prefix}-{sha256_bytes(logical_relative_path.encode('utf-8'))}"


def stat_record(path: Path, logical_relative_path: str, kind: str, root_device: int) -> dict[str, Any]:
    try:
        stat = path.lstat()
    except OSError as exc:
        return {
            "item_id": path_id(kind, logical_relative_path),
            "kind": kind,
            "logical_scope": "CODEX_SESSIONS" if kind == "session" else "CODEX_STATE",
            "status": "lstat_error",
            "error_type": type(exc).__name__,
        }

    is_symlink = path.is_symlink()
    is_regular = path.is_file() and not is_symlink
    birth = int(getattr(stat, "st_birthtime", 0) or 0)
    return {
        "item_id": path_id(kind, logical_relative_path),
        "kind": kind,
        "logical_scope": "CODEX_SESSIONS" if kind == "session" else "CODEX_STATE",
        "status": "ok",
        "partition": session_partition(logical_relative_path) if kind == "session" else "state",
        "suffix": path.suffix.lower()[:24] or "none",
        "logical_bytes": stat.st_size,
        "allocated_bytes": stat.st_blocks * 512,
        "mtime_epoch": int(stat.st_mtime),
        "birthtime_epoch": birth,
        "uid_matches": stat.st_uid == os.getuid(),
        "same_device": stat.st_dev == root_device,
        "mode": oct(stat.st_mode & 0o777),
        "nlink": stat.st_nlink,
        "is_symlink": is_symlink,
        "is_regular": is_regular,
    }


def session_partition(logical_relative_path: str) -> str:
    parts = Path(logical_relative_path).parts
    if len(parts) >= 3 and all(part.isdigit() for part in parts[:3]):
        return "/".join(parts[:2])
    return "other"


def session_paths() -> list[tuple[Path, str]]:
    rows: list[tuple[Path, str]] = []
    for directory, dirnames, filenames in os.walk(SESSIONS, followlinks=False):
        dirnames.sort()
        for filename in sorted(filenames):
            path = Path(directory) / filename
            rows.append((path, path.relative_to(SESSIONS).as_posix()))
    return rows


def state_paths() -> list[tuple[Path, str]]:
    paths: list[Path] = []
    for path in ROOT.iterdir():
        if path.is_file() and (path.suffix == ".sqlite" or path.name.endswith((".sqlite-wal", ".sqlite-shm"))):
            paths.append(path)
    if STATE_DIR.is_dir():
        for path in STATE_DIR.iterdir():
            if path.is_file() and (path.suffix == ".sqlite" or path.name.endswith((".sqlite-wal", ".sqlite-shm"))):
                paths.append(path)
    return [(path, path.relative_to(ROOT).as_posix()) for path in sorted(paths, key=lambda item: item.as_posix())]


def scan_metadata() -> tuple[list[dict[str, Any]], dict[str, Path]]:
    session_device = SESSIONS.lstat().st_dev
    state_device = ROOT.lstat().st_dev
    rows: list[dict[str, Any]] = []
    absolute_by_id: dict[str, Path] = {}
    for path, relative in session_paths():
        row = stat_record(path, relative, "session", session_device)
        rows.append(row)
        absolute_by_id[row["item_id"]] = path
    for path, relative in state_paths():
        row = stat_record(path, relative, "state", state_device)
        rows.append(row)
        absolute_by_id[row["item_id"]] = path
    rows.sort(key=lambda row: row["item_id"])
    return rows, absolute_by_id


def lsof_open_ids(absolute_by_id: dict[str, Path]) -> tuple[str, Counter[str]]:
    lsof = shutil.which("lsof")
    if not lsof:
        return "unavailable", Counter()

    reverse = {str(path): item_id for item_id, path in absolute_by_id.items()}
    counts: Counter[str] = Counter()
    commands: list[list[str]] = [[lsof, "-nP", "-Fn", "+D", str(SESSIONS)]]
    state_paths_only = [str(path) for item_id, path in absolute_by_id.items() if item_id.startswith("state-")]
    if state_paths_only:
        commands.append([lsof, "-nP", "-Fn", *state_paths_only])

    for command in commands:
        try:
            process = subprocess.run(command, capture_output=True, text=True, timeout=45)
        except subprocess.TimeoutExpired:
            return "timeout", Counter()
        if process.returncode not in (0, 1):
            return "error", Counter()
        for line in process.stdout.splitlines():
            if not line.startswith("n"):
                continue
            item_id = reverse.get(line[1:])
            if item_id:
                counts[item_id] += 1
    return "ok", counts


def stable_fields(row: dict[str, Any]) -> tuple[Any, ...]:
    keys = (
        "status",
        "logical_bytes",
        "allocated_bytes",
        "mtime_epoch",
        "birthtime_epoch",
        "uid_matches",
        "same_device",
        "mode",
        "nlink",
        "is_symlink",
        "is_regular",
    )
    return tuple(row.get(key) for key in keys)


def disposition(row: dict[str, Any], now: int, lsof_status: str) -> tuple[str, str]:
    if row.get("status") != "ok":
        return "unknown", "metadata_guard_failed"
    if not row.get("uid_matches") or not row.get("same_device") or row.get("is_symlink") or not row.get("is_regular"):
        return "unknown", "owner_device_symlink_or_type_guard_failed"
    if lsof_status != "ok":
        return "unknown", "lsof_guard_unknown"
    if not row.get("stable_between_rounds"):
        return "preserve", "metadata_changed_between_rounds"
    if row.get("open_records", 0) > 0:
        return "preserve", "open_record_observed"

    age_days = row.get("age_days")
    if row["kind"] == "state":
        if age_days is not None and age_days < RECENT_DAYS:
            return "preserve", "recent_state_database"
        return "unknown", "state_semantics_not_visible_to_metadata_only_review"

    if row.get("suffix") != ".jsonl":
        return "unknown", "non_jsonl_session_entry"
    if age_days is None or age_days < RECENT_DAYS:
        return "preserve", "recent_session"
    if age_days >= ARCHIVE_AGE_DAYS:
        return "archive_candidate", "old_stable_closed_session_candidate_for_external_archive_only"
    return "preserve", "session_within_retention_window"


def capacity_samples() -> list[int]:
    values = []
    for _ in range(5):
        stat = os.statvfs(OUTPUT)
        values.append(stat.f_bavail * stat.f_frsize)
    return values


def compile_review() -> tuple[dict[str, Any], list[dict[str, Any]], str]:
    generated_at = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
    before_capacity = capacity_samples()
    round_1, paths_1 = scan_metadata()
    lsof_1_status, open_1 = lsof_open_ids(paths_1)
    round_2, paths_2 = scan_metadata()
    lsof_2_status, open_2 = lsof_open_ids(paths_2)
    after_capacity = capacity_samples()

    map_1 = {row["item_id"]: row for row in round_1}
    map_2 = {row["item_id"]: row for row in round_2}
    now = int(time.time())
    queue: list[dict[str, Any]] = []
    for item_id in sorted(set(map_1) | set(map_2)):
        first = map_1.get(item_id)
        second = map_2.get(item_id)
        row = dict(second or first or {})
        row["present_round_1"] = first is not None
        row["present_round_2"] = second is not None
        row["stable_between_rounds"] = bool(first and second and stable_fields(first) == stable_fields(second))
        row["open_records_round_1"] = open_1.get(item_id, 0)
        row["open_records_round_2"] = open_2.get(item_id, 0)
        row["open_records"] = max(row["open_records_round_1"], row["open_records_round_2"])
        mtime = row.get("mtime_epoch")
        row["age_days"] = None if not isinstance(mtime, int) else max(0, (now - mtime) // 86400)
        route, reason = disposition(row, now, "ok" if lsof_1_status == lsof_2_status == "ok" else "unknown")
        row["disposition"] = route
        row["reason"] = reason
        queue.append(row)

    by_disposition: dict[str, dict[str, int]] = defaultdict(lambda: {"items": 0, "allocated_bytes": 0})
    by_kind: dict[str, dict[str, int]] = defaultdict(lambda: {"items": 0, "allocated_bytes": 0})
    by_partition: dict[str, dict[str, int]] = defaultdict(lambda: {"items": 0, "allocated_bytes": 0})
    for row in queue:
        allocated = int(row.get("allocated_bytes") or 0)
        for bucket, key in ((by_disposition, row["disposition"]), (by_kind, row["kind"]), (by_partition, row.get("partition", "unknown"))):
            bucket[key]["items"] += 1
            bucket[key]["allocated_bytes"] += allocated

    for required_route in ("preserve", "archive_candidate", "cleanup_candidate", "unknown"):
        by_disposition[required_route]

    prior_json = PRIOR / "broader-aggregate-capacity-attribution.json"
    prior_receipt = PRIOR / "receipt.md"
    review = {
        "schema_version": "p2s.codex-session-state-lifecycle-review.v1",
        "generated_at": generated_at,
        "scope": "Codex historical session/state hash-bound metadata-only lifecycle review",
        "evidence_grade": "L2-local-read-only-metadata",
        "policy": {
            "recent_days": RECENT_DAYS,
            "archive_age_days": ARCHIVE_AGE_DAYS,
            "archive_candidate_meaning": "eligible for a later owner review and external archive only; not authorized or executed",
            "cleanup_candidate_requires": "independent proof of safe lifecycle semantics and a separate exact authorization",
        },
        "authorization": {
            "content_read_authorized": False,
            "delete_authorized": False,
            "move_authorized": False,
            "compress_authorized": False,
            "database_read_authorized": False,
            "database_write_authorized": False,
            "cleanup_authorized": False,
            "target_creation_authorized": False,
            "forward_port_authorized": False,
            "production_mutation_authorized": False,
            "governance_artifact_write": True,
        },
        "source_bindings": {
            "prior_json_sha256": sha256_file(prior_json),
            "prior_receipt_sha256": sha256_file(prior_receipt),
            "instruction_sha256": sha256_bytes("授权 Codex historical session/state hash-bound metadata-only lifecycle review；仍不删除、不移动、不压缩、不修改数据库。".encode("utf-8")),
        },
        "guards": {
            "lsof_round_1": lsof_1_status,
            "lsof_round_2": lsof_2_status,
            "metadata_round_1_items": len(round_1),
            "metadata_round_2_items": len(round_2),
            "stable_item_count": sum(1 for row in queue if row["stable_between_rounds"]),
            "changed_item_count": sum(1 for row in queue if not row["stable_between_rounds"]),
            "open_item_count": sum(1 for row in queue if row["open_records"] > 0),
        },
        "capacity_guard": {
            "required_free_bytes": GUARD_BYTES,
            "before_samples": before_capacity,
            "after_samples": after_capacity,
            "before_minimum_free_bytes": min(before_capacity),
            "after_minimum_free_bytes": min(after_capacity),
            "after_shortfall_bytes": max(0, GUARD_BYTES - min(after_capacity)),
            "after_pass_count": sum(value >= GUARD_BYTES for value in after_capacity),
        },
        "summary": {
            "by_disposition": dict(sorted(by_disposition.items())),
            "by_kind": dict(sorted(by_kind.items())),
            "by_partition": dict(sorted(by_partition.items())),
            "theoretical_archive_candidate_bytes": by_disposition["archive_candidate"]["allocated_bytes"],
            "cleanup_candidate_bytes": by_disposition["cleanup_candidate"]["allocated_bytes"],
            "cleanup_candidate_items": by_disposition["cleanup_candidate"]["items"],
        },
        "facts": [
            "the queue is bound to hashed logical relative paths and contains no raw session or state basenames",
            "session and SQLite contents were not opened or queried",
            "archive_candidate is not cleanup authorization or actual reclaimed capacity",
            "state databases without visible lifecycle semantics remain preserve or unknown",
        ],
        "inferences": [
            "old stable closed JSONL sessions may be suitable for a later external archive after owner review",
            "without an eligible external volume or content-aware lifecycle contract, no historical Codex data is an executable cleanup candidate",
        ],
        "unknowns": [
            "project ownership and uniqueness of each session because content inspection is forbidden",
            "database table semantics and application reference contracts",
            "actual APFS reclaim from any later authorized action",
        ],
        "queue": queue,
        "gate_result": "PASS_L2_LOCAL_CODEX_SESSION_STATE_LIFECYCLE_REVIEW_ASSESSED",
        "verdict": "NO_GO_NO_EXECUTABLE_CLEANUP_CANDIDATE_AND_PENDING_EXTERNAL_ARCHIVE_OR_SEPARATE_LIFECYCLE_AUTHORIZATION",
    }

    csv_rows = []
    for row in queue:
        csv_rows.append(
            {
                "item_id": row["item_id"],
                "kind": row["kind"],
                "partition": row.get("partition", "unknown"),
                "allocated_bytes": row.get("allocated_bytes", 0),
                "age_days": row.get("age_days", ""),
                "stable_between_rounds": str(row.get("stable_between_rounds", False)).lower(),
                "open_records": row.get("open_records", 0),
                "disposition": row["disposition"],
                "reason": row["reason"],
                "mutation_authorized": "false",
            }
        )

    lines = [
        "# Codex Session/State Lifecycle Review Summary",
        "",
        f"- Gate result: `{review['gate_result']}`",
        f"- Wider state: `{review['verdict']}`",
        f"- Evidence grade: `{review['evidence_grade']}`",
        f"- Queue items: `{len(queue)}`",
        f"- Stable between rounds: `{review['guards']['stable_item_count']}`",
        f"- Changed between rounds: `{review['guards']['changed_item_count']}`",
        f"- Open items observed: `{review['guards']['open_item_count']}`",
        f"- Capacity guard: `{review['capacity_guard']['after_pass_count']}/5`",
        "",
        "## Disposition",
        "",
        "| Disposition | Items | Allocated bytes |",
        "|---|---:|---:|",
    ]
    for key, values in sorted(by_disposition.items()):
        lines.append(f"| `{key}` | {values['items']} | {values['allocated_bytes']} |")
    lines.extend(
        [
            "",
            "`archive_candidate` only means eligible for a later owner review and external archive. No move, compression, deletion, database operation, target creation or production mutation occurred.",
            "",
            "## Stop boundary",
            "",
            "No item is an executable cleanup candidate under metadata-only evidence. The next gate must either provide an eligible external archive volume or establish a separate content/lifecycle contract and exact authorization.",
        ]
    )

    return review, csv_rows, "\n".join(lines) + "\n"


def write_outputs(review: dict[str, Any], csv_rows: list[dict[str, Any]], summary: str) -> None:
    json_bytes = (json.dumps(review, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
    summary_bytes = summary.encode("utf-8")

    fieldnames = [
        "item_id",
        "kind",
        "partition",
        "allocated_bytes",
        "age_days",
        "stable_between_rounds",
        "open_records",
        "disposition",
        "reason",
        "mutation_authorized",
    ]
    import io

    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fieldnames, lineterminator="\n")
    writer.writeheader()
    writer.writerows(csv_rows)
    csv_bytes = buffer.getvalue().encode("utf-8")

    for directory in (CANDIDATE, VERIFY):
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "session-state-lifecycle-review.json").write_bytes(json_bytes)
        (directory / "session-state-lifecycle-queue.csv").write_bytes(csv_bytes)
        (directory / "session-state-lifecycle-summary.md").write_bytes(summary_bytes)


def main() -> None:
    review, csv_rows, summary = compile_review()
    write_outputs(review, csv_rows, summary)
    disposition = review["summary"]["by_disposition"]
    print("queue_items", len(review["queue"]))
    print("stable_items", review["guards"]["stable_item_count"])
    print("changed_items", review["guards"]["changed_item_count"])
    print("open_items", review["guards"]["open_item_count"])
    print("lsof_rounds", review["guards"]["lsof_round_1"], review["guards"]["lsof_round_2"])
    for key, values in sorted(disposition.items()):
        print("disposition", key, values["items"], values["allocated_bytes"])
    print("capacity_after_pass", review["capacity_guard"]["after_pass_count"], "of 5")
    print("capacity_after_shortfall", review["capacity_guard"]["after_shortfall_bytes"])
    print("cleanup_candidate_items", review["summary"]["cleanup_candidate_items"])


if __name__ == "__main__":
    main()
