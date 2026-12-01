"""Deterministic, review-only migration manifest for a detached project snapshot.

The compiler compares a non-Git current tree with one exact, clean canonical
Git checkout.  It classifies every relative path but never copies source files,
creates branches, commits, pushes, or reads environment/credential contents.
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Mapping, Sequence
from copy import deepcopy
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any


MANIFEST_SCHEMA_VERSION = "paper2skills.git-provenance-migration-manifest.v1"
QUEUE_SCHEMA_VERSION = "paper2skills.git-provenance-migration-review-queue.v1"
RULESET_VERSION = "paper2skills.git-provenance-classification.2026-08-23.v1"
OUTPUT_FILENAMES = {
    "migration_manifest": "migration-manifest.json",
    "migration_review_queue": "migration-review-queue.json",
}
CATEGORIES = {
    "runtime_code",
    "tests",
    "configuration",
    "documentation_content",
    "generated_artifact",
    "environment_ephemeral",
}
ENVIRONMENT_ROOTS = {
    ".codegraph",
    ".mas",
    ".mypy_cache",
    ".omo",
    ".playwright-cli",
    ".playwright-mcp",
    ".preview",
    ".pytest_cache",
    ".ruff_cache",
    ".venv",
    "graphify-out",
    "logs",
    "node_modules",
    "tmp",
    "venv",
}
GENERATED_ROOTS = {".evo", "archive", "artifacts", "playbook"}
RUNTIME_ROOTS = {
    "mas",
    "paper2skills-code",
    "paper2skills-services",
    "paper2skills-skills",
    "paper2skills_common",
}
CODE_SUFFIXES = {".css", ".html", ".js", ".mjs", ".py", ".sh", ".ts", ".tsx"}
DOCUMENT_SUFFIXES = {".csv", ".md", ".pdf", ".rst", ".txt"}
CONFIG_NAMES = {
    ".gitignore",
    ".graphifyignore",
    ".python-version",
    "Makefile",
    "pyproject.toml",
    "uv.lock",
}
SENSITIVE_NAMES = {
    ".netrc",
    ".npmrc",
    ".pypirc",
    "credentials",
    "credentials.json",
    "id_ed25519",
    "id_rsa",
    "token.json",
}
SENSITIVE_SUFFIXES = {".key", ".p12", ".pem", ".pfx"}
SENSITIVE_STRUCTURED_SUFFIXES = {
    ".cfg",
    ".conf",
    ".csv",
    ".ini",
    ".json",
    ".log",
    ".toml",
    ".txt",
    ".yaml",
    ".yml",
}
SENSITIVE_BASENAME_PATTERN = re.compile(
    r"(?:^|[._-])(?:password|passwd|credentials?|secrets?|private[._-]?key|"
    r"api[._-]?key|access[._-]?token|auth[._-]?token)(?:[._-]|$)",
    re.IGNORECASE,
)
SUBSYSTEMS = {
    ".github": "ci_governance",
    ".codex": "local_host_configuration",
    "archive": "archive",
    "artifacts": "audit_evidence",
    "docs": "documentation",
    "mas": "mas_runtime",
    "paper2skills-code": "code_templates",
    "paper2skills-data": "sample_data",
    "paper2skills-services": "services",
    "paper2skills-skills": "skill_pipeline",
    "paper2skills-vault": "knowledge_vault",
    "paper2skills_common": "common_runtime",
    "playbook": "generated_playbook",
}


class GitProvenanceManifestError(ValueError):
    """Raised when the read-only migration-manifest contract does not hold."""


def _canonical_json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_json(value: object) -> str:
    return _sha256_bytes(_canonical_json(value).encode("utf-8"))


def _with_content_digest(value: Mapping[str, Any]) -> dict[str, Any]:
    document = deepcopy(dict(value))
    document["content_sha256"] = _sha256_json(document)
    return document


def _render_json(value: Mapping[str, Any]) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode(
        "utf-8"
    )


def _validate_generated_at(value: str) -> str:
    try:
        parsed = datetime.fromisoformat(value)
    except (TypeError, ValueError):
        raise GitProvenanceManifestError(
            "generated_at must be an ISO-8601 timestamp with timezone"
        ) from None
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise GitProvenanceManifestError("generated_at must include a timezone")
    return value


def _validate_expected_head(value: str) -> str:
    if not re.fullmatch(r"[0-9a-f]{40}", value):
        raise GitProvenanceManifestError("expected_head must be a lowercase Git SHA-1")
    return value


def _run_git(repository: Path, *args: str, binary: bool = False) -> bytes | str:
    result = subprocess.run(
        ["git", "-C", str(repository), *args],
        capture_output=True,
        text=not binary,
    )
    if result.returncode != 0:
        error = result.stderr if isinstance(result.stderr, str) else result.stderr.decode(
            "utf-8", "replace"
        )
        raise GitProvenanceManifestError(f"git {' '.join(args)} failed: {error.strip()}")
    return result.stdout


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
    except OSError:
        raise GitProvenanceManifestError(f"file could not be hashed: {path.name}") from None
    return digest.hexdigest()


def _path_set_digest(paths: Sequence[str]) -> str:
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(path.encode("utf-8") + b"\n")
    return digest.hexdigest()


def _is_sensitive_path(relative: str) -> bool:
    path = Path(relative)
    lowered = [part.lower() for part in path.parts]
    basename = lowered[-1]
    return (
        any(part == ".env" or part.startswith(".env.") for part in lowered)
        or basename in SENSITIVE_NAMES
        or path.suffix.lower() in SENSITIVE_SUFFIXES
        or (
            path.suffix.lower() in SENSITIVE_STRUCTURED_SUFFIXES
            and SENSITIVE_BASENAME_PATTERN.search(basename) is not None
        )
    )


def _is_environment_path(relative: str) -> bool:
    path = Path(relative)
    parts = path.parts
    return (
        _is_sensitive_path(relative)
        or not parts
        or parts[0] in ENVIRONMENT_ROOTS
        or "__pycache__" in parts
        or path.name == ".DS_Store"
        or path.suffix.lower() == ".pyc"
    )


def _is_test_path(relative: str) -> bool:
    path = Path(relative)
    name = path.name
    return "tests" in path.parts or name.startswith("test_") or name.endswith("_test.py")


def _is_configuration_path(relative: str) -> bool:
    path = Path(relative)
    return (
        path.parts[0] in {".codex", ".github"}
        or path.name in CONFIG_NAMES
        or path.name.startswith("requirements")
        or "config" in path.parts
        or path.suffix.lower() in {".toml", ".yaml", ".yml"}
    )


def _category_for_path(relative: str) -> tuple[str, bool]:
    path = Path(relative)
    top = path.parts[0]
    if _is_environment_path(relative):
        return "environment_ephemeral", True
    if top in GENERATED_ROOTS or (
        len(path.parts) == 1 and path.suffix.lower() in {".jpeg", ".jpg", ".log", ".png"}
    ):
        return "generated_artifact", True
    if _is_test_path(relative):
        return "tests", True
    if _is_configuration_path(relative):
        return "configuration", True
    if top in RUNTIME_ROOTS and path.suffix.lower() in CODE_SUFFIXES:
        return "runtime_code", True
    if (
        top in {"docs", "paper2skills-data", "paper2skills-vault"}
        or path.name in {"AGENTS.md", "CLAUDE.md", "README.md"}
        or path.suffix.lower() in DOCUMENT_SUFFIXES
    ):
        return "documentation_content", True
    return "documentation_content", False


def _subsystem_for_path(relative: str) -> str:
    return SUBSYSTEMS.get(Path(relative).parts[0], "root_governance")


def _action_and_batch(
    *, relative: str, status: str, category: str, recognized: bool
) -> tuple[str, str | None, str]:
    top = Path(relative).parts[0]
    if status == "same":
        return "no_action", None, "bytes_match_canonical"
    if status == "canonical_only":
        return "retain_canonical", None, "canonical_path_is_not_deleted_by_manifest"
    if category == "environment_ephemeral":
        return "exclude_environment", None, "environment_content_is_not_migrated"
    if status in {"content_skipped", "type_mismatch"} or not recognized:
        return "owner_review", "B5-evidence-review", "fail_closed_owner_review"
    if category == "tests":
        return "forward_port_candidate", "B1-governance-tests", "test_requires_diff_review"
    if category == "configuration":
        return "owner_review", "B1-governance-tests", "configuration_requires_owner_review"
    if category == "runtime_code":
        batch = (
            "B3-skill-pipeline"
            if top in {"paper2skills-code", "paper2skills-skills"}
            else "B2-runtime-foundation"
        )
        return "forward_port_candidate", batch, "runtime_source_requires_forward_port"
    if category == "documentation_content":
        return (
            "forward_port_candidate",
            "B4-knowledge-content",
            "content_requires_forward_port",
        )
    if category == "generated_artifact" and top == "playbook":
        return (
            "regenerate_from_source",
            "B6-regenerate-after-source",
            "generated_playbook_is_rebuilt_after_sources",
        )
    if category == "generated_artifact":
        return "preserve_evidence", "B5-evidence-review", "evidence_requires_retention_review"
    raise GitProvenanceManifestError(f"unhandled migration category: {category}")


def _canonical_entries(canonical_root: Path) -> dict[str, dict[str, str]]:
    raw = _run_git(canonical_root, "ls-tree", "-r", "-z", "HEAD", binary=True)
    assert isinstance(raw, bytes)
    entries: dict[str, dict[str, str]] = {}
    for item in raw.split(b"\0"):
        if not item:
            continue
        try:
            metadata, encoded_path = item.split(b"\t", 1)
            mode, object_type, object_id = metadata.split(b" ")
            relative = encoded_path.decode("utf-8")
        except (UnicodeDecodeError, ValueError):
            raise GitProvenanceManifestError("canonical tree contains an invalid path") from None
        if object_type != b"blob" or mode not in {b"100644", b"100755"}:
            raise GitProvenanceManifestError(
                f"canonical tree contains unsupported entry: {relative}"
            )
        entries[relative] = {
            "git_oid": object_id.decode("ascii"),
            "mode": mode.decode("ascii"),
        }
    return entries


def _current_entries(current_root: Path) -> dict[str, str]:
    entries: dict[str, str] = {}
    for directory, names, filenames in os.walk(current_root, followlinks=False):
        base = Path(directory)
        kept_names: list[str] = []
        for name in names:
            path = base / name
            relative = path.relative_to(current_root).as_posix()
            if name == ".git":
                continue
            if path.is_symlink():
                entries[relative] = "symlink"
            else:
                kept_names.append(name)
        names[:] = kept_names
        for name in filenames:
            path = base / name
            relative = path.relative_to(current_root).as_posix()
            entries[relative] = "symlink" if path.is_symlink() else "file"
    return entries


def build_git_provenance_manifest(
    *,
    current_root: Path,
    canonical_root: Path,
    expected_head: str,
    generated_at: str,
) -> dict[str, dict[str, Any]]:
    """Classify one detached snapshot against one exact clean canonical HEAD."""

    generated_at = _validate_generated_at(generated_at)
    expected_head = _validate_expected_head(expected_head)
    try:
        current_root = current_root.resolve(strict=True)
        canonical_root = canonical_root.resolve(strict=True)
    except OSError:
        raise GitProvenanceManifestError("current and canonical roots must exist") from None
    if not current_root.is_dir() or not canonical_root.is_dir():
        raise GitProvenanceManifestError("current and canonical roots must be directories")
    if current_root == canonical_root:
        raise GitProvenanceManifestError("current and canonical roots must differ")

    observed_head = str(_run_git(canonical_root, "rev-parse", "HEAD")).strip()
    if observed_head != expected_head:
        raise GitProvenanceManifestError("canonical HEAD mismatch")
    if str(_run_git(canonical_root, "status", "--porcelain=v1", "-uall")).strip():
        raise GitProvenanceManifestError("canonical tree must be clean")
    canonical_tree = str(_run_git(canonical_root, "rev-parse", "HEAD^{tree}")).strip()
    canonical = _canonical_entries(canonical_root)
    current = _current_entries(current_root)
    union_paths = sorted(set(canonical) | set(current))

    status_counts: Counter[str] = Counter()
    category_counts: Counter[str] = Counter()
    action_counts: Counter[str] = Counter()
    subsystem_counts: Counter[str] = Counter()
    classification_ledger = hashlib.sha256()
    canonical_manifest = hashlib.sha256()
    current_pathset = hashlib.sha256()
    status_paths: dict[str, list[str]] = {}
    action_paths: dict[str, list[str]] = {}
    queue_entries: list[dict[str, Any]] = []
    sensitive_paths: list[dict[str, Any]] = []

    for relative in sorted(current):
        current_pathset.update(relative.encode("utf-8") + b"\n")

    for relative in union_paths:
        canonical_item = canonical.get(relative)
        current_kind = current.get(relative)
        category, recognized = _category_for_path(relative)
        if category not in CATEGORIES:
            raise GitProvenanceManifestError(f"invalid migration category: {category}")
        sensitive = _is_sensitive_path(relative)
        content_allowed = category != "environment_ephemeral" and not sensitive
        canonical_sha256: str | None = None
        current_sha256: str | None = None

        if canonical_item is not None and content_allowed:
            canonical_path = canonical_root / relative
            if not canonical_path.is_file() or canonical_path.is_symlink():
                raise GitProvenanceManifestError(
                    f"canonical checkout entry is not a regular file: {relative}"
                )
            canonical_sha256 = _sha256_file(canonical_path)
        if current_kind == "file" and content_allowed:
            current_sha256 = _sha256_file(current_root / relative)

        if canonical_item is None:
            status = "current_only"
        elif current_kind is None:
            status = "canonical_only"
        elif current_kind != "file":
            status = "type_mismatch"
        elif not content_allowed:
            status = "content_skipped"
        else:
            status = "same" if current_sha256 == canonical_sha256 else "different"

        action, batch, reason = _action_and_batch(
            relative=relative,
            status=status,
            category=category,
            recognized=recognized,
        )
        subsystem = _subsystem_for_path(relative)
        record = {
            "action": action,
            "batch": batch,
            "canonical_git_oid": canonical_item["git_oid"] if canonical_item else None,
            "canonical_sha256": canonical_sha256,
            "category": category,
            "current_sha256": current_sha256,
            "path": relative,
            "reason": reason,
            "status": status,
            "subsystem": subsystem,
        }
        classification_ledger.update(_canonical_json(record).encode("utf-8") + b"\n")
        status_counts[status] += 1
        category_counts[category] += 1
        action_counts[action] += 1
        subsystem_counts[subsystem] += 1
        status_paths.setdefault(status, []).append(relative)
        action_paths.setdefault(action, []).append(relative)

        if sensitive:
            sensitive_paths.append(
                {
                    "action": action,
                    "category": category,
                    "content_read": False,
                    "current_sha256": None,
                    "path": relative,
                    "status": status,
                }
            )
        if batch is not None:
            queue_entries.append(record)

        canonical_manifest.update(
            _canonical_json(
                {
                    "git_oid": canonical_item["git_oid"] if canonical_item else None,
                    "mode": canonical_item["mode"] if canonical_item else None,
                    "path": relative,
                    "sha256": canonical_sha256,
                }
            ).encode("utf-8")
            + b"\n"
        )

    queue_entries.sort(key=lambda item: (item["batch"], item["subsystem"], item["path"]))
    batch_counts = Counter(entry["batch"] for entry in queue_entries)
    queue = _with_content_digest(
        {
            "schema_version": QUEUE_SCHEMA_VERSION,
            "ruleset_version": RULESET_VERSION,
            "generated_at": generated_at,
            "canonical_head": expected_head,
            "batch_counts": dict(sorted(batch_counts.items())),
            "entries": queue_entries,
            "next_gate": "owner_review_before_any_forward_port",
        }
    )
    manifest = _with_content_digest(
        {
            "schema_version": MANIFEST_SCHEMA_VERSION,
            "ruleset_version": RULESET_VERSION,
            "generated_at": generated_at,
            "canonical": {
                "head": expected_head,
                "tree": canonical_tree,
                "tracked_blobs": len(canonical),
                "manifest_sha256": canonical_manifest.hexdigest(),
            },
            "current": {
                "files_and_symlinks": len(current),
                "pathset_sha256": current_pathset.hexdigest(),
            },
            "summary": {
                "action_counts": dict(sorted(action_counts.items())),
                "category_counts": dict(sorted(category_counts.items())),
                "classified_paths": sum(status_counts.values()),
                "review_queue_count": len(queue_entries),
                "status_counts": dict(sorted(status_counts.items())),
                "subsystem_counts": dict(sorted(subsystem_counts.items())),
                "union_paths": len(union_paths),
            },
            "path_set_sha256": {
                "actions": {
                    key: _path_set_digest(value)
                    for key, value in sorted(action_paths.items())
                },
                "statuses": {
                    key: _path_set_digest(value)
                    for key, value in sorted(status_paths.items())
                },
            },
            "classification_ledger_sha256": classification_ledger.hexdigest(),
            "review_queue_content_sha256": queue["content_sha256"],
            "sensitive_paths": sorted(sensitive_paths, key=lambda item: item["path"]),
            "boundaries": {
                "branch_created": False,
                "canonical_tree_mutated": False,
                "commit_performed": False,
                "copy_performed": False,
                "current_tree_mutated": False,
                "external_side_effects": False,
                "production_accessed": False,
                "remote_mutated": False,
                "secrets_read": False,
            },
            "promotion_status": "NO_GO_PENDING_BATCH_OWNER_REVIEW",
        }
    )
    return {
        "migration_manifest": manifest,
        "migration_review_queue": queue,
    }


def _normalize_output_directories(
    *, current_root: Path, output_dirs: Sequence[Path]
) -> list[Path]:
    current_root = current_root.resolve(strict=True)
    if len(output_dirs) != 2:
        raise GitProvenanceManifestError("exactly two output directories are required")
    normalized: list[Path] = []
    for raw in output_dirs:
        path = raw if raw.is_absolute() else current_root / raw
        path = path.resolve(strict=False)
        try:
            relative = path.relative_to(current_root)
        except ValueError:
            raise GitProvenanceManifestError(
                "output directory must stay inside current root"
            ) from None
        if not relative.parts or relative.parts[0] == "playbook":
            raise GitProvenanceManifestError("output directory must stay outside playbook")
        if path.exists() and (not path.is_dir() or any(path.iterdir())):
            raise GitProvenanceManifestError("output directory must be empty")
        normalized.append(path)
    if normalized[0] == normalized[1]:
        raise GitProvenanceManifestError("output directories must be distinct")
    return normalized


def write_git_provenance_manifest(
    *,
    current_root: Path,
    output_dirs: Sequence[Path],
    documents: Mapping[str, Mapping[str, Any]],
) -> None:
    """Write two byte-identical review directories after all validation passes."""

    if set(documents) != set(OUTPUT_FILENAMES):
        raise GitProvenanceManifestError("document labels do not match output contract")
    normalized = _normalize_output_directories(
        current_root=current_root,
        output_dirs=output_dirs,
    )
    rendered = {
        OUTPUT_FILENAMES[label]: _render_json(documents[label])
        for label in sorted(OUTPUT_FILENAMES)
    }
    for output in normalized:
        output.mkdir(parents=True, exist_ok=True)
        for filename, content in rendered.items():
            (output / filename).write_bytes(content)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build a deterministic review-only Git migration manifest"
    )
    parser.add_argument("--current-root", required=True)
    parser.add_argument("--canonical-root", required=True)
    parser.add_argument("--expected-head", required=True)
    parser.add_argument("--generated-at", required=True)
    parser.add_argument("--output-dir", action="append", default=[], required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    current_root = Path(args.current_root).resolve()
    documents = build_git_provenance_manifest(
        current_root=current_root,
        canonical_root=Path(args.canonical_root),
        expected_head=args.expected_head,
        generated_at=args.generated_at,
    )
    second_documents = build_git_provenance_manifest(
        current_root=current_root,
        canonical_root=Path(args.canonical_root),
        expected_head=args.expected_head,
        generated_at=args.generated_at,
    )
    if documents != second_documents:
        raise GitProvenanceManifestError("in-memory manifest generation is not deterministic")
    output_dirs = [Path(value) for value in args.output_dir]
    write_git_provenance_manifest(
        current_root=current_root,
        output_dirs=output_dirs,
        documents=documents,
    )
    queue = documents["migration_review_queue"]
    summary = {
        "generated_at": args.generated_at,
        "manifest_content_sha256": documents["migration_manifest"]["content_sha256"],
        "output_dirs": [
            str((path if path.is_absolute() else current_root / path).resolve().relative_to(current_root))
            for path in output_dirs
        ],
        "promotion_status": documents["migration_manifest"]["promotion_status"],
        "review_queue_count": len(queue["entries"]),
    }
    print(_canonical_json(summary))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except GitProvenanceManifestError as error:
        print(f"manifest_failed:{error}", file=sys.stderr)
        raise SystemExit(2) from error
