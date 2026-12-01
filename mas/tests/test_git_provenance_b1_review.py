"""Contracts for the read-only B1 governance/tests migration review."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess

import pytest


GENERATED_AT = "2026-08-23T17:00:00+08:00"


def _git(repository: Path, *args: str) -> str:
    environment = os.environ.copy()
    if args and args[0] == "commit":
        environment.update(
            {
                "GIT_AUTHOR_DATE": "2026-08-23T00:00:00+08:00",
                "GIT_COMMITTER_DATE": "2026-08-23T00:00:00+08:00",
            }
        )
    result = subprocess.run(
        ["git", "-C", str(repository), *args],
        check=True,
        capture_output=True,
        env=environment,
        text=True,
    )
    return result.stdout.strip()


def _write(root: Path, relative: str, content: str) -> None:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _pathset_sha256(paths: list[str]) -> str:
    payload = "".join(f"{path}\n" for path in sorted(paths)).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _fixture(
    tmp_path: Path,
) -> tuple[Path, Path, str, dict, list[str], str]:
    from paper2skills_common.git_provenance_manifest import (
        build_git_provenance_manifest,
    )

    tmp_path.mkdir(parents=True, exist_ok=True)
    canonical = tmp_path / "canonical"
    current = tmp_path / "current"
    canonical.mkdir()
    _git(canonical, "init", "-b", "main")
    _git(canonical, "config", "user.name", "P2S Test")
    _git(canonical, "config", "user.email", "p2s-test@example.invalid")
    _write(canonical, "README.md", "same\n")
    _write(canonical, "requirements.txt", "pkg==1\n")
    _write(
        canonical,
        "tests/test_existing.py",
        "def test_old():\n    assert True\n",
    )
    _git(canonical, "add", ".")
    _git(canonical, "commit", "-m", "canonical fixture")
    head = _git(canonical, "rev-parse", "HEAD")

    shutil.copytree(canonical, current, ignore=shutil.ignore_patterns(".git"))
    _write(current, "requirements.txt", "pkg==2\nextra==1\n")
    _write(
        current,
        "tests/test_existing.py",
        "def test_new():\n    assert True\n",
    )
    _write(current, "tests/test_added.py", "def test_added():\n    assert True\n")
    _write(current, ".github/workflows/ci.yml", "name: test\non: workflow_dispatch\n")
    _write(
        current,
        ".codex/config.toml",
        '[mcp_servers.demo]\ncommand = "TOP_SECRET_DO_NOT_EMIT"\nenabled = true\n',
    )
    _write(current, ".graphifyignore", "playbook/\n")
    _write(current, "uv.lock", "version = 1\n")
    _write(current, "@danger.yaml", "value: harmless\n")

    documents = build_git_provenance_manifest(
        current_root=current,
        canonical_root=canonical,
        expected_head=head,
        generated_at=GENERATED_AT,
    )
    migration_queue = documents["migration_review_queue"]
    expected_paths = [
        ".codex/config.toml",
        ".github/workflows/ci.yml",
        ".graphifyignore",
        "@danger.yaml",
        "requirements.txt",
        "tests/test_added.py",
        "tests/test_existing.py",
        "uv.lock",
    ]
    return (
        current,
        canonical,
        head,
        migration_queue,
        expected_paths,
        _pathset_sha256(expected_paths),
    )


def _build_review(tmp_path: Path) -> tuple[dict, Path, Path, dict]:
    from paper2skills_common.git_provenance_b1_review import (
        build_b1_review_queue,
    )

    current, canonical, head, migration_queue, expected_paths, pathset = _fixture(
        tmp_path
    )
    review = build_b1_review_queue(
        current_root=current,
        canonical_root=canonical,
        migration_queue=migration_queue,
        expected_head=head,
        expected_queue_content_sha256=migration_queue["content_sha256"],
        expected_b1_pathset_sha256=pathset,
        expected_b1_count=len(expected_paths),
        generated_at=GENERATED_AT,
    )
    return review, current, canonical, migration_queue


def test_b1_review_binds_real_bytes_without_emitting_contents(tmp_path: Path) -> None:
    # Removing per-path hash checks, diff metrics, recommendation separation, or
    # raw-content suppression must make this test fail.
    review, _, _, migration_queue = _build_review(tmp_path)

    assert review["source_binding"]["migration_queue_content_sha256"] == (
        migration_queue["content_sha256"]
    )
    assert review["stats"] == {
        "configuration_items": 6,
        "confirmed_high_items": 0,
        "different_items": 2,
        "high_review_items": 2,
        "items": 8,
        "low_review_items": 2,
        "medium_review_items": 4,
        "pending_owner_decisions": 8,
        "test_items": 2,
    }
    by_path = {item["path"]: item for item in review["items"]}
    assert by_path[".github/workflows/ci.yml"]["review_tier"] == "high_review"
    assert by_path[".github/workflows/ci.yml"]["recommendation"] == (
        "rewrite_against_canonical"
    )
    assert by_path[".github/workflows/ci.yml"]["risk_signals"] == [
        "ci_execution_surface"
    ]
    assert by_path[".codex/config.toml"]["risk_signals"] == [
        "project_host_registration"
    ]
    assert by_path["requirements.txt"]["diff"] == {
        "added_lines": 2,
        "canonical_bytes": 7,
        "canonical_lines": 1,
        "current_bytes": 16,
        "current_lines": 2,
        "deleted_lines": 1,
        "replacement_blocks": 1,
    }
    assert by_path["uv.lock"]["recommendation"] == "drop_current_candidate"
    assert by_path[".graphifyignore"]["recommendation"] == (
        "retain_current_candidate"
    )
    assert by_path["@danger.yaml"]["recommendation"] == "defer_for_evidence"
    assert by_path["tests/test_existing.py"]["review_tier"] == "medium_review"
    assert by_path["tests/test_added.py"]["review_tier"] == "low_review"
    assert all(
        item["owner_decision"]
        == {"decision": None, "owner": None, "owner_note": None}
        and item["confirmed_issue_severity"] == "none"
        and item["auto_mutation_allowed"] is False
        for item in review["items"]
    )
    serialized = json.dumps(review, ensure_ascii=False, sort_keys=True)
    assert "TOP_SECRET_DO_NOT_EMIT" not in serialized
    assert "diff_hunk" not in serialized
    assert str(tmp_path) not in serialized
    assert review["boundaries"] == {
        "branch_created": False,
        "commit_performed": False,
        "copy_performed": False,
        "external_side_effects": False,
        "host_configuration_mutated": False,
        "owner_decisions_recorded": False,
        "production_accessed": False,
        "remote_mutated": False,
        "source_files_mutated": False,
    }


def test_b1_review_fails_closed_on_queue_or_current_tree_drift(tmp_path: Path) -> None:
    # Accepting a tampered queue or bytes that changed after the migration
    # snapshot would make this test fail.
    from paper2skills_common.git_provenance_b1_review import (
        GitProvenanceB1ReviewError,
        build_b1_review_queue,
    )

    current, canonical, head, migration_queue, expected_paths, pathset = _fixture(
        tmp_path
    )
    tampered = json.loads(json.dumps(migration_queue))
    tampered["entries"][0]["path"] = "tampered.py"
    with pytest.raises(GitProvenanceB1ReviewError, match="queue content digest"):
        build_b1_review_queue(
            current_root=current,
            canonical_root=canonical,
            migration_queue=tampered,
            expected_head=head,
            expected_queue_content_sha256=migration_queue["content_sha256"],
            expected_b1_pathset_sha256=pathset,
            expected_b1_count=len(expected_paths),
            generated_at=GENERATED_AT,
        )

    _write(current, "requirements.txt", "drifted\n")
    with pytest.raises(GitProvenanceB1ReviewError, match="current SHA-256 drift"):
        build_b1_review_queue(
            current_root=current,
            canonical_root=canonical,
            migration_queue=migration_queue,
            expected_head=head,
            expected_queue_content_sha256=migration_queue["content_sha256"],
            expected_b1_pathset_sha256=pathset,
            expected_b1_count=len(expected_paths),
            generated_at=GENERATED_AT,
        )


def test_b1_review_rejects_current_symlink_before_reading(tmp_path: Path) -> None:
    # Resolving a repository-internal symlink before checking its file type
    # would silently accept a different path identity with matching bytes.
    from paper2skills_common.git_provenance_b1_review import (
        GitProvenanceB1ReviewError,
        build_b1_review_queue,
    )

    current, canonical, head, migration_queue, expected_paths, pathset = _fixture(
        tmp_path
    )
    requirements = current / "requirements.txt"
    shadow = current / "requirements-shadow.txt"
    shadow.write_bytes(requirements.read_bytes())
    requirements.unlink()
    requirements.symlink_to(shadow.name)

    with pytest.raises(GitProvenanceB1ReviewError, match="non-symlink file"):
        build_b1_review_queue(
            current_root=current,
            canonical_root=canonical,
            migration_queue=migration_queue,
            expected_head=head,
            expected_queue_content_sha256=migration_queue["content_sha256"],
            expected_b1_pathset_sha256=pathset,
            expected_b1_count=len(expected_paths),
            generated_at=GENERATED_AT,
        )


def test_b1_review_fails_closed_on_wrong_or_dirty_canonical(tmp_path: Path) -> None:
    # Removing exact-HEAD or clean-canonical validation must make this test fail.
    from paper2skills_common.git_provenance_b1_review import (
        GitProvenanceB1ReviewError,
        build_b1_review_queue,
    )

    current, canonical, head, migration_queue, expected_paths, pathset = _fixture(
        tmp_path
    )
    with pytest.raises(GitProvenanceB1ReviewError, match="canonical HEAD mismatch"):
        build_b1_review_queue(
            current_root=current,
            canonical_root=canonical,
            migration_queue=migration_queue,
            expected_head="0" * 40,
            expected_queue_content_sha256=migration_queue["content_sha256"],
            expected_b1_pathset_sha256=pathset,
            expected_b1_count=len(expected_paths),
            generated_at=GENERATED_AT,
        )

    _write(canonical, "README.md", "dirty\n")
    with pytest.raises(GitProvenanceB1ReviewError, match="canonical tree must be clean"):
        build_b1_review_queue(
            current_root=current,
            canonical_root=canonical,
            migration_queue=migration_queue,
            expected_head=head,
            expected_queue_content_sha256=migration_queue["content_sha256"],
            expected_b1_pathset_sha256=pathset,
            expected_b1_count=len(expected_paths),
            generated_at=GENERATED_AT,
        )


def test_b1_review_is_deterministic_and_writes_safe_owner_artifacts(
    tmp_path: Path,
) -> None:
    # Non-deterministic ordering, unsafe spreadsheet cells, invalid digests, or
    # writing under playbook must make this test fail.
    from paper2skills_common.git_provenance_b1_review import (
        GitProvenanceB1ReviewError,
        verify_b1_review_queue_hash,
        write_b1_review_artifacts,
    )

    review, current, _, _ = _build_review(tmp_path)
    second, _, _, _ = _build_review(tmp_path / "second")
    assert review == second
    assert verify_b1_review_queue_hash(review) is True

    first_dir = current / "artifacts" / "candidate"
    second_dir = current / "artifacts" / "determinism-verify"
    first = write_b1_review_artifacts(
        queue=review,
        output_dir=first_dir,
        repository_root=current,
    )
    second_files = write_b1_review_artifacts(
        queue=review,
        output_dir=second_dir,
        repository_root=current,
    )
    assert set(first) == {"queue_json", "owner_review_csv", "summary_markdown"}
    for label in first:
        assert first[label].read_bytes() == second_files[label].read_bytes()

    rows = list(csv.DictReader(io.StringIO(first["owner_review_csv"].read_text())))
    formula_path = next(row for row in rows if row["path"] == "'@danger.yaml")
    assert formula_path["decision"] == ""
    assert formula_path["owner"] == ""
    assert formula_path["owner_note"] == ""
    summary = first["summary_markdown"].read_text()
    assert "TOP_SECRET_DO_NOT_EMIT" not in summary

    with pytest.raises(GitProvenanceB1ReviewError, match="outside playbook"):
        write_b1_review_artifacts(
            queue=review,
            output_dir=current / "playbook" / "b1-review",
            repository_root=current,
        )
