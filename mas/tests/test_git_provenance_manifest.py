"""Contracts for the review-only Git provenance migration manifest."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import subprocess

import pytest


GENERATED_AT = "2026-08-23T16:00:00+08:00"


def _git(repository: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(repository), *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _write(root: Path, relative: str, content: str) -> None:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _fixture_trees(tmp_path: Path) -> tuple[Path, Path, str]:
    canonical = tmp_path / "canonical"
    current = tmp_path / "current"
    canonical.mkdir()
    _git(canonical, "init", "-b", "main")
    _git(canonical, "config", "user.name", "P2S Test")
    _git(canonical, "config", "user.email", "p2s-test@example.invalid")

    files = {
        "README.md": "same\n",
        "paper2skills_common/app.py": "VALUE = 'canonical'\n",
        "mas/tests/test_app.py": "def test_canonical():\n    assert True\n",
        ".github/workflows/ci.yml": "name: canonical\n",
        "playbook/index.html": "<p>canonical</p>\n",
        "artifacts/old.json": '{"state":"canonical"}\n',
        "docs/guide.md": "canonical guide\n",
        "only-canonical.md": "retain me\n",
    }
    for relative, content in files.items():
        _write(canonical, relative, content)
    _git(canonical, "add", ".")
    _git(canonical, "commit", "-m", "canonical fixture")
    head = _git(canonical, "rev-parse", "HEAD")

    shutil.copytree(canonical, current, ignore=shutil.ignore_patterns(".git"))
    (current / "only-canonical.md").unlink()
    _write(current, "paper2skills_common/app.py", "VALUE = 'current'\n")
    _write(current, "mas/tests/test_app.py", "def test_current():\n    assert True\n")
    _write(current, ".github/workflows/ci.yml", "name: current\n")
    _write(current, "playbook/index.html", "<p>current</p>\n")
    _write(current, "artifacts/old.json", '{"state":"current"}\n')
    _write(current, "docs/guide.md", "current guide\n")
    _write(current, "paper2skills_common/new_module.py", "NEW = True\n")
    _write(current, "venv/bin/activate", "environment-only\n")
    _write(current, ".env.local", "must-not-be-read\n")
    (current / ".env.local").chmod(0)
    _write(
        current,
        "artifacts/REAL_PASSWORD_LOGIN_UAT.json",
        '{"password":"must-not-be-read"}\n',
    )
    (current / "artifacts/REAL_PASSWORD_LOGIN_UAT.json").chmod(0)
    _write(current, "unknown.bin", "owner review\n")
    return current, canonical, head


def _sha256_without_content_digest(value: dict) -> str:
    payload = {key: item for key, item in value.items() if key != "content_sha256"}
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def test_manifest_classifies_every_path_without_copying_or_reading_sensitive_content(
    tmp_path: Path,
) -> None:
    # Treating environment output as source, dropping canonical-only files, or
    # omitting any union path from the ledger must break this test.
    from paper2skills_common.git_provenance_manifest import (
        build_git_provenance_manifest,
    )

    current, canonical, head = _fixture_trees(tmp_path)
    documents = build_git_provenance_manifest(
        current_root=current,
        canonical_root=canonical,
        expected_head=head,
        generated_at=GENERATED_AT,
    )
    manifest = documents["migration_manifest"]
    queue = documents["migration_review_queue"]

    assert manifest["summary"]["status_counts"] == {
        "canonical_only": 1,
        "current_only": 5,
        "different": 6,
        "same": 1,
    }
    assert manifest["summary"]["action_counts"] == {
        "exclude_environment": 3,
        "forward_port_candidate": 4,
        "no_action": 1,
        "owner_review": 2,
        "preserve_evidence": 1,
        "regenerate_from_source": 1,
        "retain_canonical": 1,
    }
    assert manifest["summary"]["union_paths"] == 13
    assert manifest["summary"]["classified_paths"] == 13
    assert manifest["summary"]["review_queue_count"] == 8
    assert queue["batch_counts"] == {
        "B1-governance-tests": 2,
        "B2-runtime-foundation": 2,
        "B4-knowledge-content": 1,
        "B5-evidence-review": 2,
        "B6-regenerate-after-source": 1,
    }

    by_path = {entry["path"]: entry for entry in queue["entries"]}
    assert by_path["paper2skills_common/app.py"]["action"] == (
        "forward_port_candidate"
    )
    assert by_path["paper2skills_common/app.py"]["batch"] == (
        "B2-runtime-foundation"
    )
    assert by_path["mas/tests/test_app.py"]["category"] == "tests"
    assert by_path[".github/workflows/ci.yml"]["action"] == "owner_review"
    assert by_path["playbook/index.html"]["action"] == "regenerate_from_source"
    assert by_path["artifacts/old.json"]["action"] == "preserve_evidence"
    assert by_path["docs/guide.md"]["batch"] == "B4-knowledge-content"
    assert by_path["unknown.bin"]["action"] == "owner_review"
    assert "venv/bin/activate" not in by_path
    assert ".env.local" not in by_path
    assert "artifacts/REAL_PASSWORD_LOGIN_UAT.json" not in by_path
    assert "only-canonical.md" not in by_path
    assert "README.md" not in by_path

    sensitive = manifest["sensitive_paths"]
    assert sensitive == [
        {
            "action": "exclude_environment",
            "category": "environment_ephemeral",
            "content_read": False,
            "current_sha256": None,
            "path": ".env.local",
            "status": "current_only",
        },
        {
            "action": "exclude_environment",
            "category": "environment_ephemeral",
            "content_read": False,
            "current_sha256": None,
            "path": "artifacts/REAL_PASSWORD_LOGIN_UAT.json",
            "status": "current_only",
        },
    ]
    assert manifest["boundaries"] == {
        "branch_created": False,
        "canonical_tree_mutated": False,
        "commit_performed": False,
        "copy_performed": False,
        "current_tree_mutated": False,
        "external_side_effects": False,
        "production_accessed": False,
        "remote_mutated": False,
        "secrets_read": False,
    }


def test_manifest_is_deterministic_and_contains_only_relative_review_paths(
    tmp_path: Path,
) -> None:
    # Non-deterministic ordering, absolute path leakage, or an invalid content
    # digest must break this test.
    from paper2skills_common.git_provenance_manifest import (
        build_git_provenance_manifest,
    )

    current, canonical, head = _fixture_trees(tmp_path)
    first = build_git_provenance_manifest(
        current_root=current,
        canonical_root=canonical,
        expected_head=head,
        generated_at=GENERATED_AT,
    )
    second = build_git_provenance_manifest(
        current_root=current,
        canonical_root=canonical,
        expected_head=head,
        generated_at=GENERATED_AT,
    )

    assert first == second
    assert set(first) == {"migration_manifest", "migration_review_queue"}
    for document in first.values():
        assert document["content_sha256"] == _sha256_without_content_digest(document)
    serialized = json.dumps(first, ensure_ascii=False, sort_keys=True)
    assert str(tmp_path) not in serialized
    for entry in first["migration_review_queue"]["entries"]:
        assert not Path(entry["path"]).is_absolute()
    assert first["migration_review_queue"]["entries"] == sorted(
        first["migration_review_queue"]["entries"],
        key=lambda item: (item["batch"], item["subsystem"], item["path"]),
    )


def test_manifest_fails_closed_on_wrong_head_or_dirty_canonical(
    tmp_path: Path,
) -> None:
    # Removing the exact-head or clean-canonical precondition must break this test.
    from paper2skills_common.git_provenance_manifest import (
        GitProvenanceManifestError,
        build_git_provenance_manifest,
    )

    current, canonical, head = _fixture_trees(tmp_path)
    with pytest.raises(GitProvenanceManifestError, match="canonical HEAD mismatch"):
        build_git_provenance_manifest(
            current_root=current,
            canonical_root=canonical,
            expected_head="0" * 40,
            generated_at=GENERATED_AT,
        )

    _write(canonical, "README.md", "dirty\n")
    with pytest.raises(GitProvenanceManifestError, match="canonical tree must be clean"):
        build_git_provenance_manifest(
            current_root=current,
            canonical_root=canonical,
            expected_head=head,
            generated_at=GENERATED_AT,
        )


def test_writer_emits_two_identical_repository_local_review_directories(
    tmp_path: Path,
) -> None:
    # Writing outside the current root, under playbook, or producing different
    # candidate bytes must break this test.
    from paper2skills_common.git_provenance_manifest import (
        GitProvenanceManifestError,
        build_git_provenance_manifest,
        write_git_provenance_manifest,
    )

    current, canonical, head = _fixture_trees(tmp_path)
    documents = build_git_provenance_manifest(
        current_root=current,
        canonical_root=canonical,
        expected_head=head,
        generated_at=GENERATED_AT,
    )
    first = current / "artifacts" / "candidate"
    second = current / "artifacts" / "determinism-verify"
    write_git_provenance_manifest(
        current_root=current,
        output_dirs=[first, second],
        documents=documents,
    )

    expected_files = {"migration-manifest.json", "migration-review-queue.json"}
    assert {path.name for path in first.iterdir()} == expected_files
    assert {path.name for path in second.iterdir()} == expected_files
    for name in expected_files:
        assert (first / name).read_bytes() == (second / name).read_bytes()

    with pytest.raises(GitProvenanceManifestError, match="outside playbook"):
        write_git_provenance_manifest(
            current_root=current,
            output_dirs=[current / "playbook" / "candidate", current / "safe"],
            documents=documents,
        )
