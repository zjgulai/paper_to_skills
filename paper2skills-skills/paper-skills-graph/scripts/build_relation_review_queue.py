#!/usr/bin/env python3
"""Build the local P0-8D-R2 relation owner review supplement."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Sequence


BASE_DIR = Path(__file__).resolve().parents[3]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from paper2skills_common.skill_graph_relation_review import (  # noqa: E402
    SkillGraphRelationReviewError,
    build_relation_review_queue,
    write_relation_review_artifacts,
)


def _relative_path(value: str, *, label: str) -> Path:
    path = Path(value)
    if path.is_absolute() or not path.parts or ".." in path.parts:
        raise SkillGraphRelationReviewError(f"{label} must be repository-relative")
    return path


def _resolve_repository_input(root: Path, value: str, *, label: str) -> Path:
    relative = _relative_path(value, label=label)
    try:
        resolved = (root / relative).resolve(strict=True)
        resolved.relative_to(root)
    except (FileNotFoundError, OSError, ValueError):
        raise SkillGraphRelationReviewError(
            f"{label} is unavailable inside repository root"
        ) from None
    if not resolved.is_file():
        raise SkillGraphRelationReviewError(f"{label} must be a regular file")
    return resolved


def _resolve_asset_root(value: str) -> Path:
    try:
        root = Path(value).resolve(strict=True)
    except (FileNotFoundError, OSError):
        raise SkillGraphRelationReviewError("asset root is unavailable") from None
    if not root.is_dir():
        raise SkillGraphRelationReviewError("asset root must be a directory")
    return root


def _resolve_graph(asset_root: Path, value: str) -> Path:
    relative = _relative_path(value, label="graph path")
    try:
        resolved = (asset_root / relative).resolve(strict=True)
        resolved.relative_to(asset_root)
    except (FileNotFoundError, OSError, ValueError):
        raise SkillGraphRelationReviewError(
            "graph asset is unavailable inside asset root"
        ) from None
    if not resolved.is_file():
        raise SkillGraphRelationReviewError("graph asset must be a regular file")
    return resolved


def _resolve_output(root: Path, value: str) -> Path:
    relative = _relative_path(value, label="output directory")
    if relative.parts[0] == "playbook":
        raise SkillGraphRelationReviewError(
            "output directory cannot be inside generated playbook"
        )
    try:
        resolved = (root / relative).resolve()
        resolved.relative_to(root)
    except (OSError, ValueError):
        raise SkillGraphRelationReviewError(
            "output directory must remain inside repository root"
        ) from None
    return resolved


def _load_json_object(path: Path, *, label: str, max_bytes: int) -> dict[str, Any]:
    try:
        size = path.stat().st_size
        if size <= 0 or size > max_bytes:
            raise SkillGraphRelationReviewError(f"{label} size is outside the allowed range")
        value = json.loads(path.read_bytes().decode("utf-8"))
    except SkillGraphRelationReviewError:
        raise
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        raise SkillGraphRelationReviewError(
            f"{label} must be strict UTF-8 JSON"
        ) from None
    if not isinstance(value, dict):
        raise SkillGraphRelationReviewError(f"{label} root must be an object")
    return value


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build a non-mutating P0-8D-R2 relation owner review queue"
    )
    parser.add_argument("--root", required=True, help="repository root")
    parser.add_argument("--asset-root", required=True, help="isolated asset root")
    parser.add_argument(
        "--graph", required=True, help="Runtime Graph path relative to --asset-root"
    )
    parser.add_argument(
        "--suite", required=True, help="frozen suite path relative to --root"
    )
    parser.add_argument(
        "--report", required=True, help="shadow report path relative to --root"
    )
    parser.add_argument("--expected-graph-build-id", required=True)
    parser.add_argument(
        "--out", required=True, help="repository-local output directory, not playbook/"
    )
    parser.add_argument(
        "--generated-at", required=True, help="ISO-8601 timestamp with timezone"
    )
    return parser


def _run(args: argparse.Namespace) -> dict[str, Any]:
    try:
        root = Path(args.root).resolve(strict=True)
    except (FileNotFoundError, OSError):
        raise SkillGraphRelationReviewError("repository root is unavailable") from None
    if not root.is_dir():
        raise SkillGraphRelationReviewError("repository root must be a directory")
    asset_root = _resolve_asset_root(args.asset_root)
    graph_path = _resolve_graph(asset_root, args.graph)
    suite_path = _resolve_repository_input(root, args.suite, label="suite path")
    report_path = _resolve_repository_input(root, args.report, label="report path")
    output = _resolve_output(root, args.out)
    snapshot = _load_json_object(
        graph_path, label="runtime graph", max_bytes=20_000_000
    )
    suite = _load_json_object(suite_path, label="shadow suite", max_bytes=5_000_000)
    report = _load_json_object(
        report_path, label="shadow report", max_bytes=10_000_000
    )
    if snapshot.get("graph_build_id") != args.expected_graph_build_id:
        raise SkillGraphRelationReviewError(
            "expected graph build ID does not match runtime graph"
        )
    queue = build_relation_review_queue(
        snapshot=snapshot,
        suite=suite,
        report=report,
        generated_at=args.generated_at,
    )
    paths = write_relation_review_artifacts(
        queue=queue,
        output_dir=output,
        repository_root=root,
    )
    return {
        "result": queue["result"],
        "evidence_grade": queue["evidence_grade"],
        "graph_build_id": queue["graph_build_id"],
        "evaluation_id": queue["evaluation_id"],
        "queue_content_sha256": queue["content_sha256"],
        "review_items": queue["stats"]["review_items"],
        "outputs": {
            key: path.relative_to(root).as_posix()
            for key, path in sorted(paths.items())
        },
        "external_side_effects": False,
        "source_mutations": 0,
    }


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    result = _run(args)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SkillGraphRelationReviewError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2) from error
