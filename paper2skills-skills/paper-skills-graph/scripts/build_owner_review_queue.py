#!/usr/bin/env python3
"""Generate the P0-8C read-only Skill Graph owner review queue.

This command reads one isolated Runtime Graph snapshot/audit pair and the
canonical vault sources. It writes governance evidence under an explicit
repository-local output directory; generated Playbook paths are rejected.
"""

from __future__ import annotations

import argparse
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any


BASE_DIR = Path(__file__).resolve().parents[3]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

GRAPH_SCRIPT_DIR = (
    BASE_DIR / "paper2skills-skills" / "paper-skills-graph" / "scripts"
)
if str(GRAPH_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(GRAPH_SCRIPT_DIR))

GENERATOR_SCRIPT_DIR = (
    BASE_DIR / "paper2skills-skills" / "playbook-generator" / "scripts"
)
if str(GENERATOR_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(GENERATOR_SCRIPT_DIR))

from config.agents_data import AGENT_CATALOG  # type: ignore  # noqa: E402
from skills_graph_analyzer import SkillsGraph  # type: ignore  # noqa: E402

from paper2skills_common.skill_graph_governance import (  # noqa: E402
    SkillGraphGovernanceError,
    build_owner_review_queue,
    collect_legacy_copy_records,
    write_owner_review_artifacts,
)


def _load_json_object(path: Path, *, label: str) -> dict[str, Any]:
    try:
        raw = path.read_text(encoding="utf-8", errors="strict")
    except (OSError, UnicodeDecodeError) as error:
        raise SkillGraphGovernanceError(f"cannot read {label}: {path}") from error
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as error:
        raise SkillGraphGovernanceError(f"{label} is not valid JSON: {path}") from error
    if not isinstance(value, dict):
        raise SkillGraphGovernanceError(f"{label} must be a JSON object")
    return value


def _repository_path(root: Path, value: str, *, label: str) -> Path:
    path = Path(value)
    candidate = path if path.is_absolute() else root / path
    resolved = candidate.resolve()
    if not resolved.is_relative_to(root):
        raise SkillGraphGovernanceError(f"{label} must stay inside repository root")
    return resolved


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Build a non-mutating P0-8C owner queue from one verified Runtime Graph"
        )
    )
    parser.add_argument("--root", default=str(BASE_DIR), help="repository root")
    parser.add_argument(
        "--vault",
        default="paper2skills-vault",
        help="vault path relative to repository root",
    )
    parser.add_argument(
        "--snapshot",
        required=True,
        help="isolated skill-graph-runtime.json path",
    )
    parser.add_argument(
        "--audit",
        required=True,
        help="isolated skill-graph-runtime-audit.json path",
    )
    parser.add_argument(
        "--out",
        required=True,
        help="repository-local governance artifact directory (not playbook/)",
    )
    parser.add_argument(
        "--generated-at",
        required=True,
        help="ISO-8601 timestamp with UTC offset; explicit for reproducibility",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    root = Path(args.root).resolve()
    if not root.is_dir():
        raise SkillGraphGovernanceError(f"repository root is not a directory: {root}")
    vault = _repository_path(root, args.vault, label="vault")
    output = _repository_path(root, args.out, label="output")
    snapshot_path = Path(args.snapshot).resolve()
    audit_path = Path(args.audit).resolve()
    snapshot = _load_json_object(snapshot_path, label="runtime snapshot")
    audit = _load_json_object(audit_path, label="runtime audit")

    graph = SkillsGraph(str(vault))
    with redirect_stdout(sys.stderr):
        graph.build_graph()
    edge_rows = [
        {
            "source": edge.source,
            "target": edge.target,
            "type": edge.edge_type,
            "declared_by": getattr(edge, "declared_by", edge.source),
        }
        for edge in graph.edges
    ]
    source_diagnostics = getattr(graph, "source_diagnostics", {})
    ignored_paths = source_diagnostics.get("ignored_nested_paths", [])
    if not isinstance(ignored_paths, list):
        raise SkillGraphGovernanceError(
            "graph source diagnostics ignored_nested_paths must be a list"
        )
    legacy_copies = collect_legacy_copy_records(
        repository_root=root,
        vault_relative_path=vault.relative_to(root).as_posix(),
        snapshot=snapshot,
        ignored_nested_paths=ignored_paths,
    )
    queue = build_owner_review_queue(
        snapshot=snapshot,
        audit=audit,
        edge_rows=edge_rows,
        legacy_copies=legacy_copies,
        agent_catalog=AGENT_CATALOG,
        generated_at=args.generated_at,
    )
    paths = write_owner_review_artifacts(
        queue=queue,
        output_dir=output,
        repository_root=root,
    )
    receipt = {
        "result": queue["result"],
        "evidence_grade": queue["evidence_grade"],
        "graph_build_id": queue["graph_build_id"],
        "queue_content_sha256": queue["content_sha256"],
        "stats": queue["stats"],
        "outputs": {
            key: path.relative_to(root).as_posix()
            for key, path in sorted(paths.items())
        },
        "external_side_effects": False,
        "source_mutations": 0,
    }
    print(json.dumps(receipt, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SkillGraphGovernanceError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2) from error
