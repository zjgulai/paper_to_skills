#!/usr/bin/env python3
"""Run the bounded P0-8D local Skill Graph shadow evaluation."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import sys
from typing import Sequence


_REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
if str(_REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPOSITORY_ROOT))

from mas.skills.skill_graph_shadow_evaluation import (
    ShadowEvaluationContractError,
    evaluate_shadow_suite,
    load_shadow_suite,
    load_shadow_suite_with_relation_overlay,
    render_shadow_summary,
)


_REPORT_NAME = "skill-graph-shadow-evaluation.json"
_SUMMARY_NAME = "skill-graph-shadow-evaluation-summary.md"


class ShadowEvaluationCLIError(ValueError):
    """Raised for unsafe or incomplete local CLI configuration."""


def _relative_path(value: str, label: str) -> Path:
    path = Path(value)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise ShadowEvaluationCLIError(f"{label} must be repository-relative")
    return path


def _resolve_input(root: Path, value: str, label: str) -> Path:
    relative = _relative_path(value, label)
    try:
        resolved = (root / relative).resolve(strict=True)
        resolved.relative_to(root)
    except (FileNotFoundError, OSError, ValueError):
        raise ShadowEvaluationCLIError(f"{label} is unavailable inside the configured root") from None
    if not resolved.is_file():
        raise ShadowEvaluationCLIError(f"{label} must be a regular file")
    return resolved


def _resolve_asset_root(root: Path, value: str) -> Path:
    candidate = Path(value)
    try:
        resolved = candidate.resolve(strict=True) if candidate.is_absolute() else (root / candidate).resolve(strict=True)
    except (FileNotFoundError, OSError):
        raise ShadowEvaluationCLIError("asset root is unavailable") from None
    if not resolved.is_dir():
        raise ShadowEvaluationCLIError("asset root must be a directory")
    return resolved


def _resolve_graph(asset_root: Path, value: str) -> Path:
    relative = _relative_path(value, "graph path")
    try:
        resolved = (asset_root / relative).resolve(strict=True)
        resolved.relative_to(asset_root)
    except (FileNotFoundError, OSError, ValueError):
        raise ShadowEvaluationCLIError("graph asset is unavailable inside the asset root") from None
    if not resolved.is_file():
        raise ShadowEvaluationCLIError("graph asset must be a regular file")
    return resolved


def _resolve_output(root: Path, value: str) -> Path:
    relative = _relative_path(value, "output directory")
    if relative.parts[0] == "playbook":
        raise ShadowEvaluationCLIError("output directory cannot be inside generated playbook assets")
    try:
        resolved = (root / relative).resolve()
        resolved.relative_to(root)
    except (OSError, ValueError):
        raise ShadowEvaluationCLIError("output directory must remain inside the repository root") from None
    return resolved


def _load_snapshot(path: Path) -> dict:
    try:
        size = path.stat().st_size
        if size <= 0 or size > 20_000_000:
            raise ShadowEvaluationCLIError("graph asset size is outside the allowed range")
        value = json.loads(path.read_bytes().decode("utf-8"))
    except ShadowEvaluationCLIError:
        raise
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        raise ShadowEvaluationCLIError("graph asset must be strict UTF-8 JSON") from None
    if not isinstance(value, dict):
        raise ShadowEvaluationCLIError("graph asset root must be an object")
    return value


def _atomic_write(path: Path, content: str) -> None:
    temporary = path.with_name(f".{path.name}.p0-8d.tmp")
    temporary.write_text(content, encoding="utf-8", newline="\n")
    os.replace(temporary, path)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the local read-only P0-8D Skill Graph shadow evaluation"
    )
    parser.add_argument("--root", required=True, help="Repository root")
    parser.add_argument("--asset-root", required=True, help="Isolated candidate asset root")
    parser.add_argument(
        "--graph",
        required=True,
        help="Runtime graph JSON path relative to --asset-root",
    )
    parser.add_argument(
        "--suite",
        required=True,
        help="Pre-registered suite path relative to --root",
    )
    parser.add_argument(
        "--relation-label-overlay",
        help="Exact-bound R2-C relation label overlay path relative to --root",
    )
    parser.add_argument(
        "--owner-decisions",
        help="Owner decision record path relative to --root; required with the overlay",
    )
    parser.add_argument("--expected-graph-build-id", required=True)
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Artifact directory relative to --root; playbook/ is forbidden",
    )
    parser.add_argument("--evaluated-at", required=True, help="ISO-8601 timestamp with timezone")
    return parser


def _run(args: argparse.Namespace) -> tuple[int, dict]:
    try:
        root = Path(args.root).resolve(strict=True)
    except (FileNotFoundError, OSError):
        raise ShadowEvaluationCLIError("repository root is unavailable") from None
    if not root.is_dir():
        raise ShadowEvaluationCLIError("repository root must be a directory")
    if not re.fullmatch(r"p2s-sg-[0-9a-f]{16}", args.expected_graph_build_id):
        raise ShadowEvaluationCLIError("expected graph build ID is invalid")
    overlay_value = args.relation_label_overlay
    owner_decisions_value = args.owner_decisions
    if bool(overlay_value) != bool(owner_decisions_value):
        raise ShadowEvaluationCLIError(
            "relation label overlay and owner decisions must be provided together"
        )

    asset_root = _resolve_asset_root(root, args.asset_root)
    graph_path = _resolve_graph(asset_root, args.graph)
    suite_path = _resolve_input(root, args.suite, "suite path")
    output_dir = _resolve_output(root, args.output_dir)
    snapshot = _load_snapshot(graph_path)
    if snapshot.get("graph_build_id") != args.expected_graph_build_id:
        raise ShadowEvaluationCLIError("expected graph build ID does not match the asset")
    overlay_binding = None
    if overlay_value and owner_decisions_value:
        overlay_path = _resolve_input(
            root,
            overlay_value,
            "relation label overlay path",
        )
        owner_decisions_path = _resolve_input(
            root,
            owner_decisions_value,
            "owner decisions path",
        )
        suite, overlay_binding = load_shadow_suite_with_relation_overlay(
            suite_path,
            overlay_path,
            owner_decisions_path,
        )
    else:
        suite = load_shadow_suite(suite_path)
    report = evaluate_shadow_suite(
        snapshot=snapshot,
        suite=suite,
        evaluated_at=args.evaluated_at,
        relation_label_overlay_binding=overlay_binding,
    )
    if report["graph_build_id"] != args.expected_graph_build_id:
        raise ShadowEvaluationCLIError("evaluated graph build ID does not match the pin")

    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        _atomic_write(
            output_dir / _REPORT_NAME,
            json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        )
        _atomic_write(output_dir / _SUMMARY_NAME, render_shadow_summary(report))
    except OSError:
        raise ShadowEvaluationCLIError("local evaluation artifacts could not be written") from None

    relative_output = output_dir.relative_to(root)
    safe_result = {
        "gate_status": report["gate"]["status"],
        "evaluation_id": report["evaluation_id"],
        "graph_build_id": report["graph_build_id"],
        "failed_metrics": report["gate"]["failed_metrics"],
        "relation_label_overlay_applied": overlay_binding is not None,
        "report": str(relative_output / _REPORT_NAME),
        "summary": str(relative_output / _SUMMARY_NAME),
        "external_side_effects": False,
        "promotion_authorized": False,
    }
    exit_code = 0 if report["gate"]["status"] == "PASS_L2_LOCAL_SHADOW" else 3
    return exit_code, safe_result


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        exit_code, safe_result = _run(args)
    except (ShadowEvaluationCLIError, ShadowEvaluationContractError) as exc:
        print(json.dumps({"error": str(exc), "external_side_effects": False}, sort_keys=True), file=sys.stderr)
        return 2
    print(json.dumps(safe_result, ensure_ascii=False, sort_keys=True))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
