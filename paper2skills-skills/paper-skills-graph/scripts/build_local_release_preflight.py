#!/usr/bin/env python3
"""Build an inactive, exact-pinned local Skill Graph registration candidate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


BASE_DIR = Path(__file__).resolve().parents[3]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from paper2skills_common.skill_graph_release_preflight import (  # noqa: E402
    SkillGraphReleasePreflightError,
    build_local_release_preflight,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Validate exact L2 Skill Graph evidence and emit an inactive local "
            "stdio MCP registration candidate"
        )
    )
    parser.add_argument("--root", default=str(BASE_DIR), help="repository root")
    parser.add_argument(
        "--output-dir",
        required=True,
        help="empty repository-local output directory outside playbook/",
    )
    parser.add_argument(
        "--generated-at",
        required=True,
        help="ISO-8601 timestamp with UTC offset",
    )
    parser.add_argument("--expected-graph-build-id", required=True)
    parser.add_argument("--expected-graph-content-sha256", required=True)
    parser.add_argument(
        "--bind",
        action="append",
        default=[],
        metavar="LABEL=PATH@SHA256",
        help="repeat once for every exact-bound preflight input",
    )
    return parser


def _parse_bindings(values: list[str]) -> dict[str, dict[str, str]]:
    bindings: dict[str, dict[str, str]] = {}
    for value in values:
        label, separator, remainder = value.partition("=")
        path, hash_separator, digest = remainder.rpartition("@")
        if not separator or not hash_separator or not label or not path or not digest:
            raise SkillGraphReleasePreflightError(
                "each --bind must use LABEL=PATH@SHA256"
            )
        if label in bindings:
            raise SkillGraphReleasePreflightError(f"duplicate --bind label: {label}")
        bindings[label] = {"path": path, "sha256": digest}
    return bindings


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    root = Path(args.root).resolve()
    output = Path(args.output_dir)
    if not output.is_absolute():
        output = root / output
    documents = build_local_release_preflight(
        repository_root=root,
        output_dir=output,
        generated_at=args.generated_at,
        expected_graph_build_id=args.expected_graph_build_id,
        expected_graph_content_sha256=args.expected_graph_content_sha256,
        bound_inputs=_parse_bindings(args.bind),
    )
    report = documents["preflight_report"]
    summary = {
        "candidate_id": report["candidate_id"],
        "output_dir": str(output.resolve().relative_to(root)),
        "promotion_status": report["promotion_status"],
        "result": report["result"],
    }
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SkillGraphReleasePreflightError as error:
        print(f"preflight_failed:{error}", file=sys.stderr)
        raise SystemExit(2) from error
