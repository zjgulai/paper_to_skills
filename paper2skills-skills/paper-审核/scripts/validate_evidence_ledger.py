#!/usr/bin/env python3
"""Validate a claim ledger without network or external side effects."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from paper2skills_common.evidence import ValidationReport, validate_ledger


def _error_payload(message: str, target_state: str | None) -> dict[str, Any]:
    return ValidationReport(errors=(message,), target_state=target_state).to_dict()


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate a paper2skills claim ledger")
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--expected-candidate-id", required=True)
    parser.add_argument("--target-state", default=None)
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    args = parser.parse_args()

    root = args.root.resolve()
    if args.ledger.is_absolute() or ".." in args.ledger.parts:
        payload = _error_payload(
            "ledger path must be repository-relative and cannot traverse parents",
            args.target_state,
        )
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 1
    ledger_path = (root / args.ledger).resolve()
    try:
        ledger_path.relative_to(root)
    except ValueError:
        payload = _error_payload(
            "ledger path must resolve inside the repository root",
            args.target_state,
        )
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 1
    try:
        ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        payload = _error_payload(f"ledger_input_error: {type(exc).__name__}: {exc}", args.target_state)
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 1

    report = validate_ledger(
        ledger,
        project_root=root,
        target_state=args.target_state,
        expected_candidate_id=args.expected_candidate_id,
    )
    payload = report.to_dict()
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if report.valid else 1


if __name__ == "__main__":
    raise SystemExit(main())
