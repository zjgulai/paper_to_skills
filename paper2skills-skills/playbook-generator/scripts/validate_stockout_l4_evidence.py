#!/usr/bin/env python3
"""Validate a sanitized WF-A stockout evidence artifact without registering it."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from stockout_l4_evidence import validate_stockout_evidence_file


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Validate the bounded workflow:wf-a:outcomes:2 evidence artifact."
    )
    parser.add_argument("artifact", type=Path)
    parser.add_argument("--mode", choices=("template", "evidence"), default="evidence")
    args = parser.parse_args()

    report = validate_stockout_evidence_file(args.artifact, mode=args.mode)
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if str(report.get("result", "")).startswith("PASS_") else 2


if __name__ == "__main__":
    raise SystemExit(main())

