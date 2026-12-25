#!/usr/bin/env python3
"""Verify the active outbound reference catalog against Sage's rules."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from paper2skills_common.outbound import CONTRACT_RELATIVE_PATH, check_outbound  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--contract", type=Path, default=None)
    args = parser.parse_args()
    root = args.root.absolute()
    result = check_outbound(root, args.contract or root / CONTRACT_RELATIVE_PATH)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["result"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
