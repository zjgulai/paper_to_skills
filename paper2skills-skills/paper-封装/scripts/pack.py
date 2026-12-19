#!/usr/bin/env python3
"""Build an isolated reference catalog; never claim Sage skill acceptance."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from paper2skills_common.outbound import CONTRACT_RELATIVE_PATH, export_catalog  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--playbook", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--contract", type=Path, default=None)
    args = parser.parse_args()
    root = args.root.absolute()
    contract = args.contract or root / CONTRACT_RELATIVE_PATH
    try:
        result = export_catalog(root, args.playbook, args.out, contract)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(json.dumps({"result": "blocked", "error": str(exc)}, ensure_ascii=False))
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
