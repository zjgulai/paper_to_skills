#!/usr/bin/env python3
"""Generate or verify the source-led capability-supply alignment map."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from paper2skills_common.supply_map import (  # noqa: E402
    CAPABILITY_LEDGER_RELATIVE_PATH,
    EXPERT_MATRIX_RELATIVE_PATH,
    build_supply_map,
    check_supply_map,
    write_supply_map,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--playbook", type=Path, default=None)
    parser.add_argument("--ledger", type=Path, default=None)
    parser.add_argument("--matrix", type=Path, default=None)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    root = args.root.absolute()
    playbook = args.playbook or root / "playbook"
    ledger = args.ledger or root / CAPABILITY_LEDGER_RELATIVE_PATH
    matrix = args.matrix or root / EXPERT_MATRIX_RELATIVE_PATH
    if args.check:
        result = check_supply_map(root, playbook, ledger, matrix)
    else:
        try:
            supply_map = build_supply_map(root, playbook, ledger, matrix)
            path, sha = write_supply_map(root, supply_map)
            result = {"result": "pass", "path": path.relative_to(root).as_posix(),
                      "sha256": sha, **supply_map["counts"]}
        except (OSError, ValueError, KeyError, TypeError) as exc:
            result = {"result": "blocked", "errors": [str(exc)]}
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["result"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
