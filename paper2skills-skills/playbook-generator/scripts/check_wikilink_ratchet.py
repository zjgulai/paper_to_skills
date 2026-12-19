#!/usr/bin/env python3
"""vault 的 [[Skill-*]] 悬空棘轮：check_internal_links 只查已构建的 playbook 链接，
抓不到 vault 里指向不存在卡片的 wikilink。存量冻结进基线，只拦新增与迁移未收紧的旧债。

用法：check_wikilink_ratchet.py --write-baseline | --ratchet | --report
"""
import argparse
import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[3]
VAULT = ROOT / "paper2skills-vault"
BASELINE = ROOT / "artifacts" / "wikilink-ratchet-2026-12-18.json"

LINK = re.compile(r"\[\[([^\]|#]+)")


def dangling():
    stems = {f.stem for f in VAULT.rglob("Skill-*.md")}
    found = {}
    for f in sorted(VAULT.rglob("Skill-*.md")):
        hits = sorted({m.group(1).strip() for m in LINK.finditer(f.read_text(encoding="utf-8", errors="replace"))
                       if m.group(1).strip().startswith("Skill-") and m.group(1).strip() not in stems})
        if hits:
            found[str(f.relative_to(ROOT))] = hits
    return found


def edges(found):
    return {f"{card}|{target}" for card, targets in found.items() for target in targets}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write-baseline", action="store_true")
    ap.add_argument("--ratchet", action="store_true")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    found = dangling()
    cur = edges(found)
    n = len(cur)
    if a.write_baseline:
        BASELINE.write_text(json.dumps({"known_dangling": sorted(cur), "count": n}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"baseline frozen: {n} dangling edges / {len(found)} cards / {len({e.split('|')[1] for e in cur})} targets")
        return 0
    if not BASELINE.exists():
        print("baseline missing; run --write-baseline", file=sys.stderr)
        return 1
    known = set(json.loads(BASELINE.read_text(encoding="utf-8"))["known_dangling"])
    fresh = sorted(cur - known)
    closed = sorted(known - cur)
    print(f"dangling edges: {n} (baseline {len(known)}); new {len(fresh)}, closed {len(closed)}")
    if a.report:
        for e in fresh[:20]: print("  NEW", e)
        return 0
    print(json.dumps({"new": len(fresh), "closed": len(closed), "examples": fresh[:10]}, ensure_ascii=False))
    if fresh:
        print("NEW DANGLING WIKILINKS (baseline ratchet):", file=sys.stderr)
        for e in fresh[:30]: print("  " + e, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
