#!/usr/bin/env python3
"""关联质量棘轮：技能关联节内可解析目标 <2 的卡（CLAUDE.md 基线：关联 ≥2 个既有技能）。

_relations_status 只分有没有 wikilink，不分够不够；本尺把「欠关联」集合冻结进基线，
只拦新增、允许收紧。用法：check_relations_ratchet.py --write-baseline | --ratchet | --report
"""
import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from paper2skills_common.assets import _relations_section  # noqa: E402

VAULT = ROOT / "paper2skills-vault"
BASELINE = ROOT / "artifacts" / "relations-ratchet-2026-12-18.json"

WIKILINK = re.compile(r"\[\[([^\]|#]+)")
MDLINK = re.compile(r"\]\(([^)#\s]+\.md)(?:#[^)]*)?\)")


def domain_cards():
    return [f for f in VAULT.glob("*/Skill-*.md") if f.parent.name[:1].isdigit()]


def underlinked():
    stems = {f.stem for f in VAULT.rglob("Skill-*.md")}
    out = {}
    for f in sorted(domain_cards()):
        content = f.read_text(encoding="utf-8", errors="replace")
        section = _relations_section(content)
        if section is None:
            out[str(f.relative_to(ROOT))] = (-1, "无关联节")
            continue
        targets = {m.group(1).strip() for m in WIKILINK.finditer(section)
                   if m.group(1).strip().startswith("Skill-") and m.group(1).strip() in stems}
        targets |= {pathlib.Path(m.group(1)).stem for m in MDLINK.finditer(section)
                    if not m.group(1).startswith(("http", "file:")) and (f.parent / m.group(1)).exists()}
        if len(targets) < 2:
            out[str(f.relative_to(ROOT))] = (len(targets), "、".join(sorted(targets)))
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--write-baseline", action="store_true")
    ap.add_argument("--ratchet", action="store_true")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    cur = underlinked()
    if a.report:
        for c, (n, t) in sorted(cur.items(), key=lambda x: x[1][0]):
            print(f"  [{n if n >= 0 else '缺节'}] {c} 现有关联: {t[:70]}")
        print(f"underlinked 合计: {len(cur)}")
        return 0
    if a.write_baseline:
        BASELINE.write_text(json.dumps({"known_underlinked": sorted(cur), "count": len(cur)},
                                       ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"baseline frozen: {len(cur)} underlinked cards")
        return 0
    if not BASELINE.exists():
        print("baseline missing; run --write-baseline", file=sys.stderr)
        return 1
    known = set(json.loads(BASELINE.read_text(encoding="utf-8"))["known_underlinked"])
    fresh = sorted(set(cur) - known)
    closed = sorted(known - set(cur))
    print(f"underlinked cards: {len(cur)} (baseline {len(known)}); new {len(fresh)}, closed {len(closed)}")
    print(json.dumps({"new": len(fresh), "closed": len(closed), "examples": fresh[:10]}, ensure_ascii=False))
    if fresh:
        print("NEW UNDERLINKED CARDS (relations ratchet):", file=sys.stderr)
        for e in fresh[:30]:
            print(f"  {e} -> {cur[e]}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
