#!/usr/bin/env python3
"""P2 阶段 2 排批用（只读）：按「有效卡片」列出每个方法域还剩多少张未裁决。

    python3 paper2skills-skills/playbook-generator/scripts/p2_queue.py

分母口径与门禁一致：空壳卡（card_integrity=stub_prod_sync）不计入有效覆盖，
所以「待裁决(有效)」= 域内卡片 − 空壳 − 已裁决；已裁决里的空壳会让该列偏小，属预期。
"""
import collections
import os
import sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
CFG = os.path.join(HERE, "config")
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
import card_integrity

from paper2skills_common.assets import iter_skill_files  # noqa: E402


def main():
    paths = {}
    for p in sorted(str(x) for x in iter_skill_files(ROOT)):
        sid = os.path.basename(p)[:-3]
        if sid not in paths or p.count(os.sep) < paths[sid].count(os.sep):
            paths[sid] = p
    done = set((yaml.safe_load(open(os.path.join(CFG, "skill_biz_map.yaml"), encoding="utf-8"))
                .get("skills") or {}))
    total, stub, adjud, adjud_eff, stub_no_ps = (collections.Counter() for _ in range(5))
    ps_ids = set()
    for line in open(os.path.join(CFG, "skill_ps_override.yaml"), encoding="utf-8"):
        if line.strip().startswith("Skill-"):
            ps_ids.add(line.split(":", 1)[0].strip())
    for sid, p in paths.items():
        dom = os.path.basename(os.path.dirname(p))
        total[dom] += 1
        st = card_integrity.classify(open(p, encoding="utf-8", errors="replace").read())[0] == "stub_prod_sync"
        if st:
            stub[dom] += 1
            if sid not in ps_ids:
                stub_no_ps[dom] += 1
        if sid in done:
            adjud[dom] += 1
            if not st:
                adjud_eff[dom] += 1
    rows = []
    for dom in total:
        eff = total[dom] - stub[dom]
        rows.append((dom, total[dom], stub[dom], stub_no_ps[dom], eff, adjud[dom], eff - adjud_eff[dom]))
    rows.sort(key=lambda r: -r[6])
    print(f"{'方法域':<22}{'卡片':>5}{'空壳':>5}{'空壳无ps':>9}{'有效':>6}{'已裁':>6}{'待裁(有效)':>11}")
    for r in rows:
        print(f"{r[0]:<22}{r[1]:>6}{r[2]:>6}{r[3]:>8}{r[4]:>7}{r[5]:>7}{r[6]:>10}")
    print(f"\n合计 卡片 {sum(r[1] for r in rows)} / 空壳 {sum(r[2] for r in rows)}"
          f" / 空壳无ps(不可裁决) {sum(r[3] for r in rows)}"
          f" / 有效 {sum(r[4] for r in rows)} / 已裁 {sum(r[5] for r in rows)}"
          f" / 待裁(有效) {sum(r[6] for r in rows)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
