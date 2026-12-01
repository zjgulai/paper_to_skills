#!/usr/bin/env python3
"""把 playbooks_data.steps[].skills 的挂接**增量并入** skill_handbook_map.yaml。

    python3 .../sync_handbook_map.py            # 只报告将写什么
    python3 .../sync_handbook_map.py --write    # 落盘（带 .orig 备份 + 回读校验）

只做加法：文件已有条目一律保留；steps 明写而文件缺失的 (skill → playbook) 才补。
引用了 vault 里不存在卡片的 step 不补（那是另一类问题，交 derive_biz_fields.py 报）。
"""
import argparse
import collections
import json
import os
import shutil
import sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
CFG = os.path.join(HERE, "config")
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
sys.path.insert(0, CFG)
MAP = os.path.join(CFG, "skill_handbook_map.yaml")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()

    import card_integrity  # noqa: F401  (共用 vault 口径)
    from paper2skills_common.assets import iter_skill_files
    cards = {os.path.basename(str(p))[:-3] for p in iter_skill_files(ROOT)}
    import playbooks_data as P
    names = {p["id"]: p["name"] for p in P.TOB_PLAYBOOKS}

    derived = collections.defaultdict(set)
    skipped = []
    for pb in P.TOB_PLAYBOOKS:
        for st in pb.get("steps") or []:
            for sk in st.get("skills") or []:
                sid = sk.get("id")
                if not sid:
                    continue
                if sid not in cards:
                    skipped.append((pb["id"], sid))
                    continue
                derived[sid].add(pb["id"])

    cur = yaml.safe_load(open(MAP, encoding="utf-8")) or {}
    cur_norm = {}
    for sid, items in cur.items():
        cur_norm[sid] = [(i["id"] if isinstance(i, dict) else i) for i in (items or [])]

    added = {}
    for sid, pbs in derived.items():
        miss = sorted(pbs - set(cur_norm.get(sid, [])))
        if miss:
            added[sid] = miss
    n_pairs = sum(len(v) for v in added.values())
    print(f"  现有 {sum(len(v) for v in cur_norm.values())} 对 / {len(cur_norm)} 张卡；"
          f"steps 引用 vault 缺失 = {len(skipped)} 对（不补）")
    print(f"  将补 {n_pairs} 对，涉及 {len(added)} 张卡")
    for sid in list(added)[:10]:
        print(f"    + {sid} → {added[sid]}")
    if not args.write:
        print("  （dry-run，未写任何字节；加 --write 落盘）")
        return 0
    if not n_pairs:
        print("  ✓ 无需改动")
        return 0

    bak = MAP + ".pre-hr7-sync"
    if not os.path.exists(bak):
        shutil.copy2(MAP, bak)
        print(f"  备份 → {os.path.basename(bak)}")

    merged = {k: list(v) for k, v in cur_norm.items()}
    for sid, miss in added.items():
        merged.setdefault(sid, [])
        merged[sid] = merged[sid] + miss

    out = ["# 由 sync_handbook_map.py 增量并入 playbooks_data.steps[] 的挂接（HR-7 派生一致性）",
           "# 原有条目全部保留；备份在 skill_handbook_map.yaml.pre-hr7-sync",
           "# 结构：Skill-ID → [{id: 手册 id, name: 手册名}]，供 Skill 详情页渲染「所属手册」回链"]
    for sid in sorted(merged):
        out.append(f"{sid}:")
        for pb in merged[sid]:
            # 标量用 JSON 双引号（合法 YAML 且保证单行）；
            # yaml.safe_dump(str) 会额外吐一行 '...' 文档结束符，会把文件写坏
            out.append(f"- id: {json.dumps(pb, ensure_ascii=False)}")
            out.append(f"  name: {json.dumps(names.get(pb, pb), ensure_ascii=False)}")
    tmp = MAP + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write("\n".join(out) + "\n")
    back = yaml.safe_load(open(tmp, encoding="utf-8")) or {}
    got = sum(len(v or []) for v in back.values())
    if got != sum(len(v) for v in merged.values()) or set(back) != set(merged):
        print(f"  ✗ 回读不符（{got} vs {sum(len(v) for v in merged.values())}），放弃替换", file=sys.stderr)
        os.remove(tmp)
        return 1
    os.replace(tmp, MAP)
    print(f"  ✓ 已写入：{len(back)} 张卡 / {got} 对挂接（回读校验通过）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
