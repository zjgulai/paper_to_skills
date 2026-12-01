#!/usr/bin/env python3
"""P2 阶段 2 辅助：按方法域导出「业务节点裁决工作表」（只读，不改任何文件）。

    python3 paper2skills-skills/playbook-generator/scripts/dump_adjudication_worksheet.py --domain 25-搜索流量工程
    python3 ... --domain ALL --limit 40

工作表每行给裁决者看：卡片 ID、ps_override 业务句（可引用为证据）、
预筛 top-5 候选（含分数与命中词）。裁决写盘由 write_biz_map.py 负责，本脚本只读。
"""
import argparse
import json
import os
import re
import sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
CFG = os.path.join(HERE, "config")
VAULT = os.path.join(ROOT, "paper2skills-vault")
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
import card_integrity


def load_prefilter(path):
    if not os.path.exists(path):
        print(f"  ✗ 找不到预筛产物：{path}\n    先跑 prefilter_biz_nodes.py", file=sys.stderr)
        sys.exit(2)
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def ps_lines():
    out = {}
    p = os.path.join(CFG, "skill_ps_override.yaml")
    for line in open(p, encoding="utf-8"):
        m = re.match(r"^(Skill-[^:]+):\s*(.+)$", line.strip())
        if m:
            out[m.group(1)] = m.group(2)
    return out


def head_lines(sid, path, n=2):
    """② 应用案例开头若干行，作为 ps 缺失时的证据来源。"""
    try:
        raw = open(path, encoding="utf-8", errors="replace").read()
    except OSError:
        return ""
    m = re.search(r"^##\s*②[\s\S]*?(?=\n##\s|\Z)", raw, re.M)
    if not m:
        return ""
    body = [l.strip().lstrip("#> -*") for l in m.group(0).splitlines() if len(l.strip()) > 12]
    return " ⧸ ".join(body[:n])[:180]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", required=True, help="方法域目录名，如 25-搜索流量工程；或 ALL")
    ap.add_argument("--prefilter", default=os.path.join(ROOT, "artifacts", "p2-prefilter-2026-10-01", "prefilter.json"))
    ap.add_argument("--limit", type=int, default=0, help="只输出前 N 张（0=不限）")
    ap.add_argument("--only-none", action="store_true", help="只输出预筛判 NONE 的卡片")
    args = ap.parse_args()

    pre = load_prefilter(args.prefilter)
    ps = ps_lines()
    nodes = {n["id"]: n for n in yaml.safe_load(
        open(os.path.join(CFG, "biz_nodes_catalog.yaml"), encoding="utf-8"))["nodes"]}

    from paper2skills_common.assets import iter_skill_files
    files = sorted(str(p) for p in iter_skill_files(ROOT))
    cards = [(os.path.basename(p)[:-3], os.path.basename(os.path.dirname(p)), p) for p in files]
    if args.domain != "ALL":
        cards = [c for c in cards if c[1] == args.domain]
    if not cards:
        print(f"  ✗ 方法域不存在或无卡片：{args.domain}", file=sys.stderr)
        return 2

    shown = 0
    total = sum(1 for _ in cards)
    for sid, dom, path in cards:
        rec = pre["per_card"].get(sid, {"candidates": [], "none": True})
        if args.only_none and not rec.get("none"):
            continue
        shown += 1
        if args.limit and shown > args.limit:
            break
        cand = rec.get("candidates", [])
        if cand:
            cs = " | ".join(f"{c['node']}:{c['score']}({','.join(c['terms'][:3])})" for c in cand)
        else:
            cs = "NONE"
        integ = card_integrity.classify(open(path, encoding="utf-8", errors="replace").read())[0]
        flag = "" if integ == "ok" else f"[{integ}]"
        ev = ps.get(sid, "") or head_lines(sid, path)
        print(f"{sid}\t{dom}{flag}\t{cs}\t{ev[:200]}")
    print(f"# 本域共 {total} 张，本次输出 {shown} 张（方法域 {args.domain}）", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
