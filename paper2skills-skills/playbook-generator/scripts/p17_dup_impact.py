#!/usr/bin/env python3
"""给定「保留哪张 / 退役哪张」的裁定，先算**机械影响面**再动手。

合并一张重复卡会牵动：vault 里的 [[双括号链接]]、图谱边（入/出，含类型）、
handbook_map / risk_events / agents_data 的引用、真值表条目、ps_override、方法域页。
这个脚本只读，把每一项数量打出来并落到 JSON，供裁定时判断"退役这张到底丢什么"。
**不改任何文件。**
"""
import json
import os
import re
import sys
from collections import Counter

import yaml

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
SCRIPTS = os.path.join(ROOT, "paper2skills-skills/playbook-generator/scripts")
CONFIG = os.path.join(SCRIPTS, "config")
VAULT = os.path.join(ROOT, "paper2skills-vault")


def all_cards():
    out = {}
    for dp, _d, files in os.walk(VAULT):
        if os.sep + "papers" in dp:
            continue
        for fn in files:
            if fn.startswith("Skill-") and fn.endswith(".md"):
                sid = fn[:-3]
                path = os.path.join(dp, fn)
                out.setdefault(sid, []).append(os.path.relpath(path, ROOT))
    return out


def wikilinks():
    """skill_id -> Counter(引用它的卡)。只看代码块外，避免把代码里的 [[list]] 当链接。"""
    ref = {}
    for dp, _d, files in os.walk(VAULT):
        if os.sep + "papers" in dp:
            continue
        for fn in files:
            if not fn.endswith(".md"):
                continue
            self_id = fn[:-3]
            text = open(os.path.join(dp, fn), encoding="utf-8").read()
            prose = re.sub(r"```.*?```", "", text, flags=re.S)
            for tgt in re.findall(r"\[\[([^\]|#]+)", prose):
                tgt = tgt.strip()
                if tgt and tgt != self_id:
                    ref.setdefault(tgt, Counter())[self_id] += 1
    return ref


def edges():
    g = json.load(open(os.path.join(ROOT, "playbook", "assets", "graph-data.json"), encoding="utf-8"))
    out = {}
    for e in g.get("links", []):
        out.setdefault(e["source"], []).append(("out", e["type"], e["target"]))
        out.setdefault(e["target"], []).append(("in", e["type"], e["source"]))
    return out


def config_refs(ids):
    out = {i: Counter() for i in ids}
    for kind, fn in (("handbook", "skill_handbook_map.yaml"), ("risk", "risk_events_ontology.yaml"),
                     ("agent", "agents_data.py")):
        p = os.path.join(CONFIG, fn)
        if not os.path.exists(p):
            continue
        for tok in re.findall(r"Skill-[A-Za-z0-9_一-鿿\-]+", open(p, encoding="utf-8").read()):
            if tok in out:
                out[tok][kind] += 1
    biz = yaml.safe_load(open(os.path.join(CONFIG, "skill_biz_map.yaml"), encoding="utf-8"))
    ps = yaml.safe_load(open(os.path.join(CONFIG, "skill_ps_override.yaml"), encoding="utf-8"))
    for i in ids:
        out[i]["biz_map"] = 1 if i in (biz.get("skills") or {}) else 0
        out[i]["ps_override"] = 1 if i in (ps or {}) else 0
    return out


def quality(sid):
    hits = all_cards().get(sid, [])
    if len(hits) != 1:
        return {"dup_path": hits}
    text = open(os.path.join(ROOT, hits[0]), encoding="utf-8").read()
    has_code = "```python" in text
    return {"lines": len(text.splitlines()),
            "code": has_code, "test_marker": "[✓]" in text,
            "stub": "见生产站点" in text,
            "modules": [m for m in "①②③④⑤" if re.search(r"^##\s*" + m, text, re.M)],
            "arxiv": sorted(set(re.findall(r"\b\d{4}\.\d{4,5}\b", text)))}


def main():
    args = [a for a in sys.argv[1:]]
    plan_path = args[0]
    out_json = args[args.index("--json-out") + 1] if "--json-out" in args else None
    plan = json.load(open(plan_path, encoding="utf-8"))
    links, ed = wikilinks(), edges()
    retire_ids = [p["retire"] for p in (plan["decisions"] if isinstance(plan, dict) else plan)]
    cfg = config_refs(set(retire_ids) | {p["keep"] for p in (plan["decisions"] if isinstance(plan, dict) else plan)})
    rows = []
    print("%-46s %-6s %5s %5s %6s  %s" % ("退役卡", "行数", "入链", "边", "被引", "去向（保留卡）"))
    for d in (plan["decisions"] if isinstance(plan, dict) else plan):
        r, k = d["retire"], d["keep"]
        qr, qk = quality(r), quality(k)
        inb = sum(links.get(r, Counter()).values())
        es = len(ed.get(r, []))
        cr = sum(cfg[r].values())
        rows.append({"retire": r, "keep": k, "retire_q": qr, "keep_q": qk,
                     "inbound_links": inb, "inbound_from": dict(links.get(r, {})),
                     "edges": es, "edge_kinds": dict(Counter(t for _, t, _ in ed.get(r, []))),
                     "config_refs": dict(cfg[r]), "reason": d.get("reason", ""),
                     "evidence": d.get("evidence", "")})
        print("%-46s %-6s %5d %5d %6d  %s" % (r.replace("Skill-", ""), qr.get("lines"), inb, es, cr,
                                              k.replace("Skill-", "")))
        warn = []
        if qk.get("dup_path"):
            warn.append("保留卡有多份副本")
        if not qk.get("test_marker"):
            warn.append("保留卡无 [✓] 测试标记")
        if qr.get("modules") and len(qr["modules"]) > len(qk.get("modules", [])):
            warn.append("退役卡模块比保留卡多")
        if inb:
            warn.append(f"有 {inb} 处入链需重指向")
        if warn:
            print("      ⚠ " + "; ".join(warn))
    tot = {"retire": len(rows), "inbound_links": sum(r["inbound_links"] for r in rows),
           "edges": sum(r["edges"] for r in rows),
           "config": {k: sum(r["config_refs"].get(k, 0) for r in rows)
                      for k in ("handbook", "risk", "agent", "biz_map", "ps_override")}}
    print("\n合计：退役 %d 张 / 入链 %d 处 / 图谱边 %d 行需重指向 / biz_map %d 条 / ps %d 条 / handbook %d / risk %d / agent %d"
          % (tot["retire"], tot["inbound_links"], tot["edges"], tot["config"]["biz_map"],
             tot["config"]["ps_override"], tot["config"]["handbook"], tot["config"]["risk"],
             tot["config"]["agent"]))
    print("卡片数 1378 → %d（部署需单独授权）" % (1378 - tot["retire"]))
    if out_json:
        json.dump({"total": tot, "rows": rows}, open(out_json, "w", encoding="utf-8"),
                  ensure_ascii=False, indent=2)
        print("→ " + os.path.relpath(out_json, ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
