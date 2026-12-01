#!/usr/bin/env python3
"""为「改名重复候选」配对取证，只读不改卡。

find_name_swap_duplicates.py 只按名字给候选；能不能合并要看**交付物是否同一个**。
本脚本把每对的两张卡拉到同一张证据表上：① 正文相似度、论文来源是否同一个、业务主归属、
problem_solved 语句、图谱入出度、被 handbook/风险事件/Agent 引用数——并给出**带理由的分层**。
分层只是排序建议，不自动裁定；裁定前两张卡都不许重建（否则重复变成三份）。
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

SKILL_TOKEN = re.compile(r"Skill-[A-Za-z0-9_一-鿿\-]+")


def cards():
    """skill_id -> {frontmatter 字段, ① 正文, 路径}"""
    out = {}
    for dirpath, _dirs, files in os.walk(VAULT):
        if os.sep + "papers" in dirpath or os.sep + "archive" in dirpath:
            continue
        for fn in files:
            if not fn.startswith("Skill-") or not fn.endswith(".md"):
                continue
            sid = fn[:-3]
            if sid in out:
                out[sid]["dup"] = True
                continue
            text = open(os.path.join(dirpath, fn), encoding="utf-8").read()
            fm = {}
            m = re.match(r"^---\n(.*?)\n---", text, re.S)
            if m:
                try:
                    fm = yaml.safe_load(m.group(1)) or {}
                except Exception:
                    fm = {}
            body = re.split(r"^##\s*②", text, maxsplit=1, flags=re.M)[0]
            sec1 = text.split("## ①", 1)[1].split("## ②", 1)[0] if "## ①" in text else ""
            out[sid] = {
                "path": os.path.relpath(os.path.join(dirpath, fn), ROOT),
                "title": str(fm.get("title") or ""),
                "topic": str(fm.get("topic") or ""),
                "source": str(fm.get("source") or ""),
                "sec1": sec1,
                "body": body,
                "chars": len(text),
                "lines": len(text.splitlines()),
                "arxiv": sorted(set(re.findall(r"\b\d{4}\.\d{4,5}\b", text))),
                "dup": False,
            }
    return out


def grams(s, n=3):
    s = re.sub(r"[\s`*_>#|\-]+", "", s.lower())
    return {s[i:i + n] for i in range(max(0, len(s) - n + 1))}


def sim(a, b):
    ga, gb = grams(a), grams(b)
    return round(len(ga & gb) / len(ga | gb), 3) if ga and gb else 0.0


def ref_counts(ids):
    """被 handbook / 风险事件 / Agent 定义引用的次数（按整 token 匹配，不算子串）。"""
    counts = {i: Counter() for i in ids}
    src = {
        "handbook": os.path.join(CONFIG, "skill_handbook_map.yaml"),
        "risk": os.path.join(CONFIG, "risk_events_ontology.yaml"),
        "agent": os.path.join(CONFIG, "agents_data.py"),
    }
    for kind, path in src.items():
        if not os.path.exists(path):
            continue
        for tok in SKILL_TOKEN.findall(open(path, encoding="utf-8").read()):
            if tok in counts:
                counts[tok][kind] += 1
    return {i: dict(c) for i, c in counts.items()}


def graph_degree(ids):
    gp = os.path.join(ROOT, "playbook", "assets", "graph-data.json")
    out = {i: {"in": 0, "out": 0} for i in ids}
    if not os.path.exists(gp):
        return out
    g = json.load(open(gp, encoding="utf-8"))
    edges = g.get("edges") or g.get("links") or []
    for e in edges:
        s, t = e.get("source"), e.get("target")
        if s in out:
            out[s]["out"] += 1
        if t in out:
            out[t]["in"] += 1
    return out


def biz_fields():
    p = os.path.join(CONFIG, "skill_biz_map.yaml")
    out = {}
    if not os.path.exists(p):
        return out
    data = yaml.safe_load(open(p, encoding="utf-8")) or {}
    recs = data.get("skills") if isinstance(data.get("skills"), dict) else data
    it = recs.items() if isinstance(recs, dict) else [(r.get("skill"), r) for r in recs]
    for k, v in it:
        if isinstance(v, dict):
            out[k] = {"lane": v.get("lane"), "primary": v.get("biz_primary"),
                      "label_source": v.get("label_source")}
    return out


def ps_fields():
    p = os.path.join(CONFIG, "skill_ps_override.yaml")
    if not os.path.exists(p):
        return {}
    return yaml.safe_load(open(p, encoding="utf-8")) or {}


def tier(rec):
    """分层建议 + 理由（不自动裁定）。"""
    reasons = []
    score = 0
    shared_arxiv = sorted(set(rec["a"]["arxiv"]) & set(rec["b"]["arxiv"]))
    if shared_arxiv:
        score += 3
        reasons.append(f"同一论文来源 {shared_arxiv}")
    if rec["sec1_sim"] >= 0.45:
        score += 3
        reasons.append(f"① 正文高度相似 {rec['sec1_sim']}")
    elif rec["sec1_sim"] >= 0.25:
        score += 1
        reasons.append(f"① 正文部分相似 {rec['sec1_sim']}")
    if rec["a"]["title"] and rec["a"]["title"] == rec["b"]["title"]:
        score += 2
        reasons.append("frontmatter title 完全相同")
    if rec["a"]["topic"] and rec["a"]["topic"] == rec["b"]["topic"]:
        score += 1
        reasons.append(f"topic 相同 {rec['a']['topic']}")
    if rec["biz"] == rec["biz2"] and rec["biz"] not in (None, "UNMAPPED"):
        score += 1
        reasons.append(f"业务主归属相同 {rec['biz']}")
    if rec["ps_sim"] >= 0.6:
        score += 2
        reasons.append(f"problem_solved 近乎同一句 {rec['ps_sim']}")
    if score >= 5:
        return "T1_同一交付物_建议合并", reasons
    if score >= 3:
        return "T2_需读正文才能判", reasons
    return "T3_名字像但交付物不同_建议各自留", reasons


def main():
    args = sys.argv[1:]
    out_json = None
    if "--json-out" in args:
        i = args.index("--json-out")
        out_json = args[i + 1]
        del args[i:i + 2]
    only_real = "--stubs" not in args
    args = [a for a in args if a != "--stubs"]
    pairs_path = args[0] if args else os.path.join(
        ROOT, "artifacts", "p5-name-swap-duplicates-2026-10-02.json")

    pairs = json.load(open(pairs_path, encoding="utf-8"))["pairs"]

    def is_real(p):
        return "stub_prod_sync" not in (p["a_integrity"], p["b_integrity"])

    pairs = [p for p in pairs if is_real(p) or not only_real]
    wanted = sorted({s for p in pairs for s in (p["a"], p["b"])})

    C = cards()
    refs = ref_counts(set(wanted))
    deg = graph_degree(set(wanted))
    biz = biz_fields()
    ps = ps_fields()

    recs = []
    for p in pairs:
        a, b = C.get(p["a"]), C.get(p["b"])
        if not a or not b:
            continue
        rec = {
            "a": a, "b": b, "name_jaccard": p["name_jaccard"],
            "shared_terms": p["shared_terms"],
            "sec1_sim": sim(a["sec1"], b["sec1"]),
            "ps_sim": sim(str(ps.get(p["a"], "")), str(ps.get(p["b"], ""))),
            "biz_a": (biz.get(p["a"], {}) or {}).get("primary"),
            "biz_b": (biz.get(p["b"], {}) or {}).get("primary"),
            "lane_a": (biz.get(p["a"], {}) or {}).get("lane"),
            "lane_b": (biz.get(p["b"], {}) or {}).get("lane"),
            "deg_a": deg[p["a"]], "deg_b": deg[p["b"]],
            "ref_a": refs[p["a"]], "ref_b": refs[p["b"]],
        }
        rec["biz"] = rec.pop("biz_a")
        rec["biz2"] = rec.pop("biz_b")
        rec["tier"], rec["reasons"] = tier(rec)
        recs.append({"a_id": p["a"], "b_id": p["b"], **rec})

    recs.sort(key=lambda r: (r["tier"], -r["sec1_sim"]))
    cnt = Counter(r["tier"] for r in recs)
    print("配对 %d 组（只看两张都已是实卡的）：" % len(recs))
    for k, v in sorted(cnt.items()):
        print("  %-40s %d" % (k, v))
    print("\n——— T1 同一交付物证据最强（建议合并）———")
    for r in recs:
        if r["tier"].startswith("T1"):
            print("  %s | %s" % (r["a_id"], r["b_id"]))
            print("     ①相似 %.3f ps相似 %.2f 归属 %s/%s 行 %d/%d 被引 %s/%s 度 %s/%s"
                  % (r["sec1_sim"], r["ps_sim"], r["biz"], r["biz2"],
                     r["a"]["lines"], r["b"]["lines"], r["ref_a"], r["ref_b"],
                     r["deg_a"], r["deg_b"]))
            print("     理由: %s" % "; ".join(r["reasons"]))
    print("\n——— T3 名字像但交付物不同（前 12）———")
    for r in [x for x in recs if x["tier"].startswith("T3")][:12]:
        print("  %s | %s  ①相似 %.3f 归属 %s/%s" % (r["a_id"], r["b_id"], r["sec1_sim"],
                                                    r["biz"], r["biz2"]))
    if out_json:
        json.dump({"rule": "只取证与分层建议，不自动裁定；裁定前两张卡都不许重建",
                   "pairs_path": os.path.relpath(pairs_path, ROOT),
                   "counts": dict(cnt), "records": recs},
                  open(out_json, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        print("\n清单 → %s" % os.path.relpath(out_json, ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
