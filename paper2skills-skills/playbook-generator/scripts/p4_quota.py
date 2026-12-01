#!/usr/bin/env python3
"""P4 检索配额推导（**只读**：从实测信号算，不沿用手工猜的配额表）。

    python3 paper2skills-skills/playbook-generator/scripts/p4_quota.py
    python3 ... --json-out artifacts/p4-quota-2026-10-01.json

三份互不合并的需求池（合并会造出假精确，所以分开算、分开报）：

A **供给侧缺口**：59 业务节点各自的有效主归属数（空壳单独计，不混进"有知识"）。
  `scope_status=out_of_scope` 的节点按裁定 4 **排除**，不占配额（HR-5）。
B **手册侧硬需求**：`artifacts/hr7-declared-step-gaps-*.json` 里 37 份场景手册明写要用、
  库里却没有的卡。这是最硬的一档——已有交付场景在等。
C **卡片侧声明未建**：`dangling-links.json` 的 `[[wikilink]]` 悬空目标（318 种 / 347 次），
  按被引用次数加权，代表库内自己长出来的需求。

节点归属线索（B/C 用）走 `prefilter_biz_nodes` 的同一套分词 + 词表，**只当线索不当裁决**：
新卡萃取出来后仍要走阶段 2 的逐条裁决与 `[MAP-GOLD]` 门禁。

退出码：0 正常；2 输入缺失（不许与 0 合并）。
"""
import argparse
import datetime
import glob
import json
import os
import re
import sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
CFG = os.path.join(HERE, "config")
ART = os.path.join(ROOT, "artifacts")
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

from prefilter_biz_nodes import tokens  # 复用同一分词，避免第二套匹配口径  # noqa: E402

TIER_RULES = [
    (0, "P0 硬缺口", "有效主归属 0 条：该节点在业务轴上完全没有可交付知识"),
    (2, "P1 薄", "有效主归属 1–2 条：单点存在但无法支撑端到端交付"),
    (5, "P2 偏薄", "有效主归属 3–5 条：够演示不够复用"),
    (10 ** 9, "P3 已足", "有效主归属 >5 条：本轮不占配额（除 B 池点名）"),
]


def tier_of(eff: int):
    for hi, name, why in TIER_RULES:
        if eff <= hi:
            return name, why
    return "P3 已足", ""


def load_inputs():
    paths = {
        "map": os.path.join(CFG, "skill_biz_map.yaml"),
        "catalog": os.path.join(CFG, "biz_nodes_catalog.yaml"),
        "schema": os.path.join(CFG, "skill_biz_map.schema.yaml"),
        "lex": os.path.join(CFG, "biz_node_lexicon.yaml"),
    }
    missing = [k for k, p in paths.items() if not os.path.exists(p)]
    if missing:
        return None, f"缺输入：{missing}"
    docs = {k: yaml.safe_load(open(p, encoding="utf-8")) for k, p in paths.items()}
    gap_files = sorted(glob.glob(os.path.join(ART, "hr7-declared-step-gaps-*.json")))
    if not gap_files:
        return None, "缺 artifacts/hr7-declared-step-gaps-*.json（HR-7 缺口登记未生成）"
    dangling_files = sorted(glob.glob(os.path.join(ART, "p1-harvest-*", "dangling-links.json")))
    if not dangling_files:
        return None, "缺 artifacts/p1-harvest-*/dangling-links.json（悬空链接清单未生成）"
    docs["playbook_gaps"] = json.load(open(gap_files[-1], encoding="utf-8"))
    docs["dangling"] = json.load(open(dangling_files[-1], encoding="utf-8"))
    docs["_sources"] = {"playbook_gaps": os.path.relpath(gap_files[-1], ROOT),
                        "dangling": os.path.relpath(dangling_files[-1], ROOT)}
    return docs, None


def node_supply(docs):
    skills = docs["map"].get("skills") or {}
    rows = []
    for n in docs["catalog"].get("nodes") or []:
        nid = n["id"]
        pri = [s for s, r in skills.items() if (r or {}).get("biz_primary") == nid]
        stub = [s for s in pri if (skills[s] or {}).get("card_integrity") == "stub_prod_sync"]
        sec = [s for s, r in skills.items() if nid in ((r or {}).get("biz_secondary") or [])]
        eff = len(pri) - len(stub)
        tname, twhy = tier_of(eff)
        rows.append({
            "node": nid, "name": n["name"], "domain": n.get("domain"),
            "domain_name": n.get("domain_name"), "owner": n.get("owner"),
            "deliver": n.get("deliver"), "question": n.get("question"),
            "effective_primary": eff, "stub_primary": len(stub), "secondary": len(sec),
            "tier": tname, "tier_why": twhy,
            "scope_status": n.get("scope_status"), "gap": n.get("gap"),
            "role_node": n.get("role_node"),
            "role_undetermined": (n.get("role_node") or "UNMAPPED")
                                 not in (docs["schema"].get("role_nodes_confirmed") or {}),
            # HR-5：scope_status ≠ in_scope 的节点一律不得进检索配额表。
            # 不写死 "retrieval_out_of_scope" 字面量——目录里实际值就是这个，
            # 但按"非 in_scope 即排除"处理，枚举改名时不会静默失效（我第一版就写死了
            # "out_of_scope"，结果排除数为 0，给三个裁定不投配额的节点分了 22 篇）。
            "excluded_from_quota": (n.get("scope_status") or "in_scope") != "in_scope",
            "excluded_because": n.get("scope_status"),
        })
    return sorted(rows, key=lambda r: (r["excluded_from_quota"], r["effective_primary"], -r["secondary"]))


def lex_terms(docs):
    out = {}
    for nid, terms in (docs["lex"].get("lexicon") or {}).items():
        bag = set()
        for t in terms or []:
            bag |= {x.lower() for x in tokens(str(t))}
        out[nid] = bag
    return out


def hints(text, lex, top=3):
    """词表命中当线索：命中数相同再按节点 id 排，保证可复现（不依赖 dict 顺序）。"""
    bag = {x.lower() for x in tokens(text)}
    if not bag:
        return []
    scored = [(len(bag & terms), nid) for nid, terms in lex.items() if bag & terms]
    scored.sort(key=lambda x: (-x[0], x[1]))
    return [{"node": nid, "hits": sc, "note": "线索非裁决"} for sc, nid in scored[:top]]


def playbook_demand(docs, lex):
    gaps = docs["playbook_gaps"].get("gaps") or []
    by_pb = {}
    for g in gaps:
        by_pb.setdefault(g["playbook"], []).append(g)
    rows = []
    for pb, items in sorted(by_pb.items()):
        for g in items:
            text = f"{g.get('missing_skill_id','')} {g.get('why','')}"
            rows.append({
                "playbook": pb, "step": g.get("step"),
                "missing_skill_id": g.get("missing_skill_id"), "why": g.get("why"),
                "candidate_nodes": hints(text, lex),
            })
    return rows, {pb: len(v) for pb, v in sorted(by_pb.items())}


def dangling_demand(docs, lex):
    d = docs["dangling"]
    rows = []
    for item in d.get("top60") or []:
        rows.append({
            "target": item["target"], "refs": item["refs"],
            "from_domains": item.get("from_domains") or [],
            "candidate_nodes": hints(item["target"], lex),
        })
    return {"total_kinds": d.get("dangling_kinds"), "total_refs": d.get("dangling_refs"),
            "weighted_top": rows, "refs_ge_3": sum(1 for r in rows if r["refs"] >= 3)}


def build_plan(supply, pb_rows, dang):
    """配额建议：A 池按档位给基础篇数，B 池点名即加，C 池按引用数加。排除项单列。"""
    plan = []
    pb_hits = {}
    for r in pb_rows:
        for c in r["candidate_nodes"]:
            pb_hits[c["node"]] = pb_hits.get(c["node"], 0) + 1
    dang_hits = {}
    for r in dang["weighted_top"]:
        for c in r["candidate_nodes"]:
            dang_hits[c["node"]] = dang_hits.get(c["node"], 0) + r["refs"]
    for s in supply:
        if s["excluded_from_quota"]:
            continue
        base = {"P0 硬缺口": 6, "P1 薄": 4, "P2 偏薄": 2, "P3 已足": 0}[s["tier"]]
        pb_bonus = 2 if pb_hits.get(s["node"]) else 0
        dang_bonus = 1 if dang_hits.get(s["node"], 0) >= 3 else 0
        extra = pb_bonus + dang_bonus
        if base + extra == 0:
            continue
        plan.append({
            "node": s["node"], "name": s["name"], "tier": s["tier"],
            "effective_primary": s["effective_primary"], "stub_primary": s["stub_primary"],
            "base_papers": base, "playbook_demand_bonus": pb_bonus,
            "dangling_demand_bonus": dang_bonus,
            "secondary": s["secondary"],
            # 主归属 0 但辅标签很多 = "别人顺路服务它、没人主责"。
            # 这类节点的第一剂药是**把已有卡收拢成主责交付**（改裁决 + 补缺口卡），
            # 未必要花检索配额；所以单独标出来，把建议篇数降到一半并写明替代动作。
            "consolidate_first": s["effective_primary"] == 0 and s["secondary"] >= 10,
            "proposed_papers": (base + extra + 1) // 2 if (s["effective_primary"] == 0 and s["secondary"] >= 10) else base + extra,
            "role_undetermined": s["role_undetermined"],
            "owner": s["owner"], "deliver": s["deliver"],
        })
    plan.sort(key=lambda p: (-p["proposed_papers"], -p["effective_primary"], p["node"]))
    return plan, sorted(s["node"] for s in supply if s["excluded_from_quota"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json-out", default="")
    ap.add_argument("--top", type=int, default=20)
    args = ap.parse_args()

    docs, err = load_inputs()
    if err:
        print(f"  ✗ {err}", file=sys.stderr)
        return 2

    supply = node_supply(docs)
    lex = lex_terms(docs)
    pb_rows, pb_by_pb = playbook_demand(docs, lex)
    dang = dangling_demand(docs, lex)
    plan, excluded = build_plan(supply, pb_rows, dang)

    # HR-5 自检：范围外节点一旦出现在配额表里就是硬违规，直接非零退出，
    # 不靠人事后看表发现（我第一版就因为把枚举值写错成 "out_of_scope" 而漏排了 3 个节点）。
    leak = [p["node"] for p in plan if p["node"] in excluded]
    if leak:
        print(f"  ✗ HR-5 违规：范围外节点仍进了配额表 {leak}", file=sys.stderr)
        return 1

    tiers = {}
    for s in supply:
        tiers[s["tier"]] = tiers.get(s["tier"], 0) + 1

    print("  A 供给侧（59 节点，实测）")
    for t in ("P0 硬缺口", "P1 薄", "P2 偏薄", "P3 已足"):
        print(f"    {t:9s} {tiers.get(t, 0):2d} 个节点")
    print(f"    按 HR-5 排除、不占配额（裁定 4）：{'、'.join(excluded) or '无'}"
          f"（{len(excluded)} 个）")
    print(f"    其中「有效 0 条」的节点：" +
          "、".join(f"{s['node']} {s['name']}" for s in supply
                    if s["effective_primary"] == 0 and not s["excluded_from_quota"]))
    print(f"\n  B 手册侧硬需求（实测 {len(pb_rows)} 条，已登记）")
    print("    " + "；".join(f"{pb} {n} 条" for pb, n in pb_by_pb.items()))
    print(f"\n  C 卡片侧声明未建（实测 {dang['total_kinds']} 种 / {dang['total_refs']} 次引用，"
          f"其中被引 ≥3 次的 {dang['refs_ge_3']} 种）")

    total = sum(p["proposed_papers"] for p in plan)
    print(f"\n  配额建议（A∪B∪C，共 {len(plan)} 个节点 / {total} 篇）")
    print(f"    {'节点':7s} {'档位':9s} {'有效':>4s} {'空壳':>4s} {'建议':>4s}  责任节点")
    for p in plan[:args.top]:
        flag = "未确认→兜底岗" if p["role_undetermined"] else "已确认"
        note = "  ← 主 0 / 辅 " + str(p["secondary"]) + "：先收拢已有卡，配额减半" if p["consolidate_first"] else ""
        print(f"    {p['node']:7s} {p['tier']:9s} {p['effective_primary']:4d} {p['stub_primary']:4d} "
              f"{p['proposed_papers']:4d}  {flag}{note}")
    if len(plan) > args.top:
        print(f"    …另有 {len(plan) - args.top} 个节点在表内（--top 调整）")
    print(f"\n    合计建议 {total} 篇；B 池每条点名缺口另需 1–2 篇（{len(pb_rows)} 条 → "
          f"{len(pb_rows)}–{2 * len(pb_rows)} 篇），两池有重叠时以 B 池归属为准")
    print("    ⚠ 归属列出的 candidate_nodes 只是词表线索，新卡仍须走阶段 2 逐条裁决 + [MAP-GOLD] 门禁")

    if args.json_out:
        out = {
            "artifact": "paper2skills.p4-quota",
            "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
            "sources": docs["_sources"],
            "method": "A 供给侧(实测有效主归属) + B 手册登记缺口 + C 悬空链接加权；三池不合并",
            "supply_tiers": tiers,
            "excluded_out_of_scope": excluded,
            "supply": supply,
            "playbook_demand": {"count": len(pb_rows), "by_playbook": pb_by_pb, "items": pb_rows},
            "dangling_demand": dang,
            "quota_plan": plan,
            "proposed_papers_total": total,
        }
        os.makedirs(os.path.dirname(os.path.abspath(args.json_out)), exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump(out, fh, ensure_ascii=False, indent=1)
        print(f"  ✓ 写出 {args.json_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
