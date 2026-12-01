#!/usr/bin/env python3
"""P0 存量基线冻结：从文件实测 vault / config / builders 的真实数量。

不引用 AGENTS.md 里的任何数字（该文档历史上多次滞后于实际内容）。

    python3 paper2skills-skills/playbook-generator/scripts/build_taxonomy_baseline.py
    python3 ... --out artifacts/taxonomy-baseline-2026-10-01.json

退出码 0 = 生成成功；输出内容与已提交基线不一致时打印 DIFF 提示（供回归对比）。
"""
import argparse
import datetime as dt
import glob
import importlib.util
import json
import os
import re
import sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
VAULT = os.path.join(ROOT, "paper2skills-vault")
CFG = os.path.join(ROOT, "paper2skills-skills", "playbook-generator", "scripts", "config")
DATE = dt.date.today().isoformat()

sys.path.insert(0, HERE)
import card_integrity


def p(*parts):
    return os.path.join(ROOT, *parts)


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def norm(x):
    return x.replace("Skill-", "").lower().replace("_", "-")


def skill_ids_in(path, recursive=False):
    if recursive:
        return sorted(os.path.basename(f)[:-3]
                      for root, _, fs in os.walk(path)
                      if (root == path or recursive) and root != path
                      for f in fs if f.startswith("Skill-") and f.endswith(".md"))
    return sorted(f[:-3] for f in os.listdir(path)
                  if f.startswith("Skill-") and f.endswith(".md"))


def domain_rows():
    rows = []
    for d in sorted(os.listdir(VAULT)):
        path = os.path.join(VAULT, d)
        if not os.path.isdir(path) or not re.match(r"^\d", d):
            continue
        top = skill_ids_in(path)
        nested = skill_ids_in(path, recursive=True)
        if not top and not nested:
            continue
        rows.append({"dir": d, "skills_top": len(top),
                     "skills_legacy_nested": len(nested), "ids_nested": nested})
    return rows


def risk_phase_entries(ev):
    out = []
    for e in ev:
        for v in (e.get("phases") or {}).values():
            if isinstance(v, list):
                out.extend(v)
    return out


def build():
    rows = domain_rows()
    cards = {os.path.basename(f)[:-3]
             for f in glob.glob(os.path.join(VAULT, "*", "Skill-*.md"))}

    ps_ids = re.findall(r"^(Skill-[^:]+):",
                        open(os.path.join(CFG, "skill_ps_override.yaml"), encoding="utf-8").read(),
                        re.M)
    hm = yaml.safe_load(open(os.path.join(CFG, "skill_handbook_map.yaml"), encoding="utf-8"))
    ro = yaml.safe_load(open(os.path.join(CFG, "risk_events_ontology.yaml"), encoding="utf-8"))
    ev = ro.get("risk_events") or ro.get("events")
    mapped = {s.get("skill_id") for s in risk_phase_entries(ev) if isinstance(s, dict)}

    wf = [yaml.safe_load(open(f, encoding="utf-8"))
          for f in sorted(glob.glob(p("paper2skills-skills", "paper-workflow", "definitions", "*.yaml")))]

    agents = load_module(os.path.join(CFG, "agents_data.py"), "agents_data").AGENT_CATALOG
    playbooks = load_module(os.path.join(CFG, "playbooks_data.py"), "playbooks_data").TOB_PLAYBOOKS
    solutions = load_module(p("paper2skills-skills", "playbook-generator", "scripts",
                              "builders", "solutions_data.py"), "solutions_data").SOLUTIONS_CATALOG

    gd = json.load(open(p("playbook", "assets", "graph-data.json"), encoding="utf-8"))
    br = json.load(open(p("playbook", "build-report.json"), encoding="utf-8"))
    nodes = {n["id"] for n in gd["nodes"]}
    gn = {norm(x) for x in nodes}

    return {
        "artifact": "taxonomy-baseline",
        "date": DATE,
        "purpose": "P0 冻结存量基线，供 59 业务节点重分类前后对比",
        "method": "脚本实测 vault / config / builders，不引用 AGENTS.md 数字",
        "regenerate": "python3 paper2skills-skills/playbook-generator/scripts/build_taxonomy_baseline.py",
        "vault": {
            "skill_files_top_level": sum(r["skills_top"] for r in rows),
            "skill_files_legacy_nested": sum(r["skills_legacy_nested"] for r in rows),
            "unique_cards": len(cards),
            "skill_bearing_domains": len(rows),
            "domains": {r["dir"]: r["skills_top"] for r in rows},
            "legacy_nested_by_domain": {r["dir"]: r["skills_legacy_nested"]
                                        for r in rows if r["skills_legacy_nested"]},
        },
        "indices": {
            "ps_override_entries": len(ps_ids),
            "ps_override_unique": len(set(ps_ids)),
            "handbook_map_skills": len([k for k in hm if not str(k).startswith("_")
                                        and isinstance(hm[k], (list, dict)) or str(k).startswith("Skill-")]),
            "risk_events": len(ev),
            "risk_mappings": len(risk_phase_entries(ev)),
            "risk_distinct_skills": len(mapped),
            "risk_dangling_skill_ids": sorted(x for x in mapped if x and x not in cards),
            "agent_catalog": len(agents),
            "agent_linked_skill_refs": sum(len(a.get("linked_skills", [])) for a in agents),
            "agent_linked_skills_distinct": len({s for a in agents for s in a.get("linked_skills", [])}),
            "agent_linked_skills_unresolved": sorted(
                {s for a in agents for s in a.get("linked_skills", [])} - cards),
            "playbooks_defined": len(playbooks),
            "workflow_defs": len([w for w in wf if isinstance(w, dict) and w.get("id")]),
            "solutions_catalog": len(solutions),
        },
        "graph": {
            "nodes": len(nodes),
            "edges": len(gd.get("links", gd.get("edges", []))),
            "build_report_generated_at": br.get("generated_at"),
            "build_report": br,
            "cards_not_in_graph": sorted(c for c in cards if norm(c) not in gn),
            "graph_nodes_without_card": sorted(x for x in nodes if norm(x)
                                               not in {norm(c) for c in cards}),
        },
        "integrity": card_integrity.summary(card_integrity.scan(VAULT)),
        "taxonomy_p1": {
            "schema": "config/skill_biz_map.schema.yaml",
            "node_catalog": "config/biz_nodes_catalog.yaml",
            "lexicon": "config/biz_node_lexicon.yaml",
            "gold_labels": "config/taxonomy_gold_labels.yaml",
            "gate": "scripts/validate_taxonomy_assets.py",
        },
        "legacy_dupes": [{"dir": r["dir"], "count": r["skills_legacy_nested"], "ids": r["ids_nested"]}
                         for r in rows if r["skills_legacy_nested"]],
        "domains_detail": rows,
    }


def main():
    global DATE
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default=DATE, help="基线快照日期；默认取当天，避免改写历史冻结快照")
    ap.add_argument("--force", action="store_true", help="允许改写日期不一致的既有基线文件")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    DATE = args.date
    if args.out is None:
        args.out = os.path.join(ROOT, "artifacts", f"taxonomy-baseline-{DATE}.json")

    data = build()
    data["date"] = DATE
    txt = json.dumps(data, ensure_ascii=False, indent=1)

    old = None
    if os.path.exists(args.out):
        old = open(args.out, encoding="utf-8").read()
        if old == txt:
            print(f"  ✓ 与现有基线字节一致（可复现），未改写 {os.path.relpath(args.out, ROOT)}")
            return 0
        if not args.force:
            print(f"  ✗ {os.path.relpath(args.out, ROOT)} 已存在且内容不同。基线是冻结参照，"
                  f"默认不改写；要更新请加 --force，或 --out 写到新日期文件", file=sys.stderr)
            return 1

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        fh.write(txt)

    v, i, g = data["vault"], data["indices"], data["graph"]
    print(f"  cards {v['unique_cards']} (顶层 {v['skill_files_top_level']} "
          f"+ 同 ID 版本分叉 {v['skill_files_legacy_nested']}) / {v['skill_bearing_domains']} 方法域")
    print(f"  graph nodes {g['nodes']} edges {g['edges']} (build {g['build_report_generated_at']})")
    print(f"  未发布卡片: {g['cards_not_in_graph'] or '无'}")
    print(f"  ps {i['ps_override_entries']} / risk {i['risk_events']}事件 {i['risk_mappings']}映射 "
          f"{i['risk_distinct_skills']}去重 / 悬挂 {len(i['risk_dangling_skill_ids'])}")
    integ = data["integrity"]
    print(f"  完整性: 有效 {integ['cards_effective']} / 空壳 {integ['stub_prod_sync']} "
          f"({integ['stub_rate']:.1%}) / 偏薄 {integ['cards_thin']}  ← 覆盖率分母用有效数")
    print(f"  playbooks {i['playbooks_defined']} workflows {i['workflow_defs']} "
          f"solutions {i['solutions_catalog']} agents {i['agent_catalog']}")
    if i["risk_dangling_skill_ids"]:
        for x in i["risk_dangling_skill_ids"]:
            print("    DANGLING", x)
    print(f"\n  wrote {os.path.relpath(args.out, ROOT)}")
    if old is not None and old != txt:
        print("  NOTE 基线内容与上次提交不一致（数量漂移），请核对后决定是否更新引用文档")
    return 0


if __name__ == "__main__":
    sys.exit(main())
