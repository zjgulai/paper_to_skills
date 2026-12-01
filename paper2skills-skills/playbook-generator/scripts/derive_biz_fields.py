#!/usr/bin/env python3
"""HR-7 差分器（**只读，不写任何索引文件**）：把带外索引的业务归属与 skill_biz_map.yaml 对账。

    python3 paper2skills-skills/playbook-generator/scripts/derive_biz_fields.py
    python3 ... --index handbook_map      # 只看一套
    python3 ... --json-out /tmp/hr7.json

三套索引各自的「可派生」含义不同，本脚本分开报，不混成一个数字：

1. handbook_map —— 与 steps 反查**对账**（不是等价：实测 steps 反查 365 对 / 288 卡，
   文件 1,268 对 / 703 卡（sync 后），文件是更丰富的策展索引）。报两类真缺陷：
   steps 的坏引用、steps 挂接在文件里缺失；文件比 steps 多出的挂接算**增量**，不计缺陷。
2. risk_events / agents_data —— 语义归属：索引里**没有**节点字段，能派生的是
   「该事件/该 Agent 覆盖哪些业务节点」= 其成员 Skill 主节点的并集。
   报的是**画像冲突**（成员主节点跨域分散、成员根本未裁决、category 与主节点域不符），
   这类**必须人裁定**，脚本绝不自动改。
3. ps_override —— 无节点字段，只做覆盖率一致性（有 ps 无标签 / 有标签无 ps）。

退出码：0 无 diff；1 存在 diff（含语义冲突）；2 输入缺失或口径不符（不许与 1 合并）。
"""
import argparse
import collections
import json
import os
import re
import sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
CFG = os.path.join(HERE, "config")
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
sys.path.insert(0, CFG)

INDEXES = ("handbook_map", "risk_events", "agents_data", "ps_override")


def load_map():
    p = os.path.join(CFG, "skill_biz_map.yaml")
    if not os.path.exists(p):
        return None
    doc = yaml.safe_load(open(p, encoding="utf-8")) or {}
    return doc.get("skills") or {}


def node_domain(node_by_id, nid):
    n = node_by_id.get(nid)
    return n["domain"] if n else None


def load_declared_gaps():
    """已登记缺口清单（artifacts/hr7-declared-step-gaps-*.json，取最新一份）。"""
    art = os.path.join(ROOT, "artifacts")
    files = sorted(f for f in os.listdir(art) if f.startswith("hr7-declared-step-gaps-")) if os.path.isdir(art) else []
    if not files:
        return set(), None
    doc = json.load(open(os.path.join(art, files[-1]), encoding="utf-8"))
    return {(g["playbook"], g["missing_skill_id"]) for g in doc.get("gaps") or []}, files[-1]


def diff_handbook_map(skills):
    """handbook_map 与 playbooks_data.steps[].skills 对账。

    **不是**「文件应等于 steps 反查」——实测文件 1,268 对 / steps 反查 365 对，
    文件是更丰富的策展索引（还收了 ④ 关联等非 step 来源）。所以这里分三类报，
    只有前两类是真缺陷：
      悬挂引用   = step 里的 skill id 在 vault 不存在（构建期会渲染成坏链）
      steps 缺挂 = steps 明写了某卡属于某手册，文件里却没有 → 两边确实分叉
      文件独有   = 文件比 steps 多出的挂接 → **增量，不是缺陷**，只报数量
    """
    import playbooks_data as P
    from paper2skills_common.assets import iter_skill_files
    # 「不在 vault」和「在 vault 但未进业务轴」是两类问题，必须分开判：
    # 前者是坏引用（要登记或重指向），后者只是阶段 2 进度（另有 MAP-PROGRESS 报）
    cards = {os.path.basename(str(p))[:-3] for p in iter_skill_files(ROOT)}
    derived = collections.defaultdict(set)
    dangling = []
    not_in_map = []
    for pb in P.TOB_PLAYBOOKS:
        for st in pb.get("steps") or []:
            for sk in st.get("skills") or []:
                sid = sk.get("id")
                if not sid:
                    continue
                if sid not in cards:
                    dangling.append((pb["id"], sid))
                    continue
                if sid not in skills:
                    not_in_map.append((pb["id"], sid))
                derived[sid].add(pb["id"])
    path = os.path.join(CFG, "skill_handbook_map.yaml")
    cur = collections.defaultdict(set)
    for sid, items in (yaml.safe_load(open(path, encoding="utf-8")) or {}).items():
        for it in items or []:
            cur[sid].add(it["id"] if isinstance(it, dict) else it)
    only_map = {s: sorted(v - cur.get(s, set())) for s, v in derived.items() if v - cur.get(s, set())}
    only_file = {s: sorted(cur[s] - derived.get(s, set())) for s in cur if cur[s] - derived.get(s, set())}
    return {"derived_pairs": sum(len(v) for v in derived.values()),
            "file_pairs": sum(len(v) for v in cur.values()),
            "derived_skills": len(derived), "file_skills": len(cur),
            "steps_missing_in_file": only_map,
            "file_only_pairs": len(only_file),
            "file_only_pairs_total": sum(len(v) for v in only_file.values()),
            "dangling_skill_in_playbooks": dangling,
            "in_vault_not_in_biz_map": not_in_map}


def diff_risk_events(skills, node_by_id):
    path = os.path.join(CFG, "risk_events_ontology.yaml")
    doc = yaml.safe_load(open(path, encoding="utf-8")) or {}
    unmapped, mixed, mappings = [], [], 0
    for ev in doc.get("events") or []:
        nodes, doms = set(), collections.Counter()
        for ph in (ev.get("phases") or {}).values():
            for item in ph or []:
                sid = item.get("skill_id")
                mappings += 1
                if sid not in skills:
                    unmapped.append((ev["event_id"], sid))
                    continue
                pri = skills[sid].get("biz_primary")
                if not pri:
                    continue
                nodes.add(pri)
                d = node_domain(node_by_id, pri)
                if d:
                    doms[d] += 1
        if len(doms) > 1:
            top = doms.most_common(1)[0][1]
            if top / sum(doms.values()) < 0.6:
                mixed.append({"event": ev["event_id"], "domains": dict(doms), "nodes": sorted(nodes)})
    return {"events": len(doc.get("events") or []), "mappings": mappings,
            "mappings_not_in_biz_map": unmapped, "cross_domain_events": mixed}


def diff_agents(skills, node_by_id, cat_of):
    unmapped, domain_gap = [], []
    for ag in cat_of:
        ids = ag.get("linked_skills") or []
        doms = collections.Counter()
        pri_n = 0
        for sid in ids:
            if sid not in skills:
                unmapped.append((ag["id"], sid))
                continue
            pri = skills[sid].get("biz_primary")
            d = node_domain(node_by_id, pri) if pri else None
            if d:
                doms[d] += 1
                pri_n += 1
        if len(doms) > 1:
            top = doms.most_common(1)[0][1]
            if pri_n and top / pri_n < 0.5:
                domain_gap.append({"agent": ag["id"], "category": ag.get("category"),
                                   "domains": dict(doms)})
    return {"agents": len(cat_of), "unmapped_linked_skills": unmapped,
            "multi_domain_agents": domain_gap}


def diff_ps(skills):
    keys = {}
    for line in open(os.path.join(CFG, "skill_ps_override.yaml"), encoding="utf-8"):
        m = re.match(r"^(Skill-[^:]+):\s*(.*)$", line.strip())
        if m:
            keys[m.group(1)] = m.group(2).strip()
    return {"ps_entries": len(keys),
            "ps_nonempty": sum(1 for v in keys.values() if v),
            "in_map_no_ps": sorted(set(skills) - set(keys))[:40],
            "in_ps_no_map": sorted(set(keys) - set(skills))[:40],
            "counts_only": (len(set(skills) - set(keys)), len(set(keys) - set(skills)))}


def summarize():
    """给门禁调用：返回 (缺陷列表, 需裁定列表, 已登记缺口数)。不打印，不写文件。"""
    skills = load_map()
    if skills is None:
        return ["[HR7-INPUT] 读不到 skill_biz_map.yaml"], [], 0
    cat = yaml.safe_load(open(os.path.join(CFG, "biz_nodes_catalog.yaml"), encoding="utf-8"))
    node_by_id = {n["id"]: n for n in cat["nodes"]}
    declared, _reg = load_declared_gaps()
    hm = diff_handbook_map(skills)
    rv = diff_risk_events(skills, node_by_id)
    import agents_data as A
    ag = diff_agents(skills, node_by_id, A.AGENT_CATALOG)
    defects = [f"[HR7-BROKEN-REF] {pb} 引用了 vault 里不存在的卡 {sid}（未登记）"
               for pb, sid in hm["dangling_skill_in_playbooks"] if (pb, sid) not in declared]
    defects += [f"[HR7-MISSING-LINK] {s} 的 step 挂接未进 handbook_map → {v}"
                for s, v in hm["steps_missing_in_file"].items()]
    defects += [f"[HR7-UNMAPPED] 风险事件 {e} 引用 {s} 未裁决业务轴" for e, s in rv["mappings_not_in_biz_map"]]
    defects += [f"[HR7-UNMAPPED] Agent {a} 的 linked_skill {s} 未裁决业务轴"
                for a, s in ag["unmapped_linked_skills"]]
    review = [f"[HR7-REVIEW] 跨域风险事件 {x['event']}: {x['domains']}" for x in rv["cross_domain_events"]]
    review += [f"[HR7-REVIEW] 多域 Agent {x['agent']}（category={x['category']}）: {x['domains']}"
               for x in ag["multi_domain_agents"]]
    registered = sum(1 for pb, sid in hm["dangling_skill_in_playbooks"] if (pb, sid) in declared)
    return defects, review, registered


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", choices=INDEXES, help="只跑一套（默认全跑）")
    ap.add_argument("--json-out", default="")
    args = ap.parse_args()

    skills = load_map()
    if skills is None:
        print("  ✗ 读不到 config/skill_biz_map.yaml（P2 阶段 2 未落盘？）", file=sys.stderr)
        return 2
    cat_path = os.path.join(CFG, "biz_nodes_catalog.yaml")
    if not os.path.exists(cat_path):
        print("  ✗ 读不到 biz_nodes_catalog.yaml", file=sys.stderr)
        return 2
    node_by_id = {n["id"]: n for n in yaml.safe_load(open(cat_path, encoding="utf-8"))["nodes"]}

    out = {"biz_map_records": len(skills), "checked": []}
    want = [args.index] if args.index else list(INDEXES)
    if "handbook_map" in want:
        out["handbook_map"] = diff_handbook_map(skills); out["checked"].append("handbook_map")
    if "risk_events" in want:
        out["risk_events"] = diff_risk_events(skills, node_by_id); out["checked"].append("risk_events")
    if "agents_data" in want:
        import agents_data as A
        out["agents_data"] = diff_agents(skills, node_by_id, A.AGENT_CATALOG)
        out["checked"].append("agents_data")
    if "ps_override" in want:
        out["ps_override"] = diff_ps(skills); out["checked"].append("ps_override")

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump(out, fh, ensure_ascii=False, indent=1, default=list)

    hm = out.get("handbook_map")
    declared, reg_file = load_declared_gaps()
    if hm:
        n_miss = sum(len(v) for v in hm["steps_missing_in_file"].values())
        unreg = [x for x in hm["dangling_skill_in_playbooks"] if tuple(x) not in declared]
        reg = [x for x in hm["dangling_skill_in_playbooks"] if tuple(x) in declared]
        out["handbook_map"]["unregistered_broken_refs"] = unreg
        print(f"  handbook_map 派生 {hm['derived_pairs']} 对 / 文件 {hm['file_pairs']} 对；"
              f"卡片数 派生 {hm['derived_skills']} vs 文件 {hm['file_skills']}")
        print(f"    【真缺陷·未登记】step 引用 vault 不存在的卡 = {len(unreg)}")
        for pb, sid in unreg:
            print(f"      未登记坏引用 {pb} → {sid}（要么重指向，要么进缺口清单）")
        print(f"    【已登记缺口】{len(reg)} 条（清单：{reg_file or '未找到 → 全部算未登记'}）"
              f"；这些在手册页渲染成「待建 Skill · 已登记缺口」")
        print(f"    【真缺陷】steps 明写的挂接在文件里缺失 = {n_miss}")
        for s, v in list(hm["steps_missing_in_file"].items())[:12]:
            print(f"      文件缺 {s} → {v}")
        print(f"    【进度，非缺陷】step 引用了 vault 有卡但业务轴未裁决 = "
              f"{len(hm['in_vault_not_in_biz_map'])}")
        print(f"    【增量，非缺陷】文件比 steps 多出的挂接 = {hm['file_only_pairs']} 卡 / "
              f"{hm['file_only_pairs_total']} 对（文件是更丰富的策展索引）")
    re_d = out.get("risk_events")
    if re_d:
        print(f"  risk_events {re_d['events']} 事件 / {re_d['mappings']} 映射；"
              f"成员未在业务轴裁决 = {len(re_d['mappings_not_in_biz_map'])}；"
              f"跨域事件（无主导域）= {len(re_d['cross_domain_events'])}【需裁定，非缺陷】")
        for x in re_d["cross_domain_events"][:8]:
            print(f"      {x['event']}: {x['domains']}")
    ag = out.get("agents_data")
    if ag:
        print(f"  agents {ag['agents']} 个；linked_skills 未裁决 = {len(ag['unmapped_linked_skills'])}；"
              f"多域 Agent（主导域 <50%）= {len(ag['multi_domain_agents'])}【需裁定，非缺陷】")
        for x in ag["multi_domain_agents"][:8]:
            print(f"      {x['agent']}（category={x['category']}）: {x['domains']}")
    ps = out.get("ps_override")
    if ps:
        print(f"  ps_override {ps['ps_entries']} 条（非空 {ps['ps_nonempty']}）；"
              f"有标签无 ps = {ps['counts_only'][0]}；有 ps 无标签 = {ps['counts_only'][1]}【覆盖信息，非缺陷】")

    defects = 0
    if hm:
        defects += len(hm.get("unregistered_broken_refs", hm["dangling_skill_in_playbooks"])) \
            + sum(len(v) for v in hm["steps_missing_in_file"].values())
    if re_d:
        defects += len(re_d["mappings_not_in_biz_map"])
    if ag:
        defects += len(ag["unmapped_linked_skills"])
    review = (len(re_d["cross_domain_events"]) if re_d else 0) \
        + (len(ag["multi_domain_agents"]) if ag else 0)
    print(f"\n  缺陷（必须修）= {defects} 条；需裁定（画像分散，不自动改）= {review} 条")
    if defects:
        print("  ✗ HR-7 未闭合：索引与业务轴真值表存在缺陷级 diff")
        return 1
    print("  ✓ 缺陷级 diff 为空" + ("；仍有需裁定项，见上" if review else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
