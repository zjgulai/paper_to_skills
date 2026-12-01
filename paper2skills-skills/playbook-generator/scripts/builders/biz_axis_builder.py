#!/usr/bin/env python3
"""P3 业务轴投影（**只从 config/skill_biz_map.yaml + biz_nodes_catalog.yaml 派生，不新建真值源**）。

三个函数是纯函数：给定已加载的轴数据产出 HTML 字符串，由 build_playbook.py 负责写盘。

口径纪律（这几条决定了投影是不是在骗人）：
1. 覆盖率分母用**有效卡片**（`card_integrity != stub_prod_sync`）；空壳单独计数并显式标注，
   否则 HR-8 刚扣除的分母又在页面上被算回"已覆盖"。
2. **车道可见**：cvs / cross_cutting 的条目没有业务主节点，若只按节点列目录就会让它们整体隐身，
   所以总览页必须单独列出，而不是折成"未分类"。
3. **未裁决要出声**：地图里没有的卡（prod-sync 空壳且给不出原文引用）在总览页列数量与原因，
   不静默省略。
4. 节点页的岗位/交付/范围/责任节点**逐字来自 catalog 与 schema**，本模块不补写任何字段；
   `role_node=UNMAPPED` 显示为"无已确认责任节点 + fallback 岗"，不自造第 21 个身份。
5. 数字一律由 `load_biz_axis()` 从数据算出，页面与门禁引用同一份计算结果（防手抄）。
"""
from __future__ import annotations

import collections
import html
import os
from typing import Any, Callable, Dict, List, Optional

LANE_LABEL = {
    "bvs": "直接服务业务经营结果",
    "cvs": "能力供给（岗位产品化、数据产品、平台治理）",
    "cross_cutting": "方法基础件（多节点复用，无单一归属）",
}
LANE_ORDER = ("bvs", "cvs", "cross_cutting")
INTEGRITY_LABEL = {
    "ok": "",
    "thin": "待扩充",
    "stub_prod_sync": "框架待补全",
}


def load_biz_axis(cfg_dir: str) -> Optional[Dict[str, Any]]:
    """读三份 P1 资产 + 真值表，产出渲染所需的派生索引。缺文件返回 None（调用方须跳过投影而不是崩）。"""
    import yaml

    def _load(name: str):
        p = os.path.join(cfg_dir, name)
        if not os.path.exists(p):
            return None
        with open(p, encoding="utf-8") as fh:
            return yaml.safe_load(fh) or {}

    cmap, cat, schema = _load("skill_biz_map.yaml"), _load("biz_nodes_catalog.yaml"), _load("skill_biz_map.schema.yaml")
    if not (cmap and cat and schema):
        return None
    skills: Dict[str, dict] = cmap.get("skills") or {}
    nodes: List[dict] = cat.get("nodes") or []
    node_by_id = {n["id"]: n for n in nodes}

    primary: Dict[str, List[str]] = collections.defaultdict(list)
    secondary: Dict[str, List[str]] = collections.defaultdict(list)
    lanes: Dict[str, List[str]] = collections.defaultdict(list)
    vs_on_node: Dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    chains_on_node: Dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    for sid, rec in skills.items():
        lane = rec.get("lane") or "bvs"
        lanes[lane].append(sid)
        pri = rec.get("biz_primary")
        for vs in rec.get("value_stream") or []:
            if vs:
                if pri:
                    vs_on_node[pri][vs] += 1
                elif lane != "bvs":
                    vs_on_node["__lane__" + lane][vs] += 1
        gate = rec.get("chain_gate")
        if gate:
            if pri:
                chains_on_node[pri][str(gate)] += 1
            elif lane != "bvs":
                chains_on_node["__lane__" + lane][str(gate)] += 1
        if pri and pri in node_by_id:
            primary[pri].append(sid)
        for sec in rec.get("biz_secondary") or []:
            if sec in node_by_id and sec != pri:
                secondary[sec].append(sid)

    def is_stub(sid: str) -> bool:
        return (skills.get(sid) or {}).get("card_integrity") == "stub_prod_sync"

    low_conf = sorted(sid for sid, rec in skills.items() if float(rec.get("confidence") or 1.0) < 0.6)
    stub_in_map = sorted(sid for sid in skills if is_stub(sid))
    role_names = {k: v for k, v in (schema.get("role_nodes_confirmed") or {}).items()}
    clusters_by_node: Dict[str, dict] = {}
    for cl in ((schema.get("role_gaps") or {}).get("clusters") or []):
        for nid in cl.get("nodes") or []:
            clusters_by_node[nid] = cl

    by_role: Dict[str, List[str]] = collections.defaultdict(list)
    by_agt: Dict[str, Dict[str, List[str]]] = collections.defaultdict(lambda: {"lead": [], "contrib": []})
    for n in nodes:
        if n.get("role_node"):
            by_role[n["role_node"]].append(n["id"])
        if n.get("lead_agt"):
            by_agt[n["lead_agt"]]["lead"].append(n["id"])
        for a in n.get("contrib_agt") or []:
            by_agt[a]["contrib"].append(n["id"])

    by_stream: Dict[str, Dict[str, Any]] = {}
    by_chain: Dict[str, Dict[str, Any]] = {}
    for sid, rec in skills.items():
        pri = rec.get("biz_primary")
        for vs in rec.get("value_stream") or []:
            if not vs:
                continue
            d = by_stream.setdefault(vs, {"records": [], "nodes": collections.Counter()})
            d["records"].append(sid)
            if pri:
                d["nodes"][pri] += 1
        gate = str(rec.get("chain_gate") or "")
        if gate:
            jid = gate.split("/")[0]
            d = by_chain.setdefault(jid, {"records": [], "nodes": collections.Counter(), "gates": collections.Counter()})
            d["records"].append(sid)
            d["gates"][gate] += 1
            if pri:
                d["nodes"][pri] += 1

    return {
        "skills": skills,
        "nodes": nodes,
        "node_by_id": node_by_id,
        "domains": cat.get("domains") or [],
        "primary": {n["id"]: sorted(primary.get(n["id"], [])) for n in nodes},
        "secondary": {n["id"]: sorted(secondary.get(n["id"], [])) for n in nodes},
        "lanes": {k: sorted(v) for k, v in lanes.items()},
        "vs_on_node": vs_on_node,
        "chains_on_node": chains_on_node,
        "value_streams": schema.get("value_streams") or {},
        "chains": schema.get("chains") or {},
        "referenced_undefined": cat.get("referenced_undefined") or [],
        "role_names": role_names,
        "role_gaps": schema.get("role_gaps") or {},
        "clusters_by_node": clusters_by_node,
        "by_role": {k: sorted(v) for k, v in by_role.items()},
        "by_agt": {k: {"lead": sorted(v["lead"]), "contrib": sorted(v["contrib"])} for k, v in by_agt.items()},
        "by_stream": {k: {"records": sorted(v["records"]), "nodes": v["nodes"]} for k, v in by_stream.items()},
        "by_chain": {k: {"records": sorted(v["records"]), "nodes": v["nodes"], "gates": v["gates"]}
                     for k, v in by_chain.items()},
        "low_conf": low_conf,
        "stub_in_map": stub_in_map,
        "counts": {
            "adjudicated": len(skills),
            "cards_effective": len(skills) - len(stub_in_map),
            "stubs_in_map": len(stub_in_map),
            "by_lane": {k: len(v) for k, v in lanes.items()},
            "nodes_total": len(nodes),
            "nodes_with_primary": sum(1 for n in nodes if primary.get(n["id"])),
            "nodes_empty": sorted(n["id"] for n in nodes if not primary.get(n["id"])),
            "role_unmapped": len((schema.get("role_gaps") or {}).get("unmapped_nodes") or []),
            "low_conf": len(low_conf),
            "roles_confirmed": len([k for k in role_names if by_role.get(k)]),
            "agts_referenced": len(by_agt),
            "stream_records_total": sum(len(v["records"]) for v in by_stream.values()),
            "chain_records_total": sum(len(v["records"]) for v in by_chain.values()),
            "streams_total": len(schema.get("value_streams") or {}),
            "chains_total": len(schema.get("chains") or {}),
        },
    }


def nodes_for_skills(axis: dict, ids: List[str]) -> List[tuple]:
    """一组 Skill 落在哪些业务节点上（诊断事件 / Agent 的节点绑定都用它，口径唯一）。"""
    cnt: collections.Counter = collections.Counter()
    for sid in ids:
        pri = (axis["skills"].get(sid) or {}).get("biz_primary")
        if pri:
            cnt[pri] += 1
    return [(nid, n, (axis["node_by_id"].get(nid) or {}).get("name", ""))
            for nid, n in cnt.most_common()]


def _chip(sid: str, title: str, href: Optional[str], cls: str = "bz-chip") -> str:
    label = html.escape(title or sid)
    if href:
        return f'<a class="{cls}" href="{href}">{label}</a>'
    return f'<span class="{cls} bz-chip-missing" title="卡片尚未发布">{label}</span>'


def _integrity_mark(rec: dict) -> str:
    marks = []
    stub = INTEGRITY_LABEL.get(rec.get("card_integrity") or "ok")
    if stub:
        marks.append(html.escape(stub))
    if float(rec.get("confidence") or 1.0) < 0.6:
        marks.append("置信度待复核")
    return f"<i class='bz-mini'>{' · '.join(marks)}</i>" if marks else ""


def _lane_chips(ids: List[str], axis: dict, skill_title: Callable[[str], str],
                skill_href: Callable[[str], Optional[str]], limit: int = 18) -> str:
    parts = []
    for sid in ids:
        rec = axis["skills"].get(sid) or {}
        parts.append(_chip(sid, skill_title(sid), skill_href(sid)) + _integrity_mark(rec))
    if len(parts) <= limit:
        return "".join(parts)
    head = "".join(parts[:limit])
    tail = "".join(parts[limit:])
    return (
        f"{head}<details style='width:100%;margin-top:6px'>"
        f"<summary style='cursor:pointer;font-size:12.5px;font-weight:600;color:var(--accent-dark)'>"
        f"展开其余 {len(parts) - limit} 项 Skill</summary>"
        f"<div class='bz-chips' style='margin-top:8px'>{tail}</div></details>"
    )


def _vs_names(codes, vs_catalog: dict) -> str:
    out = []
    for c in codes:
        v = vs_catalog.get(c) or {}
        out.append(f"<span class='bz-vs'>{html.escape(c)} {html.escape(str(v.get('name', '')))}</span>")
    return "".join(out)


def render_biz_index_page(axis: dict, skill_title: Callable[[str], str],
                          skill_href: Callable[[str], Optional[str]],
                          unadjudicated: List[str], nav: str = "",
                          evidence_html: str = "") -> str:
    c = axis["counts"]
    dom_name = {d["id"]: d["name"] for d in axis["domains"]}
    dom_q = {d["id"]: d.get("question", "") for d in axis["domains"]}

    groups = []
    for d in axis["domains"]:
        did = d["id"]
        cards = []
        for n in [x for x in axis["nodes"] if x["domain"] == did]:
            nid = n["id"]
            npri, nsec = len(axis["primary"][nid]), len(axis["secondary"][nid])
            stubs = sum(1 for s in axis["primary"][nid]
                        if (axis["skills"].get(s) or {}).get("card_integrity") == "stub_prod_sync")
            role = n.get("role_node") or ""
            if role == "UNMAPPED" or role not in axis["role_names"]:
                cl = axis["clusters_by_node"].get(nid) or {}
                fb = "、".join(cl.get("fallback") or []) or "AGT 兜底未登记"
                role_html = f"<span class='bz-role bz-role-gap'>责任节点未确认 → 兜底 {html.escape(fb)}</span>"
            else:
                role_html = f"<span class='bz-role'>C 责任节点 {html.escape(role)} {html.escape(axis['role_names'][role].get('name',''))}</span>"
            badge = ""
            if n.get("scope_status") == "out_of_scope":
                badge = "<span class='bz-state bz-state-scope'>检索范围外</span>"
            elif npri == 0:
                badge = "<span class='bz-state bz-state-gap'>待补齐主 Skill</span>"
            elif stubs:
                badge = f"<span class='bz-state bz-state-thin'>含待补全 {stubs} 项</span>"
            cards.append(
                f"<a class='bz-node-card' href='{nav}business/{html.escape(nid)}.html'>"
                f"<span class='bz-node-id'>{html.escape(nid)}</span>"
                f"<span class='bz-node-name'>{html.escape(n['name'])}</span>"
                f"<span class='bz-node-nums'><b>{npri}</b> 主 · {nsec} 辅</span>"
                f"{role_html}{badge}"
                f"<span class='bz-node-q'>{html.escape(n.get('question') or '')}</span>"
                f"</a>"
            )
        groups.append(
            f"<section class='bz-domain-group'>"
            f"<h2>{html.escape(did)} · {html.escape(dom_name.get(did, did))}"
            f"<span class='bz-domain-count'>{len(cards)} 节点</span></h2>"
            f"<p class='page-lead'>{html.escape(dom_q.get(did, ''))}</p>"
            f"<div class='bz-grid'>{''.join(cards)}</div></section>"
        )

    def lane_block(lane: str, intro: str) -> str:
        ids = axis["lanes"].get(lane) or []
        if not ids:
            return ""
        return (f"<section class='bz-lane-block'><h2>{html.escape(lane.upper())}"
                f"<span class='bz-domain-count'>{len(ids)} 条</span></h2>"
                f"<p class='page-lead'>{html.escape(intro)}</p>"
                f"<div class='bz-chips'>{_lane_chips(ids, axis, skill_title, skill_href)}</div></section>")

    lanes_html = (
        lane_block("cvs", LANE_LABEL["cvs"]
                   + "——这些条目没有业务主节点是设计如此，不是漏标；它们服务岗位产品化、数据产品与平台治理。")
        + lane_block("cross_cutting", LANE_LABEL["cross_cutting"]
                     + "——被多个节点复用的方法底座，硬塞进某一个业务节点会制造假归属。")
    )

    unadj_html = ""
    if unadjudicated:
        unadj_html = (
            f"<section class='bz-lane-block'><h2>待归属校准<span class='bz-domain-count'>{len(unadjudicated)} 项</span></h2>"
            f"<p class='page-lead'>以下条目正在补充可验证的业务原文锚点，完成校准后将并入对应业务节点。</p>"
            f"<div class='bz-chips'>{_lane_chips(unadjudicated, axis, skill_title, skill_href)}</div>"
            f"</section>"
        )

    empty_nodes = "、".join(c["nodes_empty"]) or "无"
    stat = (
        f"<div class='bz-stats'>"
        f"<div><b>{c['adjudicated']}</b><span>已登记记录</span></div>"
        f"<div><b>{c['cards_effective']}</b><span>已就绪卡片</span></div>"
        f"<div><b>{c['stubs_in_map']}</b><span>框架待补全</span></div>"
        f"<div><b>{c['by_lane'].get('bvs', 0)}</b><span>业务价值流 (BVS)</span></div>"
        f"<div><b>{c['by_lane'].get('cvs', 0)}</b><span>能力供给 (CVS)</span></div>"
        f"<div><b>{c['by_lane'].get('cross_cutting', 0)}</b><span>通用方法底座</span></div>"
        f"<div><b>{c['nodes_with_primary']}/{c['nodes_total']}</b><span>已覆盖节点</span></div>"
        f"<div><b>{c['low_conf']}</b><span>待人工复核</span></div>"
        f"</div>"
    )

    body = (
        "<div class='breadcrumbs'><a href='" + nav + "index.html'>总览</a> / 业务价值网络</div>"
        "<h1>业务轴总览</h1>"
        f"<p class='page-lead'>按业务价值网络组织全部 Skill 资产：7 大业务域 × {c['nodes_total']} 个业务节点，"
        "与 25 个技术方法域互为双轴索引。</p>"
        + stat
        + evidence_html
        + "<div class='bz-note-strip'>本页数据由 <code>config/skill_biz_map.yaml</code> 实时派生（按实际交付物归属）；"
          f"待补齐主 Skill 的节点：{html.escape(empty_nodes)}。</div>"
        + "".join(groups)
        + lanes_html
        + unadj_html
    )
    return body


def render_biz_node_page(node: dict, axis: dict, skill_card: Callable[[str], str],
                         skill_title: Callable[[str], str],
                         skill_href: Callable[[str], Optional[str]], nav: str = "../",
                         evidence_html: str = "") -> str:
    nid = node["id"]
    pri = axis["primary"][nid]
    sec = axis["secondary"][nid]
    stubs = sum(1 for s in pri if (axis["skills"].get(s) or {}).get("card_integrity") == "stub_prod_sync")
    eff = len(pri) - stubs
    dom = next((d for d in axis["domains"] if d["id"] == node["domain"]), {})
    role = node.get("role_node") or "UNMAPPED"
    cl = axis["clusters_by_node"].get(nid) or {}

    if role in axis["role_names"]:
        rv = axis["role_names"][role]
        role_html = (f"<div class='bz-kv'><span class='bz-kv-k'>专业责任节点</span>"
                     f"<span class='bz-kv-v'><b>{html.escape(role)}</b> {html.escape(rv.get('name',''))}"
                     f"<i>交付：{html.escape(str(rv.get('deliver','')))} </i></span></div>")
    else:
        role_html = (f"<div class='bz-kv'><span class='bz-kv-k'>专业责任节点</span>"
                     f"<span class='bz-kv-v bz-warn'>尚无已确认责任节点"
                     f"（兜底岗 {html.escape('、'.join(cl.get('fallback') or []) or '未登记')}）"
                     f"<i>{html.escape(str(cl.get('note', '')))}</i></span></div>")

    kvs = [
        ("业务域", f"{html.escape(node['domain'])} {html.escape(dom.get('name',''))}"),
        ("负责角色", html.escape(node.get("owner") or "—")),
        ("核心交付", html.escape(node.get("deliver") or "—")),
        ("要回答的问题", html.escape(node.get("question") or "—")),
        ("范围", html.escape(node.get("scope") or "—")),
        ("主导岗 / 参与岗", html.escape(f"{node.get('lead_agt') or '—'} / "
                                        f"{'、'.join(node.get('contrib_agt') or []) or '—'}")),
    ]
    kv_html = "".join(f"<div class='bz-kv'><span class='bz-kv-k'>{k}</span><span class='bz-kv-v'>{v}</span></div>"
                      for k, v in kvs)

    scope_bits = []
    if node.get("scope_status") and node["scope_status"] != "in_scope":
        scope_bits.append(f"scope_status=<code>{html.escape(node['scope_status'])}</code>")
    if node.get("gap") and node["gap"] != "none":
        scope_bits.append(f"gap=<code>{html.escape(node['gap'])}</code>")
    if node.get("mapping_evidence"):
        scope_bits.append(f"预筛证据 <code>{html.escape(str(node['mapping_evidence']))}</code>")
    scope_html = f"<p class='muted'>{' · '.join(scope_bits)}</p>" if scope_bits else ""

    vs_codes = [k for k, _ in axis["vs_on_node"].get(nid, collections.Counter()).most_common()]
    ch_codes = [k for k, _ in axis["chains_on_node"].get(nid, collections.Counter()).most_common()]
    flow_html = ""
    if vs_codes or ch_codes:
        flow_html = ("<div class='bz-flow'><div class='bz-flow-row'><span class='bz-flow-k'>涉及价值流</span>"
                     + _vs_names(vs_codes, axis["value_streams"])
                     + "</div><div class='bz-flow-row'><span class='bz-flow-k'>涉及经营链</span>"
                     + "".join(f"<span class='bz-vs'>{html.escape(str(c))} "
                               f"{html.escape(str(axis['chains'].get(str(c), '') if isinstance(axis['chains'].get(str(c), ''), str) else ''))}</span>"
                               for c in ch_codes)
                     + "</div></div>")

    if pri:
        head = (f"<p class='bz-count'><b>{len(pri)}</b> 项主归属 Skill"
                f"（已就绪 {eff} / 待补全 {stubs}）· 另 {len(sec)} 项作为辅助支撑</p>")
        cards = "".join(skill_card(s) for s in pri)
        main_html = f"<div class='cards'>{cards}</div>"
    else:
        head = "<p class='bz-count bz-warn'>当前节点暂无主归属 Skill，已纳入下一阶段论文萃取规划。</p>"
        main_html = ""

    sec_html = ""
    if sec:
        sec_html = ("<h2>辅助支撑 Skill（主归属位于相邻节点）</h2>"
                    f"<div class='bz-chips'>{_lane_chips(sec, axis, skill_title, skill_href)}</div>")

    low = [s for s in pri if s in set(axis["low_conf"])]
    low_html = ""
    if low:
        low_html = (f"<h2>待人工复核</h2><p class='muted'>以下 {len(low)} 项归属置信度待业务负责人二次确认。</p>"
                    f"<div class='bz-chips'>{_lane_chips(low, axis, skill_title, skill_href)}</div>")

    return (
        f"<div class='breadcrumbs'><a href='{nav}index.html'>总览</a> / "
        f"<a href='{nav}business/index.html'>业务轴</a> / {html.escape(nid)}</div>"
        f"<h1><span class='bz-node-id-lg'>{html.escape(nid)}</span> {html.escape(node['name'])}</h1>"
        + kv_html + role_html + scope_html + flow_html + evidence_html
        + f"<h2>主归属 Skill</h2>{head}{main_html}{sec_html}{low_html}"
        + f"<p class='muted'>本页由 <code>config/skill_biz_map.yaml</code> 派生；"
          f"改归属请改真值表并重跑门禁，不要改页面。</p>"
    )


def render_skill_axis_strip(sid: str, axis: dict, nav: str = "../") -> str:
    """Skill 详情页的业务条带：这张卡服务哪个业务节点、交给谁、走哪条流。"""
    rec = (axis["skills"] or {}).get(sid)
    if not rec:
        return (f"<div class='bz-axis-strip bz-axis-none'><span class='bz-axis-k'>业务归属</span>"
                f"<span class='bz-axis-v'>正在补充业务节点映射锚点。</span></div>")
    chips = []
    pri = rec.get("biz_primary")
    if pri and pri in axis["node_by_id"]:
        n = axis["node_by_id"][pri]
        chips.append(f"<a class='bz-axis-chip bz-axis-primary' href='{nav}business/{html.escape(pri)}.html'>"
                     f"主节点 {html.escape(pri)} {html.escape(n['name'])}</a>")
    for sec in rec.get("biz_secondary") or []:
        n = axis["node_by_id"].get(sec)
        if n:
            chips.append(f"<a class='bz-axis-chip' href='{nav}business/{html.escape(sec)}.html'>"
                         f"辅 {html.escape(sec)} {html.escape(n['name'])}</a>")
    lane = rec.get("lane") or "bvs"
    chips.insert(0, f"<span class='bz-axis-chip bz-axis-lane'>车道 {html.escape(lane)} · "
                    f"{html.escape(LANE_LABEL.get(lane, ''))}</span>")
    for vs in (rec.get("value_stream") or [])[:3]:
        v = axis["value_streams"].get(vs) or {}
        chips.append(f"<span class='bz-axis-chip bz-axis-vs'>{html.escape(str(vs))} "
                     f"{html.escape(str(v.get('name', '')))}</span>")
    extra = []
    mark = _integrity_mark(rec)
    if mark:
        extra.append(mark)
    if rec.get("role_basis") == "none" or (rec.get("role_node") or "") == "UNMAPPED":
        fb = rec.get("role_fallback_agt")
        extra.append(f"<i class='bz-mini'>责任节点未确认 · 兜底 {html.escape(str(fb)) if fb else '未登记'}</i>")
    else:
        rn = rec.get("role_node")
        nm = (axis["role_names"].get(rn) or {}).get("name", "")
        extra.append(f"<i class='bz-mini'>专业责任节点 {html.escape(str(rn))} {html.escape(nm)}</i>")
    return (f"<div class='bz-axis-strip'><span class='bz-axis-k'>业务轴</span>"
            f"<div class='bz-axis-chips'>{''.join(chips)}</div>"
            f"<div class='bz-axis-extra'>{''.join(extra)}</div></div>")


def _node_chip(nid: str, name: str, count: int, nav: str) -> str:
    return (f"<a class='bz-chip' href='{nav}business/{html.escape(nid)}.html'>"
            f"{html.escape(nid)} {html.escape(name)}"
            f"{f'<i class=&#39;bz-mini&#39;>{count}</i>' if count else ''}</a>")


def _stub_split(axis: dict, ids: List[str]) -> tuple:
    stubs = [s for s in ids if (axis["skills"].get(s) or {}).get("card_integrity") == "stub_prod_sync"]
    return len(ids) - len(stubs), len(stubs)


def render_roles_index_page(axis: dict, nav: str = "", evidence_html: str = "") -> str:
    """岗位视图：20 个已确认专业责任节点 + 15 个无责任节点（按 role_gaps 簇给兜底岗）。

    **不复制 50 岗名单**：岗位名称与编制的真值在 AI-Native-Organization 的 ROSTER.md（外部只读）。
    本页只给 AGT 编号与其在本项目里的能力清单，避免把 53/55/20/50 四套口径混用。
    """
    c = axis["counts"]
    cards = []
    for rid in sorted(axis["role_names"]):
        r = axis["role_names"][rid]
        rnodes = axis["by_role"].get(rid) or []
        n_rec = sum(len(axis["primary"][nid]) for nid in rnodes)
        eff, stubs = _stub_split(axis, [s for nid in rnodes for s in axis["primary"][nid]])
        cards.append(
            f"<a class='bz-node-card' href='{nav}roles/{html.escape(rid)}.html'>"
            f"<span class='bz-node-id'>{html.escape(rid)}</span>"
            f"<span class='bz-node-name'>{html.escape(str(r.get('name', '')))}</span>"
            f"<span class='bz-node-nums'><b>{len(rnodes)}</b> 业务节点 · {n_rec} 主归属（有效 {eff} / 空壳 {stubs}）</span>"
            f"<span class='bz-node-q'>交付：{html.escape(str(r.get('deliver', '')))}</span>"
            f"</a>"
        )

    gap_rows = []
    for cl in ((axis["role_gaps"] or {}).get("clusters") or []):
        nodes_txt = "、".join(f"{n}（{(axis['node_by_id'].get(n) or {}).get('name', '')}）"
                              for n in cl.get("nodes") or [])
        gap_rows.append(
            f"<tr><td>{html.escape(str(cl.get('cluster', '')))}</td>"
            f"<td>{html.escape(nodes_txt)}</td>"
            f"<td>{html.escape('、'.join(cl.get('fallback') or []))}</td>"
            f"<td>{html.escape(str(cl.get('note', '')))}</td></tr>"
        )

    agt_rows = []
    for agt in sorted(axis["by_agt"]):
        v = axis["by_agt"][agt]
        n_rec = sum(len(axis["primary"][nid]) for nid in set(v["lead"] + v["contrib"]))
        agt_rows.append(
            f"<tr><td><code>{html.escape(agt)}</code></td>"
            f"<td>{html.escape('、'.join(v['lead']) or '—')}</td>"
            f"<td>{html.escape('、'.join(v['contrib']) or '—')}</td>"
            f"<td style='text-align:right'>{n_rec}</td></tr>"
        )

    unmapped = [n["id"] for n in axis["nodes"]
                if (n.get("role_node") or "UNMAPPED") not in axis["role_names"]]
    return (
        "<div class='breadcrumbs'><a href='" + nav + "index.html'>总览</a> / 岗位与责任</div>"
        "<h1>岗位与专业责任节点</h1>"
        f"<p class='page-lead'>三轴模型的第二轴：<b>这个岗位能调用哪些知识</b>。"
        f"当前有 <b>{c['roles_confirmed']}</b> 个已确认专业责任节点（C-018…C-055 序列，逐字来自 Career 侧交付契约），"
        f"覆盖 {sum(len(v) for v in axis['by_role'].values())} 个业务节点；"
        f"另有 <b>{len(unmapped)}</b> 个业务节点<b>尚无已确认责任节点</b>——那是 Career 侧的输入，"
        f"本项目不自造第 21 个专业身份，只登记兜底岗与缺口原因。</p>"
        + evidence_html
        + f"<section class='bz-domain-group'><h2>已确认专业责任节点"
          f"<span class='bz-domain-count'>{len(cards)} 个</span></h2>"
          f"<div class='bz-grid'>{''.join(cards)}</div></section>"
        + "<section class='bz-domain-group'><h2>尚无责任节点的节点簇"
          f"<span class='bz-domain-count'>{len(unmapped)} 个节点 / {len(gap_rows)} 簇</span></h2>"
          "<p class='page-lead'>这些节点的业务含义已经确认，缺的是「专业由谁负责」。下表逐簇列出兜底岗与原因，"
          "推进权在 Career 侧。</p>"
          f"<table class='bz-table'><thead><tr><th>簇</th><th>节点</th><th>兜底岗</th><th>缺口说明</th></tr></thead>"
          f"<tbody>{''.join(gap_rows)}</tbody></table></section>"
        + "<section class='bz-domain-group'><h2>岗位（AGT 编号）能力清单"
          f"<span class='bz-domain-count'>{len(agt_rows)} 个岗在 59 节点上被指派过</span></h2>"
          "<p class='page-lead'>由 <code>biz_nodes_catalog.yaml</code> 的 lead_agt / contrib_agt 派生。"
          "<b>岗位名称与编制不在此列</b>——真值在 AI-Native-Organization 的 ROSTER.md（外部项目，只读），"
          "复制进来会产生第二个真值源，且 50/53/55 三套口径不可互转。</p>"
          "<table class='bz-table'><thead><tr><th>岗位</th><th>主导节点</th><th>参与节点</th>"
          "<th>可调用 Skill</th></tr></thead>"
          f"<tbody>{''.join(agt_rows)}</tbody></table></section>"
        + "<p class='muted'>本页由 <code>config/skill_biz_map.yaml</code> 与 "
          "<code>biz_nodes_catalog.yaml</code> 派生；改归属请改真值表并重跑门禁。</p>"
    )


def render_role_page(rid: str, axis: dict, skill_card: Callable[[str], str],
                     skill_title: Callable[[str], str],
                     skill_href: Callable[[str], Optional[str]], nav: str = "../",
                     evidence_html: str = "") -> str:
    del skill_title, skill_href
    r = axis["role_names"].get(rid) or {}
    rnodes = axis["by_role"].get(rid) or []
    all_ids = [s for nid in rnodes for s in axis["primary"][nid]]
    eff, stubs = _stub_split(axis, all_ids)
    blocks = []
    for nid in rnodes:
        n = axis["node_by_id"][nid]
        ids = axis["primary"][nid]
        e, st = _stub_split(axis, ids)
        blocks.append(
            f"<h2><a class='bz-inline-link' href='{nav}business/{html.escape(nid)}.html'>"
            f"{html.escape(nid)} {html.escape(n['name'])}</a>"
            f"<span class='bz-domain-count'>{len(ids)} 条（有效 {e} / 空壳 {st}）</span></h2>"
            f"<p class='muted'>交付：{html.escape(str(n.get('deliver') or ''))}</p>"
            f"<div class='cards'>{''.join(skill_card(s) for s in ids)}</div>"
        )
    empty = "" if rnodes else ("<p class='bz-count bz-warn'>目录里没有任何业务节点派生到这个责任节点 ——"
                               "说明该职责尚未落到具体节点，不是页面坏了。</p>")
    return (
        "<div class='breadcrumbs'><a href='" + nav + "index.html'>总览</a> / "
        "<a href='" + nav + "roles/index.html'>岗位与责任</a> / " + html.escape(rid) + "</div>"
        + f"<h1><span class='bz-node-id-lg'>{html.escape(rid)}</span> {html.escape(str(r.get('name', '')))}</h1>"
        + f"<div class='bz-kv'><span class='bz-kv-k'>核心交付</span><span class='bz-kv-v'>{html.escape(str(r.get('deliver', '—')))}</span></div>"
        + f"<div class='bz-kv'><span class='bz-kv-k'>覆盖业务节点</span><span class='bz-kv-v'>"
          + ("、".join(f"<a class='bz-inline-link' href='{nav}business/{html.escape(x)}.html'>{html.escape(x)}</a>" for x in rnodes) or "—")
          + "</span></div>"
        + f"<p class='bz-count'><b>{len(all_ids)}</b> 条可调用 Skill（有效 {eff} / 空壳 {stubs}）· "
          f"覆盖 {len(rnodes)} 个业务节点</p>"
        + evidence_html + empty
        + "".join(blocks)
    )


def render_vs_index_page(axis: dict, nav: str = "", evidence_html: str = "",
                         agent_rows: str = "") -> str:
    c = axis["counts"]
    stream_rows = []
    for code in sorted(axis["value_streams"]):
        v = axis["value_streams"][code]
        recs = (axis["by_stream"].get(code) or {}).get("records") or []
        nodes_hit = len((axis["by_stream"].get(code) or {}).get("nodes") or {})
        kind = "BVS 业务价值流" if code.startswith("BVS") else "CVS 能力价值流"
        stream_rows.append(
            f"<tr><td><a class='bz-inline-link' href='{nav}value-stream/{html.escape(code)}.html'>"
            f"{html.escape(code)}</a></td>"
            f"<td>{html.escape(kind)}</td>"
            f"<td>{html.escape(str(v.get('name', '')))}</td>"
            f"<td>{html.escape(str(v.get('product', '')))}</td>"
            f"<td><code>{html.escape(str(v.get('result_owner', '')))}</code></td>"
            f"<td style='text-align:right'>{len(recs)}</td>"
            f"<td style='text-align:right'>{nodes_hit}</td></tr>"
        )
    chain_rows = []
    for code in sorted(axis["chains"]):
        recs = (axis["by_chain"].get(code) or {}).get("records") or []
        nodes_hit = len((axis["by_chain"].get(code) or {}).get("nodes") or {})
        chain_rows.append(
            f"<tr><td><a class='bz-inline-link' href='{nav}value-stream/{html.escape(code)}.html'>"
            f"{html.escape(code)}</a></td>"
            f"<td>{html.escape(str(axis['chains'].get(code, '')))}</td>"
            f"<td style='text-align:right'>{len(recs)}</td>"
            f"<td style='text-align:right'>{nodes_hit}</td></tr>"
        )
    zero_streams = [k for k in sorted(axis["value_streams"])
                    if not (axis["by_stream"].get(k) or {}).get("records")]
    g_note = ""
    if axis.get("referenced_undefined"):
        items = "；".join(f"<code>{html.escape(str(g.get('id')))}</code> {html.escape(str(g.get('inferred_meaning', '')))}"
                          for g in axis["referenced_undefined"])
        g_note = (f"<div class='bz-note-strip'>21 条经营链的关口引用了 <b>G-01…G-05</b> 治理节点，"
                  f"但 59 业务节点目录里<b>没有定义它们</b>（HR-6 冻结此状态）。"
                  f"实测 <code>chain_gate</code> 里带 G 后缀的记录 "
                  f"<b>{sum(1 for v in axis['skills'].values() if 'G' in str(v.get('chain_gate') or ''))} 条</b>"
                  f"——即关口级归属目前<b>全部停在链级（J-xx）</b>，G 级还没落。含义推断："
                  f"{items}。补定义属 Career 侧输入，本项目不自造节点。</div>")

    return (
        "<div class='breadcrumbs'><a href='" + nav + "index.html'>总览</a> / 价值流与经营链</div>"
        "<h1>价值流与经营链</h1>"
        f"<p class='page-lead'>三轴模型的第三轴：<b>这份知识喂给哪条流、哪条链</b>。"
        f"12 条价值流（8 BVS + 4 CVS）与 21 条跨域经营链（J-01…J-21）逐字来自 "
        f"<code>skill_biz_map.schema.yaml</code>。"
        f"当前记录级标注：价值流 {c['stream_records_total']} 条、经营链 {c['chain_records_total']} 条。</p>"
        + evidence_html
        + (f"<div class='bz-note-strip'>其中 <b>{len(zero_streams)} 条流尚无任何记录级标注</b>"
           f"（{html.escape('、'.join(zero_streams))}）。这是<b>标签缺口</b>不是内容缺口："
           f"契约只要求非 bvs 车道必填 value_stream，bvs 记录靠业务节点定位，所以多数 BVS 行了无记录级归属。"
           f"要看某条流实际有什么知识，点进流页看「由节点反推」的那一段。</div>" if zero_streams else "")
        + g_note
        + f"<section class='bz-domain-group'><h2>12 条价值流</h2>"
          f"<table class='bz-table'><thead><tr><th>编号</th><th>类型</th><th>名称</th><th>产品方案</th>"
          f"<th>结果负责人</th><th>标注记录</th><th>涉及节点</th></tr></thead>"
          f"<tbody>{''.join(stream_rows)}</tbody></table></section>"
        + f"<section class='bz-domain-group'><h2>21 条经营链</h2>"
          f"<table class='bz-table'><thead><tr><th>编号</th><th>链名</th><th>标注记录</th>"
          f"<th>涉及节点</th></tr></thead><tbody>{''.join(chain_rows)}</tbody></table></section>"
        + (f"<section class='bz-domain-group'><h2>26 个 Agent ↔ 业务轴</h2>{agent_rows}</section>" if agent_rows else "")
        + "<p class='muted'>本页由 <code>config/skill_biz_map.yaml</code> 派生；"
          "Agent 的业务轴归属是<b>只读派生视图</b>，未改动 <code>agents_data.py</code> 的任何定义。</p>"
    )


def _members_html(axis: dict, ids: List[str], skill_title: Callable[[str], str],
                  skill_href: Callable[[str], Optional[str]], nodes: collections.Counter) -> str:
    eff, stubs = _stub_split(axis, ids)
    dist = "".join(_node_chip(nid, (axis["node_by_id"].get(nid) or {}).get("name", ""), n, "../")
                   for nid, n in nodes.most_common())
    return (f"<p class='bz-count'><b>{len(ids)}</b> 条标注记录（有效 {eff} / 空壳 {stubs}）· "
            f"涉及 {len(nodes)} 个业务节点</p>"
            + (f"<div class='bz-chips'>{dist}</div>" if dist else
               "<p class='muted'>这些记录都没有业务主节点（cvs / cross_cutting 车道按契约 biz_primary 为 null）。</p>")
            + f"<div class='bz-chips'>{_lane_chips(ids, axis, skill_title, skill_href)}</div>")


def render_stream_page(code: str, axis: dict, skill_title: Callable[[str], str],
                       skill_href: Callable[[str], Optional[str]], nav: str = "../",
                       evidence_html: str = "") -> str:
    v = axis["value_streams"].get(code) or {}
    d = axis["by_stream"].get(code) or {"records": [], "nodes": collections.Counter()}
    kind = "业务价值流 BVS" if code.startswith("BVS") else "能力价值流 CVS"
    # 由节点反推：这条流的结果负责人/产品与哪些业务节点相关，用链级数据补齐"没标流但标了节点"的部分
    return (
        "<div class='breadcrumbs'><a href='" + nav + "index.html'>总览</a> / "
        "<a href='" + nav + "value-stream/index.html'>价值流与经营链</a> / " + html.escape(code) + "</div>"
        + f"<h1><span class='bz-node-id-lg'>{html.escape(code)}</span> {html.escape(str(v.get('name', '')))}</h1>"
        + f"<div class='bz-kv'><span class='bz-kv-k'>类型</span><span class='bz-kv-v'>{html.escape(kind)}</span></div>"
        + f"<div class='bz-kv'><span class='bz-kv-k'>产品方案</span><span class='bz-kv-v'>{html.escape(str(v.get('product', '—')))}</span></div>"
        + f"<div class='bz-kv'><span class='bz-kv-k'>结果负责人</span><span class='bz-kv-v'><code>{html.escape(str(v.get('result_owner', '—')))}</code></span></div>"
        + evidence_html
        + "<h2>标注到本流的 Skill</h2>"
        + (_members_html(axis, d["records"], skill_title, skill_href, d["nodes"])
           if d["records"] else
           "<p class='bz-count bz-warn'>0 条记录在 <code>value_stream</code> 字段里显式标注本流。"
           "bvs 车道的记录靠业务节点定位，不强制填流，所以这<b>不等于本流没有知识</b>——"
           "要看知识分布请回业务轴总览按节点查。</p>")
    )


def render_chain_page(code: str, axis: dict, skill_title: Callable[[str], str],
                      skill_href: Callable[[str], Optional[str]], nav: str = "../",
                      evidence_html: str = "") -> str:
    name = axis["chains"].get(code) or ""
    d = axis["by_chain"].get(code) or {"records": [], "nodes": collections.Counter(), "gates": collections.Counter()}
    gates = "、".join(f"<code>{html.escape(str(g))}</code> {n}" for g, n in d["gates"].most_common())
    return (
        "<div class='breadcrumbs'><a href='" + nav + "index.html'>总览</a> / "
        "<a href='" + nav + "value-stream/index.html'>价值流与经营链</a> / " + html.escape(code) + "</div>"
        + f"<h1><span class='bz-node-id-lg'>{html.escape(code)}</span> {html.escape(str(name))}</h1>"
        + f"<div class='bz-kv'><span class='bz-kv-k'>关口标注</span><span class='bz-kv-v'>{gates or '—'}</span></div>"
        + "<div class='bz-kv'><span class='bz-kv-k'>G 级关口</span><span class='bz-kv-v bz-warn'>"
          "本链的关口级归属尚未落地：G-01…G-05 在 59 节点目录中未定义（HR-6 冻结），"
          "因此所有记录只到链级 J-xx。</span></div>"
        + evidence_html
        + "<h2>挂在本链上的 Skill</h2>"
        + (_members_html(axis, d["records"], skill_title, skill_href, d["nodes"])
           if d["records"] else
           "<p class='bz-count bz-warn'>0 条记录的 <code>chain_gate</code> 指向本链 ——"
           "这条链目前没有可交付知识支撑，是 P4 检索配额的候选依据。</p>")
    )
