#!/usr/bin/env python3
"""Build a static HTML Playbook for paper2skills Skill cards."""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
import re
import shutil
import subprocess
import sys
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime, timezone
from html.parser import HTMLParser
from functools import lru_cache
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parents[3]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from paper2skills_common.assets import detect_code_path, iter_skill_files  # noqa: E402
from paper2skills_common.domains import load_domain_registry  # noqa: E402
from paper2skills_common.skill_graph import (  # noqa: E402
    AGENT_NODE_FIELDS,
    RUNTIME_EDGE_FIELDS,
    build_runtime_graph_artifacts,
)

GRAPH_SCRIPT_DIR = BASE_DIR / "paper2skills-skills" / "paper-skills-graph" / "scripts"
if str(GRAPH_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(GRAPH_SCRIPT_DIR))

from skills_graph_analyzer import SkillsGraph  # type: ignore  # noqa: E402

# ── Extracted data modules ──────────────────────────────────────────────────
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).parent))
from config.playbooks_data import TOB_PLAYBOOKS
from config.agents_data import AGENT_CATALOG
from builders.reference_integrity import validate_static_references
from builders.biz_axis_builder import (
    load_biz_axis,
    render_biz_index_page,
    render_biz_node_page,
    render_skill_axis_strip,
    render_roles_index_page,
    render_role_page,
    render_vs_index_page,
    render_stream_page,
    render_chain_page,
    nodes_for_skills,
)
from stockout_l4_evidence import (
    PASS_EVIDENCE as STOCKOUT_L4_PASS_RESULT,
    TARGET_CLAIM_ID as STOCKOUT_L4_CLAIM_ID,
    validate_stockout_evidence_file,
)
# ─────────────────────────────────────────────────────────────────────────────

import builders.site_config as _site_config
from builders.site_config import *  # noqa: F401,F403
from builders.site_config import _TOPIC_PATTERNS, _WF_DEFAULT_COLORS, _WF_PATTERNS, _norm_title
from builders.evidence_audit import *  # noqa: F401,F403
from builders.evidence_audit import _contains_commercial_metric
from builders.skill_parser import *  # noqa: F401,F403
from builders.skill_parser import _extract_first_code_block, build_skills as _build_skills_impl
from builders.page_shell import *  # noqa: F401,F403
from builders.page_shell import _load_evo_score, _render_code_preview
from builders.agents_pages import *  # noqa: F401,F403
from builders.catalog_pages import *  # noqa: F401,F403
from builders.catalog_pages import _render_playbook_progress_page, _render_roadmap_page_unverified_archive, _render_roi_calculator
from builders.commercial_pages import *  # noqa: F401,F403
from builders.commercial_pages import _render_index_legacy, _render_maturity_report_unverified_archive, _render_pricing_page_unverified_archive
from builders.interactive_pages import *  # noqa: F401,F403
from builders.css_builder import build_css
from builders.graph_js_builder import build_ego_graph_js, build_graph_js


def build_skills(root: Path, vault: Path, graph: SkillsGraph) -> list[PlaybookSkill]:
    # Forward module-level lookup hooks so test monkeypatches on build_playbook work.
    return _build_skills_impl(
        root,
        vault,
        graph,
        load_domain_registry_fn=load_domain_registry,
        iter_skill_files_fn=iter_skill_files,
        detect_code_fn=detect_code_path,
    )


def write_runtime_graph_assets(
    *,
    out: Path,
    root: Path,
    skills: list[PlaybookSkill],
    graph: Any,
    evidence_audit: dict[str, Any],
    build_time: datetime,
) -> dict[str, Any]:
    """Write the Agent-safe graph snapshot and its separate audit artifact."""

    snapshot, audit = build_runtime_graph_artifacts(
        skills=(skill.__dict__ for skill in skills),
        edges=(
            {
                "source": edge.source,
                "target": edge.target,
                "type": edge.edge_type,
                "declared_by": getattr(edge, "declared_by", edge.source),
            }
            for edge in graph.edges
        ),
        generated_at=build_time.isoformat(timespec="seconds"),
        provenance=build_provenance(Path(__file__), root),
        source_diagnostics=getattr(graph, "source_diagnostics", {}),
        commercial_claims=evidence_audit.get("claims", []),
    )
    write_file(
        out / "assets" / "skill-graph-runtime.json",
        json.dumps(snapshot, ensure_ascii=False, indent=2),
    )
    write_file(
        out / "assets" / "skill-graph-runtime-audit.json",
        json.dumps(audit, ensure_ascii=False, indent=2),
    )
    return {
        "schema_version": snapshot["schema_version"],
        "graph_build_id": snapshot["graph_build_id"],
        "nodes": snapshot["stats"]["nodes"],
        "edges": snapshot["stats"]["edges"],
        "audit_result": audit["result"],
        "quality": audit["quality"],
    }


def _generate_monthly_skill_digest(skills: list, out: "Path", build_ts: str) -> None:
    from datetime import datetime as _dt
    build_time = _dt.strptime(build_ts, "%Y%m%d%H%M%S")
    month = build_time.strftime("%Y-%m")
    cutoff = build_time.strftime("%Y-%m-01")
    new_skills = [s for s in skills if getattr(s, "created", None) and s.created >= cutoff]
    if not new_skills:
        by_domain: dict[str, list] = {}
        for s in skills[:30]:
            by_domain.setdefault(s.domain_dir, []).append(s)
        new_skills = [v[0] for v in list(by_domain.values())[:10]]
    lines = [
        f"# paper2skills 月度 Skill 更新摘要 — {month}",
        f"本月新增 {len(new_skills)} 个 Skill，覆盖 {len({s.domain_dir for s in new_skills})} 个领域。",
        "",
    ]
    for s in new_skills[:20]:
        ps = (s.problem_solved or s.algorithm_summary or "")[:80]
        lines.append(f"- **{s.skill_id}** ({s.domain_dir})  ")
        lines.append(f"  {ps}")
    lines += ["", "---",
              f"查看完整知识库：{SITE_URL}",
              f"构建时间：{build_ts}"]
    digest = {
        "month": month,
        "new_skill_count": len(new_skills),
        "domain_count": len({s.domain_dir for s in new_skills}),
        "skills": [{"id": s.skill_id, "domain": s.domain_dir,
                    "title": s.title, "problem_solved": (s.problem_solved or "")[:120]}
                   for s in new_skills[:20]],
        "feishu_card": {
            "title": f"📚 paper2skills 月度更新 · {month}",
            "summary": "\n".join(lines[:8]),
            "action_url": SITE_URL,
        },
        "generated_at": build_ts,
    }
    write_file(out / "assets" / "monthly-digest.json", json.dumps(digest, ensure_ascii=False, indent=2))
    write_file(out / "assets" / "monthly-digest.md", "\n".join(lines))
    og_svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="630" viewBox="0 0 1200 630">
  <defs>
    <linearGradient id="bg" x1="0" y1="0" x2="1200" y2="630" gradientUnits="userSpaceOnUse">
      <stop offset="0%" stop-color="#0C0C0C"/><stop offset="100%" stop-color="#1a1a1a"/>
    </linearGradient>
  </defs>
  <rect width="1200" height="630" fill="url(#bg)"/>
  <g stroke="#ffffff" stroke-width="0.5" opacity="0.04">
    <line x1="0" y1="210" x2="1200" y2="210"/><line x1="0" y1="420" x2="1200" y2="420"/>
    <line x1="300" y1="0" x2="300" y2="630"/><line x1="600" y1="0" x2="600" y2="630"/>
    <line x1="900" y1="0" x2="900" y2="630"/>
  </g>
  <rect x="64" y="64" width="6" height="80" fill="#B5323E" rx="3"/>
  <text x="84" y="108" font-family="system-ui,sans-serif" font-size="18" font-weight="800" fill="#B5323E" letter-spacing="2">P2S</text>
  <text x="64" y="220" font-family="system-ui,sans-serif" font-size="62" font-weight="800" fill="#ffffff" letter-spacing="-2">paper2skills</text>
  <text x="64" y="300" font-family="system-ui,sans-serif" font-size="30" font-weight="400" fill="#9ca3af">母婴跨境电商 AI 决策基础设施</text>
  <g transform="translate(64,370)">
    <rect width="200" height="72" rx="8" fill="#ffffff" fill-opacity="0.05" stroke="#ffffff" stroke-opacity="0.1"/>
    <text x="100" y="32" font-family="system-ui,sans-serif" font-size="28" font-weight="800" fill="#B5323E" text-anchor="middle">{len(skills)}</text>
    <text x="100" y="55" font-family="system-ui,sans-serif" font-size="13" fill="#6b7280" text-anchor="middle">Skill 卡片</text>
    <rect x="220" width="200" height="72" rx="8" fill="#ffffff" fill-opacity="0.05" stroke="#ffffff" stroke-opacity="0.1"/>
    <text x="320" y="32" font-family="system-ui,sans-serif" font-size="28" font-weight="800" fill="#B5323E" text-anchor="middle">26</text>
    <text x="320" y="55" font-family="system-ui,sans-serif" font-size="13" fill="#6b7280" text-anchor="middle">Agent 能力定义</text>
    <rect x="440" width="200" height="72" rx="8" fill="#ffffff" fill-opacity="0.05" stroke="#ffffff" stroke-opacity="0.1"/>
    <text x="540" y="32" font-family="system-ui,sans-serif" font-size="28" font-weight="800" fill="#B5323E" text-anchor="middle">25</text>
    <text x="540" y="55" font-family="system-ui,sans-serif" font-size="13" fill="#6b7280" text-anchor="middle">业务域覆盖</text>
  </g>
  <rect x="64" y="500" width="340" height="36" rx="6" fill="#B5323E" fill-opacity="0.15" stroke="#B5323E" stroke-opacity="0.4"/>
  <text x="84" y="523" font-family="system-ui,sans-serif" font-size="14" fill="#B5323E" font-weight="600">{SITE_DOMAIN}</text>
</svg>'''
    write_file(out / "assets" / "og-cover.svg", og_svg)
    tmpl_dir = out / "assets" / "templates"
    import os as _os
    _os.makedirs(str(tmpl_dir), exist_ok=True)
    _csvs = {
        "pnl-template.csv": (
            "sku_id,sku_name,revenue_usd,cogs_usd,fba_fee_usd,ad_spend_usd,return_cost_usd,other_cost_usd,period\n"
            "SKU-001,恒温奶瓶套装,12500.00,4200.00,1800.00,2100.00,380.00,200.00,2026-07\n"
            "SKU-002,硅胶餐具套装,8300.00,2800.00,1200.00,1400.00,210.00,150.00,2026-07\n"
        ),
        "inventory-template.csv": (
            "sku_id,asin,fba_qty,local_qty,in_transit_qty,avg_daily_sales_30d,lead_time_days,reorder_qty,last_updated\n"
            "SKU-001,B08XXXXXX1,145,200,300,18,21,500,2026-08-01\n"
            "SKU-002,B08XXXXXX2,32,50,100,8,28,200,2026-08-01\n"
        ),
        "ads-template.csv": (
            "campaign_name,campaign_type,impressions,clicks,spend_usd,attributed_sales_usd,orders,period\n"
            "SP-奶瓶-核心词,SP,52000,1560,820.50,3840.00,76,2026-07\n"
            "SB-品牌词-首页,SB,28000,420,310.00,1820.00,36,2026-07\n"
        ),
        "review-template.csv": (
            "review_id,asin,rating,review_text,review_date,helpful_votes,is_vine\n"
            'R001XXXXXX,B08XXXXXX1,5,"Great bottle warmer",2026-07-15,12,false\n'
            'R002XXXXXX,B08XXXXXX1,2,"Stopped working after 2 weeks",2026-07-18,8,false\n'
        ),
        "returns-template.csv": (
            "order_id,asin,return_reason_code,return_reason_text,return_date,refund_amount_usd,is_resellable\n"
            '112-XXXXXX-1,B08XXXXXX1,DEFECTIVE,"Product stopped working",2026-07-10,39.99,false\n'
            '112-XXXXXX-2,B08XXXXXX2,NOT_AS_DESCRIBED,"Color different from photos",2026-07-12,24.99,true\n'
        ),
    }
    for fname, content in _csvs.items():
        write_file(tmpl_dir / fname, content)


def render_pages(
    out: Path,
    root: Path,
    skills: list[PlaybookSkill],
    domains: list[dict[str, Any]],
    graph: SkillsGraph,
    wf_defs: dict[str, Any],
    build_time: datetime,
) -> dict[str, Any]:
    known_skill_ids: set[str] = {skill.skill_id for skill in skills}
    KNOWN_SKILL_IDS.clear()
    KNOWN_SKILL_IDS.update(known_skill_ids)
    static_reference_contract = validate_static_references(
        known_skill_ids=known_skill_ids,
        playbooks=TOB_PLAYBOOKS,
        handbook_map=SKILL_HANDBOOK_MAP,
        solutions=SOLUTIONS_CATALOG,
    )
    print(
        "[static-reference-contract] "
        f"{static_reference_contract['playbook_targets']} playbooks / "
        f"{static_reference_contract['handbook_references']} handbook refs / "
        f"{static_reference_contract['solution_skill_references']} solution refs"
    )
    if out.exists():
        shutil.rmtree(out)
    (out / "assets").mkdir(parents=True)

    skill_count  = len(skills)
    domain_count = len({s.domain_dir for s in skills})

    # P3 业务轴：必须**在写 Skill 页之前**加载，否则页面里的业务条带拿不到数据（降级成不渲染）。
    global BIZ_AXIS
    BIZ_AXIS = load_biz_axis(str(Path(__file__).parent / "config"))
    _site_config.BIZ_AXIS = BIZ_AXIS

    # 有效边 = 两端节点均在图谱内（与 graph-data.json 的 links 保持一致）
    _skill_title_map = {s.skill_id: s.title for s in skills}
    graph_node_ids = {n.id for n in graph.nodes.values()}
    valid_links = [
        {"source": e.source, "target": e.target, "type": e.edge_type}
        for e in graph.edges
        if e.source in graph_node_ids and e.target in graph_node_ids
    ]
    edge_count = len(valid_links)

    # Data assets
    build_ts = build_time.strftime("%Y%m%d%H%M%S")
    data = {
        "generated_at": build_time.isoformat(timespec="seconds"),
        "stats": {"skill_count": skill_count, "domain_count": domain_count, "edge_count": edge_count},
        "domains": domains,
        "skills": [skill.__dict__ for skill in skills],
    }
    if BIZ_AXIS:
        # 业务节点进全局搜索：只给定位用的最小字段 + 派生计数，不复制卡片正文
        data["biz_nodes"] = [
            {
                "id": n["id"],
                "name": n["name"],
                "domain": n.get("domain"),
                "domain_name": n.get("domain_name"),
                "question": n.get("question"),
                "deliver": n.get("deliver"),
                "owner": n.get("owner"),
                "primary_count": len(BIZ_AXIS["primary"][n["id"]]),
                "secondary_count": len(BIZ_AXIS["secondary"][n["id"]]),
            }
            for n in BIZ_AXIS["nodes"]
        ]
    write_file(out / "assets" / "playbook-data.json", json.dumps(data, ensure_ascii=False, indent=2))
    write_file(out / "assets" / "playbook-data.js",  "window.PLAYBOOK_DATA = " + json.dumps(data, ensure_ascii=False) + ";")
    evidence_audit = build_full_commercial_claim_audit(
        skills,
        AGENT_CATALOG,
        TOB_PLAYBOOKS,
        SOLUTIONS_CATALOG,
        wf_defs,
        commercial_evidence=load_commercial_evidence_registry(),
    )
    runtime_skill_graph = write_runtime_graph_assets(
        out=out,
        root=root,
        skills=skills,
        graph=graph,
        evidence_audit=evidence_audit,
        build_time=build_time,
    )

    graph_json = {
        "nodes": [
            {
                "id": n.id,
                "domain": n.domain,
                "title": _skill_title_map.get(n.id, n.id),
            }
            for n in graph.nodes.values()
        ],
        "links": valid_links,
    }
    write_file(out / "assets" / "graph-data.json", json.dumps(graph_json, ensure_ascii=False, indent=2))

    _ont = Path(__file__).parent / "config" / "risk_events_ontology.yaml"
    if _ont.exists():
        import yaml as _yaml
        with open(_ont, encoding="utf-8") as _f:
            _oraw = _yaml.safe_load(_f)
        _evts = _oraw.get("events", [])
        _sm = {s.skill_id: {"title": s.title, "problem_solved": s.problem_solved} for s in skills}
        for _ev in _evts:
            for _ph in ("diagnose", "treat", "prevent"):
                for _sk in _ev.get("phases", {}).get(_ph, []):
                    _d = _sm.get(_sk.get("skill_id", ""), {})
                    if _d:
                        _sk.setdefault("title", _d.get("title", ""))
        _re = {"version": _oraw.get("version", "1.0"), "events": _evts}
        if BIZ_AXIS:
            # 症状 → 业务节点绑定：事件成员 Skill 的主归属并集（派生值，不改 ontology 真值）
            for _ev in _evts:
                _ids = [_sk.get("skill_id", "")
                        for _ph in ("diagnose", "treat", "prevent")
                        for _sk in _ev.get("phases", {}).get(_ph, [])]
                _ev["member_skill_count"] = len(_ids)
                _ev["biz_nodes"] = [{"id": nid, "name": nm, "count": cnt}
                                    for nid, cnt, nm in nodes_for_skills(BIZ_AXIS, _ids)]
            _re["axis_note"] = ("biz_nodes 由 config/skill_biz_map.yaml 现算；"
                                "未裁决卡与能力道（cvs/cross_cutting）不产生节点。")
        write_file(out / "assets" / "risk-events.json", json.dumps(_re, ensure_ascii=False, indent=2))
        write_file(out / "assets" / "risk-events.js", "window.RISK_EVENTS = " + json.dumps(_re, ensure_ascii=False) + ";")

    write_file(out / "assets" / "style.css",  build_css())
    write_file(out / "assets" / "search.js",  build_search_js())
    write_file(out / "assets" / "graph.js",   build_graph_js())
    write_file(out / "assets" / "ego-graph.js", build_ego_graph_js())
    capability_truth = load_capability_truth()
    write_file(out / "assets" / "capabilities.json", json.dumps(capability_truth, ensure_ascii=False, indent=2))
    write_file(out / "assets" / "capability-gate.js", build_capability_gate_js())
    write_file(out / "assets" / "chat-page.js", build_chat_page_js())
    write_file(out / "chat.html", render_chat_page(skill_count=skill_count, graph_build_id=runtime_skill_graph["graph_build_id"]))
    write_file(out / "capabilities.html", render_capabilities_page())
    write_file(out / "diagnostic.html", render_diagnostic_page(skill_count=skill_count, build_ts=build_ts))

    # ── Commercial homepage: evidence-first diagnosis ──
    write_file(out / "index.html", marketing_page(
        "证据型业务诊断",
        render_index(
            skill_count,
            domain_count,
            edge_count,
            domains,
            skills,
            len(WORKFLOW_RULES),
            build_date=build_time.strftime("%Y-%m-%d"),
        ),
    ))

    # ── Skill pages ──
    for skill in skills:
        write_file(out / "skills" / f"{skill.skill_id}.html", render_skill_page(skill))
    all_cards = "".join(render_skill_card(skill, "../") for skill in skills)
    domain_opts = "".join(
        f"<option value='{html.escape(d)}'>{html.escape(d)}</option>"
        for d in sorted({s.domain_dir for s in skills})
    )
    filter_bar = f"""
<div class="filter-bar">
  <select id="filter-domain" class="filter-select">
    <option value="">全部领域</option>{domain_opts}
  </select>
  <select id="filter-diff" class="filter-select">
    <option value="">全部难度</option>
    <option value="L1 入门">L1 入门</option>
    <option value="L2 基础">L2 基础</option>
    <option value="L3 进阶">L3 进阶</option>
    <option value="L4 高阶">L4 高阶</option>
    <option value="L5 专家">L5 专家</option>
  </select>
  <span class="filter-hint muted" id="filter-count"></span>
</div>
<div id="skill-pg-bar" class="pg-bar"></div>
<script>
(function(){{
  var PAGE=48;var cur=1;
  function getVisible(){{return Array.from(document.querySelectorAll('#skill-card-grid .skill-card')).filter(function(c){{return c.style.display!=='none';}});}}
  function renderPager(total){{
    var pages=Math.ceil(total/PAGE);
    var bar=document.getElementById('skill-pg-bar');
    if(!bar)return;
    if(pages<=1){{bar.innerHTML='';return;}}
    var html='<div class="pg-inner">';
    html+='<button class="pg-btn" onclick="window._pgGo('+(cur-1)+')" '+(cur<=1?'disabled':'')+'>‹ 上一页</button>';
    for(var p=1;p<=pages;p++){{
      if(pages>8&&p>2&&p<pages-1&&Math.abs(p-cur)>1){{
        if(p===3||p===pages-2)html+='<span class="pg-ellipsis">…</span>';
        continue;
      }}
      html+='<button class="pg-btn'+(p===cur?' pg-active':'')+'" onclick="window._pgGo('+p+')">'+p+'</button>';
    }}
    html+='<button class="pg-btn" onclick="window._pgGo('+(cur+1)+')" '+(cur>=pages?'disabled':'')+'>下一页 ›</button>';
    html+='<span class="pg-info">第'+cur+'/'+pages+'页 · 共'+total+'个</span>';
    html+='</div>';
    bar.innerHTML=html;
  }}
  function applyPage(){{
    var all=getVisible();
    var start=(cur-1)*PAGE;
    all.forEach(function(c,i){{c.style.display=(i>=start&&i<start+PAGE)?'':'none';}});
    renderPager(all.length);
    window.scrollTo({{top:0,behavior:'smooth'}});
  }}
  window._pgGo=function(p){{
    var all=getVisible();
    var pages=Math.ceil(all.length/PAGE);
    cur=Math.max(1,Math.min(p,pages));
    all.forEach(function(c){{c.style.display='';}});
    applyPage();
  }};
  function applyCardFilters(){{
    cur=1;
    var domSel=document.getElementById('filter-domain');
    var diffSel=document.getElementById('filter-diff');
    var dom=domSel?domSel.value:'';
    var diff=diffSel?diffSel.value:'';
    var cards=document.querySelectorAll('#skill-card-grid .skill-card');
    cards.forEach(function(c){{
      var matchDom=!dom||c.dataset.domain===dom;
      var matchDiff=!diff||!c.dataset.diff||c.dataset.diff===diff;
      c.style.display=(matchDom&&matchDiff)?'':'none';
    }});
    var hint=document.getElementById('filter-count');
    var vis=getVisible().length;
    if(hint){{hint.textContent=(dom||diff)?('\u663e\u793a '+vis+' / '+cards.length+' \u4e2a'):('');}}
    applyPage();
  }}
  ['filter-domain','filter-diff'].forEach(function(id){{
    var el=document.getElementById(id);
    if(el)el.addEventListener('change',applyCardFilters);
  }});
  document.addEventListener('DOMContentLoaded',applyCardFilters);
}})();
</script>
<style>
.pg-bar{{margin:16px 0 8px}}
.pg-inner{{display:flex;align-items:center;gap:4px;flex-wrap:wrap}}
.pg-btn{{min-width:36px;height:32px;padding:0 10px;border:1px solid #E5E5E5;border-radius:4px;background:#fff;color:#555;font-size:12px;cursor:pointer;transition:all .12s}}
.pg-btn:hover:not([disabled]){{border-color:#0C0C0C;color:#0C0C0C}}
.pg-btn.pg-active{{background:#0C0C0C;border-color:#0C0C0C;color:#fff;font-weight:600}}
.pg-btn[disabled]{{opacity:.35;cursor:not-allowed}}
.pg-ellipsis{{color:#aaa;padding:0 4px}}
.pg-info{{font-size:12px;color:#999;margin-left:8px}}
</style>"""
    skill_index_evidence = render_evidence_statement(
        statement_id="skills:index:commercial-scope",
        statement_type="example",
        text="Skill 索引卡与搜索预览中的业务映射、ROI 和时效均为待验证内容。",
        source="paper2skills-vault/Skill-*.md#business-value",
        status="review_required",
        boundary="索引用于检索，不构成客户根因、效果或收益证明。",
        surface="skill-card",
        commercial=True,
        compact=True,
    )
    write_file(out / "skills" / "index.html", html_page(
        "全部 Skills",
        f"<h1>全部 Skills</h1>\n<p class='page-lead'>从当前知识库中查找业务场景对应的方法卡；论文映射、量化目标与案例均需按声明状态复核。</p>\n{skill_index_evidence}\n{filter_bar}<h2 style='position:absolute;width:1px;height:1px;overflow:hidden;clip:rect(0,0,0,0)'>技能卡片目录</h2><div class='cards' id='skill-card-grid'>{all_cards}</div>",
        "../",
        active_nav="skills",
    ))

    # ── Domain pages ──
    domain_index_cards: list[str] = []
    for domain in domains:
        domain_skills = [s for s in skills if s.domain_dir == domain["vault_dir"]]
        cards = "".join(render_skill_card(s, "../") for s in domain_skills)
        title = domain["vault_dir"]
        domain_search_bar = f"""
<div style='display:flex;align-items:center;gap:10px;margin:12px 0 8px'>
  <input id='domain-search' placeholder='在 {html.escape(title)} 中搜索…' autocomplete='off'
    style='flex:1;max-width:340px;padding:8px 14px;border:1px solid #e2e8f0;border-radius:8px;font-size:14px'>
  <span class='muted' id='domain-count' style='font-size:13px'></span>
</div>
<div id="dom-pg-bar" class="pg-bar"></div>
<script>
(function(){{
  var PAGE=40;var cur=1;
  function getVis(){{return Array.from(document.querySelectorAll('.cards .skill-card')).filter(function(c){{return c.style.display!=='none';}});}}
  function renderPager(total){{
    var pages=Math.ceil(total/PAGE);
    var bar=document.getElementById('dom-pg-bar');if(!bar)return;
    if(pages<=1){{bar.innerHTML='';return;}}
    var h='<div class="pg-inner">';
    h+='<button class="pg-btn" onclick="window._dpg('+(cur-1)+')" '+(cur<=1?'disabled':'')+'>‹</button>';
    for(var p=1;p<=pages;p++){{
      if(pages>8&&p>2&&p<pages-1&&Math.abs(p-cur)>1){{if(p===3||p===pages-2)h+='<span class="pg-ellipsis">…</span>';continue;}}
      h+='<button class="pg-btn'+(p===cur?' pg-active':'')+'" onclick="window._dpg('+p+')">'+p+'</button>';
    }}
    h+='<button class="pg-btn" onclick="window._dpg('+(cur+1)+')" '+(cur>=pages?'disabled':'')+'>›</button>';
    h+='<span class="pg-info">第'+cur+'/'+pages+'页 · 共'+total+'个</span></div>';
    bar.innerHTML=h;
  }}
  function applyPage(){{
    var all=getVis();
    var s=(cur-1)*PAGE;
    all.forEach(function(c,i){{c.style.display=(i>=s&&i<s+PAGE)?'':'none';}});
    renderPager(all.length);
  }}
  window._dpg=function(p){{
    var all=getVis();
    var pages=Math.ceil(all.length/PAGE);
    cur=Math.max(1,Math.min(p,pages));
    all.forEach(function(c){{c.style.display='';}});
    applyPage();
    window.scrollTo({{top:0,behavior:'smooth'}});
  }};
  var inp=document.getElementById('domain-search');
  var cnt=document.getElementById('domain-count');
  if(!inp)return;
  inp.addEventListener('input',function(){{
    cur=1;
    var q=this.value.trim().toLowerCase();
    document.querySelectorAll('.cards .skill-card').forEach(function(c){{
      c.style.display=(!q||(c.textContent||'').toLowerCase().includes(q))?'':'none';
    }});
    var vis=getVis().length;
    if(cnt)cnt.textContent=q?('\u663e\u793a '+vis+' / '+document.querySelectorAll('.cards .skill-card').length+' \u4e2a'):'';
    applyPage();
  }});
  document.addEventListener('DOMContentLoaded',applyPage);
}})();
</script>"""
        write_file(
            out / "domains" / f"{slugify(title)}.html",
            html_page(title,
                      f"<h1>{html.escape(title)}</h1>"
                      f"<p>{html.escape(domain.get('description',''))}</p>"
                      f"{domain_search_bar}"
                      f"<h2 style='position:absolute;width:1px;height:1px;overflow:hidden;clip:rect(0,0,0,0)'>领域技能列表</h2><div class='cards'>{cards}</div>",
                      "../"),
        )

        # DOMAIN_CARD_CONFIG, make_pattern_svg, svg_to_css_bg 已在全局定义

        biz_label = DOMAIN_BIZ_LABELS.get(title, "")
        cfg = DOMAIN_CARD_CONFIG.get(title, {"color": "#A8485B", "bg": "#FAF6F5", "num": "00", "icon": "", "pattern": "dots"})
        c = cfg["color"]; bg = cfg["bg"]; num = cfg["num"]; icon = cfg["icon"]
        pattern_svg = make_pattern_svg(cfg["pattern"], c)
        bg_svg = svg_to_css_bg(pattern_svg)
        domain_index_cards.append(
            f"<a class='gallery-card domain-gallery-card' href='{slugify(title)}.html' "
            f"style='--card-color:{c};--card-bg:{bg}'>"
            f"<div class='gallery-card-bg' style='background-image:{bg_svg}'></div>"
            f"<div class='gallery-card-body'>"
            f"<div class='gallery-card-num'>{num}</div>"
            f"<div class='gallery-card-icon'>{icon}</div>"
            f"<div class='gallery-card-title'>{html.escape(title.split('-', 1)[-1] if '-' in title else title)}</div>"
            f"<div class='gallery-card-desc'>{html.escape(biz_label)}</div>"
            f"</div>"
            f"<div class='gallery-card-footer'>"
            f"<span class='gallery-card-count'>{len(domain_skills)}</span>"
            f"<span class='gallery-card-unit'>Skills</span>"
            f"</div>"
            f"</a>"
        )
    write_file(
        out / "domains" / "index.html",
        render_domain_index_page(domain_index_cards, domain_count),
    )

    # ── P3 业务轴投影（节点页 /business/*.html） ──
    biz_axis_report: dict[str, Any] = {"status": "missing_inputs",
                                       "note": "config/skill_biz_map.yaml 或 biz_nodes_catalog.yaml 缺失，"
                                               "业务轴页面与 Skill 页条带均未生成"}
    if BIZ_AXIS:
        skill_by_id = {s.skill_id: s for s in skills}
        axis_ids = set(BIZ_AXIS["skills"])
        unadjudicated = sorted(sid for sid in skill_by_id if sid not in axis_ids)

        def _axis_title(sid: str) -> str:
            sk = skill_by_id.get(sid)
            return (sk.title if sk else sid)

        def _axis_href(sid: str) -> str | None:
            return f"../skills/{sid}.html" if sid in skill_by_id else None

        def _axis_card(sid: str) -> str:
            sk = skill_by_id.get(sid)
            if sk is None:
                return (f"<div class='skill-card'><h3>{html.escape(sid)}</h3>"
                        f"<p class='muted'>真值表里有这条记录，但站点没有对应卡片页 —— 说明卡片缺失或改名未同步。</p></div>")
            return render_skill_card(sk, "../")

        biz_index_evidence = render_evidence_statement(
            statement_id="business:index:projection-scope",
            statement_type="fact",
            text="本页的节点数与主/辅归属条数，由 config/skill_biz_map.yaml 与 biz_nodes_catalog.yaml 在构建时现场计算。",
            source="config/skill_biz_map.yaml",
            status="verified",
            boundary=(
                "这些是标注计数，不是客户覆盖率，也不是商业效果。"
                "卡片自带的 ROI、百分比与年化金额仍是论文方法到业务场景的估算，"
                "不因为进入业务轴投影就获得任何验证。"
            ),
            surface="business-index",
            compact=True,
        )
        write_file(
            out / "business" / "index.html",
            html_page("业务轴总览",
                      render_biz_index_page(BIZ_AXIS, _axis_title, _axis_href, unadjudicated, "../",
                                            biz_index_evidence),
                      "../", "business"),
        )
        node_pages = 0
        for node in BIZ_AXIS["nodes"]:
            nid = node["id"]
            n_pri = len(BIZ_AXIS["primary"][nid])
            n_stub = sum(1 for s in BIZ_AXIS["primary"][nid]
                         if (BIZ_AXIS["skills"].get(s) or {}).get("card_integrity") == "stub_prod_sync")
            node_evidence = render_evidence_statement(
                statement_id=f"business:{nid}:projection-scope",
                statement_type="fact",
                text=f"本节点成员由真值表派生：主归属 {n_pri} 条，其中 prod-sync 空壳 {n_stub} 条。",
                source="config/skill_biz_map.yaml",
                status="verified",
                boundary=(
                    "成员数反映标注情况，不反映该节点的业务重要性或落地程度；"
                    "空壳卡内容未重建，计入分母会虚增覆盖，因此单独扣除并标注。"
                ),
                surface="business-node",
                compact=True,
            )
            write_file(
                out / "business" / f"{nid}.html",
                html_page(f"{nid} {node['name']}",
                          render_biz_node_page(node, BIZ_AXIS, _axis_card, _axis_title, _axis_href, "../",
                                               node_evidence),
                          "../", "business"),
            )
            node_pages += 1

        # ── P3 第二刀：/roles/（岗位与专业责任节点） ──
        roles_ev = render_evidence_statement(
            statement_id="roles:index:projection-scope",
            statement_type="fact",
            text="岗位视图由 biz_nodes_catalog 的 role_node / lead_agt / contrib_agt 与真值表主归属派生。",
            source="config/biz_nodes_catalog.yaml",
            status="verified",
            boundary=(
                "可调用 Skill 数反映标注情况，不是岗位胜任度，也不构成业务动作授权；"
                "岗位名称与编制的真值在外部 AI-Native-Organization ROSTER.md，本项目不复制名单。"
            ),
            surface="roles-index",
            compact=True,
        )
        write_file(
            out / "roles" / "index.html",
            html_page("岗位与专业责任节点", render_roles_index_page(BIZ_AXIS, "../", roles_ev), "../", "roles"),
        )
        from builders.experts_view import render_experts_index_page
        experts_ev = render_evidence_statement(
            statement_id="experts:index:projection-scope",
            statement_type="fact",
            text="3+50 数字专家视图由 orgmap_experts_3plus50.json、biz_nodes_catalog、真值表主归属与卡片 expert_seats 派生。",
            source="config/orgmap_experts_3plus50.json",
            status="verified",
            boundary=(
                "本页统计每位数字专家关联的 Skill 数量与画布归属，"
                "不代表岗位胜任度或自动执行授权；所有高危动作仍受 L4 人工门控约束。"
            ),
            surface="experts-index",
            compact=True,
        )
        experts_html = experts_ev + render_experts_index_page(
            _pathlib.Path(__file__).resolve().parent / "config",
            _pathlib.Path(__file__).resolve().parents[3] / "paper2skills-vault",
            BIZ_AXIS,
            _axis_title,
            _axis_href,
        )
        write_file(
            out / "experts" / "index.html",
            html_page("3+50 数字专家业务全景分类", experts_html, "../", "roles"),
        )
        role_pages = 0
        for rid in sorted(BIZ_AXIS["role_names"]):
            rnodes = BIZ_AXIS["by_role"].get(rid) or []
            r_ids = [s for nid in rnodes for s in BIZ_AXIS["primary"][nid]]
            role_ev = render_evidence_statement(
                statement_id=f"roles:{rid}:projection-scope",
                statement_type="fact",
                text=f"本责任节点覆盖 {len(rnodes)} 个业务节点、{len(r_ids)} 条主归属 Skill。",
                source="config/biz_nodes_catalog.yaml",
                status="verified",
                boundary="这是知识可达性清单，不是岗位授权，也不表示该岗位已使用这些知识。",
                surface="roles-page",
                compact=True,
            )
            write_file(
                out / "roles" / f"{rid}.html",
                html_page(f"{rid} {(BIZ_AXIS['role_names'][rid] or {}).get('name', '')}",
                          render_role_page(rid, BIZ_AXIS, _axis_card, _axis_title, _axis_href, "../", role_ev),
                          "../", "roles"),
            )
            role_pages += 1

        # ── P3 第二刀：/value-stream/（12 流 + 21 链 + Agent 落点） ──
        muted_no_node = "<span class='muted'>无可定位业务节点（成员多为未裁决或能力道）</span>"
        agent_rows_list = []
        for ag in AGENT_CATALOG:
            ids = ag.get("linked_skills") or []
            node_hits = nodes_for_skills(BIZ_AXIS, ids)
            mapped = sum(1 for s in ids if s in BIZ_AXIS["skills"])
            chips = "".join(
                f"<a class='bz-chip' href='../business/{html.escape(nid)}.html'>{html.escape(nid)} "
                f"{html.escape(nm)}<i class='bz-mini'>{cnt}</i></a>"
                for nid, cnt, nm in node_hits[:5]) or muted_no_node
            agent_rows_list.append(
                f"<tr><td><code>{html.escape(str(ag.get('id', '')))}</code></td>"
                f"<td>{html.escape(str(ag.get('category') or ''))}</td>"
                f"<td class='bz-num'>{len(ids)}</td><td class='bz-num'>{mapped}</td>"
                f"<td><div class='bz-chips'>{chips}</div></td></tr>")
        agent_rows = (
            "<p class='page-lead'>26 个 Agent 的 <code>linked_skills</code> 落到哪些业务节点——"
            "由真值表现算的<b>只读派生视图</b>，未改动 <code>agents_data.py</code> 的任何定义。"
            "落点分散的 Agent 仍是需人裁定的画像问题（门禁 <code>[HR7-REVIEW]</code> 清单），"
            "本页不替它收敛。</p>"
            "<table class='bz-table'><thead><tr><th>Agent</th><th>分类</th><th>引用 Skill</th>"
            "<th>已裁决</th><th>主要落点节点（top 5）</th></tr></thead>"
            f"<tbody>{''.join(agent_rows_list)}</tbody></table>")

        vs_ev = render_evidence_statement(
            statement_id="value-stream:index:projection-scope",
            statement_type="fact",
            text="价值流与经营链的成员数由 skill_biz_map 的 value_stream 与 chain_gate 字段现算。",
            source="config/skill_biz_map.schema.yaml",
            status="verified",
            boundary=(
                "标注数不等于该流的完成度，也不表示关口已通过；"
                "链级 G-01…G-05 关口在 59 节点目录中未定义（HR-6 冻结），本页不推断进度。"
            ),
            surface="value-stream-index",
            compact=True,
        )
        write_file(
            out / "value-stream" / "index.html",
            html_page("价值流与经营链",
                      render_vs_index_page(BIZ_AXIS, "../", vs_ev, agent_rows), "../", "value-stream"),
        )
        stream_pages = chain_pages = 0
        for code in sorted(BIZ_AXIS["value_streams"]):
            recs = (BIZ_AXIS["by_stream"].get(code) or {}).get("records") or []
            ev = render_evidence_statement(
                statement_id=f"value-stream:{code}:projection-scope",
                statement_type="fact",
                text=f"显式标注本流的记录 {len(recs)} 条。",
                source="config/skill_biz_map.yaml",
                status="verified",
                boundary="bvs 车道记录按契约不强制填 value_stream，因此 0 条标注不代表本流没有知识。",
                surface="value-stream-page",
                compact=True,
            )
            write_file(
                out / "value-stream" / f"{code}.html",
                html_page(f"{code} {(BIZ_AXIS['value_streams'][code] or {}).get('name', '')}",
                          render_stream_page(code, BIZ_AXIS, _axis_title, _axis_href, "../", ev),
                          "../", "value-stream"),
            )
            stream_pages += 1
        for code in sorted(BIZ_AXIS["chains"]):
            recs = (BIZ_AXIS["by_chain"].get(code) or {}).get("records") or []
            ev = render_evidence_statement(
                statement_id=f"chain:{code}:projection-scope",
                statement_type="fact",
                text=f"挂在本链上的记录 {len(recs)} 条，全部停在链级 J-xx（无 G 级关口标注）。",
                source="config/skill_biz_map.yaml",
                status="verified",
                boundary="关口级归属未落地：G-01…G-05 在 59 节点目录中未定义（HR-6），不得由本页推断链的完成度。",
                surface="value-stream-page",
                compact=True,
            )
            write_file(
                out / "value-stream" / f"{code}.html",
                html_page(f"{code} {BIZ_AXIS['chains'][code]}",
                          render_chain_page(code, BIZ_AXIS, _axis_title, _axis_href, "../", ev),
                          "../", "value-stream"),
            )
            chain_pages += 1

        listed_primary = sum(len(v) for v in BIZ_AXIS["primary"].values())
        mapped_primary = sum(1 for r in BIZ_AXIS["skills"].values() if r.get("biz_primary"))
        assert node_pages == BIZ_AXIS["counts"]["nodes_total"], f"节点页数 {node_pages} ≠ 目录 {BIZ_AXIS['counts']['nodes_total']}"
        assert listed_primary == mapped_primary, f"节点页主归属合计 {listed_primary} ≠ 真值表 {mapped_primary}（投影与真值分叉）"
        assert role_pages == len(BIZ_AXIS["role_names"]), f"责任节点页 {role_pages} ≠ 契约 {len(BIZ_AXIS['role_names'])}"
        assert stream_pages == BIZ_AXIS["counts"]["streams_total"], f"流页 {stream_pages} ≠ 契约 {BIZ_AXIS['counts']['streams_total']}"
        assert chain_pages == BIZ_AXIS["counts"]["chains_total"], f"链页 {chain_pages} ≠ 契约 {BIZ_AXIS['counts']['chains_total']}"
        assert sum(len(v["records"]) for v in BIZ_AXIS["by_chain"].values()) == BIZ_AXIS["counts"]["chain_records_total"]
        biz_axis_report = {
            "status": "built",
            "node_pages": node_pages,
            "nodes_with_primary": BIZ_AXIS["counts"]["nodes_with_primary"],
            "nodes_empty": BIZ_AXIS["counts"]["nodes_empty"],
            "adjudicated": BIZ_AXIS["counts"]["adjudicated"],
            "cards_effective": BIZ_AXIS["counts"]["cards_effective"],
            "stubs_in_map": BIZ_AXIS["counts"]["stubs_in_map"],
            "by_lane": BIZ_AXIS["counts"]["by_lane"],
            "listed_primary_on_nodes": listed_primary,
            "skill_strips_total": len(skills),
            "unadjudicated_cards": len(unadjudicated),
            "low_conf_review": BIZ_AXIS["counts"]["low_conf"],
            "roles_pages": role_pages,
            "role_skill_links_total": sum(len(BIZ_AXIS["primary"][nid])
                                          for ids in BIZ_AXIS["by_role"].values() for nid in ids),
            "stream_pages": stream_pages,
            "chain_pages": chain_pages,
            "stream_records_total": BIZ_AXIS["counts"]["stream_records_total"],
            "chain_records_total": BIZ_AXIS["counts"]["chain_records_total"],
            "agts_referenced": BIZ_AXIS["counts"]["agts_referenced"],
        }
        print(f"[business-axis] {node_pages} 节点页 / 主归属 {listed_primary} 条 / "
              f"未裁决 {len(unadjudicated)} 张 / 空壳 {BIZ_AXIS['counts']['stubs_in_map']} 张（已从有效分母扣除）")
        print(f"[roles] {role_pages} 责任节点页 / 引用岗 {BIZ_AXIS['counts']['agts_referenced']} 个；"
              f"[value-stream] {stream_pages} 流页 + {chain_pages} 链页 / "
              f"流标注 {BIZ_AXIS['counts']['stream_records_total']} 条 / 链标注 {BIZ_AXIS['counts']['chain_records_total']} 条")

    # ── Topic pages ──
    all_topics = sorted({topic for s in skills for topic in s.topics})

    # ── 主题卡片颜色配置 (使用全局变量) ──
    # TOPIC_CARD_COLORS 和 _TOPIC_PATTERNS 已定义在全局

    topic_cards: list[str] = []
    for _ti, topic in enumerate(all_topics):
        topic_skills = [s for s in skills if topic in s.topics]
        cards = "".join(render_skill_card(s, "../") for s in topic_skills)
        path = f"{slugify(topic)}.html"
        topic_search = (
            "<input id='topic-search' placeholder='在 " + html.escape(topic) + " 中搜索…'"
            " style='max-width:320px;padding:8px 14px;border:1px solid #e2e8f0;"
            "border-radius:8px;font-size:14px;margin:10px 0 16px;display:block'>"
            "<script>(function(){var inp=document.getElementById('topic-search');"
            "var cs=document.querySelectorAll('.cards .skill-card');"
            "if(!inp)return;inp.addEventListener('input',function(){"
            "var q=this.value.trim().toLowerCase();"
            "cs.forEach(function(c){c.style.display=(!q||(c.textContent||'').toLowerCase().includes(q))?'':'none';});"
            "});})()</script>"
        )
        write_file(out / "topics" / path, html_page(
            topic,
            f"<h1>{html.escape(topic)}</h1>{topic_search}<h2 style='position:absolute;width:1px;height:1px;overflow:hidden;clip:rect(0,0,0,0)'>主题技能列表</h2><div class='cards'>{cards}</div>",
            "../",
        ))
        _tcfg = TOPIC_CARD_COLORS.get(topic, {"color": "#A8485B", "icon": ""})
        _tc = _tcfg["color"]; _ticon = _tcfg["icon"]
        _tpat = _TOPIC_PATTERNS[_ti % len(_TOPIC_PATTERNS)]
        _tsvg = make_pattern_svg(_tpat, _tc)
        _tbg  = svg_to_css_bg(_tsvg)
        topic_cards.append(
            f"<a class='gallery-card topic-gallery-card' href='{path}' style='--card-color:{_tc}'>"
            f"<div class='gallery-card-bg' style='background-image:{_tbg}'></div>"
            f"<div class='gallery-card-body'>"
            f"<div class='gallery-card-icon gallery-card-icon-lg'>{_ticon}</div>"
            f"<div class='gallery-card-title'>{html.escape(topic)}</div>"
            f"</div>"
            f"<div class='gallery-card-footer'>"
            f"<span class='gallery-card-count'>{len(topic_skills)}</span>"
            f"<span class='gallery-card-unit'>Skills</span>"
            f"</div>"
            f"</a>"
        )
    write_file(
        out / "topics" / "index.html",
        render_topic_index_page(topic_cards),
    )
    # ── Workflow pages (Phase 2B: YAML-first, keyword fallback) ──
    skill_lookup = {s.skill_id: s for s in skills}
    # WF_CARD_CONFIG 等已在全局定义

    workflow_cards: list[str] = []
    for _wfi, workflow_name in enumerate(WORKFLOW_RULES):
        slug_path = f"{slugify(workflow_name)}.html"
        wf_id = slugify(workflow_name).split("-")[0] + "-" + slugify(workflow_name).split("-")[1]

        if wf_defs and wf_id in wf_defs:
            page_html = render_workflow_page(wf_defs[wf_id], skill_lookup)
        else:
            wf_skills = [s for s in skills if workflow_name in s.workflows]
            cards = "".join(render_skill_card(s, "../") for s in wf_skills)
            page_html = html_page(
                workflow_name,
                f"<h1>{html.escape(workflow_name)}</h1>"
                f"<p class='muted'>按业务流程推荐的 Skill 链。</p>"
                f"<div class='cards'>{cards}</div>",
                "../",
            )
            wf_skills_for_count = wf_skills

        write_file(out / "workflows" / slug_path, page_html)
        _wf_steps_dict = wf_defs.get(wf_id, {})
        wf_skill_count = len(_wf_steps_dict.get("steps", [])) or len([s for s in skills if workflow_name in s.workflows])
        
        _wcfg = WF_CARD_CONFIG.get(workflow_name, {
            "color": _WF_DEFAULT_COLORS[_wfi % len(_WF_DEFAULT_COLORS)],
            "icon": "",
            "pattern": _WF_PATTERNS[_wfi % len(_WF_PATTERNS)]
        })
        _wc = _wcfg["color"]; _wicon = _wcfg["icon"]; _wpat = _wcfg["pattern"]
        _wsvg = make_pattern_svg(_wpat, _wc)
        _wbg  = svg_to_css_bg(_wsvg)
        # 提取WF编号
        _wf_num = workflow_name.split(" ")[0] if " " in workflow_name else workflow_name[:4]
        _wf_title = workflow_name.split(" ", 1)[1] if " " in workflow_name else workflow_name
        workflow_cards.append(
            f"<a class='gallery-card wf-gallery-card' href='{slug_path}' style='--card-color:{_wc}'>"
            f"<div class='gallery-card-bg' style='background-image:{_wbg}'></div>"
            f"<div class='gallery-card-body'>"
            f"<div class='gallery-card-num gallery-card-num-sm'>{_wf_num}</div>"
            f"<div class='gallery-card-icon'>{_wicon}</div>"
            f"<div class='gallery-card-title'>{html.escape(_wf_title)}</div>"
            f"</div>"
            f"<div class='gallery-card-footer'>"
            f"<span class='gallery-card-count'>{wf_skill_count}</span>"
            f"<span class='gallery-card-unit'>步骤</span>"
            f"</div>"
            f"</a>"
        )
    write_file(
        out / "workflows" / "index.html",
        render_workflow_index_page(workflow_cards),
    )

    # ── Skills Graph (Phase 3D: D3 visualisation) ──
    write_file(out / "graph" / "overview.html", render_graph_page(skill_count, edge_count, build_ts))

    # ── CEO Roadmap whitepaper ──
    write_file(out / "ai-roadmap.html", render_roadmap_page(skill_lookup, skill_count=skill_count))
    write_file(out / "maturity-report.html", render_maturity_report(skill_count=skill_count, edge_count=edge_count, domain_count=domain_count))
    write_file(out / "agents.html", render_agents_page(skill_lookup))
    write_file(out / "agent-report.html", render_agent_report_page())
    write_file(out / "pricing.html", render_pricing_page(skill_count=skill_count))
    write_file(out / "settings.html", render_settings_page())
    write_file(out / "privacy.html", render_privacy_page())
    write_file(out / "solutions" / "index.html", render_solutions_index(total_skill_count=skill_count))
    for sol in SOLUTIONS_CATALOG:
        write_file(out / "solutions" / f"{sol['id']}.html", render_solution_detail(sol, total_skill_count=skill_count))

    # ── toB Scene Playbooks (Phase F) ──
    for pb in TOB_PLAYBOOKS:
        write_file(
            out / "playbooks" / f"{pb['id']}.html",
            render_tob_playbook(pb, skill_lookup),
        )
    def _pb_card(pb: dict) -> str:
        pb_id = pb["id"]
        name  = html.escape(pb["name"])
        tag   = html.escape(pb.get("tag", ""))
        desc  = html.escape(pb["desc"])
        total_steps = len(pb.get("steps", []))

        # Gallery卡片配置
        cfg  = PB_CARD_CONFIG.get(pb_id, {"color": "#555", "pattern": "dots", "num": "??"})
        c    = cfg["color"]
        num  = cfg["num"]
        pat  = cfg["pattern"]
        bg_svg = svg_to_css_bg(make_pattern_svg(pat, c))

        # 使用现有 svg_icon（已是 24px SVG）
        icon_svg = pb.get("svg_icon", "")

        return (
            f"<a class='gallery-card pb-gallery-card' href='{pb_id}.html' "
            f"data-tag='{tag}' style='--card-color:{c}'>"
            f"<div class='gallery-card-bg' style='background-image:{bg_svg}'></div>"
            f"<div class='gallery-card-body'>"
            f"<div class='pb-gallery-num'>{num}</div>"
            f"<div class='pb-gallery-icon' style='color:{c}'>{icon_svg}</div>"
            f"<div class='gallery-card-title'>{name}</div>"
            f"<div class='pb-gallery-tag'>{tag}</div>"
            f"</div>"
            f"<div class='gallery-card-footer'>"
            f"<span class='gallery-card-count'>{total_steps}</span>"
            f"<span class='gallery-card-unit'>步骤</span>"
            f"<div id='prog-{pb_id}' class='pb-gallery-prog'></div>"
            f"</div>"
            f"</a>"
            f"<script>(function(){{"
            f"var done=JSON.parse(localStorage.getItem('pb_progress_{pb_id}')||'[]');"
            f"var el=document.getElementById('prog-{pb_id}');"
            f"if(el&&done.length>0){{"
            f"var pct=Math.round(done.length/{total_steps}*100);"
            f"el.innerHTML='<div style=\"width:'+pct+'%;height:2px;background:{c};border-radius:2px\"></div>';"
            f"}}}})();</script>"
        )

    tob_index_cards = "".join(_pb_card(pb) for pb in TOB_PLAYBOOKS)
    pb_search_bar = """<div style='margin:12px 0 20px;display:flex;flex-wrap:wrap;gap:8px;align-items:center'>
  <input id='pb-search' placeholder='搜索手册名称…' autocomplete='off'
    style='padding:8px 14px;border:1px solid #e2e8f0;border-radius:8px;font-size:14px;min-width:200px'>
  <button class='pb-tag-btn active' data-tag='' onclick='pbFilter("")'
    style='padding:5px 14px;border-radius:20px;border:1px solid #e2e8f0;background:#f8fafc;cursor:pointer;font-size:12px;font-weight:600'>全部</button>
  <button class='pb-tag-btn' data-tag='供应链' onclick='pbFilter("供应链")'
    style='padding:5px 14px;border-radius:20px;border:1px solid #e2e8f0;background:#f8fafc;cursor:pointer;font-size:12px'>供应链</button>
  <button class='pb-tag-btn' data-tag='广告' onclick='pbFilter("广告")'
    style='padding:5px 14px;border-radius:20px;border:1px solid #e2e8f0;background:#f8fafc;cursor:pointer;font-size:12px'>广告</button>
  <button class='pb-tag-btn' data-tag='合规' onclick='pbFilter("合规")'
    style='padding:5px 14px;border-radius:20px;border:1px solid #e2e8f0;background:#f8fafc;cursor:pointer;font-size:12px'>合规风控</button>
  <button class='pb-tag-btn' data-tag='选品' onclick='pbFilter("选品")'
    style='padding:5px 14px;border-radius:20px;border:1px solid #e2e8f0;background:#f8fafc;cursor:pointer;font-size:12px'>选品增长</button>
  <button class='pb-tag-btn' data-tag='Agent' onclick='pbFilter("Agent")'
    style='padding:5px 14px;border-radius:20px;border:1px solid #e2e8f0;background:#f8fafc;cursor:pointer;font-size:12px'>AI Agent</button>
  <button class='pb-tag-btn' data-tag='客服' onclick='pbFilter("客服")'
    style='padding:5px 14px;border-radius:20px;border:1px solid #e2e8f0;background:#f8fafc;cursor:pointer;font-size:12px'>客服运营</button>
  <a href='progress.html' style='margin-left:auto;display:inline-flex;align-items:center;gap:5px;padding:6px 14px;background:var(--panel);color:var(--ink-2);border:1px solid var(--line-strong);border-radius:6px;font-size:12.5px;font-weight:600;text-decoration:none'>本地进度看板</a>
</div>
<script>
(function(){
  var bizCards = [];
  var searchInput = document.getElementById('pb-search');
  var currentTag = '';
  function initCards() {
    bizCards = Array.from(document.querySelectorAll('.gallery-grid .pb-gallery-card'));
  }
  function applyFilter() {
    var q = searchInput ? searchInput.value.trim().toLowerCase() : '';
    bizCards.forEach(function(c) {
      var tagMatch = !currentTag || (c.dataset.tag||'').includes(currentTag);
      var textMatch = !q || (c.textContent||'').toLowerCase().includes(q);
      c.style.display = (tagMatch && textMatch) ? '' : 'none';
    });
  }
  window.pbFilter = function(tag) {
    currentTag = tag;
    document.querySelectorAll('.pb-tag-btn').forEach(function(b) {
      var isActive = b.dataset.tag === tag;
      b.style.background = isActive ? 'var(--accent)' : '#f8fafc';
      b.style.color = isActive ? '#fff' : '';
      b.style.borderColor = isActive ? 'var(--accent)' : '#e2e8f0';
    });
    applyFilter();
  };
  if(searchInput) searchInput.addEventListener('input', applyFilter);
  document.addEventListener('DOMContentLoaded', function() {
    initCards();
  });
  if(document.readyState !== 'loading') initCards();
})();
</script>"""
    playbook_index_evidence = render_evidence_statement(
        statement_id="playbook:index:commercial-scope",
        statement_type="example",
        text="场景手册中的步骤、时效与预期 ROI 均为待企业数据验证的配置侧示例。",
        source="config/playbooks_data.py#TOB_PLAYBOOKS",
        status="review_required",
        boundary="手册索引不代表已经执行、取得收益或形成客户案例。",
        surface="playbook",
        commercial=True,
        compact=True,
    )
    write_file(out / "playbooks" / "index.html", html_page(
        "场景手册",
        "<h1>场景手册</h1>"
        "<p class='page-lead'>按业务场景浏览分步操作、所需数据与待复核结果；页面不表示手册已经在企业环境执行。</p>"
        f"{playbook_index_evidence}"
        "<div class='playbook-quick-tags' style='display:flex;flex-wrap:wrap;gap:8px;margin:0 0 20px'>"
        "  <span class='pq-tag'>供应链</span>"
        "  <span class='pq-tag'>广告投放</span>"
        "  <span class='pq-tag'>风险防御</span>"
        "  <span class='pq-tag'>用户增长</span>"
        "  <span class='pq-tag'>合规关税</span>"
        "  <span class='pq-tag'>搜索流量</span>"
        "</div>"
        f"{pb_search_bar}"
        f"<div class='gallery-grid'>{tob_index_cards}</div>",
        "../",
        active_nav="playbooks",
    ))

    write_file(out / "playbooks" / "progress.html", _render_playbook_progress_page(TOB_PLAYBOOKS))

    write_file(out / "README.md", "# paper2skills Playbook\n\n打开 `index.html` 浏览。\n")

    for html_file in out.rglob("*.html"):
        try:
            content = html_file.read_text(encoding="utf-8")
            new_content = content.replace(
                'playbook-data.js"',
                f'playbook-data.js?v={build_ts}"'
            ).replace(
                "playbook-data.js'",
                f"playbook-data.js?v={build_ts}'"
            )
            if new_content != content:
                write_file(html_file, new_content)
        except Exception:
            pass
    evidence_coverage = validate_generated_evidence_coverage(out, evidence_audit)
    evidence_audit["coverage"] = evidence_coverage
    evidence_audit["summary"]["generated_scope_coverage"] = evidence_coverage["result"]
    residual_metric_audit = audit_generated_residual_metrics(out)
    write_file(
        out / "assets" / "evidence-residual-audit.json",
        json.dumps(residual_metric_audit, ensure_ascii=False, indent=2),
    )
    evidence_audit["residual_metric_audit"] = {
        key: value
        for key, value in residual_metric_audit.items()
        if key != "metric_pages"
    }
    evidence_audit["summary"]["residual_metric_coverage"] = (
        residual_metric_audit["result"]
    )
    evidence_audit["summary"]["residual_metric_page_count"] = (
        residual_metric_audit["metric_page_count"]
    )
    evidence_audit["summary"]["unscoped_metric_page_count"] = (
        residual_metric_audit["unscoped_metric_page_count"]
    )
    write_full_commercial_claim_audit(out, evidence_audit)
    report = {
        "skill_pages": skill_count,
        "domains": domain_count,
        "edges": edge_count,
        "generated_at": data["generated_at"],
        "provenance": build_provenance(Path(__file__), root),
        "static_reference_contract": static_reference_contract,
        "evidence_governance": evidence_audit["summary"],
        "skill_graph_runtime": runtime_skill_graph,
        "business_axis": biz_axis_report,
    }
    assert skill_count > 1000, f"Unexpected skill count: {skill_count}"
    write_file(out / "build-report.json", json.dumps(report, ensure_ascii=False, indent=2))

    skill_index = []
    for s in skills:
        summary = " ".join(filter(None, [
            s.algorithm_summary[:150] if s.algorithm_summary else "",
            s.problem_solved[:100] if s.problem_solved else "",
        ]))
        keywords = build_search_keywords(s.tags or [], s.problem_solved or "")
        skill_index.append({
            "id": s.skill_id,
            "title": s.title,
            "domain": s.domain_dir,
            "summary": summary,
            "keywords": keywords,
        })
    write_file(out / "assets" / "skill-index.json", json.dumps(skill_index, ensure_ascii=False))
    _generate_monthly_skill_digest(skills, out, build_ts)
    import shutil as _shutil
    _seed_src = Path(__file__).parent / "scripts" / "config" / "seed_reports.json"
    if not _seed_src.exists():
        _seed_src = Path(__file__).parent / "config" / "seed_reports.json"
    if _seed_src.exists():
        _shutil.copy2(_seed_src, out / "assets" / "seed_reports.json")
    return report


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

def build(
    root: Path,
    vault: Path,
    out: Path,
    *,
    build_time: datetime | None = None,
) -> dict[str, Any]:
    resolved_build_time = build_time or resolve_build_time()
    graph  = build_graph(vault)
    skills = build_skills(root, vault, graph)
    domains = domain_dicts(root)
    wf_defs = load_workflow_defs(root)
    return render_pages(
        out,
        root,
        skills,
        domains,
        graph,
        wf_defs,
        resolved_build_time,
    )


def domain_dicts(root: Path) -> list[dict[str, Any]]:
    registry = load_domain_registry(root)
    return [
        {
            "key": entry.key,
            "vault_dir": entry.vault_dir,
            "description": entry.description,
            "skill_count": entry.skill_count,
            "code_status": entry.code_status,
        }
        for entry in registry.entries
    ]


def _post_build_patch(out: "Path") -> None:
    """Post-build patch; all templates are cleanly rendered in render_pages()."""
    del out
    return None



def main() -> int:
    parser = argparse.ArgumentParser(description="Build paper2skills static Playbook")
    parser.add_argument("--root",  default=str(BASE_DIR))
    parser.add_argument("--vault", default="paper2skills-vault")
    parser.add_argument("--out",   default="playbook")
    parser.add_argument(
        "--source-date-epoch",
        default=None,
        help=(
            "non-negative Unix timestamp used for every generated timestamp; "
            "overrides the SOURCE_DATE_EPOCH environment variable"
        ),
    )
    args = parser.parse_args()

    root  = Path(args.root).resolve()
    vault = (root / args.vault).resolve() if not Path(args.vault).is_absolute() else Path(args.vault)
    out   = (root / args.out).resolve()   if not Path(args.out).is_absolute()   else Path(args.out)
    try:
        build_time = resolve_build_time(args.source_date_epoch)
    except ValueError as exc:
        parser.error(str(exc))
    report = build(root, vault, out, build_time=build_time)
    _post_build_patch(out)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
