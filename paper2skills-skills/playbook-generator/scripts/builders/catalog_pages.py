#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import html
import json
import os
import re
import sys
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import lru_cache
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
BASE_DIR = SCRIPTS_DIR.parents[2]
for _p in (str(BASE_DIR), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import yaml as _yaml
from builders.site_config import (
    DOMAIN_CARD_CONFIG,
    PB_CARD_CONFIG,
    PlaybookSkill,
    SKILL_HANDBOOK_MAP,
    SOLUTIONS_CATALOG,
    TOB_PLAYBOOKS,
    TOPIC_CARD_COLORS,
    WF_CARD_CONFIG,
    WORKFLOW_RULES,
    _TOPIC_PATTERNS,
    _WF_DEFAULT_COLORS,
    _WF_PATTERNS,
    make_pattern_svg,
    ramp_var,
    svg_to_css_bg,
)
from builders.evidence_audit import render_evidence_statement
from builders.page_shell import html_page

def load_workflow_defs(root: Path) -> dict[str, Any]:
    """
    Load structured workflow YAML definitions from
    paper2skills-skills/paper-workflow/definitions/*.yaml
    Returns dict keyed by workflow id (e.g. "wf-b").
    Falls back to empty dict if PyYAML unavailable or no files found.
    """
    wf_dir = root / "paper2skills-skills" / "paper-workflow" / "definitions"
    if not wf_dir.exists():
        return {}
    try:
        import yaml  # type: ignore
    except ImportError:
        return {}
    defs: dict[str, Any] = {}
    for yf in sorted(wf_dir.glob("*.yaml")):
        try:
            data = yaml.safe_load(yf.read_text(encoding="utf-8"))
            if isinstance(data, dict) and "id" in data:
                data["_source_path"] = yf.relative_to(root).as_posix()
                defs[data["id"]] = data
        except Exception as e:
            import sys
            print(f"WARN: failed to load workflow YAML {yf.name}: {e}", file=sys.stderr)
    return defs


def render_workflow_step(step: dict[str, Any], skill_lookup: dict[str, "PlaybookSkill"], depth: int = 0) -> str:
    """Recursively render a workflow step as nested HTML decision tree."""
    parts: list[str] = []
    indent = "  " * depth
    name = html.escape(step.get("name", ""))
    question = html.escape(step.get("question", ""))
    context = html.escape(step.get("context", ""))

    parts.append(f'<div class="wf-step" style="--depth:{depth}">')
    if name:
        parts.append(f'  <div class="wf-step-name">{name}</div>')
    if question:
        parts.append(f'  <div class="wf-question">{question}</div>')
    if context:
        parts.append(f'  <div class="wf-context">{context}</div>')

    branches = step.get("branches", [])
    if branches:
        parts.append('  <div class="wf-branches">')
        for branch in branches:
            cond = html.escape(branch.get("condition", ""))
            parts.append(f'    <details class="wf-branch" open>')
            parts.append(f'      <summary class="wf-condition">{cond}</summary>')
            branch_skills = branch.get("skills", [])
            if branch_skills:
                parts.append('      <div class="wf-branch-skills">')
                for bs in branch_skills:
                    sid = bs.get("id", "")
                    role = html.escape(bs.get("role", ""))
                    sk = skill_lookup.get(sid)
                    if sk:
                        parts.append(
                            f'        <a class="wf-skill-chip" href="../skills/{html.escape(sid)}.html">'
                            f'<span class="chip-name">{html.escape(sk.title)}</span>'
                            f'<span class="chip-role">{role}</span></a>'
                        )
                    else:
                        parts.append(
                            f'        <span class="wf-skill-chip missing">'
                            f'<span class="chip-name">{html.escape(sid)}</span>'
                            f'<span class="chip-role">{role}</span></span>'
                        )
                parts.append('      </div>')
            parts.append('    </details>')
        parts.append('  </div>')

    # Inline (non-branching) skills
    inline_skills = step.get("skills", [])
    if inline_skills and not branches:
        parts.append('  <div class="wf-branch-skills">')
        for bs in inline_skills:
            sid = bs.get("id", "")
            role = html.escape(bs.get("role", ""))
            sk = skill_lookup.get(sid)
            if sk:
                parts.append(
                    f'    <a class="wf-skill-chip" href="../skills/{html.escape(sid)}.html">'
                    f'<span class="chip-name">{html.escape(sk.title)}</span>'
                    f'<span class="chip-role">{role}</span></a>'
                )
        parts.append('  </div>')

    parts.append('</div>')
    return "\n".join(parts)


def render_solutions_index(total_skill_count: int) -> str:
    """方案库首页：所有系统方案的卡片列表"""
    cards_html = ""
    for sol in SOLUTIONS_CATALOG:
        tags_html = "".join(f'<span class="sol-tag">{t}</span>' for t in sol["tags"][:4])
        phase_count = len(sol.get("phases", []))
        sol_skill_count = len(sol.get("core_skills", []))
        cards_html += f"""
<a class="sol-card" href="{sol['id']}.html">
  <div class="sol-card-header">
    <div class="sol-icon">{sol['icon']}</div>
    <div class="sol-card-meta">
      <span class="sol-category">{sol['category']}</span>
      <span class="sol-updated">更新 {sol['updated']}</span>
    </div>
  </div>
  <h3 class="sol-title">{sol['title']}</h3>
  <p class="sol-subtitle">{sol['subtitle']}</p>
  <p class="sol-summary">{sol['summary'][:120]}…</p>
  <div class="sol-roi">{sol['roi_headline']}</div>
  <div class="sol-footer">
    <div class="sol-tags">{tags_html}</div>
    <div class="sol-stats">
      <span>{phase_count} 阶段</span>
      <span>{sol_skill_count} Skills</span>
    </div>
  </div>
</a>"""

    solution_index_evidence = render_evidence_statement(
        statement_id="solution:index:commercial-scope",
        statement_type="example",
        text="方案卡中的收益、时效与路线图均为候选设计，缺少企业样本时保持待验证状态。",
        source="builders/solutions_data.py#SOLUTIONS_CATALOG",
        status="review_required",
        boundary="方案索引不是合同、SLA、客户案例或交付回执。",
        surface="solution",
        commercial=True,
        compact=True,
    )
    body = f"""
<div class="sol-hero">
  <h1>方案库</h1>
  <p class="muted">从 Palantir 方法论到可落地的 AI 决策系统方案，每个方案含完整架构设计、分阶段路线图、核心 Skill 索引</p>
  <div class="sol-hero-stats">
    <span><strong>{len(SOLUTIONS_CATALOG)}</strong> 个方案</span>
    <span><strong>{total_skill_count}</strong> 个 Skills 支撑</span>
    <span><strong>24</strong> 个知识域覆盖</span>
  </div>
</div>

{solution_index_evidence}

<div class="sol-grid">
  <h2 class="sr-only" style="position:absolute;width:1px;height:1px;overflow:hidden;clip:rect(0,0,0,0)">全部架构方案列表</h2>
{cards_html}
</div>

<style>
.sol-hero{{padding:12px 0 24px;border-bottom:1px solid var(--line);margin-bottom:24px}}
.sol-hero h1{{font-size:30px;font-weight:700;margin:0 0 8px;color:var(--ink)}}
.sol-hero .muted{{max-width:620px;margin:0 0 14px;color:var(--ink-2);font-size:14.5px;line-height:1.65}}
.sol-hero-stats{{display:flex;gap:24px;flex-wrap:wrap}}
.sol-hero-stats span{{font-size:13px;color:var(--muted)}}
.sol-hero-stats strong{{color:var(--ink);font-size:18px;font-weight:700;font-variant-numeric:tabular-nums}}
.sol-grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(320px,1fr));gap:16px;margin-bottom:32px}}
.sol-card{{display:flex;flex-direction:column;gap:10px;padding:20px;background:var(--panel);border:1px solid var(--line);border-radius:var(--r-lg);text-decoration:none;color:inherit;transition:border-color var(--t-card),box-shadow var(--t-card),transform var(--t-card);cursor:pointer}}
.sol-card:hover{{border-color:var(--line-accent);box-shadow:var(--shadow-md);transform:translateY(-1px);text-decoration:none}}
.sol-card-header{{display:flex;align-items:center;gap:10px}}
.sol-icon{{width:36px;height:36px;border-radius:var(--r-md);display:flex;align-items:center;justify-content:center;font-size:12px;font-weight:700;flex-shrink:0;background:var(--accent-bg)!important;color:var(--accent-dark)!important;border:1px solid var(--line-accent)!important}}
.sol-card-meta{{display:flex;flex-direction:column;gap:2px}}
.sol-category{{font-size:12px;font-weight:600;color:var(--accent-dark)}}
.sol-updated{{font-size:12px;color:var(--muted)}}
.sol-title{{font-size:15px;font-weight:600;color:var(--ink);margin:0;line-height:1.38}}
.sol-subtitle{{font-size:13px;color:var(--muted);margin:0;line-height:1.45}}
.sol-summary{{font-size:13px;color:var(--ink-2);margin:0;line-height:1.6}}
.sol-roi{{font-size:12.5px;font-weight:600;color:var(--green-dark);background:var(--green-bg);border:1px solid var(--line-strong);border-radius:var(--r-xs);padding:6px 10px}}
.sol-footer{{display:flex;align-items:center;justify-content:space-between;margin-top:auto;padding-top:10px;border-top:1px solid var(--line)}}
.sol-tags{{display:flex;gap:6px;flex-wrap:wrap}}
.sol-tag{{font-size:12px;background:var(--panel-2);color:var(--ink-2);padding:2px 8px;border-radius:var(--r-xs);border:1px solid var(--line)}}
.sol-stats{{display:flex;gap:8px;font-size:12px;color:var(--muted)}}
</style>
"""
    return html_page("系统架构方案", body, nav="../", active_nav="solutions")


def render_solution_detail(sol: dict, total_skill_count: int) -> str:
    """方案详情页：完整架构 + 分层设计 + 实施路线图"""

    # 七层架构（统一暖蔷薇单色阶梯）
    layers_html = ""
    for layer in sol.get("layers", []):
        layers_html += f"""
<div class="sd-layer">
  <div class="sd-layer-no">{layer['no']}</div>
  <div class="sd-layer-body">
    <strong>{layer['name']}</strong>
    <span>{layer['desc']}</span>
  </div>
</div>"""

    # 实施阶段
    phases_html = ""
    for phase in sol.get("phases", []):
        phases_html += f"""
<div class="sd-phase">
  <div class="sd-phase-header">
    <span class="sd-phase-name">{phase['name']}</span>
    <span class="sd-phase-dur">{phase['duration']}</span>
  </div>
  <div class="sd-phase-action">{phase['action']}</div>
  <div class="sd-phase-roi">{phase['roi']}</div>
</div>"""

    # 三大陷阱
    traps_html = ""
    for trap in sol.get("traps", []):
        traps_html += f"""
<div class="sd-trap">
  <span class="sd-trap-no">{trap['no']}</span>
  <div>
    <strong>{trap['title']}</strong>
    <p>{trap['desc']}</p>
  </div>
</div>"""

    # 核心 Skills
    skills_html = ""
    for sid in sol.get("core_skills", []):
        label = sid.replace("Skill-", "").replace("-", " ")[:36]
        skills_html += f'<a class="sd-skill-chip" href="../skills/{sid}.html">{label}</a>'

    solution_evidence = render_evidence_statement(
        statement_id=f"solution:{sol['id']}:commercial-scope",
        statement_type="example",
        text="本页架构、实施时效与收益数字均为候选方案示例，需以企业数据和正式范围评审复核。",
        source=f"builders/solutions_data.py#{sol['id']}",
        status="review_required",
        boundary="不构成客户结果、合同、交付周期或 SLA 承诺。",
        surface="solution",
        commercial=True,
        compact=True,
    )

    body = f"""
<nav class="breadcrumbs"><a href="../index.html">首页</a> / <a href="index.html">方案库</a> / {sol['title']}</nav>

<div class="sd-hero">
  <div class="sd-hero-icon">{sol['icon']}</div>
  <div>
    <div class="sd-hero-meta"><span class="sd-category">{sol['category']}</span><span class="sd-updated">更新于 {sol['updated']}</span></div>
    <h1>{sol['title']}</h1>
    <p class="sd-subtitle">{sol['subtitle']}</p>
  </div>
</div>

{solution_evidence}

<div class="sd-roi-banner">
  <strong>目标收益参考：</strong> {sol['roi_headline']}
</div>

<p class="sd-summary">{sol['summary']}</p>

<div class="sd-grid-2">
  <div class="sd-section">
    <h2>{len(sol.get("layers", []))} 层架构设计</h2>
    <p class="sd-sec-desc">从原始数据采集到受控决策执行的完整分层</p>
    <div class="sd-layers">
{layers_html}
    </div>
  </div>

  <div class="sd-section">
    <h2>分阶段实施路线图</h2>
    <p class="sd-sec-desc">MVP 验证 → 规模化部署</p>
    <div class="sd-phases">
{phases_html}
    </div>
  </div>
</div>

<div class="sd-section sd-full">
  <h2>关键架构避坑指南</h2>
  <p class="sd-sec-desc">工程落地中最容易被忽视、代价最大的设计决策风险</p>
  <div class="sd-traps">
{traps_html}
  </div>
</div>

<div class="sd-section sd-full">
  <h2>核心 Skill 索引（{len(sol.get('core_skills', []))} 个）</h2>
  <p class="sd-sec-desc">本方案涉及的关键 Skills，点击查看详情</p>
  <div class="sd-skills">
{skills_html}
  </div>
  <div style="margin-top:12px">
    <a href="../skills/index.html" style="font-size:13px;color:var(--accent-dark);font-weight:600;text-decoration:none">查看全部 {total_skill_count} 个 Skills →</a>
  </div>
</div>

<style>
.sd-hero{{display:flex;align-items:flex-start;gap:14px;margin-bottom:18px;padding-bottom:18px;border-bottom:1px solid var(--line)}}
.sd-hero-icon{{width:48px;height:48px;border-radius:var(--r-lg);display:flex;align-items:center;justify-content:center;font-size:15px;font-weight:700;flex-shrink:0;background:var(--accent-bg);color:var(--accent-dark);border:1px solid var(--line-accent)}}
.sd-hero-meta{{display:flex;align-items:center;gap:10px;margin-bottom:5px}}
.sd-category{{font-size:12px;font-weight:600;color:var(--accent-dark);background:var(--accent-bg);padding:2px 8px;border-radius:var(--r-xs)}}
.sd-updated{{font-size:12px;color:var(--muted)}}
.sd-hero h1{{font-size:24px;font-weight:700;margin:0 0 3px;color:var(--ink)}}
.sd-subtitle{{font-size:13.5px;color:var(--muted);margin:0}}
.sd-roi-banner{{background:var(--green-bg);border:1px solid var(--line-strong);border-radius:var(--r-md);padding:10px 14px;font-size:13px;font-weight:600;color:var(--green-dark);display:flex;align-items:center;gap:8px;margin-bottom:14px}}
.sd-summary{{font-size:14px;color:var(--ink-2);line-height:1.7;margin-bottom:20px}}
.sd-grid-2{{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-bottom:16px}}
@media(max-width:768px){{.sd-grid-2{{grid-template-columns:1fr}}}}
.sd-section{{background:var(--panel);border:1px solid var(--line);border-radius:var(--r-lg);padding:20px;margin-bottom:16px}}
.sd-section h2{{font-size:16px;font-weight:600;margin:0 0 4px;color:var(--ink)}}
.sd-sec-desc{{font-size:12.5px;color:var(--muted);margin:0 0 12px}}
.sd-full{{margin-top:0}}
.sd-layers{{display:flex;flex-direction:column;gap:8px}}
.sd-layer{{display:flex;align-items:center;gap:10px}}
.sd-layer-no{{width:32px;height:30px;border-radius:var(--r-xs);display:flex;align-items:center;justify-content:center;font-size:12px;font-weight:600;flex-shrink:0;background:var(--accent-bg);color:var(--accent-dark);font-family:var(--font-num)}}
.sd-layer-body{{display:flex;flex-direction:column;gap:2px}}
.sd-layer-body strong{{font-size:13.5px;font-weight:600;color:var(--ink)}}
.sd-layer-body span{{font-size:12.5px;color:var(--ink-2);line-height:1.45}}
.sd-phases{{display:flex;flex-direction:column;gap:8px}}
.sd-phase{{padding:12px 14px;background:var(--panel-2);border-radius:var(--r-md)}}
.sd-phase-header{{display:flex;align-items:center;justify-content:space-between;margin-bottom:4px}}
.sd-phase-name{{font-size:13.5px;font-weight:600;color:var(--accent-dark)}}
.sd-phase-dur{{font-size:12px;color:var(--muted)}}
.sd-phase-action{{font-size:13px;color:var(--ink-2);margin-bottom:4px}}
.sd-phase-roi{{font-size:12.5px;color:var(--green-dark);font-weight:600}}
.sd-traps{{display:flex;flex-direction:column;gap:10px}}
.sd-trap{{display:flex;gap:10px;padding:14px;background:var(--amber-bg);border:1px solid var(--amber-line);border-radius:var(--r-md)}}
.sd-trap-no{{width:26px;height:26px;background:var(--amber);color:var(--panel);border-radius:50%;display:flex;align-items:center;justify-content:center;font-size:12px;font-weight:600;flex-shrink:0;margin-top:2px}}
.sd-trap strong{{font-size:13.5px;font-weight:600;color:var(--amber-dark);display:block;margin-bottom:3px}}
.sd-trap p{{font-size:12.5px;color:var(--amber-dark);margin:0;line-height:1.55}}
.sd-skills{{display:flex;flex-wrap:wrap;gap:6px}}
.sd-skill-chip{{font-size:12.5px;background:var(--panel-2);color:var(--ink-2);border:1px solid var(--line);border-radius:var(--r-xs);padding:4px 10px;text-decoration:none;transition:border-color var(--t),color var(--t)}}
.sd-skill-chip:hover{{border-color:var(--accent);color:var(--accent-dark)}}
</style>
"""
    return html_page(sol['title'], body, nav="../", active_nav="solutions")


def _render_roi_calculator(calc: dict[str, Any] | None) -> str:
    """Render an interactive ROI calculator as self-contained HTML+JS. No backend needed."""
    if not calc:
        return ""

    sections = calc.get("sections", [])

    # Sections bind a ramp colour, not a slot number: ramp_var resolves it to the token
    # whose value follows the theme, and the binding survives any future ramp reorder.
    tabs_html = "".join(
        "<button class='calc-tab{active}' data-sec='{sid}' style='--tc:{color}'>{label}</button>".format(
            active=" active" if i == 0 else "",
            sid=html.escape(sec["id"]),
            color=html.escape(ramp_var(sec["color"])),
            label=html.escape(sec["label"]),
        )
        for i, sec in enumerate(sections)
    )

    panels_html = ""
    for i, sec in enumerate(sections):
        inputs_html = ""
        for inp in sec["inputs"]:
            inputs_html += f"""
<div class='calc-row'>
  <label class='calc-label' for='{html.escape(sec["id"])}_{html.escape(inp["id"])}'>{html.escape(inp["label"])}</label>
  <div class='calc-input-wrap'>
    <input class='calc-input' type='range'
      id='{html.escape(sec["id"])}_{html.escape(inp["id"])}'
      data-sec='{html.escape(sec["id"])}' data-var='{html.escape(inp["id"])}'
      min='{inp["min"]}' max='{inp["max"]}' step='{inp["step"]}' value='{inp["default"]}'>
    <span class='calc-val' id='v_{html.escape(sec["id"])}_{html.escape(inp["id"])}'>{inp["default"]}</span>
    <span class='calc-unit'>{html.escape(inp["unit"])}</span>
  </div>
</div>"""

        active_cls = " active" if i == 0 else ""
        panels_html += (
            "<div class='calc-panel{active}' id='panel_{sid}' data-sec='{sid}' style='--tc:{color}'>"
            "<div class='calc-inputs'>{inputs}</div>"
            "<div class='calc-result'>"
            "<div class='calc-result-label'>年化 ROI 估算</div>"
            "<div class='calc-result-num' id='result_{sid}'>—</div>"
            "<div class='calc-result-unit'>万元/年</div>"
            "<div class='calc-disclaimer'>基于行业平均改善率保守估算，实际收益因业务规模与实施深度而异</div>"
            "</div></div>"
        ).format(
            active=active_cls,
            sid=html.escape(sec["id"]),
            color=html.escape(ramp_var(sec["color"])),
            inputs=inputs_html,
        )

    formulas_js = "{\n"
    for sec in sections:
        var_names = [inp["id"] for inp in sec["inputs"]]
        defaults = {inp["id"]: inp["default"] for inp in sec["inputs"]}
        formulas_js += f"  '{html.escape(sec['id'])}': {{\n"
        formulas_js += f"    vars: {json.dumps(var_names)},\n"
        formulas_js += f"    defaults: {json.dumps(defaults)},\n"
        formula_body = sec["formula"].strip().replace("\n", "\n    ")
        formulas_js += f"    compute: function({', '.join(var_names)}) {{\n    {formula_body}\n    }},\n"
        formulas_js += f"  }},\n"
    formulas_js += "}"

    js = f"""
<script>
(function(){{
  var CALC = {formulas_js};
  var state = {{}};
  Object.keys(CALC).forEach(function(sec){{
    state[sec] = Object.assign({{}}, CALC[sec].defaults);
  }});

  function compute(sec){{
    var cfg = CALC[sec];
    var args = cfg.vars.map(function(v){{ return state[sec][v]; }});
    try {{
      var result = cfg.compute.apply(null, args);
      var el = document.getElementById('result_' + sec);
      if(el) el.textContent = isNaN(result) || result < 0 ? '—' : result.toLocaleString('zh-CN');
    }} catch(e) {{}}
  }}

  document.querySelectorAll('.calc-input').forEach(function(inp){{
    var sec = inp.dataset.sec, v = inp.dataset.var;
    var valEl = document.getElementById('v_' + sec + '_' + v);
    inp.addEventListener('input', function(){{
      state[sec][v] = parseFloat(this.value);
      if(valEl) valEl.textContent = this.value;
      compute(sec);
    }});
    compute(sec);
  }});

  document.querySelectorAll('.calc-tab').forEach(function(btn){{
    btn.addEventListener('click', function(){{
      var sec = this.dataset.sec;
      document.querySelectorAll('.calc-tab').forEach(function(b){{ b.classList.remove('active'); }});
      document.querySelectorAll('.calc-panel').forEach(function(p){{ p.classList.remove('active'); }});
      this.classList.add('active');
      var panel = document.getElementById('panel_' + sec);
      if(panel){{ panel.classList.add('active'); compute(sec); }}
    }});
  }});

  Object.keys(CALC).forEach(compute);
}})();
</script>"""

    return f"""
<div class='calc-wrapper'>
  <div class='calc-header'>
    <h2>{html.escape(calc.get('title', 'ROI 计算器'))}</h2>
    <p class='muted'>{html.escape(calc.get('subtitle', ''))}</p>
  </div>
  <div class='calc-tabs'>{tabs_html}</div>
  <div class='calc-body'>{panels_html}</div>
</div>
{js}"""


def render_tob_playbook(pb: dict[str, Any], skill_lookup: dict[str, "PlaybookSkill"]) -> str:
    nav = "../"
    steps_html = ""
    for i, step in enumerate(pb.get("steps", []), 1):
        skills_html = ""
        for bs in step.get("skills", []):
            sid = bs["id"]
            why = html.escape(bs.get("why", ""))
            sk = skill_lookup.get(sid)
            if sk:
                roi = f"<span class='roi-badge'>{html.escape(sk.roi_figure)}</span>" if sk.roi_figure else ""
                diff = f"<span class='diff-badge'>{html.escape(sk.difficulty)}</span>" if sk.difficulty else ""
                skills_html += (
                    f"<div class='pb-skill'>"
                    f"<div class='pb-skill-header'>"
                    f"<a href='../skills/{html.escape(sid)}.html' class='pb-skill-name'>{html.escape(sk.title)}</a>"
                    f"<div class='pb-skill-badges'>{roi}{diff}</div>"
                    f"</div>"
                    f"<p class='pb-skill-why'>→ {why}</p>"
                    f"</div>"
                )
            else:
                # 链路明写需要这张卡，但 vault 里没有 → 标成「待建」缺口而不是灰字裸 ID。
                # 这类缺口由 derive_biz_fields.py 登记成清单并做棘轮（新增未登记项 = 构建门变红）。
                gap_note = f"<p class='pb-skill-why'>→ {why}</p>" if why else ""
                skills_html += (
                    f"<div class='pb-skill pb-skill-gap'>"
                    f"<span class='pb-skill-name'>{html.escape(sid)}</span>"
                    f"<span class='gap-badge'>待建 Skill · 已登记缺口</span>"
                    f"{gap_note}"
                    f"</div>"
                )

        data_req = html.escape(step.get("data", ""))
        output = html.escape(step.get("output", ""))
        step_title_safe = html.escape(step['step']).replace("'", "\\'")
        pb_name_safe_q = html.escape(pb['name']).replace("'", "\\'")
        pb_id_safe = pb.get('id', 'unknown')
        exec_btn = f"""<div style='margin-top:12px;display:flex;align-items:center;gap:10px;flex-wrap:wrap'>
      <button id='step-done-{pb_id_safe}-{i}' type='button'
         onclick='markStepDone("{pb_id_safe}",{i},{len(pb.get("steps",[]))},this)'
         style='display:inline-flex;align-items:center;gap:6px;padding:6px 12px;background:var(--panel-2);border:1px solid var(--line-strong);color:var(--ink-2);border-radius:6px;font-size:12.5px;font-weight:600;cursor:pointer'>
        标记本步已完成
      </button>
    </div>
    <script>
    (function(){{
      var k='pb_progress_{pb_id_safe}';
      var done=JSON.parse(localStorage.getItem(k)||'[]');
      if(done.includes({i})){{
        var btn=document.getElementById('step-done-{pb_id_safe}-{i}');
        if(btn){{btn.textContent='已完成';btn.style.background='var(--green-bg)';btn.style.borderColor='var(--line-strong)';btn.style.color='var(--green-dark)';}}
      }}
    }})();
    function markStepDone(pbId,stepNum,totalSteps,btn){{
      var k='pb_progress_'+pbId;
      var done=JSON.parse(localStorage.getItem(k)||'[]');
      if(!done.includes(stepNum)){{done.push(stepNum);localStorage.setItem(k,JSON.stringify(done));}}
      btn.textContent='已完成';btn.style.background='var(--green-bg)';btn.style.borderColor='var(--line-strong)';btn.style.color='var(--green-dark)';
      var counter=document.getElementById('pb-step-done-'+pbId);
      if(counter)counter.textContent=done.length;
    }}
    </script>"""
        steps_html += f"""
<div class='pb-step'>
  <div class='pb-step-num'>Step {i}</div>
  <div class='pb-step-body'>
    <h3 class='pb-step-title'>{html.escape(step['step'])}</h3>
    <p class='pb-problem'>{html.escape(step['problem'])}</p>
    <div class='pb-skills'>{skills_html}</div>
    {'<div class="pb-data"><strong>所需数据：</strong>' + data_req + '</div>' if data_req else ''}
    {'<div class="pb-output"><strong>输出结果：</strong>' + output + '</div>' if output else ''}
    {exec_btn}
  </div>
</div>"""

    outcomes = "".join(f"<li>{html.escape(o)}</li>" for o in pb.get("outcomes", []))
    calc_html = _render_roi_calculator(pb.get("roi_calculator")) if pb.get("roi_calculator") else ""
    pb_name_safe = pb['name'].replace(' ', '%20').replace('&', '%26')
    playbook_evidence = render_evidence_statement(
        statement_id=f"playbook:{pb['id']}:commercial-scope",
        statement_type="example",
        text="本手册的问题映射、步骤时效、预期收益与 ROI 均为配置侧示例，需以企业数据复核。",
        source=f"config/playbooks_data.py#{pb['id']}",
        status="review_required",
        boundary="不构成已执行结果、免费服务、响应时效或收益承诺。",
        surface="playbook",
        commercial=True,
        compact=True,
    )
    body = f"""
<nav class="breadcrumbs"><a href="../index.html">首页</a> / <a href="../playbooks/index.html">场景执行手册</a> / {html.escape(pb['name'])}</nav>
<div class='pb-hero'>
  <span class='pb-icon'>{pb.get('svg_icon') or pb['icon']}</span>
  <div>
    <h1>{html.escape(pb['name'])}</h1>
    <p class='lead'>{html.escape(pb['desc'])}</p>
    <span class='biz-tag'>{html.escape(pb['tag'])}</span>
  </div>
</div>
{playbook_evidence}
{''.join([f"<div class='pb-roi-callout'>{html.escape(item['label'])}<span class='pb-roi-val'>{html.escape(item['value'])}</span></div>" for item in pb.get('roi_callout', [])])}
<div class='pb-intro'>{html.escape(pb['intro'])}</div>
{'<div class="wf-outcomes"><h3>预期改善目标（示例）</h3><ul>' + outcomes + '</ul></div>' if outcomes else ''}
<div class='pb-feishu-bar' style='display:flex;align-items:center;gap:10px;margin:12px 0;padding:10px 16px;background:var(--panel);border:1px solid var(--line);border-radius:8px;flex-wrap:wrap'>
  <span style='font-size:13px;color:var(--ink-2);flex:1'>本地步骤进度：<strong id="pb-step-done-{pb['id']}">0</strong> / {len(pb.get('steps',[]))} 步</span>
  <a href='progress.html' style='font-size:12.5px;color:var(--accent-dark);font-weight:600'>查看全部手册进度 →</a>
</div>
<div class='pb-steps'>{steps_html}</div>
{calc_html}
"""
    return html_page(pb["name"], body, nav)


def render_workflow_page(wf_def: dict[str, Any], skill_lookup: dict[str, "PlaybookSkill"]) -> str:
    """Render a full decision-tree workflow page from YAML definition."""
    nav = "../"
    workflow_id = str(wf_def.get("id", "workflow")).strip() or "workflow"
    source_path = str(wf_def.get("_source_path", "")).strip() or (
        "paper2skills-skills/paper-workflow/definitions/"
        f"{workflow_id}.yaml"
    )
    name = html.escape(wf_def.get("name", ""))
    description = html.escape(wf_def.get("description", "按业务流程推荐的 Skill 链。"))
    entry_q = html.escape(wf_def.get("entry_question", ""))
    target_users = wf_def.get("target_users", [])
    outcomes = wf_def.get("outcomes", [])
    steps = wf_def.get("steps", [])

    user_tags = "".join(
        f"<span class='tag'>{html.escape(u)}</span>" for u in target_users
    )
    outcome_items = "".join(
        f"<li>{html.escape(o)}</li>" for o in outcomes
    )
    step_html = "".join(render_workflow_step(s, skill_lookup) for s in steps)
    workflow_evidence = render_evidence_statement(
        statement_id=f"workflow:{workflow_id}:commercial-scope",
        statement_type="example",
        text=(
            "本工作流的决策路径、阈值、时效、预期收益与 Skill 角色均为"
            "待企业数据验证的配置候选。"
        ),
        source=source_path,
        status="review_required",
        boundary="不构成已执行流程、自动化结果、客户案例或收益承诺。",
        surface="workflow",
        commercial=True,
        compact=True,
    )

    body = f"""
<nav class="breadcrumbs"><a href="../index.html">首页</a> / <a href="../workflows/index.html">工作流</a> / {name}</nav>
<h1>{name}</h1>
<p class="lead">{description}</p>
{workflow_evidence}
<div class="wf-meta">
  <div><strong>适用角色</strong>{user_tags}</div>
  {'<div class="wf-entry-question"><strong>入口问题：</strong>' + entry_q + '</div>' if entry_q else ''}
</div>
{'<div class="wf-outcomes"><h3>预期收益</h3><ul>' + outcome_items + '</ul></div>' if outcomes else ''}
<div class="wf-tree">
  {step_html}
</div>
"""
    return html_page(wf_def.get("name", "工作流"), body, nav)


def _wb_entry(href: str, icon: str, title: str, desc: str, count: str) -> str:
    count_html = f'<div class="wb-entry-count">{html.escape(count)}</div>' if count else ""
    return (
        f'<a class="wb-entry" href="{href}">'
        f'<div class="wb-entry-icon"><i class="ph {icon}" aria-hidden="true"></i></div>'
        f'<div class="wb-entry-title">{html.escape(title)}</div>'
        f'<div class="wb-entry-desc">{html.escape(desc)}</div>'
        f'{count_html}</a>'
    )


def render_workbench_home(
    *,
    skill_count: int,
    domain_count: int,
    edge_count: int,
    node_count: int,
    playbook_count: int,
    workflow_count: int,
    domain_rows: list[dict[str, Any]],
    build_date: str,
) -> str:
    """个人知识工作台首页：检索入口 + 计数条 + 八条主路径 + 方法域直达。"""
    num = lambda n: f"{n:,}"
    stats = (
        ("Skill 卡", num(skill_count)),
        ("方法域", num(domain_count)),
        ("关系边", num(edge_count)),
        ("业务节点", num(node_count)),
        ("场景手册", num(playbook_count)),
        ("决策工作流", num(workflow_count)),
    )
    stats_html = "".join(
        f'<div class="wb-stat"><div class="wb-stat-num">{html.escape(v)}</div>'
        f'<div class="wb-stat-label">{html.escape(k)}</div></div>'
        for k, v in stats
    )

    entries = [
        _wb_entry("skills/index.html", "ph-stack", "全部 Skills",
                  "按卡片逐张查阅，含来源与可运行代码", num(skill_count)),
        _wb_entry("playbooks/index.html", "ph-books", "场景执行手册",
                  "面向具体业务场景的步骤与判定", num(playbook_count)),
        _wb_entry("chat.html", "ph-file-search", "知识库检索路由",
                  "用自然语言提问，落到候选技能", ""),
        _wb_entry("graph/overview.html", "ph-path", "技能关系图谱",
                  "看前置、组合与扩展关系怎么连", num(edge_count)),
        _wb_entry("business/index.html", "ph-grid-four", "业务节点总览",
                  "从业务问题反查承接的 Skill", num(node_count)),
        _wb_entry("domains/index.html", "ph-list", "按方法域浏览",
                  "25 个技术领域分类入口", num(domain_count)),
        _wb_entry("topics/index.html", "ph-sparkle", "按业务主题浏览",
                  "跨域聚合的主题索引", ""),
        _wb_entry("workflows/index.html", "ph-check-circle", "业务决策工作流",
                  "多技能串成的决策流程", num(workflow_count)),
    ]

    domain_html = "".join(
        f'<a class="wb-domain" href="domains/{html.escape(r["slug"])}.html" '
        f'style="--domain-color:{r["color"]}">'
        f'<span class="wb-domain-dot" aria-hidden="true"></span>'
        f'<span class="wb-domain-name">{html.escape(r["name"])}</span>'
        f'<span class="wb-domain-count">{r["count"]}</span></a>'
        for r in domain_rows
    )

    taxonomy_evidence = render_evidence_statement(
        statement_id="workbench:index:taxonomy-boundary",
        statement_type="fact",
        text=(
            f"本次受控构建渲染 {skill_count} 张 Skill 卡、{domain_count} 个方法域、"
            f"{edge_count} 条关系边、{node_count} 个业务节点。"
        ),
        source="build-report.json",
        status="verified",
        boundary="计数是构建产物实测，不是客户覆盖率、成熟度或商业效果。",
        surface="workbench-home",
        compact=True,
    )

    body = f"""<div class="wb p2s-icons">
  <header class="wb-hero">
    <p class="wb-eyebrow"><i class="ph ph-books" aria-hidden="true"></i>paper2skills · 母婴跨境电商 AI 决策知识库</p>
    <h1>把论文读成能直接查的决策卡</h1>
    <p class="wb-lead">{num(skill_count)} 张 Skill 卡由顶刊论文萃取而来，按方法域、业务主题、业务节点与场景手册四条路径组织；每张卡带来源、适用边界和可运行代码。</p>
  </header>
  <button class="wb-search" type="button" data-open-cmdk aria-haspopup="dialog" aria-label="打开搜索面板（⌘K）">
    <i class="ph ph-file-search" aria-hidden="true"></i>
    <span>搜索技能 / 业务节点 / 入口…</span>
    <kbd class="kbd">⌘K</kbd>
  </button>
  <div class="wb-stats">{stats_html}</div>
  {taxonomy_evidence}
  <section class="wb-section">
    <div class="wb-section-head"><h2>从这里开始</h2><p>八条主路径</p></div>
    <div class="wb-grid">{''.join(entries)}</div>
  </section>
  <section class="wb-section">
    <div class="wb-section-head"><h2>按方法域进入</h2><p>{domain_count} 个域 · 直达域内卡片</p></div>
    <div class="wb-domains">{domain_html}</div>
  </section>
  <div class="wb-foot">
    构建于 <code>{html.escape(build_date)}</code> · 另见 <a href="solutions/index.html">系统架构方案</a>、<a href="agents.html">智能体目录</a>、<a href="roles/index.html">岗位与责任节点</a>、<a href="value-stream/index.html">价值流与经营链</a>。
  </div>
</div>"""
    return html_page("知识工作台", body, "", active_nav="index")


def render_domain_index_page(
    domain_index_cards: list[str], domain_count: int
) -> str:
    """Render the domain taxonomy with an explicit build-metadata boundary."""
    taxonomy_evidence = render_evidence_statement(
        statement_id="domains:index:taxonomy-boundary",
        statement_type="fact",
        text=f"本次受控构建渲染 {domain_count} 个技术领域分类。",
        source="build-report.json#domains",
        status="verified",
        boundary="分类、卡片数量和业务标签不是客户覆盖率或商业效果。",
        surface="domain-index",
        compact=True,
    )
    body = f"""<h1>按领域浏览</h1>
<p class='page-lead'>从技术领域进入，每个领域包含 Skill 卡片、引用关系和业务场景。不熟悉领域名称？按业务方向选择：</p>
{taxonomy_evidence}
<div class='domain-biz-tags' style='display:flex;flex-wrap:wrap;gap:8px;margin-bottom:20px'>
  <a href='04-供应链.html' class='domain-tag'>供应链&amp;库存</a>
  <a href='13-广告分析.html' class='domain-tag'>广告&amp;归因</a>
  <a href='06-增长模型.html' class='domain-tag'>用户增长</a>
  <a href='19-风控反欺诈.html' class='domain-tag'>风控&amp;安全</a>
  <a href='07-nlp-voc.html' class='domain-tag'>VOC&amp;评论</a>
  <a href='21-合规决策.html' class='domain-tag'>合规&amp;关税</a>
</div>
<div class='gallery-grid'>{''.join(domain_index_cards)}</div>"""
    return html_page("按领域", body, "../", active_nav="domains")


def render_topic_index_page(topic_cards: list[str]) -> str:
    """Render cross-domain topic navigation with a taxonomy-only boundary."""
    topic_evidence = render_evidence_statement(
        statement_id="topics:index:taxonomy-boundary",
        statement_type="fact",
        text="专题卡片是当前受控构建中的跨域聚合索引。",
        source="build_playbook.py#render_topic_index_page",
        status="verified",
        boundary="专题名称、Skill 数量和业务标签不是客户覆盖率或商业效果。",
        surface="topic-index",
        compact=True,
    )
    return html_page(
        "按主题",
        "<h1>按主题浏览</h1>"
        "<p class='page-lead'>按业务主题聚合的 AI 技能索引，快速定位你关心的场景。</p>"
        f"{topic_evidence}<div class='gallery-grid'>{''.join(topic_cards)}</div>",
        "../",
        active_nav="topics",
    )


def render_workflow_index_page(workflow_cards: list[str]) -> str:
    """Render workflow navigation with a fail-closed commercial boundary."""
    workflow_evidence = render_evidence_statement(
        statement_id="workflows:index:commercial-scope",
        statement_type="example",
        text=(
            "工作流索引中的步骤、阈值、时效、收益与 Skill 角色均为"
            "待企业数据验证的配置候选。"
        ),
        source="paper2skills-skills/paper-workflow/definitions/*.yaml",
        status="review_required",
        boundary="不构成已执行流程、自动化结果、客户采用或收益证明。",
        surface="workflow-index",
        commercial=True,
        compact=True,
    )
    return html_page(
        "工作流",
        "<h1>业务工作流</h1>"
        "<p class='page-lead'>端到端业务决策路径；每条路径均需按来源与验证状态复核。</p>"
        f"{workflow_evidence}<div class='gallery-grid'>{''.join(workflow_cards)}</div>",
        "../",
        active_nav="workflows",
    )


def _render_playbook_progress_page(playbooks: list) -> str:
    progress_evidence = render_evidence_statement(
        statement_id="playbook-progress:local-state-boundary",
        statement_type="fact",
        text="进度与导出内容只来自当前浏览器 localStorage。",
        source="build_playbook.py#_render_playbook_progress_page",
        status="verified",
        boundary="不证明服务端执行、客户采用、团队协作或业务结果。",
        surface="playbook-progress",
        compact=True,
    )
    pb_meta_json = json.dumps(
        [{"id": pb["id"], "name": pb["name"], "total": len(pb.get("steps", []))}
         for pb in playbooks],
        ensure_ascii=False
    )
    pb_cards = ""
    for pb in playbooks:
        pb_id = pb["id"]
        pb_name = html.escape(pb["name"])
        pb_icon = pb.get("svg_icon") or pb["icon"]
        pb_tag = html.escape(pb.get("tag", ""))
        step_items = "".join(
            f"<div class='prog-step' data-pb='{pb_id}' data-step='{i+1}'>"
            f"<span class='prog-step-num'>{i+1}</span>"
            f"<span class='prog-step-title'>{html.escape(s.get('step',''))[:50]}</span>"
            f"<span class='prog-step-status'>待完成</span>"
            f"</div>"
            for i, s in enumerate(pb.get("steps", []))
        )
        pb_cards += (
            f"<div class='prog-card' id='prog-card-{pb_id}'>"
            f"<div class='prog-card-header'>"
            f"<span class='prog-icon'>{pb_icon}</span>"
            f"<div class='prog-info'>"
            f"<div class='prog-name'>{pb_name}</div>"
            f"<div class='prog-tag'>{pb_tag}</div>"
            f"</div>"
            f"<div class='prog-pct' id='pct-{pb_id}'>0%</div>"
            f"</div>"
            f"<div class='prog-bar'><div class='prog-bar-fill' id='bar-{pb_id}' style='width:0'></div></div>"
            f"<div class='prog-steps'>{step_items}</div>"
            f"<div class='prog-actions'>"
            f"<a href='{pb_id}.html' class='prog-btn-open'>进入手册 →</a>"
            f"<button class='prog-btn-export' onclick='exportProgress(\"{pb_id}\",\"{pb_name}\")'>导出报告</button>"
            f"<button class='prog-btn-reset' onclick='resetProgress(\"{pb_id}\")'>重置</button>"
            f"</div>"
            f"</div>"
        )

    body = f"""
<style>
  .prog-grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(320px,1fr));gap:16px;padding:16px 0}}
  .prog-card{{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:18px;transition:box-shadow .15s}}
  .prog-card:hover{{box-shadow:var(--shadow-md);border-color:var(--line-accent)}}
  .prog-card-header{{display:flex;align-items:center;gap:12px;margin-bottom:10px}}
  .prog-icon{{width:38px;height:38px;border-radius:8px;background:var(--accent-bg);border:1px solid var(--line-accent);display:flex;align-items:center;justify-content:center;color:var(--accent-dark);font-size:13px;font-weight:700;flex-shrink:0}}
  .prog-icon svg{{width:20px;height:20px}}
  .prog-name{{font-size:14.5px;font-weight:600;color:var(--ink)}}
  .prog-tag{{font-size:12px;color:var(--muted);margin-top:2px}}
  .prog-pct{{margin-left:auto;font-size:15px;font-weight:700;color:var(--accent-dark);flex-shrink:0;font-variant-numeric:tabular-nums}}
  .prog-bar{{height:6px;background:var(--panel-2);border-radius:3px;overflow:hidden;margin-bottom:12px}}
  .prog-bar-fill{{height:100%;background:var(--accent);border-radius:3px;transition:width .4s ease}}
  .prog-steps{{display:flex;flex-direction:column;gap:4px;margin-bottom:14px}}
  .prog-step{{display:flex;align-items:center;gap:8px;padding:6px 8px;border-radius:6px;background:var(--bg)}}
  .prog-step.done{{background:var(--green-bg)}}
  .prog-step-num{{width:20px;height:20px;border-radius:4px;background:var(--panel-2);display:flex;align-items:center;justify-content:center;font-size:12px;font-weight:600;color:var(--muted);flex-shrink:0;font-family:var(--font-num)}}
  .prog-step.done .prog-step-num{{background:var(--green);color:var(--panel)}}
  .prog-step-title{{font-size:12.5px;color:var(--ink-2);flex:1;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}}
  .prog-step-status{{font-size:12px;flex-shrink:0;color:var(--muted)}}
  .prog-step.done .prog-step-status{{color:var(--green-dark);font-weight:600}}
  .prog-actions{{display:flex;gap:8px;flex-wrap:wrap}}
  .prog-btn-open{{display:inline-flex;align-items:center;padding:6px 14px;background:var(--accent);color:var(--panel)!important;border-radius:6px;font-size:12.5px;font-weight:600;text-decoration:none!important}}
  .prog-btn-open:hover{{background:var(--accent-dark)}}
  .prog-btn-export,.prog-btn-reset{{padding:6px 12px;background:var(--panel-2);border:1px solid var(--line-strong);border-radius:6px;font-size:12.5px;font-weight:600;cursor:pointer;color:var(--ink-2);font-family:var(--font)}}
  .prog-btn-export:hover{{border-color:var(--accent);color:var(--accent-dark)}}
  .prog-btn-reset:hover{{border-color:var(--red);color:var(--red)}}
  .prog-summary{{display:grid;grid-template-columns:repeat(4,1fr);gap:1px;background:var(--line);border-radius:10px;margin-bottom:18px;border:1px solid var(--line);overflow:hidden}}
  .prog-sum-item{{background:var(--panel);padding:14px 16px}}
  .prog-sum-num{{font-size:22px;font-weight:700;color:var(--ink);font-variant-numeric:tabular-nums}}
  .prog-sum-label{{font-size:12px;color:var(--muted);margin-top:2px}}
</style>
<nav class="breadcrumbs"><a href="../index.html">首页</a> / <a href="index.html">场景执行手册</a> / 本地进度看板</nav>
<div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:16px;flex-wrap:wrap;gap:10px">
  <div><h1 style="margin:0 0 4px">手册执行进度看板</h1><p class="muted" style="margin:0">{len(playbooks)} 本场景手册 · 跟踪浏览器本地步骤完成状态并支持导出 Markdown</p></div>
  <div style="display:flex;gap:8px">
    <button onclick="exportAllProgress()" class="btn-primary">导出全部进度</button>
    <a href="index.html" class="btn-secondary">← 返回手册列表</a>
  </div>
</div>
{progress_evidence}
<div class="prog-summary" id="overall-summary">
  <div class="prog-sum-item"><div class="prog-sum-num" id="sum-total">{len(playbooks)}</div><div class="prog-sum-label">手册总数</div></div>
  <div class="prog-sum-item"><div class="prog-sum-num" id="sum-started">0</div><div class="prog-sum-label">进行中</div></div>
  <div class="prog-sum-item"><div class="prog-sum-num" id="sum-completed">0</div><div class="prog-sum-label">已完成</div></div>
  <div class="prog-sum-item"><div class="prog-sum-num" id="sum-steps">0</div><div class="prog-sum-label">已完成步骤</div></div>
</div>
<div class="prog-grid">{pb_cards}</div>
<script>
const PB_META = {pb_meta_json};
function loadAllProgress() {{
  let started=0,completed=0,totalSteps=0;
  PB_META.forEach(pb => {{
    const done = JSON.parse(localStorage.getItem('pb_progress_'+pb.id)||'[]');
    const pct = pb.total>0 ? Math.round(done.length/pb.total*100) : 0;
    const pctEl=document.getElementById('pct-'+pb.id);
    const barEl=document.getElementById('bar-'+pb.id);
    if(pctEl) pctEl.textContent=pct+'%';
    if(barEl) barEl.style.width=pct+'%';
    document.querySelectorAll('.prog-step[data-pb="'+pb.id+'"]').forEach(step => {{
      const stepNum = parseInt(step.dataset.step);
      const isDone = done.includes(stepNum);
      step.classList.toggle('done', isDone);
      step.querySelector('.prog-step-status').textContent = isDone ? '已完成' : '待完成';
    }});
    if(done.length>0) started++;
    if(pct>=100) completed++;
    totalSteps+=done.length;
  }});
  document.getElementById('sum-started').textContent=started;
  document.getElementById('sum-completed').textContent=completed;
  document.getElementById('sum-steps').textContent=totalSteps;
}}
function resetProgress(pbId) {{
  if(!confirm('确认重置「'+pbId+'」的进度吗？')) return;
  localStorage.removeItem('pb_progress_'+pbId);
  loadAllProgress();
}}
function exportProgress(pbId, pbName) {{
  const pb = PB_META.find(p=>p.id===pbId);
  if(!pb) return;
  const done = JSON.parse(localStorage.getItem('pb_progress_'+pbId)||'[]');
  const pct = pb.total>0?Math.round(done.length/pb.total*100):0;
  let md = '# '+pbName+' — 进度报告\\n\\n';
  md += '> 导出时间: '+new Date().toLocaleString('zh-CN')+'\\n\\n';
  md += '## 完成情况\\n\\n';
  md += '- 完成步骤: '+done.length+'/'+pb.total+'\\n';
  md += '- 完成率: '+pct+'%\\n\\n';
  md += '## 已完成步骤\\n\\n';
  done.forEach(s => {{ md += '- [x] Step '+s+'\\n'; }});
  const undone = Array.from({{length:pb.total}},((_,i)=>i+1)).filter(s=>!done.includes(s));
  if(undone.length) {{ md += '\\n## 待完成步骤\\n\\n'; undone.forEach(s=>{{md+='- [ ] Step '+s+'\\n';}}); }}
  const blob = new Blob([md], {{type:'text/markdown;charset=utf-8'}});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = pbId+'-progress-'+new Date().toISOString().slice(0,10)+'.md';
  a.click();
}}
function exportAllProgress() {{
  let md = '# paper2skills 全部手册进度报告\\n\\n';
  md += '> 导出时间: '+new Date().toLocaleString('zh-CN')+'\\n\\n';
  md += '| 手册 | 完成率 | 步骤 |\\n|------|--------|------|\\n';
  PB_META.forEach(pb => {{
    const done = JSON.parse(localStorage.getItem('pb_progress_'+pb.id)||'[]');
    const pct = pb.total>0?Math.round(done.length/pb.total*100):0;
    md += '| '+pb.name+' | '+pct+'% | '+done.length+'/'+pb.total+' |\\n';
  }});
  const blob = new Blob([md], {{type:'text/markdown;charset=utf-8'}});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'playbook-progress-'+new Date().toISOString().slice(0,10)+'.md';
  a.click();
}}
window.addEventListener('DOMContentLoaded', loadAllProgress);
</script>
"""
    return html_page("手册执行进度看板", body, nav="../", active_nav="playbooks")

