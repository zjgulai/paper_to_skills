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

import builders.site_config as site_config
from builders.site_config import (
    AGENT_CATALOG,
    BASE_DIR,
    CODE_PREVIEW_MAX_LINES,
    KNOWN_SKILL_IDS,
    PlaybookSkill,
    SKILL_HANDBOOK_MAP,
    SITE_DOMAIN,
    SITE_URL,
    load_capability_truth,
)
from builders.evidence_audit import _contains_commercial_metric, render_evidence_statement
from builders.skill_parser import display_title, is_arxiv_id, slugify
from builders.biz_axis_builder import render_skill_axis_strip

# Mirrors .brand-icon in css_builder. Colors are literal because an SVG served as
# an icon renders isolated from the document, so var(--accent) never resolves here.
FAVICON_SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32" role="img" aria-label="paper2skills">
  <style>
    .bg { fill: #586B9F } .fg { fill: #FFFFFF }
    @media (prefers-color-scheme: dark) {
      .bg { fill: #8A9FD3 } .fg { fill: #242F4D }
    }
  </style>
  <rect width="32" height="32" rx="7" class="bg"/>
  <text x="16" y="23.5" text-anchor="middle" font-family="system-ui,sans-serif" font-size="21" font-weight="800" class="fg">P</text>
</svg>
"""


def favicon_tags(nav: str = "") -> str:
    return f'<link rel="icon" type="image/svg+xml" href="{nav}assets/favicon.svg">'


def render_auth_widget(suffix: str = "") -> str:
    """Render the static identity boundary; the site ships no login surface."""
    return (
        f'<div id="p2s-auth-widget{suffix}" class="p2s-auth-boundary" '
        'style="margin-left:8px;display:flex;align-items:center;gap:6px;color:var(--muted);font-size:12px;white-space:nowrap" '
        'title="Portal 身份尚未映射到产品角色">'
        '<span>访客模式</span></div>'
    )


def theme_bootstrap() -> str:
    """Resolve the theme before first paint so the page never flashes the wrong palette.

    Must stay inline and blocking in <head>: any external script would let the
    browser paint the light palette first, then repaint dark.
    """
    return (
        '<script>'
        '(function(){try{'
        'var s=localStorage.getItem("p2s-theme");'
        'var m=window.matchMedia&&window.matchMedia("(prefers-color-scheme: dark)").matches;'
        'var t=(s==="dark"||s==="light")?s:(m?"dark":"light");'
        'document.documentElement.setAttribute("data-theme",t);'
        'document.documentElement.style.colorScheme=t;'
        '}catch(e){document.documentElement.setAttribute("data-theme","light");}})();'
        '</script>'
    )


def theme_switch_script() -> str:
    """Wire the toggle button and follow the OS preference until the user chooses.

    Emitted from <body> scripts, so it is a plain string: no f-string brace
    doubling, and both page shells share one implementation.
    """
    return """(function () {
  var root = document.documentElement;
  var btn = document.getElementById('theme-toggle');
  function apply(next) {
    root.setAttribute('data-theme', next);
    root.style.colorScheme = next;
    // Canvas renderers bake colours at draw time, so they cannot follow the
    // CSS variables the way DOM surfaces do.
    document.dispatchEvent(new CustomEvent('p2s:theme', { detail: { theme: next } }));
  }
  if (btn) {
    btn.addEventListener('click', function () {
      var next = root.getAttribute('data-theme') === 'dark' ? 'light' : 'dark';
      apply(next);
      try { localStorage.setItem('p2s-theme', next); } catch (e) {}
    });
  }
  if (window.matchMedia) {
    var mq = window.matchMedia('(prefers-color-scheme: dark)');
    var onChange = function (e) {
      try { if (localStorage.getItem('p2s-theme')) return; } catch (err) { return; }
      apply(e.matches ? 'dark' : 'light');
    };
    if (mq.addEventListener) mq.addEventListener('change', onChange);
    else if (mq.addListener) mq.addListener(onChange);
  }
})();"""


def theme_toggle_button() -> str:
    return (
        '<button class="theme-toggle" id="theme-toggle" type="button" '
        'aria-label="切换深浅色主题" title="切换深浅色主题">'
        '<svg class="icon-moon" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/></svg>'
        '<svg class="icon-sun" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<circle cx="12" cy="12" r="4.5"/>'
        '<path d="M12 2v2.5M12 19.5V22M4.93 4.93l1.77 1.77M17.3 17.3l1.77 1.77'
        'M2 12h2.5M19.5 12H22M4.93 19.07l1.77-1.77M17.3 6.7l1.77-1.77"/></svg>'
        '</button>'
    )


def search_trigger() -> str:
    return (
        '<button class="search-trigger" id="search-trigger" type="button" '
        'aria-label="打开搜索面板（⌘K）" aria-haspopup="dialog">'
        '<span>搜索技能 / 业务节点 / 入口…</span>'
        '<kbd class="kbd">⌘K</kbd>'
        '</button>'
    )


def command_palette_markup() -> str:
    """The ⌘K palette shell. Result rows are rendered by assets/search.js."""
    return (
        '<div class="cmdk-backdrop" id="cmdk-backdrop" hidden></div>'
        '<div class="cmdk" id="cmdk" role="dialog" aria-modal="true" '
        'aria-label="搜索面板" hidden>'
        '<div class="cmdk-input-row">'
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
        'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<circle cx="11" cy="11" r="7"/><path d="M21 21l-4.35-4.35"/></svg>'
        '<input class="cmdk-input" id="cmdk-input" type="text" autocomplete="off" '
        'spellcheck="false" placeholder="搜索技能 / 业务节点 / 常用入口…" '
        'role="combobox" aria-expanded="false" aria-controls="cmdk-list" '
        'aria-autocomplete="list" aria-label="搜索技能、业务节点与常用入口">'
        '<button class="cmdk-clear" id="cmdk-clear" type="button" hidden>清除</button>'
        '<kbd class="kbd">Esc</kbd>'
        '</div>'
        '<div class="cmdk-list" id="cmdk-list" role="listbox" '
        'aria-label="搜索结果"></div>'
        '<div class="cmdk-footer">'
        '<span><kbd class="kbd">↑</kbd><kbd class="kbd">↓</kbd> 移动</span>'
        '<span><kbd class="kbd">↵</kbd> 打开</span>'
        '<span><kbd class="kbd">Esc</kbd> 关闭</span>'
        '</div>'
        '</div>'
    )


def build_capability_gate_js() -> str:
    """Build a fail-closed browser client backed by the shared truth source."""
    truth_json = json.dumps(load_capability_truth(), ensure_ascii=False, separators=(",", ":"))
    return f"""(function(){{
  'use strict';
  const staticTruth={truth_json};
  function resolve(raw,role){{
    const chosen=role||raw.default_role||'visitor';
    const caps={{}};
    Object.entries(raw.capabilities||{{}}).forEach(function(entry){{
      const id=entry[0],item=Object.assign({{}},entry[1]);
      const allowed=(item.allowed_roles||[]).includes(chosen);
      item.capability_id=id;
      item.role_allowed=allowed;
      item.action_enabled=item.status!=='unavailable'&&allowed;
      item.effective_status=item.action_enabled?item.status:'unavailable';
      caps[id]=item;
    }});
    return Object.assign({{}},raw,{{current_role:chosen,current_role_label:(raw.roles[chosen]||{{}}).label||chosen,authenticated:chosen!=='visitor',capabilities:caps}});
  }}
  let current=resolve(staticTruth,'visitor');
  let finish;
  const ready=new Promise(function(done){{finish=done;}});
  const api={{
    ready:ready,
    get:function(id){{return current.capabilities[id]||{{status:'unavailable',effective_status:'unavailable',action_enabled:false,reason:'能力未登记'}};}},
    snapshot:function(){{return current;}}
  }};
  window.P2SCapabilities=api;
  fetch('/api/capabilities',{{credentials:'include',cache:'no-store'}})
    .then(function(response){{if(!response.ok)throw new Error('capability source unavailable');return response.json();}})
    .then(function(remote){{current=remote;finish(current);document.dispatchEvent(new CustomEvent('p2s:capabilities',{{detail:current}}));}})
    .catch(function(){{finish(current);document.dispatchEvent(new CustomEvent('p2s:capabilities',{{detail:current}}));}});
}})();
"""


def html_page(title: str, body: str, nav: str = "", active_nav: str = "") -> str:
    def sidebar_link(href: str, label: str, key: str = "", icon: str = "") -> str:
        active = ' aria-current="page" class="active"' if key and key == active_nav else ""
        icon_html = f'<span class="sbl-icon">{icon}</span>' if icon else ""
        return f'<a href="{nav}{href}"{active}>{icon_html}<span class="sbl-text">{label}</span></a>'

    def sidebar_section(label: str, links: str) -> str:
        return f'<div class="sb-section"><p class="sb-label">{label}</p><div class="sb-links">{links}</div></div>'

    chart_snippet = '<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.umd.min.js"></script>' if "new Chart(" in body else ""
    auth_widget = render_auth_widget()
    theme_head = theme_bootstrap()
    theme_script = theme_switch_script()
    theme_button = theme_toggle_button()
    search_btn = search_trigger()
    palette = command_palette_markup()

    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <meta name="description" content="paper2skills — 母婴跨境电商 AI 决策知识库，{html.escape(title)}">
  <meta property="og:type" content="website">
  <meta property="og:site_name" content="paper2skills Playbook">
  <meta property="og:title" content="{html.escape(title)} · paper2skills">
  <meta property="og:description" content="母婴跨境电商 AI 决策基础设施 — {html.escape(title)}">
  <meta property="og:image" content="{SITE_URL}/assets/og-cover.svg">
  <meta property="og:url" content="{SITE_URL}/">
  <meta name="twitter:card" content="summary_large_image">
  <meta name="twitter:title" content="{html.escape(title)} · paper2skills">
  <meta name="twitter:description" content="母婴跨境电商 AI 决策知识库与 26 个结构化 Agent 能力定义">
  <meta name="twitter:image" content="{SITE_URL}/assets/og-cover.svg">
  <title>{html.escape(title)} · paper2skills</title>
  {theme_head}
  {favicon_tags(nav)}
  <link rel="stylesheet" href="{nav}assets/style.css">
  {chart_snippet}
</head>
<body>
  <header class="topbar">
    <button class="hamburger" id="hamburger" aria-label="打开导航菜单" aria-expanded="false">
      <span></span><span></span><span></span>
    </button>
    <a class="brand" href="{nav}index.html">
      <span class="brand-icon">P</span>
      <span class="brand-name">paper2skills<span class="brand-tag">Playbook</span></span>
    </a>
    <div class="topbar-right">
      {search_btn}
      {theme_button}
      {auth_widget}
    </div>
  </header>
  {palette}
  <div class="mobile-nav-overlay" id="mobile-overlay"></div>
  <main class="layout">
    <aside class="sidebar" id="sidebar">
       <div class="sb-top">
         {sidebar_section('工作台',
           sidebar_link('index.html', '知识工作台', 'index', '') +
           sidebar_link('chat.html', '知识库检索路由', 'chat', '')
         )}
         {sidebar_section('场景与方案',
           sidebar_link('playbooks/index.html', '场景执行手册', 'playbooks', '') +
           sidebar_link('solutions/index.html', '系统架构方案', 'solutions', '') +
           sidebar_link('agents.html', '智能体目录', 'agents', '')
         )}
         {sidebar_section('业务价值网络',
           sidebar_link('business/index.html', '业务节点总览', 'business', '') +
           sidebar_link('roles/index.html', '岗位与责任节点', 'roles', '') +
           sidebar_link('value-stream/index.html', '价值流与经营链', 'value-stream', '')
         )}
         {sidebar_section('方法论与图谱',
           sidebar_link('domains/index.html', '按方法域浏览', 'domains', '') +
           sidebar_link('topics/index.html', '按业务主题浏览', 'topics', '') +
           sidebar_link('workflows/index.html', '业务决策工作流', 'workflows', '') +
           sidebar_link('graph/overview.html', '技能关系图谱', 'graph', '') +
           sidebar_link('skills/index.html', '全部 Skills', 'skills', '')
         )}
      </div>
    </aside>
    <section class="content">{body}</section>
  </main>

  <!-- AI Chat Panel -->
  <script src="{nav}assets/playbook-data.js"></script>
  <script src="{nav}assets/search.js"></script>
  <script>
  const hbtn = document.getElementById('hamburger');
  const overlay = document.getElementById('mobile-overlay');
  const sidebar = document.getElementById('sidebar');
  function toggleMenu(open) {{
    hbtn.setAttribute('aria-expanded', open);
    hbtn.classList.toggle('open', open);
    sidebar.classList.toggle('open', open);
    overlay.classList.toggle('show', open);
    document.body.style.overflow = open ? 'hidden' : '';
  }}
  hbtn.addEventListener('click', () => toggleMenu(hbtn.getAttribute('aria-expanded') !== 'true'));
  overlay.addEventListener('click', () => toggleMenu(false));

  {theme_script}
  </script>
</body>
</html>"""


def skill_url(skill_id: str, nav: str = "") -> str:
    return f"{nav}skills/{skill_id}.html"


def render_skill_card(skill: PlaybookSkill, nav: str = "") -> str:
    diff_html = (
        f"<span class='sc-diff' title='实现难度' aria-label='实现难度 {html.escape(skill.difficulty)}'>{html.escape(skill.difficulty)}</span>"
        if skill.difficulty else ""
    )
    footer_html = f"<div class='sc-footer'>{diff_html}</div>" if diff_html else ""
    description = skill.problem_solved or skill.algorithm_summary
    evidence_text = description
    if skill.roi_figure:
        evidence_text = f"{description}；量化示例：{skill.roi_figure}"
    evidence = render_evidence_statement(
        statement_id=f"skill:{skill.skill_id}:card-scope",
        statement_type="example",
        text=evidence_text,
        source=skill.path,
        status="review_required",
        boundary="索引卡用于检索；业务映射与量化示例不构成客户结果或收益承诺。",
        surface="skill-card",
        commercial=_contains_commercial_metric(evidence_text),
        compact=True,
    )
    data_domain = html.escape(skill.domain_dir)
    data_diff   = html.escape(skill.difficulty or "")
    return f"""<article class="card skill-card anim-fade-in-up" data-domain="{data_domain}" data-diff="{data_diff}">
  <div class="sc-domain">{html.escape(skill.domain_dir)}</div>
  <h3 class="sc-title"><a href="{skill_url(skill.skill_id, nav)}">{html.escape(display_title(skill.title, skill.skill_id))}</a></h3>
  <div class="sc-id" style="font-size:11px;color:var(--muted,#485987);font-family:ui-monospace,SFMono-Regular,Menlo,monospace;margin:2px 0 0;letter-spacing:.01em;word-break:break-all">{html.escape(skill.skill_id)}</div>
  {evidence}
  {footer_html}
</article>"""


def link_list(items: list[str], nav: str = "", skill_ids: set[str] | None = None) -> str:
    if not items:
        return "<p class='muted'>暂无</p>"
    _ids = skill_ids if skill_ids is not None else KNOWN_SKILL_IDS
    rows = []
    for item in items:
        escaped = html.escape(item)
        if item in _ids:
            rows.append(f"<li><a href='{skill_url(item, nav)}'>{escaped}</a></li>")
        else:
            rows.append(f"<li><span class='muted'>{escaped}</span></li>")
    return "<ul>" + "".join(rows) + "</ul>"


_EVO_CACHE: dict[str, float] = {}

def _load_evo_score(skill_id: str, root: Path) -> float:
    if skill_id in _EVO_CACHE:
        return _EVO_CACHE[skill_id]
    evo_path = root / ".evo" / f"{skill_id}.jsonl"
    score = 0.0
    if evo_path.exists():
        try:
            lines = [l for l in evo_path.read_text(encoding="utf-8").strip().split("\n") if l.strip()]
            records = [json.loads(l) for l in lines]
            score = max(r.get("best", r.get("score", 0)) for r in records)
        except Exception:
            pass
    _EVO_CACHE[skill_id] = score
    return score


_FM_RE = re.compile(r"\A---[ \t]*\r?\n(.*?)\r?\n---[ \t]*(?:\r?\n|\Z)", re.DOTALL)


def frontmatter_block(content: str) -> str:
    """返回 YAML frontmatter 正文（不含两条 `---`）；没有则返回空串。

    评分器原先拿 `content[:600]` 当 frontmatter 的窗口，但窗口是**字符数**不是**结构**：
    键越多、值越长，`roadmap_phase` 就会被挤出 600 之外，卡片明明有这个字段却被判没有。
    实测 5 张 `04-供应链` 卡即如此（`roadmap_phase:` 分别落在第 604/617/629/633/641 字符）。
    """
    m = _FM_RE.match(content)
    if m:
        return m.group(1)
    if content.startswith("---"):          # 只有开栏没有闭栏：整段视作 frontmatter（与旧判据一致）
        return content.split("\n", 1)[1] if "\n" in content else ""
    return ""


def _compute_skill_radar(skill_id: str, content: str, root: Path) -> dict:
    total = _load_evo_score(skill_id, root)
    mods = sum(1 for h in ["## ①", "## ②", "## ③", "## ④", "## ⑤"] if h in content)
    fm = frontmatter_block(content)
    has_fm = bool(fm) and "roadmap_phase:" in fm and "doc_type:" in fm
    has_paper = bool(re.search(r'arXiv|arxiv|\b(NeurIPS|ICML|KDD|ICLR|AAAI|WWW|SIGIR|CIKM|WSDM)\b', content))
    v_sec = content[content.find("## ⑤"):content.find("## ⑤") + 800] if "## ⑤" in content else content[-800:]
    has_roi = bool(re.search(r'\d+\s*(?:万|%|元|亿|\$)', v_sec))
    links = len(re.findall(r'\[\[Skill-[^\]]+\]\]', content))
    has_code = bool(re.search(r'```python\n', content))

    d1 = round(mods / 5 * 8, 1)
    d2 = 5.0 if has_fm else (3.0 if content.startswith("---") else 0.0)
    d3 = 10.0 if has_paper else 0.0
    d4 = 8.0 if has_roi else 0.0
    d5 = min(links / 2 * 4, 4.0)
    d6 = 10.0 if has_code else 0.0
    rule_sum = d1 + d2 + d3 + d4 + d5 + d6

    llm_total = max(total - rule_sum, 0) if total > 0 else 28.0
    llm_weights = {"D7": 15, "D8": 10, "D9": 15, "D10": 10, "D11": 5}
    w_sum = sum(llm_weights.values())
    d7 = round(llm_total * llm_weights["D7"] / w_sum, 1)
    d8 = round(llm_total * llm_weights["D8"] / w_sum, 1)
    d9 = round(llm_total * llm_weights["D9"] / w_sum, 1)
    d10 = round(llm_total * llm_weights["D10"] / w_sum, 1)
    d11 = round(llm_total * llm_weights["D11"] / w_sum, 1)

    final_total = round(d1 + d2 + d3 + d4 + d5 + d6 + d7 + d8 + d9 + d10 + d11, 1)
    return {
        "total": final_total if total == 0 else round(total, 1),
        "D1": d1, "D2": d2, "D3": d3, "D4": d4, "D5": d5,
        "D6": d6, "D7": d7, "D8": d8, "D9": d9, "D10": d10, "D11": d11,
    }


def _render_radar_panel(scores: dict) -> str:
    total = scores["total"]
    quality = "优质" if total >= 85 else ("良好" if total >= 75 else ("中等" if total >= 65 else "待改进"))
    badge_color = ("var(--green)" if total >= 85 else
                   "var(--amber)" if total >= 75 else
                   "var(--red)" if total < 65 else "var(--muted)")

    labels = ["结构完整\nD1", "规范完整\nD2", "论文引用\nD3", "ROI量化\nD4",
              "图谱关联\nD5", "代码可执行\nD6", "算法深度\nD7", "代码论文对应\nD8",
              "场景具体\nD9", "三轨验证\nD10", "跨学科迁移\nD11"]
    maxes = [8, 5, 10, 8, 4, 10, 10, 15, 15, 10, 5]
    vals = [scores["D1"], scores["D2"], scores["D3"], scores["D4"], scores["D5"],
            scores["D6"], scores["D7"], scores["D8"], scores["D9"], scores["D10"], scores["D11"]]

    pcts = [round(v / m * 100, 1) for v, m in zip(vals, maxes)]
    weakest_idx = min(range(len(pcts)), key=lambda i: pcts[i])
    weakest_label = labels[weakest_idx].replace("\n", " ")

    labels_js = json.dumps([l.replace("\n", " ") for l in labels])
    vals_js = json.dumps(pcts)
    scores_js = json.dumps([round(v, 1) for v in vals])
    maxes_js = json.dumps(maxes)
    names_js = json.dumps(["D1_modules", "D2_frontmatter", "D3_paper", "D4_roi",
                            "D5_links", "D6_code", "D7_code_depth", "D8_algo",
                            "D9_scenario", "D10_three_track", "D11_crossdomain"])

    weak_tip = f"待加强维度：{weakest_label}（{pcts[weakest_idx]:.0f}%）" if pcts[weakest_idx] < 70 else ""

    return f"""<div class="skill-radar-panel" style="margin:12px 0;padding:16px;background:var(--panel-2);border:1px solid var(--line);border-radius:var(--r-lg,12px)">
  <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:10px">
    <span style="font-size:13px;font-weight:600;color:var(--ink)">Skill 质量评估</span>
    <span style="font-size:12px;font-weight:600;padding:2px 10px;border-radius:var(--r-sm,6px);background:{badge_color};color:var(--panel)">{quality} · {total:.0f}分</span>
  </div>
  {"<div style='font-size:12px;color:var(--red);margin-bottom:8px'>" + weak_tip + "</div>" if weak_tip else ""}
  <div style="display:flex;justify-content:center">
    <canvas id="radar-{scores['D1']:.0f}{scores['D3']:.0f}{scores['D6']:.0f}" width="280" height="230"></canvas>
  </div>
  <script>
  (function(){{
    var c=document.currentScript.previousElementSibling.querySelector('canvas');
    if(!c||typeof Chart==='undefined'){{
      document.currentScript.parentElement.querySelector('canvas').style.display='none';
      return;
    }}
    var labels={labels_js};
    var pcts={vals_js};
    var scores={scores_js};
    var maxes={maxes_js};
    var names={names_js};
    // Canvas bakes colours at draw time, so it cannot follow the CSS variables the
    // rest of the page uses; both palettes are declared here instead.
    var TIER={{
      light:['rgba(47,107,74,0.9)','rgba(143,99,38,0.9)','rgba(168,50,62,0.9)'],
      dark:['rgba(127,176,130,0.9)','rgba(195,153,101,0.9)','rgba(210,140,137,0.9)']
    }};
    var SKIN={{
      light:{{fill:'rgba(88,107,159,0.14)',edge:'rgba(88,107,159,0.8)',grid:'rgba(21,29,50,0.08)',label:'#35436A'}},
      dark:{{fill:'rgba(138,159,211,0.16)',edge:'rgba(138,159,211,0.9)',grid:'rgba(198,210,241,0.14)',label:'#C6D2F1'}}
    }};
    var reduce=!!(window.matchMedia&&window.matchMedia('(prefers-reduced-motion: reduce)').matches);
    function cfg(k){{
      var s=SKIN[k]||SKIN.light,t=TIER[k]||TIER.light;
      return {{
        type:'radar',
        data:{{
          labels:labels,
          datasets:[{{
            label:'得分率%',
            data:pcts,
            backgroundColor:s.fill,
            borderColor:s.edge,
            borderWidth:1.5,
            pointBackgroundColor:pcts.map(function(p){{return t[p<50?2:(p<70?1:0)];}}),
            pointRadius:3.5,
            pointHoverRadius:5
          }}]
        }},
        options:{{
          scales:{{r:{{min:0,max:100,ticks:{{display:false,stepSize:25}},grid:{{color:s.grid}},pointLabels:{{font:{{size:11}},color:s.label}}}}}},
          plugins:{{
            legend:{{display:false}},
            tooltip:{{callbacks:{{label:function(ctx){{
              var i=ctx.dataIndex;
              return labels[i]+'：'+scores[i]+'/'+maxes[i]+'分 ('+pcts[i]+'%)';
            }}}}}}
          }},
          responsive:false,
          animation:{{duration:reduce?0:260}}
        }}
      }};
    }}
    function readTheme(){{return document.documentElement.getAttribute('data-theme')==='dark'?'dark':'light';}}
    var chart=new Chart(c,cfg(readTheme()));
    document.addEventListener('p2s:theme',function(e){{
      var k=(e.detail&&e.detail.theme)||readTheme();
      chart.destroy();
      chart=new Chart(c,cfg(k==='dark'?'dark':'light'));
    }});
  }})();
  </script>
</div>"""


def render_skill_page(skill: PlaybookSkill) -> str:
    nav = "../"

    # Handbook uplinks: show which handbooks use this skill
    hb_refs = SKILL_HANDBOOK_MAP.get(skill.skill_id, [])
    handbook_uplinks = ""
    if hb_refs:
        chips = "".join(
            f"<a class='hb-uplink' href='../playbooks/{html.escape(pb_id)}.html'>{html.escape(pb_name)}</a>"
            for pb_id, pb_name in hb_refs
        )
        handbook_uplinks = f"<div class='hb-uplinks'><span class='hb-uplinks-label'>收录于</span>{chips}</div>"

    _biz = site_config.BIZ_AXIS
    biz_axis_strip = render_skill_axis_strip(skill.skill_id, _biz, "../") if _biz else ""

    # Scenario section: prefer prose paragraphs; fall back to bullet list
    if skill.scenario_paragraphs:
        scenario_html = "".join(f"<p>{html.escape(p)}</p>" for p in skill.scenario_paragraphs)
    elif skill.business_scenarios:
        scenario_html = render_items(skill.business_scenarios)
    else:
        scenario_html = "<p class='muted'>未自动抽取；请查看原始 Skill 卡片。</p>"

    # ROI / value panel
    roi_meta = ""
    if skill.roi_figure or skill.difficulty or skill.priority:
        parts = []
        if skill.roi_figure:
            parts.append(f"<div class='roi-item'><span class='roi-label'>ROI 估算（待验证）</span><span class='roi-value'>{html.escape(skill.roi_figure)}</span></div>")
        if skill.difficulty:
            parts.append(f"<div class='roi-item'><span class='roi-label'>实现难度</span><span class='roi-value'>{html.escape(skill.difficulty)}</span></div>")
        if skill.priority:
            parts.append(f"<div class='roi-item'><span class='roi-label'>业务优先级</span><span class='roi-value'>{html.escape(skill.priority)}</span></div>")
        roi_meta = (
            "<div class='roi-panel anim-fade-in-up anim-delay-2'>"
            + "".join(parts)
            + "</div>"
        )

    # Business context panel (injected from DOMAIN_BUSINESS_CONTEXT)
    biz_panel = ""
    if skill.biz_role or skill.biz_trigger:
        role_html = (
            f"<div class='biz-ctx-item'>"
            f"<span class='biz-ctx-label'>适用角色</span>"
            f"<span class='biz-ctx-value'>{html.escape(skill.biz_role)}"
            + (f"<span class='biz-ctx-secondary'> · {html.escape(skill.biz_role2)}</span>" if skill.biz_role2 else "")
            + f"</span></div>"
        )
        trigger_html = (
            f"<div class='biz-ctx-item biz-ctx-full'>"
            f"<span class='biz-ctx-label'>什么情况下用</span>"
            f"<span class='biz-ctx-value'>{html.escape(skill.biz_trigger)}</span>"
            f"</div>"
        ) if skill.biz_trigger else ""
        outcome_html = (
            f"<div class='biz-ctx-item biz-ctx-full'>"
            f"<span class='biz-ctx-label'>示例目标（需企业数据验证）</span>"
            f"<span class='biz-ctx-value biz-ctx-outcome'>{html.escape(skill.biz_outcome)}</span>"
            f"</div>"
        ) if skill.biz_outcome else ""
        pain_html = (
            f"<div class='biz-ctx-item biz-ctx-full'>"
            f"<span class='biz-ctx-label'>业务痛点</span>"
            f"<div class='biz-pain-tags'>"
            + "".join(
                f"<span class='biz-pain-tag'>{html.escape(p.strip())}</span>"
                for p in skill.biz_pain.split("·") if p.strip()
            )
            + f"</div></div>"
        ) if skill.biz_pain else ""
        platform_html = (
            f"<div class='biz-ctx-item'>"
            f"<span class='biz-ctx-label'>适用平台</span>"
            f"<span class='biz-ctx-value'>{html.escape(skill.biz_platform)}</span>"
            f"</div>"
        ) if skill.biz_platform else ""
        biz_panel = (
            f"<div class='biz-ctx-panel'>"
            f"<div class='biz-ctx-header'>业务视角</div>"
            f"<div class='biz-ctx-grid'>"
            f"{role_html}{platform_html}{trigger_html}{outcome_html}{pain_html}"
            f"</div></div>"
        )

    skill_evidence_statements = [
        render_evidence_statement(
            statement_id=f"{skill.skill_id}:problem",
            statement_type="inference",
            text=skill.problem_solved or skill.algorithm_summary,
            source=skill.path,
            status="review_required",
            boundary="论文方法到业务问题的项目侧映射，不自动证明客户根因。",
            surface="skill",
        )
    ]
    if skill.roi_figure or skill.biz_outcome:
        skill_evidence_statements.append(
            render_evidence_statement(
                statement_id=f"{skill.skill_id}:commercial-example",
                statement_type="example",
                text=skill.roi_figure or skill.biz_outcome,
                source=f"{skill.path}#business-value",
                status="review_required",
                boundary="方法估算或场景示例，不等于客户结果或收益承诺。",
                surface="skill",
                commercial=True,
            )
        )
    skill_evidence_html = (
        "<section class='evidence-statement-group' aria-label='声明证据'>"
        + "".join(skill_evidence_statements)
        + "</section>"
    )

    agent_cases_html = ""

    # ── Phase 8: 一键调用Agent入口（每个Skill页面注入） ──
    from config.agents_data import AGENT_CATALOG as _AGENT_CATALOG
    _skill_to_agents: dict[str, list[dict]] = {}
    for _ag in _AGENT_CATALOG:
        for _sid in _ag.get("linked_skills", []):
            _skill_to_agents.setdefault(_sid, []).append({"id": _ag["id"], "name": _ag["name"]})
    related_agents = _skill_to_agents.get(skill.skill_id, [])
    agent_invoke_html = ""
    if related_agents:
        btns = "".join(
            f"<a href='../agents.html' "
            f"style='display:inline-flex;align-items:center;gap:6px;padding:7px 14px;"
            f"background:var(--accent);color:var(--panel);"
            f"border-radius:6px;font-size:12.5px;font-weight:600;text-decoration:none'>"
            f"{html.escape(ag['name'])}"
            f"</a>"
            for ag in related_agents[:3]
        )
        agent_invoke_html = (
            f"<div style='margin:16px 0;padding:14px 16px;"
            f"background:var(--accent-bg);"
            f"border:1px solid var(--line-accent);border-radius:10px'>"
            f"<div style='font-size:12.5px;font-weight:600;color:var(--accent-dark);margin-bottom:8px'>"
            f"关联智能体能力规格</div>"
            f"<div style='display:flex;flex-wrap:wrap;gap:8px'>{btns}</div>"
            f"</div>"
        )
    try:
        candidate_paths = [
            Path(skill.path),
            Path("paper2skills-vault") / skill.path,
            BASE_DIR / "paper2skills-vault" / skill.path,
        ]
        raw = ""
        for mp in candidate_paths:
            if mp.exists():
                raw = mp.read_text(encoding="utf-8", errors="replace")
                break
        m = re.search(r'##\s*(?:🧪\s*)?调用案例.*?$(.+?)(?=\n##\s|\Z)', raw, re.DOTALL | re.MULTILINE)
        if m:
            case_text = m.group(1).strip()
            lines_html = []
            for line in case_text.split('\n'):
                stripped = line.strip()
                if not stripped:
                    continue
                if '**' in stripped:
                    parts = re.sub(r'\*\*(.+?)\*\*', r'<strong>\1</strong>', html.escape(stripped))
                    lines_html.append(f"<p style='margin:4px 0'>{parts}</p>")
                else:
                    lines_html.append(f"<p style='margin:4px 0;color:var(--ink-2)'>{html.escape(stripped)}</p>")
            inner = "\n".join(lines_html)
            agent_cases_html = (
                f"<div style='margin-top:20px;padding:16px 18px;"
                f"background:var(--green-bg);border:1px solid var(--line-strong);border-radius:var(--r-lg,12px)'>"
                f"<div style='font-size:13px;font-weight:600;color:var(--green-dark);margin-bottom:8px'>智能体调用案例</div>"
                f"{inner}"
                f"<div style='margin-top:8px'><a href='../agents.html' "
                f"style='font-size:12.5px;color:var(--green-dark);font-weight:600'>查看智能体能力目录 →</a></div>"
                f"</div>"
            )
    except Exception:
        pass

    _radar_html = ""
    try:
        _root = BASE_DIR
        _raw_content = ""
        for _cp in [Path(skill.path),
                    Path("paper2skills-vault") / skill.path,
                    _root / "paper2skills-vault" / skill.path]:
            if _cp.exists():
                _raw_content = _cp.read_text(encoding="utf-8", errors="replace")
                break
        if _raw_content:
            _scores = _compute_skill_radar(skill.skill_id, _raw_content, _root)
            _radar_html = _render_radar_panel(_scores)
    except Exception:
        pass

    body = f"""
<nav class="breadcrumbs"><a href="../index.html">首页</a> / <a href="../domains/{slugify(skill.domain_dir)}.html">{html.escape(skill.domain_dir)}</a> / {html.escape(skill.skill_id)}</nav>
<div class="skill-header-block">
  <div class="skill-domain-chip">{html.escape(skill.domain_dir)}</div>
  <h1 class="skill-main-title">{html.escape(skill.title)}</h1>
  <p class="skill-skill-id">{html.escape(skill.skill_id)}</p>
</div>
<div class="skill-toc">
  <a href="#s-problem">1. 问题</a>
  <a href="#s-algo">2. 算法</a>
  <a href="#s-scenario">3. 场景</a>
  <a href="#s-value">4. 价值</a>
  <a href="#s-code">5. 代码</a>
  <a href="#s-relations">6. 关联</a>
</div>
{skill_evidence_html}
<div class="two-col">
  <section class="skill-main-col">
    {biz_panel}
    <h2 id="s-problem">1. 解决的问题</h2>
    <p>{html.escape(skill.problem_solved or skill.algorithm_summary)}</p>
    <h2 id="s-algo">2. 核心算法逻辑</h2>
    {render_md_body(skill.algorithm_body) or f"<p>{html.escape(skill.algorithm_summary)}</p>"}
    <h2 id="s-scenario">3. 业务应用场景</h2>
    {scenario_html}
    <h2 id="s-inputs">4. 输入数据要求</h2>{render_items(skill.inputs) if skill.inputs else "<p class='muted'>未提取到输入条目；请核对原始 Skill 卡片与代码。</p>"}
    <h2 id="s-outputs">5. 输出结果</h2>{render_items(skill.outputs) if skill.outputs else "<p class='muted'>未提取到输出条目；请核对原始 Skill 卡片与代码。</p>"}
    <h2 id="s-value">6. 业务价值与 ROI</h2>{render_items(skill.roi) if skill.roi else ("<p>" + html.escape(skill.roi_figure) + "</p>" if skill.roi_figure else "<p class='muted'>未自动抽取；请查看原始 Skill 卡片。</p>")}
    <h2 id="s-code">7. 代码模板</h2>
    <p class="muted">代码块数量：{skill.code_blocks}{(' · 路径：' + html.escape(skill.code_path)) if skill.code_path else ''}</p>
    {_render_code_preview(skill.code_preview)}
    {agent_cases_html}
    <h2>8. 论文来源</h2>
    {render_paper_sources(skill.papers)}
  </section>
  <aside class="relation-panel" id="s-relations">
    {roi_meta}
    {_radar_html}
    {biz_axis_strip}
    {handbook_uplinks}
    {agent_invoke_html}
    <div class=" tag-row">{''.join(f"<span class='tag'>{html.escape(t)}</span>" for t in skill.tags + skill.topics + skill.workflows)}</div>
    <h2>关联技能网络</h2>
    <svg id="ego-graph" data-skill="{html.escape(skill.skill_id)}" width="280" height="220"></svg>
    <div id="ego-legend" class="ego-legend">
      <span class="edge-dot prereq"></span>前置
      <span class="edge-dot combo" style="margin-left:8px"></span>组合
      <span class="edge-dot ext" style="margin-left:8px"></span>延伸
    </div>
    <h3>前置技能</h3>{link_list(skill.relations.get('prerequisite', []), nav)}
    <h3>延伸技能</h3>{link_list(skill.relations.get('extends', []), nav)}
    <h3>可组合技能</h3>{link_list(skill.relations.get('combinable', []), nav)}
    <h3>对照技能</h3>{link_list(skill.relations.get('contrast', []), nav)}
  </aside>
</div>
<script src="https://cdn.jsdelivr.net/npm/d3@7/dist/d3.min.js"></script>
<script src="../assets/ego-graph.js"></script>
<script>
function copyCode(btn) {{
  // 按钮在 .code-header 内，nextElementSibling 恒为 null —— 旧写法一直复制的是空串
  var wrap = btn.closest ? btn.closest('.code-wrap') : null;
  var pre = (wrap ? wrap.querySelector('pre') : null) || btn.nextElementSibling;
  var text = pre ? pre.textContent : '';
  if (!text) {{ btn.textContent = '无可复制代码'; setTimeout(function() {{ btn.textContent = '复制'; }}, 1500); return; }}
  navigator.clipboard.writeText(text).then(function() {{
    btn.textContent = '已复制';
    btn.classList.add('copied');
    setTimeout(function() {{
      btn.textContent = '复制';
      btn.classList.remove('copied');
    }}, 2000);
  }}).catch(function() {{
    btn.textContent = '复制失败';
    setTimeout(function() {{ btn.textContent = '复制'; }}, 1500);
  }});
}}
</script>"""
    return html_page(skill.title, body, nav)


def _md_inline(text: str) -> str:
    text = re.sub(r'\*\*(.+?)\*\*', r'<strong>\1</strong>', text)
    text = re.sub(r'\*([^*]+?)\*', r'<em>\1</em>', text)
    return text


_WIKILINK_RE = re.compile(r"\[\[([^\]|#]+)(?:[|#][^\]]*)?\]\]")
_TABLE_SEP_RE = re.compile(r"^\s*\|?[\s:|-]{3,}\|?\s*$")
_LIST_UL_RE = re.compile(r"^\s*[-*+]\s+(.*)$")
_LIST_OL_RE = re.compile(r"^\s*\d+[.)]\s+(.*)$")
_HEADING_RE = re.compile(r"^\s*(#{1,6})\s+(.*?)\s*$")


def _md_span(escaped: str) -> str:
    """行内格式：先反引号代码，再交给 _md_inline 处理粗体/斜体。"""
    escaped = re.sub(r"`([^`]+)`", r"<code>\1</code>", escaped)
    return _md_inline(escaped)


def render_md_body(text: str) -> str:
    """把整节 Markdown 正文渲染成 HTML。

    存在的理由：Skill 页此前只渲染 ① 的第一行，导致含 $$ 公式的卡片在发布页
    整块丢失（实测 567/569 张）。这里按字段结构重建：围栏代码、**整行** $$…$$ 公式、
    小标题、无序/有序列表、管道表格、段落。

    两个刻意的边界：
    - 只把"整行成对的 $$"当公式块，不碰行内 $…$，因为正文里的单个 $ 绝大多数是金额
      （如 `$1,050`、`$48万`），按行内数学处理会把商业数字渲染坏。
    - 先转义再重建标签，且 [[wikilink]] 只取显示文本 —— 关系已有右侧面板承载，
      在正文里造链接会与那边的计数重复。
    """
    if not text or not text.strip():
        return ""
    out: list[str] = []
    lines = text.split("\n")
    i, n = 0, len(lines)
    para: list[str] = []

    def flush_para() -> None:
        if para:
            chunk = " ".join(x.strip() for x in para if x.strip())
            if chunk:
                chunk = _WIKILINK_RE.sub(lambda m: m.group(1).strip(), chunk)
                out.append(f"<p>{_md_span(html.escape(chunk, quote=False))}</p>")
            para.clear()

    while i < n:
        line = lines[i]
        stripped = line.strip()

        if stripped.startswith("```"):
            flush_para()
            lang = stripped[3:].strip()
            buf: list[str] = []
            i += 1
            while i < n and not lines[i].strip().startswith("```"):
                buf.append(lines[i])
                i += 1
            i += 1  # 跳过闭合围栏
            body = html.escape("\n".join(buf), quote=False)
            label = f" data-lang='{html.escape(lang)}'" if lang else ""
            out.append(f"<pre{label}><code>{body}</code></pre>")
            continue

        if re.match(r"^\$\$.+\$\$$", stripped):
            flush_para()
            out.append(
                "<pre class='math-block' data-lang='latex'>"
                f"{html.escape(stripped[2:-2].strip(), quote=False)}</pre>")
            i += 1
            continue

        if stripped == "$$":  # 多行 $$ 块
            flush_para()
            buf = []
            i += 1
            while i < n and lines[i].strip() not in ("$$", "$$$$"):
                buf.append(lines[i].strip())
                i += 1
            i += 1
            if buf:
                out.append(
                    "<pre class='math-block' data-lang='latex'>"
                    f"{html.escape(' '.join(buf), quote=False)}</pre>")
            continue

        m = _HEADING_RE.match(line)
        if m:
            flush_para()
            depth = min(max(len(m.group(1)) - 2, 3), 5)  # 页面用 h2 分节，节内从 h3 起
            title = _WIKILINK_RE.sub(lambda x: x.group(1).strip(), m.group(2))
            out.append(f"<h{depth}>{_md_span(html.escape(title, quote=False))}</h{depth}>")
            i += 1
            continue

        if stripped.startswith("|") and i + 1 < n and _TABLE_SEP_RE.match(lines[i + 1] or "|"):
            flush_para()
            header = [c.strip() for c in stripped.strip("|").split("|")]
            i += 2
            rows: list[list[str]] = []
            while i < n and lines[i].strip().startswith("|"):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            th = "".join(f"<th>{_md_span(html.escape(c, quote=False))}</th>" for c in header)
            trs = "".join(
                "<tr>" + "".join(f"<td>{_md_span(html.escape(c, quote=False))}</td>" for c in r) + "</tr>"
                for r in rows)
            out.append(f"<table class='md-table'><thead><tr>{th}</tr></thead><tbody>{trs}</tbody></table>")
            continue

        ul = _LIST_UL_RE.match(line)
        ol = _LIST_OL_RE.match(line) if not ul else None
        if ul or ol:
            flush_para()
            ordered = bool(ol)
            items: list[str] = []
            while i < n:
                cur = _LIST_OL_RE.match(lines[i]) if ordered else _LIST_UL_RE.match(lines[i])
                if not cur:
                    break
                items.append(_WIKILINK_RE.sub(lambda x: x.group(1).strip(), cur.group(1)))
                i += 1
            tag = "ol" if ordered else "ul"
            out.append(f"<{tag}>" + "".join(
                f"<li>{_md_span(html.escape(x, quote=False))}</li>" for x in items) + f"</{tag}>")
            continue

        if stripped == "" or stripped in ("---", "***"):
            flush_para()
            i += 1
            continue

        para.append(stripped.lstrip("> "))
        i += 1

    flush_para()
    return "".join(out)


def render_items(items: list[str]) -> str:
    if not items:
        return "<p class='muted'>未自动抽取；请查看原始 Skill 卡片。</p>"
    return "<ul>" + "".join(f"<li>{_md_inline(html.escape(item))}</li>" for item in items) + "</ul>"


@lru_cache(maxsize=1)
def _paper_titles() -> dict[str, str]:
    """arXiv id → 标题，取自 `artifacts/local-paper-titles.json`（712 份已下载 PDF）。

    其中 707 条标题的 `title_source` 是 `arxiv_api`，不是「PDF 首页挑最长行」的启发式，
    所以可以直接当链接文字。文件缺失或损坏时退化为裸号链接，不让构建失败。
    """
    path = BASE_DIR / "artifacts" / "local-paper-titles.json"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return {
        str(entry.get("arxiv_id")): str(entry.get("title")).strip()
        for entry in payload.get("papers", [])
        if entry.get("arxiv_id") and entry.get("title")
    }


def render_paper_sources(items: list[str]) -> str:
    """Render paper references: local title when one exists, otherwise the bare arXiv id."""
    if not items:
        return "<p class='muted'>本卡未登记论文来源。</p>"
    titles = _paper_titles()
    rendered = []
    for item in items:
        safe_item = html.escape(item)
        if not is_arxiv_id(item):
            rendered.append(f"<li>{safe_item}</li>")
            continue
        link = (
            f"<a href='https://arxiv.org/abs/{safe_item}' "
            f"target='_blank' rel='noopener noreferrer'>"
        )
        title = titles.get(item)
        if title:
            rendered.append(
                f"<li>{link}{html.escape(title)}</a> "
                f"<span class='muted'>{safe_item}</span></li>"
            )
        else:
            rendered.append(f"<li>{link}{safe_item}</a></li>")
    disclaimer = "<p class='muted'>论文链接用于核验方法来源，不自动证明本页商业结果。</p>"
    return disclaimer + "<ul>" + "".join(rendered) + "</ul>"


def _render_code_preview(code: str) -> str:
    if not code:
        return "<p class='muted'>请查看原始 Skill 卡片获取完整代码。</p>"
    total_lines = code.count("\n") + 1
    shown = code
    # CODE_PREVIEW_MAX_LINES = 0 表示无上限（用户裁定）：整块原样显示，复制即完整代码
    truncated = CODE_PREVIEW_MAX_LINES > 0 and total_lines > CODE_PREVIEW_MAX_LINES
    if truncated:
        shown = "\n".join(code.splitlines()[:CODE_PREVIEW_MAX_LINES])
    escaped = html.escape(shown)
    # 检测语言
    lang = "Python" if "import " in code or "def " in code or "print(" in code else "Code"
    line_count = shown.count("\n") + 1
    meta = (f"{line_count} / {total_lines} 行 · 已截断，复制不等于完整代码"
            if truncated else f"{line_count} 行 · 完整显示")
    return (
        f"<div class='code-wrap'>"
        f"<div class='code-header'>"
        f"<span class='code-lang-badge'>{lang}</span>"
        f"<span class='code-meta'>{meta}</span>"
        f"<button class='copy-btn' onclick='copyCode(this)' title='复制代码'>"
        f"<svg width='13' height='13' viewBox='0 0 24 24' fill='none' stroke='currentColor' stroke-width='2'><rect x='9' y='9' width='13' height='13' rx='2'/><path d='M5 15H4a2 2 0 01-2-2V4a2 2 0 012-2h9a2 2 0 012 2v1'/></svg>"
        f"复制"
        f"</button>"
        f"</div>"
        f"<pre class='code-preview' data-lang='{lang}'><code>{escaped}</code></pre>"
        f"</div>"
    )

