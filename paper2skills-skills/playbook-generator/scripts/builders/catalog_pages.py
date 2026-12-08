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
    ENTERPRISE_EMAIL,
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
.sol-roi{{font-size:12.5px;font-weight:600;color:var(--green-dark);background:var(--green-bg);border:1px solid rgba(38,99,70,.18);border-radius:var(--r-xs);padding:6px 10px}}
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
.sd-roi-banner{{background:var(--green-bg);border:1px solid rgba(38,99,70,.2);border-radius:var(--r-md);padding:10px 14px;font-size:13px;font-weight:600;color:var(--green-dark);display:flex;align-items:center;gap:8px;margin-bottom:14px}}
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
.sd-trap{{display:flex;gap:10px;padding:14px;background:var(--amber-bg);border:1px solid rgba(148,80,22,.2);border-radius:var(--r-md)}}
.sd-trap-no{{width:26px;height:26px;background:var(--amber);color:#fff;border-radius:50%;display:flex;align-items:center;justify-content:center;font-size:12px;font-weight:600;flex-shrink:0;margin-top:2px}}
.sd-trap strong{{font-size:13.5px;font-weight:600;color:var(--amber-dark);display:block;margin-bottom:3px}}
.sd-trap p{{font-size:12.5px;color:var(--amber-dark);margin:0;line-height:1.55}}
.sd-skills{{display:flex;flex-wrap:wrap;gap:6px}}
.sd-skill-chip{{font-size:12.5px;background:var(--panel-2);color:var(--ink-2);border:1px solid var(--line);border-radius:var(--r-xs);padding:4px 10px;text-decoration:none;transition:border-color var(--t),color var(--t)}}
.sd-skill-chip:hover{{border-color:var(--accent);color:var(--accent-dark)}}
</style>
"""
    return html_page(sol['title'], body, nav="../", active_nav="solutions")


def _render_roadmap_page_unverified_archive(
    skill_lookup: dict[str, "PlaybookSkill"], skill_count: int
) -> str:
    """Archived pre-P0-7C roadmap retained only for source-level comparison."""

    PHASES = [
        {
            "id": "phase1",
            "label": "Phase 1",
            "period": "第 1-3 个月",
            "theme": "立竿见影（Month 1-3）",
            "color": "#2563eb",
            "bg": "#eff6ff",
            "tagline": "30 天内出数字，首月可见 ROI",
            "roi": "800 - 1,900 万/年",
            "items": [
                {
                    "icon": "SC",
                    "title": "供应链预测基线",
                    "story": "某母婴品牌 60+ SKU × 多仓 × 多市场，每月底 2-3 名 PM 纯人工对账三层预测数字——SKU 求和对不上仓库数，仓库数对不上市场总量，相差最高 50%。",
                    "result": "HiFoReAd 分层调和后：对账人力清零，补货计划冲突率降至 < 5%",
                    "roi": "800-1,500 万/年",
                    "skills": ["Skill-Hierarchical-Demand-Forecasting-Reconciliation", "Skill-Demand-Forecasting-Supply-Chain"],
                },
                {
                    "icon": "AI",
                    "title": "客服智能路由 + 70% 工单自动化",
                    "story": "某品牌日均 5 万条跨领域工单，人工路由正确率 61%，每天约 1 万条工单需二次转单；新手妈妈咨询「宝宝 3 月夜醒频繁」，人工客服响应平均 72 小时，且有医疗合规风险。",
                    "result": "AgentRouter 路由正确率 61% → 82%；客服决策树从历史日志自学，70% 工单实现自动化处理，年节省运营成本",
                    "roi": "1,900 万/年（路由）+ 600 万/年（自动化）",
                    "skills": ["Skill-AgentRouter-KG-Guided", "Skill-Customer-Journey-Decision-Tree"],
                },
                {
                    "icon": "RA",
                    "title": "广告归因修正",
                    "story": "某品牌 TikTok 渠道被 naive 归因分配 45% 贡献，但因果 ITE 分析显示真实增量只有 32%——13% 的购买是用户自然意愿，和广告无关。",
                    "result": "纠正后 TikTok 预算从 $40K 调至 $30K，节省的 $10K 转投 Google（ITE 更高），预算效率提升",
                    "roi": "10-20 万/年",
                    "skills": ["Skill-Causal-Attribution-Bridge"],
                },
            ],
        },
        {
            "id": "phase2",
            "label": "Phase 2",
            "period": "第 4-6 个月",
            "theme": "让快赢可持续（Month 4-6）",
            "color": "#7c3aed",
            "bg": "#f5f3ff",
            "tagline": "让 Phase 1 的效果可持续、可复制",
            "roi": "200 - 500 万/年（新增）",
            "items": [
                {
                    "icon": "KG",
                    "title": "产品知识图谱",
                    "story": "AI 在没有结构化产品知识的情况下，给用户推荐「买了吸奶器的用户还需要什么」——它不知道硅胶法兰和乳头霜属于哺乳期刚需配件，推荐准确率极低。",
                    "result": "构建产品 KG 后：KGQA 查询召回率 52% → 92%，跨品类推荐 CTR +18%",
                    "roi": "20-35 万/年（推荐层增量）",
                    "skills": ["Skill-Hierarchical-Product-KG-Construction", "Skill-Ontology-Schema-Design"],
                },
                {
                    "icon": "VP",
                    "title": "A/B 实验平台",
                    "story": "某品牌每次调整定价策略或上新 listing，无法区分效果是真实改进还是季节波动。团队争论持续数周，决策依赖「感觉」。",
                    "result": "Switchback 实验体系搭建后：物流/双边市场实验可信，决策从争论变为数据裁决",
                    "roi": "1,500 万/年（错误决策避免）",
                    "skills": ["Skill-Switchback-Experiment-Design", "Skill-CUPED-Variance-Reduction"],
                },
                {
                    "icon": "AA",
                    "title": "多渠道库存池化",
                    "story": "Amazon FBA 仓吸奶器缺货（超卖），独立站海外仓还有 200 件积压，TikTok Shop 慢速消化——三渠道不互通，总库存 800 件但某渠道已断货。",
                    "result": "跨渠道动态调拨后：总库存减少 15-25%，缺货率 8% → 3%",
                    "roi": "200-400 万/年",
                    "skills": ["Skill-Multi-Channel-Inventory-Pooling"],
                },
            ],
        },
        {
            "id": "phase3",
            "label": "Phase 3",
            "period": "第 7-12 个月",
            "theme": "建立不对称优势（Month 7-12）",
            "color": "#059669",
            "bg": "#f0fdf4",
            "tagline": "竞争对手需要 18 个月才能追上这里",
            "roi": "5,000 万+ 潜力（战略级）",
            "items": [
                {
                    "icon": "PR",
                    "title": "AI 定价引擎",
                    "story": "某品牌大促前手动跟价——降太多伤利润，降太少丢份额。运营靠经验感知，每次大促前都是高压决策，无法同时优化当前销量和品牌长期溢价。",
                    "result": "AIGP 动态定价 A/B 实测：GMV +13%，实验数据非预测值",
                    "roi": "1,321 万/年（A/B 实测）",
                    "skills": ["Skill-AIGP-LLM-Dynamic-Pricing", "Skill-Dynamic-Pricing-Elasticity"],
                },
                {
                    "icon": "TC",
                    "title": "AI 内容工厂",
                    "story": "某品牌进入德国/日本市场，需要本地化口播 Review 视频。人工方案：雇本地 KOL 拍摄，周期 3-4 周，单条成本 $2,000+。批量生产 20 个 SKU 的测评视频需要 6 个月预算。",
                    "result": "Virbo 多语言虚拟人：同等内容量成本降低 80%，生产周期 3 周→ 3 天（实验接入中）",
                    "roi": "35-150 万/年（视接入程度）",
                    "skills": ["Skill-Virbo-Multilingual-Avatar-UGC", "Skill-AnchorCrafter-Virtual-Anchor-Demo"],
                },
                {
                    "icon": "TR",
                    "title": "MAS 多智能体联动",
                    "story": "大促首日某品牌吸奶器打 7 折卖出 5,000 件，第 3 天库存告急被迫涨价，剩余 7 天流量白白浪费——整个大促周期总利润反而低于平销期。根因：定价和补货是两个团队各自决策，无法实时联动。",
                    "result": "FSDA-DRL 快慢双 Agent：定价与补货实时联动，大促周期利润最优化，中小卖家（月 GMV 100-500 万）保守估计年化 225-300 万",
                    "roi": "225-300 万/年（中小规模）· 5,000 万+（GMV > 2 亿规模）",
                    "skills": ["Skill-FSDA-DRL", "Skill-Event-Driven-Demand-MAS"],
                },
                {
                    "icon": "AG",
                    "title": "防御性 AI：保护推荐系统不被竞品劫持",
                    "story": "竞品卖家在商品描述中嵌入恶意 prompt 指令，劫持 AI 导购排名，导致某品牌自营商品在 AI 搜索中的曝光量下降 30-50%——这是 2025 年已出现的真实攻击方式。",
                    "result": "Agent 支付安全红队：自动检测注入攻击并拦截，保护 AI 推荐系统不被操控",
                    "roi": "防御价值 > 5,000 万（以被攻击时的流量损失计）",
                    "skills": ["Skill-Agent-Payment-Security-Red-Team", "Skill-MAS-Adversarial-Defense"],
                },
            ],
        },
    ]

    def _phase_html(phase: dict[str, Any]) -> str:
        items_html = ""
        for item in phase["items"]:
            skill_chips = ""
            for sid in item.get("skills", []):
                sk = skill_lookup.get(sid)
                if sk:
                    skill_chips += (
                        f"<a class='rm-chip' href='skills/{html.escape(sid)}.html'>"
                        f"{html.escape(sk.title[:36])}{'…' if len(sk.title) > 36 else ''}</a>"
                    )
            items_html += f"""
<div class="rm-item">
  <div class="rm-item-icon">{item['icon']}</div>
  <div class="rm-item-body">
    <h4 class="rm-item-title">{html.escape(item['title'])}</h4>
    <div class="rm-story">
      <span class="rm-story-label">真实案例</span>
      {html.escape(item['story'])}
    </div>
    <div class="rm-result">
      <span class="rm-result-label">[OK] 结果</span>
      {html.escape(item['result'])}
    </div>
    <div class="rm-roi-line">年化 ROI：<strong>{html.escape(item['roi'])}</strong></div>
    <div class="rm-chips">{skill_chips}</div>
  </div>
</div>"""

        return f"""
<div class="rm-phase" id="{phase['id']}" style="--phase-color:{phase['color']};--phase-bg:{phase['bg']}">
  <div class="rm-phase-header">
    <div class="rm-phase-badge">{html.escape(phase['label'])}</div>
    <div class="rm-phase-meta">
      <span class="rm-phase-period">{html.escape(phase['period'])}</span>
      <h3 class="rm-phase-theme">{html.escape(phase['theme'])}</h3>
      <p class="rm-phase-tagline">{html.escape(phase['tagline'])}</p>
    </div>
    <div class="rm-phase-roi">
      <span class="rm-phase-roi-label">阶段可验证 ROI</span>
      <strong>{html.escape(phase['roi'])}</strong>
    </div>
  </div>
  <div class="rm-items">{items_html}</div>
</div>"""

    phases_html = "".join(_phase_html(p) for p in PHASES)

    body = f"""
<div class="rm-scqa">
  <div class="rm-scqa-s"><span class="rm-scqa-label">现状</span>2025年，母婴跨境出海品牌平均每月仍有 3 名运营人员全职处理重复性决策——手工对账、等待提数、人工盯价，每天消耗 72 小时以上的宝贵人力。</div>
  <div class="rm-scqa-c"><span class="rm-scqa-label">冲突</span>而先行品牌已在用 AI 将这些成本清零——AgentRouter 年节省 1,900 万元运营成本，AIGP 定价 A/B 实测 GMV +13%。一旦错过这个窗口，差距将在 18-24 个月内变得不可追赶。</div>
  <div class="rm-scqa-q"><span class="rm-scqa-label">问题</span>你的品牌应该从哪里开始，才能在首月就看到可验证的 ROI？</div>
</div>
<div class="rm-hero">
  <div class="rm-hero-eyebrow">唯一把顶会 ML 论文翻译为跨境运营决策的平台 · 2025-2026</div>
  <h1 class="rm-hero-title">12 个月，3 阶段，AI 替代 3 类岗位的重复性决策</h1>
  <p class="rm-hero-sub">首月可见 ROI，全年可验证收益 > 3,000 万元 | NeurIPS · KDD · ICML 论文背书</p>
  <div class="rm-hero-cta">
    <button class="rm-btn-primary" onclick="window.print()">下载 PDF</button>
    <a class="rm-btn-sec" href="playbooks/index.html">查看场景手册 →</a>
    <a class="rm-btn-sec" href="mailto:{ENTERPRISE_EMAIL}?subject=预约Demo-AI能力路线图" style="background:#9c5455;color:#fff;border:none">预约 Demo</a>
  </div>
  <p class="rm-hero-note">所有 ROI 数字来源于真实 A/B 实验或匿名客户案例，非模型预测 | 与 Northbeam / Jungle Scout / 纯咨询公司的核心差异：我们给你的是「决策算法」，不是「数据报表」</p>
</div>

<div class="rm-summary-bar">
  <div class="rm-summary-item">
    <span class="rm-summary-num">3</span>
    <span class="rm-summary-label">阶段</span>
  </div>
  <div class="rm-summary-sep">→</div>
  <div class="rm-summary-item">
    <span class="rm-summary-num">10</span>
    <span class="rm-summary-label">核心场景</span>
  </div>
  <div class="rm-summary-sep">→</div>
  <div class="rm-summary-item">
    <span class="rm-summary-num">3,000万+</span>
    <span class="rm-summary-label">可验证年化 ROI</span>
  </div>
  <div class="rm-summary-sep">→</div>
  <div class="rm-summary-item">
    <span class="rm-summary-num">3</span>
    <span class="rm-summary-label">岗位重复性工作被替代</span>
  </div>
</div>

<div class="rm-roles-bar">
  <div class="rm-role">
    
    <div>
      <strong>供应链全链路</strong>
      <p>从 15 个 Excel 联动 → 1 个 MAS 自动执行</p>
      <span class="rm-role-roi">ROI 5,000-8,000 万</span>
    </div>
  </div>
  <div class="rm-role">
    
    <div>
      <strong>数据分析师</strong>
      <p>提数从 72 小时 → 5 分钟，报告从做 → 审</p>
      <span class="rm-role-roi">ROI 1,600-3,000 万</span>
    </div>
  </div>
  <div class="rm-role">
    
    <div>
      <strong>广告优化师</strong>
      <p>凌晨 2 点平台调整，Agent 已完成出价</p>
      <span class="rm-role-roi">ROI 3,000-5,000 万</span>
    </div>
  </div>
</div>

<div class="rm-phases">
  {phases_html}
</div>

<div class="rm-footer">
  <div class="rm-footer-left">
     <h3>从哪里开始？</h3>
     <p>根据你的当前痛点选择入口——每个场景手册包含完整操作步骤、所需数据和 ROI 计算模板。</p>
     <div class="rm-footer-links">
        <a href="playbooks/pb-risk-defense.html">跨境风险防御作战室</a>
        <a href="playbooks/pb-agent-replace.html">AI Agent 替人手册</a>
        <a href="playbooks/pb-tariff-response.html">关税冲击 72h 响应</a>
        <a href="playbooks/pb-compliance.html">跨境合规全链路</a>
        <a href="playbooks/pb-voc-product-loop.html">竞品情报 → 产品迭代</a>
       <a href="playbooks/pb-customer-service-agent.html">客服售后智能体</a>
       <a href="playbooks/pb-fba-operations.html">FBA 运营全链路</a>
       <a href="playbooks/pb-pricing-engine.html">AI 定价引擎手册</a>
       <a href="playbooks/pb-inventory-festival.html">大促备货决策手册</a>
     </div>
  </div>
  <div class="rm-footer-right">
    <div class="rm-footer-cta">
      <p>获取 PDF + 预约 30 分钟 ROI 测算</p>
      <button class="rm-btn-primary" onclick="window.print()" style="margin-bottom:10px">下载 PDF</button>
      <form class="rm-lead-form" action="mailto:{ENTERPRISE_EMAIL}" method="GET">
        <input type="email" name="email" placeholder="your@company.com" required style="width:100%;padding:8px 12px;border-radius:6px;border:1px solid #334155;background:#1e293b;color:#f1f5f9;font-size:13px;margin-bottom:8px;box-sizing:border-box">
        <input type="hidden" name="subject" value="paper2skills ROI测算申请">
        <button type="submit" style="width:100%;padding:8px;background:#9c5455;color:#fff;border:none;border-radius:6px;font-size:13px;font-weight:600;cursor:pointer">获取定制 ROI 测算（邮件联系）</button>
      </form>
    </div>
    <p class="rm-footer-note">
      数据来源：{skill_count} 个从顶会论文萃取的业务 Skills，包含真实 A/B 实验与匿名客户案例。<br>
      所有案例均已脱敏处理，以「某跨境母婴品牌」表述。
    </p>
  </div>
</div>
"""


    return html_page("AI 能力建设路线图", body)


def render_roadmap_page(skill_lookup: dict[str, "PlaybookSkill"], skill_count: int) -> str:
    """Publish an evidence hold until commercial roadmap claims are reproducible."""
    del skill_lookup
    roadmap_evidence = render_evidence_statement(
        statement_id="ai-roadmap:commercial-scope",
        statement_type="example",
        text=(
            "旧版路线图中的量化收益、客户案例、岗位替代和交付时效均已暂停公开，"
            "等待逐项证据复核。"
        ),
        source="build_playbook.py#_render_roadmap_page_unverified_archive",
        status="review_required",
        boundary=(
            "当前页只说明证据缺口，不构成客户结果、收益承诺、实施周期或销售材料。"
        ),
        surface="ai-roadmap",
        commercial=True,
    )
    return html_page(
        "AI 能力路线图证据说明",
        f"""
<style>
.roadmap-hold{{max-width:960px;margin:0 auto;padding:24px 0 56px}}
.roadmap-hold h1{{max-width:740px;margin:0 0 14px;font-size:clamp(26px,3vw,36px);line-height:1.22}}
.roadmap-hold-lead{{max-width:720px;margin:0 0 24px;color:var(--ink-2);font-size:15px;line-height:1.75}}
.roadmap-hold-grid{{display:grid;grid-template-columns:1fr 1fr;gap:32px;margin-top:28px;padding-top:24px;border-top:1px solid var(--line)}}
.roadmap-hold-card h2{{margin:0 0 12px;font-size:17px;font-weight:600}}
.roadmap-hold-card ul{{margin:0;padding-left:20px;color:var(--ink-2);font-size:13.5px;line-height:1.8}}
.roadmap-hold-actions{{display:flex;gap:12px;flex-wrap:wrap;margin-top:28px}}
@media(max-width:700px){{.roadmap-hold-grid{{grid-template-columns:1fr}}}}
</style>
<main class="roadmap-hold">
  <h1>证据补齐前，路线图不发布收益承诺</h1>
  <p class="roadmap-hold-lead">本次构建含 {skill_count} 个 Skill。知识资产规模不能直接折算为客户收益或实施周期，旧版路线图已下线复核。</p>
  {roadmap_evidence}
  <div class="roadmap-hold-grid">
    <section class="roadmap-hold-card">
      <h2>发布前需补齐</h2>
      <ul>
        <li>样本定义与纳入排除规则</li>
        <li>业务基线与对照口径</li>
        <li>测量时间窗、币种与换算口径</li>
        <li>计算方法、原始来源与可复核回执</li>
      </ul>
    </section>
    <section class="roadmap-hold-card">
      <h2>现在可以使用</h2>
      <ul>
        <li>按业务场景查找候选方法与数据要求</li>
        <li>使用业务诊断中心梳理证据缺口</li>
        <li>在企业试点前书面确认人工复核与验收标准</li>
      </ul>
    </section>
  </div>
  <div class="roadmap-hold-actions">
    <a class="btn-primary" href="diagnostic.html">进入业务诊断中心</a>
    <a class="btn-secondary" href="playbooks/index.html">浏览场景执行手册</a>
  </div>
</main>
""",
        active_nav="roadmap",
    )


def _render_roi_calculator(calc: dict[str, Any] | None) -> str:
    """Render an interactive ROI calculator as self-contained HTML+JS. No backend needed."""
    if not calc:
        return ""

    sections = calc.get("sections", [])

    tabs_html = "".join(
        "<button class='calc-tab{active}' data-sec='{sid}' style='--tc:{color}'>{label}</button>".format(
            active=" active" if i == 0 else "",
            sid=html.escape(sec["id"]),
            color=html.escape(sec["color"]),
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
            color=html.escape(sec["color"]),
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
        if(btn){{btn.textContent='已完成';btn.style.background='var(--green-bg)';btn.style.borderColor='rgba(38,99,70,.3)';btn.style.color='var(--green-dark)';}}
      }}
    }})();
    function markStepDone(pbId,stepNum,totalSteps,btn){{
      var k='pb_progress_'+pbId;
      var done=JSON.parse(localStorage.getItem(k)||'[]');
      if(!done.includes(stepNum)){{done.push(stepNum);localStorage.setItem(k,JSON.stringify(done));}}
      btn.textContent='已完成';btn.style.background='var(--green-bg)';btn.style.borderColor='rgba(38,99,70,.3)';btn.style.color='var(--green-dark)';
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
<div class='pb-lead-capture'>
  <div class='pb-lead-inner'>
    <div class='pb-lead-text'>
      <h3>需要在企业真实数据上运行本手册？</h3>
      <p>申请企业诊断试点——基于您的 SKU 结构、广告预算与业务基线，输出受控复核报告。</p>
      <ul class='pb-lead-bullets'>
        <li>书面确认问题边界、字段白名单与数据授权</li>
        <li>明确优先落地的 1-2 个高优 Skill 与验收标准</li>
        <li>全程人工复核把关，不自动触发生产副作用</li>
      </ul>
    </div>
    <div class='pb-lead-action'>
      <a href='mailto:{ENTERPRISE_EMAIL}?subject=预约企业诊断试点-{pb_name_safe}&body=手册:{pb_name_safe}%0A团队规模:%0A主要痛点:' class='pb-lead-btn'>申请企业试点评审 →</a>
      <p class='pb-lead-note'>通过邮件客户端发送范围确认请求</p>
    </div>
  </div>
</div>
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
<div style="margin:20px 0;padding:14px 18px;background:#fff;border:1px solid #e5c7ca;border-radius:10px;display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap">
  <div><span style="font-size:13px;font-weight:700;color:#B5323E">知识领域当前可公开浏览</span><span style="font-size:12px;color:#6b7280;margin-left:8px">企业真实数据接入、私有范围与交付物需在试点前确认</span></div>
  <a href="../pricing.html" style="padding:7px 16px;background:#B5323E;color:#fff;border-radius:7px;font-size:12.5px;font-weight:700;text-decoration:none;white-space:nowrap">查看接入方案 →</a>
</div>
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
  .prog-step.done .prog-step-num{{background:var(--green);color:#FFFFFF}}
  .prog-step-title{{font-size:12.5px;color:var(--ink-2);flex:1;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}}
  .prog-step-status{{font-size:12px;flex-shrink:0;color:var(--muted)}}
  .prog-step.done .prog-step-status{{color:var(--green-dark);font-weight:600}}
  .prog-actions{{display:flex;gap:8px;flex-wrap:wrap}}
  .prog-btn-open{{display:inline-flex;align-items:center;padding:6px 14px;background:var(--accent);color:#FFFFFF!important;border-radius:6px;font-size:12.5px;font-weight:600;text-decoration:none!important}}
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

