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

from builders.site_config import (
    AGENT_CATALOG,
    BUSINESS_ENTRIES,
    DOMAIN_BIZ_LABELS,
    DOMAIN_CARD_CONFIG,
    ENTERPRISE_EMAIL,
    PlaybookSkill,
    SITE_URL,
    SOLUTIONS_CATALOG,
    TOB_PLAYBOOKS,
    load_capability_truth,
    make_pattern_svg,
    svg_to_css_bg,
)
from builders.evidence_audit import render_evidence_statement
from builders.skill_parser import slugify
from builders.page_shell import html_page, marketing_page

def _render_index_legacy(skill_count: int, domain_count: int, edge_count: int, domains: list[dict[str, Any]], skills: list[PlaybookSkill], workflow_count: int = 32) -> str:
    domain_cards = "".join(
        f"<a class='metric-card domain-card anim-fade-in-up' href='domains/{slugify(d['vault_dir'])}.html' "
        f"style='animation-delay:{i*0.03:.2f}s'>"
        f"<strong>{html.escape(d['vault_dir'])}</strong>"
        f"<span>{d.get('skill_count', 0)} Skills</span></a>"
        for i, d in enumerate(domains)
    )

    # Top 5 skills by relation count (degree centrality proxy)
    skill_degree = {s.skill_id: len(s.relations.get("prerequisite", [])) + len(s.relations.get("combinable", [])) for s in skills}
    hot_skills = sorted(skills, key=lambda s: skill_degree.get(s.skill_id, 0), reverse=True)[:5]
    hot_items = "".join(
        f"<li class='anim-fade-in-up' style='animation-delay:{i*0.04:.2f}s'>"
        f"<a href='skills/{s.skill_id}.html' class='hot-skill-link'>"
        f"<span class='hot-skill-domain'>{html.escape(s.domain_dir)}</span>"
        f"{html.escape(s.title)}"
        f"</a>"
        f"{'<span class=roi-badge>' + html.escape(s.roi_figure) + '</span>' if s.roi_figure else ''}"
        f"</li>"
        for i, s in enumerate(hot_skills)
    )

    business_cards = "".join(
        f"<a class='gallery-card biz-entry-card' href='{e['href']}' style='--card-color:{e['color']}'>"
        f"<div class='gallery-card-bg' style='background-image:{svg_to_css_bg(make_pattern_svg(e['pattern'], e['color']))}'></div>"
        f"<div class='gallery-card-body'>"
        f"<div class='biz-entry-num'>{e['num']}</div>"
        f"<div class='biz-entry-icon' style='color:{e['color']}'>{e['svg_icon']}</div>"
        f"<div class='gallery-card-title'>{html.escape(e['label'])}</div>"
        f"<div class='biz-entry-desc'>{html.escape(e['desc'])}</div>"
        f"</div>"
        f"<div class='gallery-card-footer'>"
        f"<span class='biz-entry-tag'>{html.escape(e['tag'])}</span>"
        f"<span class='biz-entry-arrow'>→</span>"
        f"</div>"
        f"</a>"
        for e in BUSINESS_ENTRIES
    )

    return f"""
<div class="hero">
  <p class="hero-badge">唯一把顶会 ML 论文翻译为跨境运营决策的平台</p>
  <h1>1123 个顶会 AI 技能 × 3.3亿元年化 ROI — 母婴跨境品牌的增长基础设施</h1>
  <p class="lead">{skill_count} 个从 NeurIPS / KDD / ICML / ICLR 顶会萃取的决策技能，覆盖因果推断·MAS多智能体·视频电商·ESG合规等最新方向。每个技能配有真实 ROI 数字（均值29万元/年）、可运行代码和业务场景——这是任何咨询公司和 SaaS 工具都无法复制的能力。</p>
  <div class="hero-primary-cta">
    <a class="btn-primary accent" href="ai-roadmap.html">查看 AI 能力路线图</a>
    <a class="btn-secondary" href="mailto:{ENTERPRISE_EMAIL}?subject=预约Demo-paper2skills" >预约 30 分钟 Demo</a>
  </div>
  <div class="hero-tabs" id="heroTabs">
    <button class="tab-btn active" data-tab="biz">业务专家 / 运营</button>
    <button class="tab-btn" data-tab="ds">数据科学家</button>
    <button class="tab-btn" data-tab="ceo">CEO / 决策层</button>
    <button class="tab-btn" data-tab="explore">技术 / 算法研究者</button>
  </div>
</div>


  <div style="margin:0 0 28px;padding:16px 22px;background:linear-gradient(135deg,#fff5f5 0%,#fff 100%);border:1.5px solid #f0c0c0;border-radius:12px;display:flex;align-items:center;justify-content:space-between;gap:16px;flex-wrap:wrap">
    <div>
      <div style="font-size:13.5px;font-weight:700;color:#B5323E;margin-bottom:3px">公开知识可浏览 · 企业真实数据需先确认试点范围</div>
      <div style="font-size:12px;color:#6b7280">正式接入前确认数据、交付物、复核人和验收方式</div>
    </div>
    <a href="pricing.html" style="padding:9px 20px;background:#B5323E;color:#fff;border-radius:8px;font-size:13px;font-weight:700;text-decoration:none;white-space:nowrap;flex-shrink:0">查看接入方案 →</a>
  </div>

  <div style="margin:32px 0 24px;padding:20px 24px;background:#fff;border:1px solid var(--line);border-radius:12px">
    <div style="font-size:11px;font-weight:700;letter-spacing:1px;text-transform:uppercase;color:var(--muted);margin-bottom:14px">从你的角色开始</div>
    <div style="display:grid;grid-template-columns:repeat(3,1fr);gap:12px">
      <a href="playbooks/pb-supply-chain-intelligence.html" style="padding:14px 16px;background:var(--bg);border:1px solid var(--line);border-radius:10px;text-decoration:none;color:inherit;transition:all .15s;display:block" onmouseover="this.style.borderColor='var(--accent)'" onmouseout="this.style.borderColor='var(--line)'">
        <div style="font-size:13px;font-weight:700;color:var(--ink);margin-bottom:3px">供应链负责人</div>
        <div style="font-size:12px;color:var(--muted)">补货·库存·履约·风险</div>
      </a>
      <a href="playbooks/pb-attribution-unification.html" style="padding:14px 16px;background:var(--bg);border:1px solid var(--line);border-radius:10px;text-decoration:none;color:inherit;transition:all .15s;display:block" onmouseover="this.style.borderColor='var(--accent)'" onmouseout="this.style.borderColor='var(--line)'">
        <div style="font-size:13px;font-weight:700;color:var(--ink);margin-bottom:3px">广告运营</div>
        <div style="font-size:12px;color:var(--muted)">ROAS·归因·MMM·预算</div>
      </a>
      <a href="ai-roadmap.html" style="padding:14px 16px;background:var(--bg);border:1px solid var(--line);border-radius:10px;text-decoration:none;color:inherit;transition:all .15s;display:block" onmouseover="this.style.borderColor='var(--accent)'" onmouseout="this.style.borderColor='var(--line)'">
        <div style="font-size:13px;font-weight:700;color:var(--ink);margin-bottom:3px">CEO / 管理层</div>
        <div style="font-size:12px;color:var(--muted)">能力路线图·ROI·成熟度</div>
      </a>
    </div>
  </div>

<div class="tab-panel active" id="tab-biz">
  <h2>从业务问题出发</h2>
  <p class="muted">选择你正在面对的挑战，直达对应的 Skill 路径与工作流。</p>
  <div class="gallery-grid">
    {business_cards}
  </div>
</div>

<div class="tab-panel" id="tab-ds">
  <h2>数据科学家视角</h2>
  <div class="ds-grid">
    <div class="ds-card">
      <h3>高连接度 Skills</h3>
      <p class="muted">被最多 Skill 依赖的核心算法，学习回报最高。</p>
      <ul class="hot-list">{hot_items}</ul>
    </div>
    <div class="ds-card">
      <h3>按算法类型</h3>
      <div class="algo-tags">
        <a class="tag" href="topics/广告与投放.html">广告与投放</a>
        <a class="tag" href="topics/供应链与补货.html">供应链与补货</a>
        <a class="tag" href="topics/知识图谱与rag.html">知识图谱&amp;RAG</a>
        <a class="tag" href="topics/mas与智能体工程.html">MAS&amp;智能体</a>
        <a class="tag" href="topics/推荐与搜索.html">推荐与搜索</a>
        <a class="tag" href="topics/定价与利润.html">定价与利润</a>
        <a class="tag" href="topics/风控与合规.html">风控与合规</a>
        <a class="tag" href="topics/视觉内容生成.html">视觉内容生成</a>
      </div>
    </div>
    <div class="ds-card">
      <h3>vs 竞品对比</h3>
      <table style="font-size:12px;margin-top:8px">
        <thead><tr><th>维度</th><th>纯咨询</th><th>SaaS工具</th><th>paper2skills</th></tr></thead>
        <tbody>
          <tr><td>证据级别</td><td>经验判断</td><td>平台数据</td><td><strong>顶会论文 + A/B实测</strong></td></tr>
          <tr><td>ROI可溯源</td><td>无</td><td>部分</td><td><strong>每个Skill有ROI数字</strong></td></tr>
          <tr><td>跨境场景</td><td>通用</td><td>通用</td><td><strong>母婴跨境专属</strong></td></tr>
          <tr><td>可执行代码</td><td>无</td><td>无</td><td><strong>{skill_count}个可运行模板</strong></td></tr>
          <tr><td>知识更新</td><td>项目制</td><td>产品迭代</td><td><strong>持续萃取顶会论文</strong></td></tr>
        </tbody>
      </table>
      <div class="algo-tags">
        <a class="tag" href="topics/广告与投放.html">广告与投放</a>
        <a class="tag" href="topics/供应链与补货.html">供应链与补货</a>
        <a class="tag" href="topics/知识图谱与rag.html">知识图谱&amp;RAG</a>
        <a class="tag" href="topics/mas与智能体工程.html">MAS&amp;智能体</a>
        <a class="tag" href="topics/推荐与搜索.html">推荐与搜索</a>
        <a class="tag" href="topics/定价与利润.html">定价与利润</a>
        <a class="tag" href="topics/风控与合规.html">风控与合规</a>
        <a class="tag" href="topics/视觉内容生成.html">视觉内容生成</a>
      </div>
    </div>
    <div class="ds-card">
      <h3>Skills Graph</h3>
      <p class="muted">{skill_count} 节点 · {edge_count} 关系边的知识图谱可视化。</p>
      <a class="btn-primary" href="graph/overview.html">打开图谱 →</a>
    </div>
  </div>
</div>

<div class="tab-panel" id="tab-ceo">
  <h2>AI 能力建设路线图</h2>
  <p class="muted">12 个月 3 阶段，替代 3 类岗位重复性工作，可验证 ROI > 3,000 万/年</p>
  <div class="ceo-entry">
    <div class="ceo-entry-body">
      <h3>「大促首日打 7 折清空库存，第 3 天涨价流量白白浪费」</h3>
      <p>这是供应链没有联动决策的代价。AI 路线图从这里开始。</p>
      <a class="btn-primary" href="ai-roadmap.html">查看完整路线图 →</a>
      <a class="btn-primary" href="ai-roadmap.html" onclick="window.open('ai-roadmap.html','_blank').print();return false;" style="margin-left:8px;background:#475569">下载 PDF</a>
    </div>
    <div class="ceo-phases">
      <div class="ceo-phase" style="border-color:#2563eb">
        <span style="color:#2563eb;font-weight:700">Phase 1</span> 快赢
        <p>HiFoReAd + AgentRouter + 归因修正</p>
        <strong style="color:#2563eb">800-1,900 万/年</strong>
      </div>
      <div class="ceo-phase" style="border-color:#7c3aed">
        <span style="color:#7c3aed;font-weight:700">Phase 2</span> 基础设施
        <p>产品 KG + 实验平台 + 库存池化</p>
        <strong style="color:#7c3aed">200-500 万/年（新增）</strong>
      </div>
      <div class="ceo-phase" style="border-color:#059669">
        <span style="color:#059669;font-weight:700">Phase 3</span> 护城河
        <p>AI 定价 + 内容工厂 + MAS 联动</p>
        <strong style="color:#059669">5,000 万+ 潜力</strong>
      </div>
    </div>
  </div>
</div>

<div class="tab-panel" id="tab-explore">
  <h2>按领域浏览</h2>
  <div class="metrics">
    <div><strong class="anim-fade-in-up" style="animation-delay:.0s">{skill_count}</strong><span>Skills</span></div>
    <div><strong class="anim-fade-in-up" style="animation-delay:.05s">{domain_count}</strong><span>领域</span></div>
    <div><strong class="anim-fade-in-up" style="animation-delay:.10s">{edge_count}</strong><span>知识边</span></div>
    <div><strong class="anim-fade-in-up" style="animation-delay:.15s">{workflow_count}</strong><span>业务工作流</span></div>
    <div><strong class="anim-fade-in-up accent-num" style="animation-delay:.20s">¥3.3亿</strong><span>年化ROI总量</span></div>
    <div><strong class="anim-fade-in-up" style="animation-delay:.25s">26</strong><span>AI Agents</span></div>
  </div>
  <div class="grid">{domain_cards}</div>
</div>

<script>
(function(){{
  const btns = document.querySelectorAll('#heroTabs .tab-btn');
  const panels = document.querySelectorAll('.tab-panel');
  btns.forEach(btn => btn.addEventListener('click', () => {{
    btns.forEach(b => b.classList.remove('active'));
    panels.forEach(p => p.classList.remove('active'));
    btn.classList.add('active');
    document.getElementById('tab-' + btn.dataset.tab).classList.add('active');
  }}));
}})();
</script>
"""


def render_index(
    skill_count: int,
    domain_count: int,
    edge_count: int,
    domains: list[dict[str, Any]],
    skills: list[PlaybookSkill],
    workflow_count: int = 32,
    *,
    build_date: str,
) -> str:
    """Render the commercial homepage as an evidence-first diagnosis workflow."""
    del skill_count, edge_count, domains, skills, workflow_count
    sample_problem = "广告 ACoS 持续升高，转化率下降"
    homepage_evidence = render_evidence_statement(
        statement_id="homepage:diagnosis-contract",
        statement_type="fact",
        text="当前首页只组织证据计划、数据缺口与人工确认边界；接口失败时不生成替代结论。",
        source="paper2skills-services/app.py#DiagnosisRequest",
        status="verified",
        boundary="仅证明本地候选契约；生产可用性仍以能力真值与新鲜回执为准。",
        surface="homepage",
        compact=True,
    )

    return f"""
<section class="commercial-hero" aria-labelledby="commercial-title">
  <div class="commercial-hero-inner">
    <div class="commercial-intro">
      <p class="commercial-eyebrow">母婴跨境 · 证据型决策系统</p>
      <h1 id="commercial-title">为母婴跨境电商团队<br>提供证据型业务诊断</h1>
      <p class="commercial-lead">输入你遇到的业务挑战，系统会组织跨平台证据、论文方法与明确的数据缺口，生成可验证、可执行的诊断结果与下一步建议。</p>

      <ul class="commercial-trust-list" aria-label="诊断原则">
        <li><i class="ph ph-file-search" aria-hidden="true"></i>来源可追溯</li>
        <li><i class="ph ph-brackets-curly" aria-hidden="true"></i>推断有边界</li>
        <li><i class="ph ph-user-check" aria-hidden="true"></i>人工确认后执行</li>
      </ul>

      <form class="commercial-diagnosis-form" id="diagnosis-form" novalidate>
        <div class="commercial-form-heading">
          <div>
            <h2>描述你正在遇到的核心问题</h2>
          </div>
          <i class="ph ph-note-pencil" aria-hidden="true"></i>
        </div>

        <label class="commercial-field-label" for="diagnosis-input">业务症状 / 决策问题</label>
        <div class="commercial-textarea-wrap">
          <textarea id="diagnosis-input" maxlength="200" aria-describedby="diagnosis-hint diagnosis-error">{html.escape(sample_problem)}</textarea>
          <span class="commercial-char-count" id="diagnosis-count" aria-live="polite">0 / 200</span>
        </div>
        <p class="commercial-field-hint" id="diagnosis-hint">建议包含时间、站点、商品、指标变化与已经执行过的动作。</p>
        <p class="commercial-form-error" id="diagnosis-error" role="alert" hidden></p>

        <div class="commercial-platform-row">
          <span class="commercial-field-label">覆盖平台（可多选）</span>
          <div class="commercial-market-group" role="group" aria-label="选择业务平台">
            <button class="commercial-market is-active" type="button" data-market="amazon" aria-pressed="true"><i class="ph ph-amazon-logo" aria-hidden="true"></i>Amazon</button>
            <button class="commercial-market is-active" type="button" data-market="tiktok" aria-pressed="true"><i class="ph ph-tiktok-logo" aria-hidden="true"></i>TikTok</button>
            <button class="commercial-market" type="button" data-market="dtc" aria-pressed="false"><i class="ph ph-globe-hemisphere-west" aria-hidden="true"></i>DTC 独立站</button>
          </div>
        </div>

        <button class="commercial-submit" id="diagnosis-submit" type="submit">
          <i class="ph-bold ph-sparkle" aria-hidden="true"></i>
          <span>生成证据型诊断</span>
          <i class="ph-bold ph-arrow-right commercial-submit-arrow" aria-hidden="true"></i>
        </button>
        <span class="commercial-time-note">缺少数据时会明确返回“无法确认”</span>
      </form>
      <p class="commercial-data-note"><i class="ph ph-shield-check" aria-hidden="true"></i>当前为示例预览：问题文本仅用于在浏览器内生成示例证据计划，不发送到服务器、不连接企业数据、不自动推送飞书。请勿填写个人信息、凭据或未授权 SKU 明细。</p>
    </div>

    <div class="commercial-flow-arrow" aria-hidden="true"><i class="ph-bold ph-arrow-right"></i></div>

    <aside class="commercial-preview" id="diagnosis-preview" aria-labelledby="preview-title" aria-busy="false">
      <header class="commercial-preview-header">
        <h2 id="preview-title" tabindex="-1">诊断预览（未提交）</h2>
        <span class="commercial-freshness"><i class="ph-bold ph-check-circle" aria-hidden="true"></i>知识更新于 {build_date}</span>
      </header>
      {homepage_evidence}

      <div class="commercial-preview-meta">
        <span id="preview-market">Amazon + TikTok</span>
        <span>广告与自然流量</span>
      </div>

      <section class="commercial-risk-block" aria-label="风险判断">
        <div class="commercial-risk-icon"><i class="ph-bold ph-warning-circle" aria-hidden="true"></i></div>
        <div>
          <p class="commercial-risk-kicker">等待结构化输入</p>
          <h3 id="preview-summary">提交问题后生成证据计划</h3>
          <p id="preview-context">系统会先登记平台范围和输入边界；缺少时间窗、指标、SKU 或来源时，只返回待补数据项，不预设业务根因。</p>
        </div>
        <span class="commercial-confidence"><span>置信度</span><strong id="preview-confidence">未确认</strong><small id="preview-confidence-note">等待契约响应</small></span>
      </section>

      <div class="commercial-preview-section">
        <h3><i class="ph ph-stack" aria-hidden="true"></i>证据计划</h3>
        <div class="commercial-evidence-list">
          <div class="commercial-evidence-row">
            <span><i class="ph ph-chart-line-down" aria-hidden="true"></i>广告报告与搜索词表现</span>
            <span class="commercial-status is-pending">待接入</span>
          </div>
          <div class="commercial-evidence-row">
            <span><i class="ph ph-storefront" aria-hidden="true"></i>店铺流量与 Listing 变更记录</span>
            <span class="commercial-status is-optional">可选</span>
          </div>
          <div class="commercial-evidence-row">
            <span><i class="ph ph-books" aria-hidden="true"></i>行业公开资料与方法依据</span>
            <span class="commercial-status is-review">需核验</span>
          </div>
        </div>
        <div class="commercial-card-metric"><span>覆盖状态</span><strong>待接入</strong><small>来源已列明</small></div>
      </div>

      <div class="commercial-preview-columns">
        <section class="commercial-preview-section">
          <h3><i class="ph ph-database" aria-hidden="true"></i>当前缺口</h3>
          <ul class="commercial-plain-list" id="preview-missing-list">
            <li>时间窗、指标与币种</li>
            <li>SKU 范围、来源与数据授权</li>
          </ul>
          <div class="commercial-card-metric"><span>影响程度</span><strong>未评估</strong><small>等待真实输入</small></div>
        </section>
        <section class="commercial-preview-section">
          <h3><i class="ph ph-path" aria-hidden="true"></i>建议动作（示例）</h3>
          <ol class="commercial-action-list" id="preview-action-list">
            <li>提交业务问题与平台范围</li>
            <li>查看契约返回的数据缺口</li>
            <li>确认边界后进入完整诊断</li>
          </ol>
          <div class="commercial-card-metric"><span>执行边界</span><strong>人工确认</strong><small>不自动执行</small></div>
        </section>
      </div>

      <div class="commercial-confirmation">
        <label for="human-confirm">
          <input id="human-confirm" type="checkbox" disabled>
          <span>我已确认：当前结果可能包含未确认项，正式报告需接入真实数据并人工复核。</span>
        </label>
        <button class="commercial-confirm-button" id="confirm-report" type="button" disabled>
          进入业务诊断中心 <i class="ph-bold ph-arrow-right" aria-hidden="true"></i>
        </button>
        <p class="commercial-report-status" id="report-status" role="status" hidden>
          <i class="ph-bold ph-check-circle" aria-hidden="true"></i>
          已完成确认。<a href="diagnostic.html?source=homepage">进入完整诊断中心</a>
        </p>
      </div>
    </aside>
  </div>
</section>

<section class="commercial-capability" aria-labelledby="capability-title">
  <div class="commercial-capability-inner">
    <header class="commercial-capability-intro">
      <h2 id="capability-title">先说清楚产品现在能做什么</h2>
      <p>把公开体验、企业交付和未来能力分开，避免用演示功能替代真实承诺。</p>
    </header>
    <div class="commercial-capability-matrix">
      <article class="commercial-capability-row is-live">
        <div class="commercial-capability-status"><i class="ph-bold ph-check-circle" aria-hidden="true"></i>现在可用</div>
        <div>
          <h3>公开知识与诊断预览</h3>
          <p>浏览 Skill、场景手册与图谱，输入业务症状并查看证据计划、数据缺口和人工确认边界。</p>
        </div>
        <a href="diagnostic.html">进入诊断中心 <i class="ph-bold ph-arrow-right" aria-hidden="true"></i></a>
      </article>
      <article class="commercial-capability-row is-pilot">
        <div class="commercial-capability-status"><i class="ph ph-user-check" aria-hidden="true"></i>企业试点</div>
        <div>
          <h3>真实数据诊断与复核报告</h3>
          <p>启动前确认问题范围、授权数据、交付物、复核人、保留周期和验收方式，再进入受控分析。</p>
        </div>
        <a href="pricing.html">查看试点范围 <i class="ph-bold ph-arrow-right" aria-hidden="true"></i></a>
      </article>
      <article class="commercial-capability-row is-boundary">
        <div class="commercial-capability-status"><i class="ph ph-shield-check" aria-hidden="true"></i>暂不承诺</div>
        <div>
          <h3>自助付费、无限调用与自动执行</h3>
          <p>在支付、账户、配额、数据合规和客户结果形成可核验证据前，不作为当前可购买能力。</p>
        </div>
        <span>等待交付证据</span>
      </article>
    </div>
  </div>
</section>

<section class="commercial-bottom-strip" aria-label="数据来源与案例">
  <div class="commercial-source-panel">
    <h2><i class="ph ph-clock-clockwise" aria-hidden="true"></i>数据新鲜度与来源</h2>
    <div class="commercial-source-grid">
      <div><i class="ph-bold ph-check" aria-hidden="true"></i><span><strong>Amazon SP/SD 报告</strong><small>待企业授权接入</small></span></div>
      <div><i class="ph-bold ph-check" aria-hidden="true"></i><span><strong>TikTok Ads 数据</strong><small>待企业授权接入</small></span></div>
      <div><i class="ph-bold ph-check" aria-hidden="true"></i><span><strong>网站分析（可选）</strong><small>来源范围需确认</small></span></div>
      <div><i class="ph ph-plugs-connected" aria-hidden="true"></i><span><strong>官方接口与企业授权</strong><small>覆盖 {domain_count} 个能力域</small></span></div>
    </div>
  </div>
  <div class="commercial-case-panel">
    <div class="commercial-case-heading"><h2>案例速览（示例）</h2><span>母婴用品 · Amazon + TikTok</span></div>
    <p>假设某母婴用品团队观察到广告效率与转化同时下降，可先把“高花费低转化词”和“落地页信任不足”作为待验证假设，再进入广告归因、Listing 与库存 Skill 链核验。</p>
    <p style="font-size:12.5px;color:var(--muted);line-height:1.6;margin-top:8px"><strong>证据状态：</strong>产品流程示例；样本、时间窗、对照基线与企业来源均未提供，不构成客户案例或效果证明。</p>
    <a href="playbooks/index.html">查看完整案例 <i class="ph-bold ph-arrow-right" aria-hidden="true"></i></a>
  </div>
</section>

<script>
(function(){{
  const form = document.getElementById('diagnosis-form');
  const input = document.getElementById('diagnosis-input');
  const counter = document.getElementById('diagnosis-count');
  const error = document.getElementById('diagnosis-error');
  const submit = document.getElementById('diagnosis-submit');
  const preview = document.getElementById('diagnosis-preview');
  const previewTitle = document.getElementById('preview-title');
  const previewMarket = document.getElementById('preview-market');
  const previewSummary = document.getElementById('preview-summary');
  const previewContext = document.getElementById('preview-context');
  const previewConfidence = document.getElementById('preview-confidence');
  const previewConfidenceNote = document.getElementById('preview-confidence-note');
  const previewMissingList = document.getElementById('preview-missing-list');
  const previewActionList = document.getElementById('preview-action-list');
  const marketButtons = Array.from(document.querySelectorAll('.commercial-market'));
  const confirmation = document.getElementById('human-confirm');
  const confirmButton = document.getElementById('confirm-report');
  const reportStatus = document.getElementById('report-status');
  const selectedMarkets = new Set(['amazon', 'tiktok']);
  let latestDiagnosisId = '';

  function updateCount(){{
    counter.textContent = input.value.length + ' / ' + input.maxLength;
  }}

  marketButtons.forEach(function(button){{
    button.addEventListener('click', function(){{
      const market = button.dataset.market;
      if (selectedMarkets.has(market)) {{
        if (selectedMarkets.size === 1) return;
        selectedMarkets.delete(market);
      }} else {{
        selectedMarkets.add(market);
      }}
      marketButtons.forEach(function(item){{
        const active = selectedMarkets.has(item.dataset.market);
        item.classList.toggle('is-active', active);
        item.setAttribute('aria-pressed', String(active));
      }});
    }});
  }});

  input.addEventListener('input', function(){{
    updateCount();
    if (!error.hidden) error.hidden = true;
  }});

  function replaceList(list, values){{
    list.replaceChildren();
    values.forEach(function(value){{
      const item = document.createElement('li');
      item.textContent = value;
      list.appendChild(item);
    }});
  }}

  function finishSubmit(label){{
    preview.setAttribute('aria-busy', 'false');
    submit.disabled = false;
    submit.classList.remove('is-loading');
    submit.setAttribute('aria-busy', 'false');
    submit.innerHTML = '<i class="ph-bold ph-check" aria-hidden="true"></i><span>' + label + '</span><i class="ph-bold ph-arrow-right commercial-submit-arrow" aria-hidden="true"></i>';
  }}

  form.addEventListener('submit', async function(event){{
    event.preventDefault();
    const problem = input.value.trim();
    if (problem.length < 18) {{
      error.textContent = '请至少提供 18 个字，并包含时间范围、业务指标或已知变化。';
      error.hidden = false;
      input.focus();
      return;
    }}

    error.hidden = true;
    submit.disabled = true;
    submit.classList.add('is-loading');
    submit.setAttribute('aria-busy', 'true');
    submit.innerHTML = '<i class="ph ph-spinner-gap" aria-hidden="true"></i><span>正在组织证据链</span>';
    preview.setAttribute('aria-busy', 'true');
    reportStatus.hidden = true;
    latestDiagnosisId = '';
    confirmation.checked = false;
    confirmation.disabled = true;
    confirmButton.disabled = true;

    const marketLabels = {{ amazon: 'Amazon', tiktok: 'TikTok', dtc: 'DTC', other: '其他' }};
    const marketText = Array.from(selectedMarkets).map(function(item){{ return marketLabels[item] || item; }}).join(' + ');
    previewMarket.textContent = marketText;
    previewTitle.textContent = '诊断预览 · 示例';
    previewSummary.textContent = '已登记问题范围与平台边界（' + marketText + '）。这是示例证据计划，不连接真实接口、不生成业务根因；正式诊断需企业试点接入授权数据并人工复核。';
    previewContext.textContent = '示例流程演示：样本、时间窗、对照基线与企业来源均未提供，不构成客户结果或收益承诺。';
    previewConfidence.textContent = '未确认';
    previewConfidenceNote.textContent = '示例预览，不代表已验证';
    replaceList(previewMissingList, [
      '时间窗、核心指标与币种',
      'SKU 范围、数据来源与授权',
      '对照基线与归因口径'
    ]);
    replaceList(previewActionList, [
      '查看证据计划涉及的 Skill 与方法依据',
      '进入业务诊断中心，按症状匹配「诊断→处置→预防」链',
      '确认数据边界后，申请企业试点进入受控分析'
    ]);
    preview.classList.remove('is-refreshed');
    void preview.offsetWidth;
    preview.classList.add('is-refreshed');
    finishSubmit('重新生成示例');
    confirmation.disabled = false;
    previewTitle.focus();
    if (typeof window.gtag === 'function') window.gtag('event', 'homepage_diagnosis_preview', {{ markets: Array.from(selectedMarkets).join(','), mode: 'sample' }});
  }});

  confirmation.addEventListener('change', function(){{
    confirmButton.disabled = !confirmation.checked;
  }});

  confirmButton.addEventListener('click', function(){{
    if (!confirmation.checked) return;
    reportStatus.hidden = false;
    reportStatus.innerHTML = '<i class="ph-bold ph-check-circle" aria-hidden="true"></i> 示例预览不产出正式报告；正式诊断需进入诊断中心并经企业试点接入数据。<a href="diagnostic.html?source=homepage">进入业务诊断中心</a>';
    confirmButton.innerHTML = '<i class="ph-bold ph-arrow-right" aria-hidden="true"></i> 进入诊断中心';
    if (typeof window.gtag === 'function') window.gtag('event', 'homepage_diagnosis_confirmed', {{ markets: Array.from(selectedMarkets).join(','), mode: 'sample' }});
  }});

  updateCount();
}})();
</script>
"""


def render_capabilities_page() -> str:
    """Render the human-readable role and commercial promise matrix."""
    truth = load_capability_truth()
    role_ids = ["visitor", "feishu_user", "enterprise_pilot"]
    status_label = {
        "available": "已验收可用",
        "pilot_only": "仅企业试点",
        "unavailable": "当前不可用",
    }
    rows = []
    for capability_id, item in truth["capabilities"].items():
        role_cells = []
        for role in role_ids:
            allowed = role in item.get("allowed_roles", [])
            if item["status"] == "available" and allowed:
                role_text = "可用"
            elif item["status"] == "pilot_only" and allowed:
                role_text = "试点范围内"
            else:
                role_text = "不可用"
            role_cells.append(f'<td data-role="{role}">{role_text}</td>')
        rows.append(
            "<tr>"
            f'<td><strong>{html.escape(item["label"])}</strong><br><code>{html.escape(capability_id)}</code></td>'
            f'<td><span class="cap-state cap-{item["status"]}">{status_label[item["status"]]}</span></td>'
            + "".join(role_cells)
            + f'<td><code>{html.escape(item["method"])} {html.escape(item["route"])}</code></td>'
            + f'<td>{html.escape(item["reason"])}</td>'
            + "</tr>"
        )
    body = f"""
<style>
.cap-hero{{max-width:1040px;margin:0 0 24px;padding:8px 0 4px}}
.cap-hero h1{{font-size:30px;margin-bottom:10px}}
.cap-summary{{display:flex;gap:8px;flex-wrap:wrap;margin:14px 0}}
.cap-summary span,.cap-state{{display:inline-flex;padding:3px 10px;border-radius:4px;font-size:12px;font-weight:600}}
.cap-available{{background:var(--green-bg);color:var(--green-dark)}}.cap-pilot_only{{background:var(--amber-bg);color:var(--amber-dark)}}.cap-unavailable{{background:var(--panel-2);color:var(--ink-2)}}
.cap-table-wrap{{overflow-x:auto;border:1px solid var(--line);border-radius:10px;background:var(--panel);padding:4px 8px}}
.cap-table{{width:100%;border-collapse:collapse;font-size:13px}}
.cap-table th,.cap-table td{{padding:12px 14px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top;line-height:1.55}}
.cap-table th{{background:var(--bg-warm);font-size:12px;color:var(--ink-2)}}
.cap-table td[data-current-role="true"]{{background:var(--accent-bg)}}
.cap-note{{margin-top:18px;padding:14px 18px;border:1px solid var(--line-accent);background:var(--accent-bg);border-radius:8px;line-height:1.65;font-size:13px;color:var(--ink-2)}}
</style>
<div class="cap-hero">
  <h1>能力与权限说明</h1>
  <p class="lead">本页直接由服务端共用的能力真值源（{html.escape(truth['schema_version'])}）生成。页面入口、角色资格与 API 状态均以此为准，登录不会自动获得企业试点能力。</p>
  <div class="cap-summary">
    <span class="cap-available">已验收可用</span><span class="cap-pilot_only">仅企业试点</span><span class="cap-unavailable">当前不可用</span>
  </div>
  <p id="cap-current-role" role="status" style="font-size:13px;font-weight:600;color:var(--accent-dark)">当前角色：核验中</p>
</div>
<div class="cap-table-wrap">
  <table class="cap-table">
    <thead><tr><th>能力</th><th>全局状态</th><th>访客</th><th>飞书登录用户</th><th>企业试点用户</th><th>路由</th><th>当前依据或阻塞</th></tr></thead>
    <tbody>{''.join(rows)}</tbody>
  </table>
</div>
<div class="cap-note"><strong>解释边界：</strong>“试点范围内”只表示角色具备申请资格，仍需满足 Bearer Key、字段白名单和书面范围等附加条件；“当前不可用”的路由会固定返回 <code>capability_unavailable</code>，不会调用模型、记录用量或回退到静态演示。</div>
<script src="assets/capability-gate.js"></script>
<script>
window.P2SCapabilities.ready.then(function(data){{
  var label=document.getElementById('cap-current-role');
  if(label) label.textContent='当前角色：'+data.current_role_label+' · 登录不会自动升级权限';
  document.querySelectorAll('[data-role="'+data.current_role+'"]').forEach(function(cell){{cell.setAttribute('data-current-role','true');}});
}});
</script>
"""
    return html_page("能力与权限说明", body, active_nav="capabilities")


def render_privacy_page() -> str:
    """Render an operational data notice, not a generic legal template."""
    privacy_evidence = render_evidence_statement(
        statement_id="privacy:retention-contract",
        statement_type="fact",
        text="页面中的应用级保留、导出与删除规则来自当前受控源代码契约。",
        source="paper2skills-services/app.py#retention-contract",
        status="verified",
        boundary="不覆盖尚无生产回执的 Nginx、代理、安全或基础设施日志。",
        surface="privacy",
        compact=True,
    )
    body = """
<style>
.pv-wrap{max-width:960px;margin:0 auto;padding:12px 0 64px}.pv-hero{padding:24px 28px;background:var(--bg-warm);color:var(--ink);border:1px solid var(--line);border-radius:10px;margin-bottom:20px}.pv-hero h1{font-size:clamp(24px,3vw,32px);line-height:1.22;margin:0 0 10px;color:var(--ink)}.pv-hero p{margin:0;max-width:720px;color:var(--ink-2);line-height:1.7}.pv-status{display:flex;gap:8px;flex-wrap:wrap;margin-top:16px}.pv-status span{border:1px solid var(--line-strong);background:var(--panel);border-radius:4px;padding:4px 10px;font-size:12px;color:var(--ink-2);font-weight:500}.pv-card{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:24px;margin-top:16px}.pv-card h2{font-size:17px;margin:0 0 12px}.pv-card h3{font-size:13.5px;margin:18px 0 8px}.pv-card p,.pv-card li{font-size:13.5px;color:var(--ink-2);line-height:1.72}.pv-card ul{margin:8px 0;padding-left:20px}.pv-table{width:100%;border-collapse:collapse;font-size:13px}.pv-table th,.pv-table td{text-align:left;vertical-align:top;padding:10px 12px;border:1px solid var(--line);line-height:1.6}.pv-table th{background:var(--bg-warm);color:var(--ink-2);font-size:12px}.pv-actions{display:flex;gap:8px;flex-wrap:wrap}.pv-actions button,.pv-actions a{border:1px solid var(--line-strong);background:var(--panel);color:var(--ink);border-radius:6px;padding:8px 14px;font-size:12.5px;font-weight:600;cursor:pointer;text-decoration:none}.pv-actions .danger{border-color:var(--line-accent);color:var(--accent-dark);background:var(--accent-bg)}.pv-result{margin-top:10px;min-height:18px;font-size:12.5px;color:var(--ink-2);white-space:pre-wrap}.pv-warning{padding:12px 16px;border:1px solid var(--line-accent);border-radius:6px;background:var(--accent-bg);font-size:13px;line-height:1.65;color:var(--accent-dark)}.pv-meta{font-size:12px;color:var(--muted);margin-top:12px}@media(max-width:700px){.pv-wrap{padding:16px 0 48px}.pv-card{padding:18px}.pv-table{display:block;overflow-x:auto}.pv-hero{padding:20px}}
</style>
<div class="pv-wrap">
  <section class="pv-hero">
    <h1>隐私与数据说明</h1>
    <p>这不是泛化法律模板，而是当前产品真实数据流的操作说明（版本 v2026-08-13.1）。事实、当前限制和企业试点前置条件分开陈述；未验证的生产配置不会写成既成承诺。</p>
    <div class="pv-status"><span>诊断问题：接口处理，不入业务数据库</span><span>报告：默认仅浏览器保存</span><span>分析统计：明确同意后加载</span></div>
  </section>

  <section class="pv-card">
    <h2>1. 公开页面与首页诊断</h2>
    <ul>
      <li>浏览公开知识页无需注册。浏览器会加载本站静态文件；包含 Skill 质量雷达图的页面还会从 jsDelivr 加载固定版本 Chart.js。</li>
      <li>首页「证据型诊断」为示例预览：问题文本和所选平台仅在你的浏览器内用于生成示例证据计划，不发送到服务器，也不写入数据库。</li>
      <li>正式诊断需进入业务诊断中心并经企业试点接入授权数据；届时的数据处理、保留与删除规则以书面试点方案为准。</li>
      <li>请勿提交个人信息、API 密钥、密码、订单级客户信息或未获授权的 SKU 明细。检测到未授权企业/平台来源时，接口会在分析前拒绝。</li>
    </ul>
    <div class="pv-warning">当前诊断预览不会调用 DeepSeek，也不会自动推送飞书。完整模型分析尚未作为公开可用能力上线。</div>
  </section>

  <section class="pv-card">
    <h2>2. 数据清单与保留</h2>
    <table class="pv-table">
      <thead><tr><th>数据</th><th>位置与用途</th><th>当前保留规则</th><th>用户控制</th></tr></thead>
      <tbody>
        <tr><td>诊断运行元数据</td><td>本站 SQLite；契约审计和边界确认</td><td>30 天，应用启动及相关请求时自动清理</td><td>不含问题文本；无法按个人定位</td></tr>
        <tr><td>Agent 报告与聊天历史</td><td>默认仅当前浏览器 localStorage</td><td>直到用户清除；报告最多 50 条，聊天最多 20 条</td><td>本页可导出或清除</td></tr>
        <tr><td>服务端 Agent 报告</td><td>只有显式远端同步同意才允许写入</td><td>30 天自动清理</td><td>按本地随机会话标识导出/删除</td></tr>
        <tr><td>月度用量</td><td>随机会话标识、月份、次数</td><td>只保留当前月</td><td>按会话标识导出/删除</td></tr>
        <tr><td>飞书登录资料（当前未采集）</td><td>入口关闭；不向 paper2skills 写入 open_id、显示名或 tier</td><td>当前无新增登录资料</td><td>历史资料删除需运营方核验；公开页不提供登录入口</td></tr>
        <tr><td>分析事件</td><td>仅用户允许后发送 Google Analytics</td><td>由 Google 按其服务配置处理</td><td>可拒绝或撤回；不发送自由文本问题和 SKU 明细</td></tr>
      </tbody>
    </table>
    <p class="pv-meta">基础设施说明：公网由共享 Nginx 提供静态与反向代理。生产访问/安全日志的精确保留配置尚未形成当前可核验回执，因此企业试点开始前必须完成运维对账，不能用本页推断其已符合 30 天规则。</p>
  </section>

  <section class="pv-card">
    <h2>3. 第三方处理者与触发条件</h2>
    <table class="pv-table">
      <thead><tr><th>处理者</th><th>触发条件</th><th>可能接收</th><th>当前边界</th></tr></thead>
      <tbody>
        <tr><td>Google Analytics</td><td>仅点击“允许匿名分析”后</td><td>页面/交互事件、设备与网络元数据</td><td>关闭广告个性化与 Google signals；不发送问题文本</td></tr>
        <tr><td>jsDelivr</td><td>打开含质量雷达图的 Skill 页面</td><td>请求 IP、User-Agent、资源路径</td><td>仅固定版本前端图表资源</td></tr>
        <tr><td>飞书</td><td>仅未来通过独立门禁的登录、明确推送或企业试点表格读取</td><td>当前公开页不发送；未来仅限明确选择的内容或白名单字段</td><td>登录、自动推送和事件入站当前均失败关闭</td></tr>
        <tr><td>DeepSeek</td><td>仅已启用的服务端分析流程</td><td>该流程明确提交的提示词/数据</td><td>首页诊断预览当前不调用；公开 chat/agent 契约仍未完成</td></tr>
      </tbody>
    </table>
  </section>

  <section class="pv-card">
    <h2>4. 你的数据控制</h2>
    <h3>浏览器本地数据</h3>
    <div class="pv-actions">
      <button type="button" onclick="exportLocalData()">导出本地报告与进度</button>
      <button type="button" class="danger" onclick="deleteLocalData()">清除本地产品数据</button>
      <button type="button" onclick="withdrawAnalytics()">撤回分析同意</button>
    </div>
    <h3>本站服务端会话数据</h3>
    <div class="pv-actions">
      <button type="button" onclick="exportServerData()">导出服务端会话数据</button>
      <button type="button" class="danger" onclick="deleteServerData()">删除服务端会话数据</button>
      <button type="button" class="danger" disabled title="飞书登录当前未开放">飞书账号入口未开放</button>
      <a href="mailto:{ENTERPRISE_EMAIL}?subject=paper2skills数据权利请求">邮件提交其他请求</a>
    </div>
    <div class="pv-result" id="privacy-result" role="status"></div>
    <p class="pv-meta">服务端会话操作依赖当前浏览器保存的随机 session key。清除本地 key 后，系统无法再把匿名服务端记录关联回当前浏览器。</p>
  </section>

  <section class="pv-card">
    <h2>5. 企业试点前置门禁</h2>
    <p>企业数据接入不是公开预览的自然延伸。开始前必须书面确认：问题范围、字段白名单、数据来源与授权、部署区域、第三方处理者、保留/删除期限、复核人、事故响应和验收方法。任何一项未确认，试点不应启动。</p>
    <p class="pv-meta">内容负责人：paper2skills 产品负责人 · 联系邮箱：{ENTERPRISE_EMAIL} · 最近更新：2026-08-13</p>
  </section>
</div>
<script>
(function(){
  const result=document.getElementById('privacy-result');
  const sessionKeys=()=>[localStorage.getItem('p2s_session'),localStorage.getItem('_p2s_sk')].filter(Boolean);
  const safeLocalExport=()=>{
    const data={exported_at:new Date().toISOString(),agent_reports:null,chat_history:{},playbook_progress:{},analytics_consent:localStorage.getItem('p2s_analytics_consent')};
    try{data.agent_reports=JSON.parse(localStorage.getItem('agentReports')||'[]');}catch(e){data.agent_reports=[];}
    for(let i=0;i<localStorage.length;i++){
      const key=localStorage.key(i)||'';
      if(key.startsWith('p2s_chat_history')){try{data.chat_history[key]=JSON.parse(localStorage.getItem(key)||'[]');}catch(e){}}
      if(key.startsWith('pb_progress_')){try{data.playbook_progress[key]=JSON.parse(localStorage.getItem(key)||'[]');}catch(e){}}
    }
    return data;
  };
  window.exportLocalData=function(){
    const blob=new Blob([JSON.stringify(safeLocalExport(),null,2)],{type:'application/json'});
    const link=document.createElement('a');link.href=URL.createObjectURL(blob);link.download='paper2skills-local-data.json';link.click();URL.revokeObjectURL(link.href);result.textContent='本地数据导出已生成；API Key 和飞书连接凭据未包含在导出文件中。';
  };
  window.deleteLocalData=function(){
    if(!confirm('确认删除当前浏览器中的报告、聊天、进度、连接配置、API Key 和会话标识？'))return;
    const prefixes=['p2s_','_p2s_','agentReports','pb_progress_'];
    const keys=[];for(let i=0;i<localStorage.length;i++)keys.push(localStorage.key(i));
    keys.filter(key=>prefixes.some(prefix=>(key||'').startsWith(prefix))).forEach(key=>localStorage.removeItem(key));
    result.textContent='当前浏览器的 paper2skills 产品数据已清除。服务端数据需单独删除。';
  };
  window.withdrawAnalytics=function(){
    localStorage.setItem('p2s_analytics_consent','denied');
    document.cookie='_ga=; Max-Age=0; path=/; SameSite=Lax';
    document.cookie='_ga_G_N9HJR3G0MR=; Max-Age=0; path=/; SameSite=Lax';
    result.textContent='分析同意已撤回；后续页面不会加载 Google Analytics。刷新后生效。';
  };
  window.exportServerData=async function(){
    const key=sessionKeys()[0];if(!key){result.textContent='当前浏览器没有可用的匿名会话标识。';return;}
    const response=await fetch('/api/privacy/export?session_key='+encodeURIComponent(key));
    if(!response.ok){result.textContent='服务端导出失败（HTTP '+response.status+'）。';return;}
    const data=await response.json();const blob=new Blob([JSON.stringify(data,null,2)],{type:'application/json'});const link=document.createElement('a');link.href=URL.createObjectURL(blob);link.download='paper2skills-server-data.json';link.click();URL.revokeObjectURL(link.href);result.textContent='服务端会话数据导出已生成。';
  };
  window.deleteServerData=async function(){
    const key=sessionKeys()[0];if(!key){result.textContent='当前浏览器没有可用的匿名会话标识。';return;}
    if(!confirm('确认删除该匿名会话在本站保存的报告与用量记录？'))return;
    const response=await fetch('/api/privacy/data',{method:'DELETE',headers:{'Content-Type':'application/json'},body:JSON.stringify({session_key:key,confirm_delete:true})});
    const data=await response.json().catch(()=>({}));result.textContent=response.ok?data.message:'服务端删除失败（HTTP '+response.status+'）。';
  };
})();
</script>
"""
    body = body.replace(
        '\n  <section class="pv-card">',
        f"\n  {privacy_evidence}\n\n  <section class=\"pv-card\">",
        1,
    )
    body = body.replace("{ENTERPRISE_EMAIL}", ENTERPRISE_EMAIL)
    return html_page("隐私与数据说明", body, active_nav="privacy")


def render_settings_page() -> str:
    return html_page(
        "数据接入设置",
        """
<style>
.settings-wrap{max-width:920px;margin:0 auto;padding:12px 0 60px}
.settings-wrap h1{font-size:30px;font-weight:700;color:var(--ink);margin:0 0 8px}
.settings-wrap .sub{font-size:14.5px;color:var(--ink-2);margin-bottom:24px;line-height:1.68}
.scard{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:24px;margin-bottom:18px}
.scard h2{font-size:16px;font-weight:600;color:var(--ink);margin:0 0 12px;display:flex;align-items:center;gap:8px}
.key-row{display:flex;gap:10px;align-items:center;margin-bottom:10px;flex-wrap:wrap}
.key-row input{flex:1;min-width:220px;padding:8px 12px;border:1px solid var(--line-strong);border-radius:6px;font-size:13px;font-family:var(--font-num);background:var(--bg);color:var(--ink)}
.scard button{padding:8px 14px;border-radius:6px;font-size:13px;font-weight:600;cursor:pointer;font-family:var(--font)}
.btn-green{background:var(--green);color:#FFFFFF;border:none}
.agent-cfg-grid{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin-top:12px}
.agent-cfg-card{border:1px solid var(--line);border-radius:8px;padding:16px;background:var(--bg)}
.agent-cfg-card.configured{border-color:var(--green);background:var(--green-bg)}
.agent-cfg-name{font-size:13.5px;font-weight:600;color:var(--ink);margin-bottom:10px;display:flex;align-items:center;gap:8px}
.agent-cfg-field{display:flex;flex-direction:column;gap:4px;margin-bottom:8px}
.agent-cfg-field label{font-size:12px;font-weight:600;color:var(--muted)}
.agent-cfg-field input{padding:7px 10px;border:1px solid var(--line-strong);border-radius:6px;font-size:12.5px;font-family:var(--font-num);background:var(--panel);color:var(--ink)}
.cfg-actions{display:flex;gap:8px;margin-top:8px}
.cfg-status{font-size:12px;margin-top:6px;color:var(--green-dark);font-weight:600;display:none}
.tag-team{display:inline-block;padding:2px 8px;background:var(--accent-bg);color:var(--accent-dark);border-radius:4px;font-size:12px;font-weight:600}
@media(max-width:640px){.agent-cfg-grid{grid-template-columns:1fr}}
</style>

<div class="settings-wrap">
  <h1>数据接入设置</h1>
  <p class="sub">查看企业试点数据接入候选字段。系统会先核验当前角色；访客和普通飞书登录用户不能保存企业试点凭据，保存配置也不代表 Agent 在线分析已经开放。</p>
  <div id="settings-capability-status" role="status" style="margin:0 0 20px;padding:12px 16px;border:1px solid var(--line-accent);background:var(--accent-bg);border-radius:8px;color:var(--ink-2);font-size:13px;line-height:1.6">当前默认失败关闭，正在核验角色与飞书数据读取资格。查看 <a href="capabilities.html">能力与角色矩阵</a>。</div>

  <!-- 飞书数据接入候选：仅企业试点资格，仍需服务端 Key 与字段白名单 -->
  <div class="scard" id="enterprise-config-card">
    <h2>飞书多维表格接入 <span class="tag-team">仅企业试点</span></h2>
    <p style="font-size:13.5px;color:var(--ink-2);margin:0 0 8px">
      为下方每个智能体配置对应的飞书多维表格字段（app_token + table_id + API Key）。凭据仅保存在当前浏览器；只有在主动运行已验收的数据读取流程时才会发送到本站同源接口。
    </p>
    <p style="font-size:13px;color:var(--muted);margin:0 0 14px">
      标准数据模板下载：<a href="assets/templates/pnl-template.csv" download style="color:var(--accent-dark);font-weight:600">P&amp;L 表格模板</a> ·
      <a href="assets/templates/inventory-template.csv" download style="color:var(--accent-dark);font-weight:600">库存模板</a> ·
      <a href="assets/templates/ads-template.csv" download style="color:var(--accent-dark);font-weight:600">广告模板</a> ·
      <a href="assets/templates/review-template.csv" download style="color:var(--accent-dark);font-weight:600">评论模板</a> ·
      <a href="assets/templates/returns-template.csv" download style="color:var(--accent-dark);font-weight:600">退货模板</a>
    </p>

    <details style="margin-top:8px">
      <summary style="cursor:pointer;font-size:13px;font-weight:600;color:var(--accent-dark);padding:6px 0">展开查看 5 个智能体的字段接入规格</summary>
      <div class="agent-cfg-grid" id="agent-cfg-grid">
        <!-- 动态渲染 -->
      </div>
    </details>

    <div style="margin-top:14px;padding:12px 16px;background:var(--amber-bg);border:1px solid rgba(148,80,22,.2);border-radius:8px;font-size:12.5px;color:var(--amber-dark);line-height:1.6">
      <strong>真实数据流说明</strong>：授权后，本站服务端会从飞书只读拉取字段白名单内的数据并返回当前浏览器。当前代码不把原始表格记录写入 SQLite，但公网访问日志和完整分析链仍需生产门禁复核。
    </div>
  </div>

  <!-- API Key 管理 -->
  <div class="scard">
    <h2>Team API Key <span class="tag-team">Team</span></h2>
    <p style="font-size:13px;color:var(--muted);margin:0 0 12px">企业试点确认后由负责人提供 API Key（格式：p2s_xxxxxxxx），用于候选飞书数据拉取接口。当前接口鉴权仍待 P0-6 加固。</p>
    <div class="key-row">
      <input type="password" id="global-api-key" placeholder="p2s_xxxxxxxxxxxxxxxx" autocomplete="off" disabled>
      <button class="btn-primary" id="global-key-save" onclick="saveGlobalApiKey()" disabled>仅企业试点可保存</button>
      <button class="btn-secondary" onclick="clearGlobalApiKey()">清除</button>
    </div>
    <div id="key-status" style="font-size:12px;color:#16a34a;min-height:18px"></div>
    <a href="pricing.html" style="font-size:12.5px;color:var(--accent);font-weight:700">查看企业试点前置条件 →</a>
  </div>

  <!-- 清除配置 -->
  <div class="scard">
    <h2>数据与隐私</h2>
    <div style="display:flex;gap:10px;flex-wrap:wrap">
      <button class="btn-secondary" onclick="clearAllCfg()">清除全部飞书配置</button>
      <button class="btn-secondary" onclick="clearReports()">清除历史分析报告</button>
      <button class="btn-secondary" onclick="clearSession()">生成新的本地会话标识</button>
      <a class="btn-secondary" href="privacy.html" style="text-decoration:none">导出/删除服务端数据</a>
    </div>
    <p style="font-size:12px;color:var(--muted);margin:10px 0 0">
      上述“清除”按钮只删除当前浏览器 localStorage，不影响飞书内容，也不会自动删除可能存在的服务端历史记录；服务端导出/删除请进入隐私与数据说明。
    </p>
  </div>
</div>

  <script src="assets/capability-gate.js"></script>
  <script>
(function(){
  const AGENTS = [
    {id:'agent-pnl-analyzer',     name:'P&L 透视镜',       icon:'PNL', desc:'SKU 利润台账'},
    {id:'agent-supply-sentinel',  name:'供应链哨兵',         icon:'SCM', desc:'库存周报表'},
    {id:'agent-ad-attribution',   name:'广告归因侦探',       icon:'ADS', desc:'广告周报'},
    {id:'agent-voc-decoder',      name:'用户之声解码器',     icon:'VOC', desc:'Review 监控表'},
    {id:'agent-return-analyzer',  name:'退货根因分析师',     icon:'RET', desc:'退货记录表'},
  ];
  let enterpriseConfigAllowed=false;

  function _sk(){
    let k=localStorage.getItem('p2s_session');
    if(!k){k='sk-'+Math.random().toString(36).slice(2)+Date.now().toString(36);localStorage.setItem('p2s_session',k);}
    return k;
  }

  function loadCfg(agentId){
    try{return JSON.parse(localStorage.getItem('p2s_feishu_cfg_'+agentId)||'null');}catch(e){return null;}
  }
  function saveCfg(agentId,cfg){
    localStorage.setItem('p2s_feishu_cfg_'+agentId,JSON.stringify(cfg));
  }

  function saveGlobalApiKey(){
    if(!enterpriseConfigAllowed)return;
    const key=document.getElementById('global-api-key').value.trim();
    if(!key||!key.startsWith('p2s_')){
      document.getElementById('key-status').style.color='#ef4444';
      document.getElementById('key-status').textContent='格式不正确，应以 p2s_ 开头';
      return;
    }
    localStorage.setItem('p2s_global_api_key',key);
    AGENTS.forEach(a=>{
      const cfg=loadCfg(a.id)||{};
      cfg.api_key=key;
      saveCfg(a.id,cfg);
    });
    document.getElementById('key-status').style.color='var(--green-dark)';
    document.getElementById('key-status').textContent='API Key 已保存并同步到全部 Agent 配置';
    renderGrid();
  }
  window.saveGlobalApiKey=saveGlobalApiKey;

  function clearGlobalApiKey(){
    localStorage.removeItem('p2s_global_api_key');
    document.getElementById('global-api-key').value='';
    document.getElementById('key-status').textContent='已清除';
  }
  window.clearGlobalApiKey=clearGlobalApiKey;

  function clearAllCfg(){
    if(!confirm('确认清除全部飞书接入配置？'))return;
    AGENTS.forEach(a=>localStorage.removeItem('p2s_feishu_cfg_'+a.id));
    localStorage.removeItem('p2s_global_api_key');
    renderGrid();
    alert('已清除');
  }
  window.clearAllCfg=clearAllCfg;

  function clearReports(){
    if(!confirm('确认清除全部历史分析报告？'))return;
    localStorage.removeItem('agentReports');
    alert('已清除');
  }
  window.clearReports=clearReports;

  function clearSession(){
    if(!confirm('确认重置会话（本月调用次数将从服务端角度独立统计，本地 session key 将重置）？'))return;
    localStorage.removeItem('p2s_session');
    location.reload();
  }
  window.clearSession=clearSession;

  function saveAgentCfg(agentId){
    if(!enterpriseConfigAllowed)return;
    const token=document.getElementById('token-'+agentId).value.trim();
    const table=document.getElementById('table-'+agentId).value.trim();
    const key=document.getElementById('key-'+agentId).value.trim()||localStorage.getItem('p2s_global_api_key')||'';
    if(!token||!table){
      alert('请填写 App Token 和 Table ID');return;
    }
    saveCfg(agentId,{app_token:token,table_id:table,api_key:key});
    document.getElementById('status-'+agentId).style.display='block';
    document.getElementById('card-'+agentId).classList.add('configured');
    setTimeout(()=>{document.getElementById('status-'+agentId).style.display='none';},3000);
  }
  window.saveAgentCfg=saveAgentCfg;

  function clearAgentCfg(agentId){
    localStorage.removeItem('p2s_feishu_cfg_'+agentId);
    document.getElementById('token-'+agentId).value='';
    document.getElementById('table-'+agentId).value='';
    document.getElementById('key-'+agentId).value='';
    document.getElementById('card-'+agentId).classList.remove('configured');
  }
  window.clearAgentCfg=clearAgentCfg;

  function renderGrid(){
    const grid=document.getElementById('agent-cfg-grid');
    grid.innerHTML=AGENTS.map(a=>{
      const cfg=loadCfg(a.id)||{};
      const configured=!!(cfg.app_token&&cfg.table_id&&cfg.api_key);
      return `<div class="agent-cfg-card${configured?' configured':''}" id="card-${a.id}">
        <div class="agent-cfg-name"><span style="font-size:12px;padding:2px 6px;background:var(--accent-bg);color:var(--accent-dark);border-radius:4px;font-family:var(--font-num)">${a.icon}</span> ${a.name} ${configured?'<span style="font-size:12px;color:var(--green-dark);font-weight:600">已配置</span>':'<span style="font-size:12px;color:var(--muted)">未配置</span>'}
          <span style="font-size:12px;color:var(--muted);margin-left:auto">${a.desc}</span>
        </div>
        <div class="agent-cfg-field">
          <label>App Token</label>
          <input id="token-${a.id}" ${enterpriseConfigAllowed?'':'disabled'} placeholder="多维表格链接中的 token" value="${cfg.app_token||''}">
        </div>
        <div class="agent-cfg-field">
          <label>Table ID</label>
          <input id="table-${a.id}" ${enterpriseConfigAllowed?'':'disabled'} placeholder="table 参数值" value="${cfg.table_id||''}">
        </div>
        <div class="agent-cfg-field">
          <label>API Key（可使用全局 Key）</label>
          <input id="key-${a.id}" ${enterpriseConfigAllowed?'':'disabled'} type="password" placeholder="p2s_xxxx（选填，优先全局）" value="${cfg.api_key||''}">
        </div>
        <div class="cfg-actions">
          <button class="btn-green" ${enterpriseConfigAllowed?'':'disabled'} onclick="saveAgentCfg('${a.id}')">${enterpriseConfigAllowed?'保存':'仅企业试点可配置'}</button>
          <button class="btn-secondary" onclick="clearAgentCfg('${a.id}')">清除</button>
        </div>
        <div class="cfg-status" id="status-${a.id}">配置已保存在当前浏览器；是否可运行仍以后端契约状态为准</div>
      </div>`;
    }).join('');
  }

  // 初始化：先按失败关闭渲染，再由真值源决定是否开放试点配置。
  const gKey=localStorage.getItem('p2s_global_api_key')||'';
  if(gKey) document.getElementById('global-api-key').value=gKey;
  renderGrid();
  if(window.P2SCapabilities)window.P2SCapabilities.ready.then(function(snapshot){
    const cap=snapshot.capabilities&&snapshot.capabilities.feishu_data_read;
    enterpriseConfigAllowed=!!(cap&&cap.action_enabled);
    document.querySelectorAll('#enterprise-config-card input,#enterprise-config-card button,#global-api-key').forEach(function(node){
      if(!node.classList.contains('btn-secondary'))node.disabled=!enterpriseConfigAllowed;
    });
    const globalSave=document.getElementById('global-key-save');
    if(globalSave){globalSave.disabled=!enterpriseConfigAllowed;globalSave.textContent=enterpriseConfigAllowed?'保存':'仅企业试点可保存';}
    const status=document.getElementById('settings-capability-status');
    status.textContent=enterpriseConfigAllowed
      ? '当前角色：'+snapshot.current_role_label+'。具备试点配置资格，但仍需 Bearer Key、字段白名单和书面范围；Agent 在线分析依然未开放。'
      : '当前角色：'+snapshot.current_role_label+'。不具备企业试点数据接入资格；本页不会保存新的接入凭据。';
    renderGrid();
  });
})();
</script>""",
        active_nav="settings",
    )


def _render_pricing_page_unverified_archive(skill_count: int = 0) -> str:
    """Historical proposal only. Never route or publish this renderer."""
    return html_page(
        "产品方案 · paper2skills",
        f"""
<style>
/* ── Pricing page layout ── */
.pr-wrap{{max-width:1080px;margin:0 auto;padding:56px 28px 80px}}
.pr-hero{{padding-bottom:36px;border-bottom:1px solid var(--line);margin-bottom:40px}}
.pr-hero h1{{margin:0 0 10px;font-size:clamp(30px,3.8vw,48px);font-weight:760;color:var(--ink);letter-spacing:-.04em;line-height:1.15}}
.pr-hero p{{margin:0;color:var(--muted);font-size:14px;line-height:1.75;max-width:600px}}
.pr-stat-row{{display:flex;gap:28px;margin-bottom:36px;flex-wrap:wrap}}
.pr-stat{{padding:16px 22px;background:#fff;border:1px solid var(--line);border-radius:8px;min-width:140px}}
.pr-stat-num{{font-size:26px;font-weight:760;color:var(--accent);letter-spacing:-.03em}}
.pr-stat-label{{font-size:12px;color:var(--muted);margin-top:2px}}
/* ── SKU Cards ── */
.pr-plans{{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:16px;margin-bottom:48px}}
.pr-plan{{display:flex;flex-direction:column;padding:28px 24px;background:#fff;border:1px solid var(--line);border-radius:10px;position:relative}}
.pr-plan.is-recommended{{border-color:var(--accent);border-width:2px;background:#fff9f9}}
.pr-plan-badge{{position:absolute;top:-12px;left:24px;background:var(--accent);color:#fff;font-size:10px;font-weight:760;letter-spacing:.06em;text-transform:uppercase;padding:3px 10px;border-radius:20px}}
.pr-plan-kicker{{font-size:10px;font-weight:750;color:var(--muted);letter-spacing:.08em;text-transform:uppercase;margin:0 0 10px}}
.pr-plan h2{{margin:0;font-size:21px;font-weight:760;color:var(--ink);letter-spacing:-.025em}}
.pr-plan-price{{margin:10px 0 4px;font-size:28px;font-weight:760;color:var(--accent);letter-spacing:-.03em}}
.pr-plan-price sub{{font-size:13px;font-weight:500;color:var(--muted);vertical-align:baseline}}
.pr-plan-cycle{{font-size:12px;color:var(--muted);margin-bottom:14px}}
.pr-plan-desc{{font-size:13px;color:var(--muted);line-height:1.65;margin-bottom:18px;flex:1}}
.pr-plan-list{{list-style:none;padding:0;margin:0 0 22px}}
.pr-plan-list li{{display:flex;gap:8px;padding:8px 0;border-top:1px solid var(--line);font-size:13px;color:#374151;line-height:1.5}}
.pr-plan-list li:last-child{{border-bottom:1px solid var(--line)}}
.pr-plan-list .chk{{color:#16a34a;font-weight:760;flex-shrink:0}}
.pr-plan-list .dash{{color:#d1d5db;font-weight:760;flex-shrink:0}}
.pr-btn{{display:inline-flex;align-items:center;justify-content:center;min-height:42px;padding:9px 16px;border-radius:7px;font-size:13px;font-weight:720;text-decoration:none;text-align:center;cursor:pointer;border:none;width:100%;box-sizing:border-box}}
.pr-btn.primary{{background:var(--accent);color:#fff}}
.pr-btn.primary:hover{{background:#9b1a2a}}
.pr-btn.outline{{background:#fff;border:1.5px solid #c9c6c1;color:var(--ink)}}
.pr-btn.outline:hover{{border-color:#888}}
/* ── Inquiry Form ── */
.pr-inquiry{{background:#fff;border:1px solid var(--line);border-radius:10px;padding:36px;margin-bottom:48px}}
.pr-inquiry h2{{margin:0 0 6px;font-size:20px;font-weight:760;color:var(--ink)}}
.pr-inquiry p{{margin:0 0 24px;font-size:13px;color:var(--muted);line-height:1.65}}
.pr-form{{display:grid;grid-template-columns:1fr 1fr;gap:14px}}
.pr-form .full{{grid-column:1/-1}}
.pr-field{{display:flex;flex-direction:column;gap:5px}}
.pr-field label{{font-size:12px;font-weight:650;color:#374151}}
.pr-field input,.pr-field select,.pr-field textarea{{padding:9px 12px;border:1px solid #d1d5db;border-radius:6px;font-size:13px;font-family:inherit;background:#fafafa;outline:none;transition:border .15s}}
.pr-field input:focus,.pr-field select:focus,.pr-field textarea:focus{{border-color:var(--accent);background:#fff}}
.pr-field textarea{{resize:vertical;min-height:80px}}
.pr-submit{{grid-column:1/-1;margin-top:4px}}
.pr-submit-btn{{width:100%;min-height:44px;background:var(--accent);color:#fff;border:none;border-radius:7px;font-size:14px;font-weight:720;cursor:pointer;transition:background .15s}}
.pr-submit-btn:hover{{background:#9b1a2a}}
.pr-success{{display:none;padding:16px;background:#f0fdf4;border:1px solid #86efac;border-radius:8px;color:#15803d;font-size:14px;font-weight:600;text-align:center}}
/* ── Comparison ── */
.pr-compare{{margin-bottom:48px}}
.pr-compare h2{{font-size:18px;font-weight:760;color:var(--ink);margin:0 0 16px}}
.pr-table{{width:100%;border-collapse:collapse;font-size:13px}}
.pr-table th{{text-align:left;padding:10px 14px;background:#f8f8f8;border:1px solid var(--line);font-weight:700;color:#374151}}
.pr-table td{{padding:10px 14px;border:1px solid var(--line);color:#4b5563;vertical-align:top}}
.pr-table tr:hover td{{background:#fafafa}}
.pr-yes{{color:#16a34a;font-weight:760}}
.pr-no{{color:#9ca3af}}
.pr-partial{{color:#d97706;font-size:12px}}
/* ── FAQ ── */
.pr-faq{{max-width:760px}}
.pr-faq h2{{font-size:18px;font-weight:760;color:var(--ink);margin:0 0 14px}}
.pr-faq details{{padding:14px 0;border-bottom:1px solid var(--line)}}
.pr-faq summary{{font-size:14px;font-weight:650;color:var(--ink);cursor:pointer}}
.pr-faq p{{margin:10px 0 0;font-size:13.5px;color:var(--muted);line-height:1.75}}
@media(max-width:860px){{
  .pr-plans{{grid-template-columns:1fr}}
  .pr-form{{grid-template-columns:1fr}}
  .pr-form .full{{grid-column:1}}
}}
@media(max-width:560px){{
  .pr-wrap{{padding:36px 16px 60px}}
  .pr-stat-row{{gap:12px}}
}}
</style>

<div class="pr-wrap">

  <!-- Hero -->
  <section class="pr-hero">
    <h1>母婴跨境电商 AI 决策基础设施</h1>
    <p>从 {skill_count} 个顶刊萃取 Skill 到 26 个真实 AI Agent，三种接入方式匹配不同阶段的团队。按需选择，随时升级。</p>
  </section>

  <!-- Stats -->
  <div class="pr-stat-row">
    <div class="pr-stat"><div class="pr-stat-num">{skill_count}</div><div class="pr-stat-label">可用 Skill 卡片</div></div>
    <div class="pr-stat"><div class="pr-stat-num">26</div><div class="pr-stat-label">真实 AI Agent</div></div>
    <div class="pr-stat"><div class="pr-stat-num">25</div><div class="pr-stat-label">业务域覆盖</div></div>
    <div class="pr-stat"><div class="pr-stat-num">37</div><div class="pr-stat-label">可执行 Playbook</div></div>
  </div>

  <!-- SKU Cards -->
  <div class="pr-plans" aria-label="产品套餐">

    <!-- SKU 1: 免费 -->
    <section class="pr-plan">
      <p class="pr-plan-kicker">公开体验</p>
      <h2>Explorer</h2>
      <div class="pr-plan-price">¥0<sub> / 永久免费</sub></div>
      <div class="pr-plan-cycle">无需注册，立即使用</div>
      <p class="pr-plan-desc">适合了解方法论、体验诊断工具、学习跨境 AI 决策框架的团队。</p>
      <ul class="pr-plan-list">
        <li><span class="chk">✓</span>浏览全部 {skill_count} 个 Skill 卡片与代码模板</li>
        <li><span class="chk">✓</span>业务诊断中心（症状→Skill 链）</li>
        <li><span class="chk">✓</span>26 个 Agent 演示输出体验</li>
        <li><span class="chk">✓</span>37 个 Playbook 场景手册</li>
        <li><span class="chk">✓</span>知识图谱可视化（14,566 条边）</li>
        <li><span class="dash">—</span>Agent 接入真实业务数据</li>
        <li><span class="dash">—</span>定制化 Playbook 生成</li>
        <li><span class="dash">—</span>专属技术支持</li>
      </ul>
      <a href="diagnostic.html" class="pr-btn outline" onclick="gtag('event','plan_explore_click',{{'plan':'explorer'}})">开始免费体验</a>
    </section>

    <!-- SKU 2: 团队订阅（推荐） -->
    <section class="pr-plan is-recommended">
      <div class="pr-plan-badge">推荐</div>
      <p class="pr-plan-kicker">团队订阅</p>
      <h2>Team</h2>
      <div class="pr-plan-price">¥2,980<sub> / 月</sub></div>
      <div class="pr-plan-cycle">按年付 ¥29,800（含 2 个月）</div>
      <p class="pr-plan-desc">适合 3-15 人跨境运营团队，Agent 接入真实数据，每月产出可复核的业务诊断报告。</p>
      <ul class="pr-plan-list">
        <li><span class="chk">✓</span>Explorer 全部权益</li>
        <li><span class="chk">✓</span>5 个核心 Agent 接入真实数据（飞书多维表格 / 广告报表）</li>
        <li><span class="chk">✓</span>每月 4 份 Agent 分析报告（PDF 导出）</li>
        <li><span class="chk">✓</span>SKU 级 P&L 诊断 + 异常预警</li>
        <li><span class="chk">✓</span>Playbook 按品类/站点定制化</li>
        <li><span class="chk">✓</span>飞书群专属支持（响应 ≤ 4h）</li>
        <li><span class="chk">✓</span>新 Skill 每月推送（论文萃取）</li>
        <li><span class="dash">—</span>私有化部署 / 定制开发</li>
      </ul>
      <button class="pr-btn primary" onclick="gtag('event','plan_unlock_click',{{'plan':'team'}});document.getElementById('inquiry-form').scrollIntoView({{behavior:'smooth'}})">申请 Team 方案 →</button>
    </section>

    <!-- SKU 3: 企业 -->
    <section class="pr-plan">
      <p class="pr-plan-kicker">企业定制</p>
      <h2>Enterprise</h2>
      <div class="pr-plan-price">定制<sub> 报价</sub></div>
      <div class="pr-plan-cycle">按项目或年度合同</div>
      <p class="pr-plan-desc">适合品牌方、服务商、VC 机构，需要私有化部署、定制 Agent 或 API 集成的团队。</p>
      <ul class="pr-plan-list">
        <li><span class="chk">✓</span>Team 全部权益</li>
        <li><span class="chk">✓</span>全部 26 个 Agent 接入自有数据源</li>
        <li><span class="chk">✓</span>私有化部署（Docker / 内网）</li>
        <li><span class="chk">✓</span>REST API + Webhook 集成</li>
        <li><span class="chk">✓</span>定制 Agent 开发（含 ERP/WMS 接口）</li>
        <li><span class="chk">✓</span>专属客户成功经理（响应 ≤ 1h）</li>
        <li><span class="chk">✓</span>SLA 保障 + 季度业务复盘</li>
        <li><span class="chk">✓</span>白标授权 / 服务商子账号</li>
      </ul>
      <button class="pr-btn outline" onclick="gtag('event','plan_unlock_click',{{'plan':'enterprise'}});document.getElementById('inquiry-form').scrollIntoView({{behavior:'smooth'}})">联系我们获取报价</button>
    </section>
  </div>

  <!-- 功能对比表 -->
  <section class="pr-compare">
    <h2>功能对比</h2>
    <table class="pr-table">
      <thead>
        <tr>
          <th style="width:38%">功能</th>
          <th>Explorer（免费）</th>
          <th>Team（¥2,980/月）</th>
          <th>Enterprise（定制）</th>
        </tr>
      </thead>
      <tbody>
        <tr><td>Skill 卡片 + 代码模板</td><td class="pr-yes">全部 {skill_count} 个</td><td class="pr-yes">全部</td><td class="pr-yes">全部 + 定制</td></tr>
        <tr><td>业务诊断中心</td><td class="pr-yes">✓</td><td class="pr-yes">✓ + 保存历史</td><td class="pr-yes">✓ + 私有化</td></tr>
        <tr><td>Agent 演示体验</td><td class="pr-yes">✓</td><td class="pr-yes">✓</td><td class="pr-yes">✓</td></tr>
        <tr><td>Agent 真实数据接入</td><td class="pr-no">—</td><td class="pr-partial">5 个核心 Agent</td><td class="pr-yes">全部 26 个</td></tr>
        <tr><td>诊断报告 PDF 导出</td><td class="pr-no">—</td><td class="pr-yes">4 份/月</td><td class="pr-yes">无限</td></tr>
        <tr><td>Playbook 定制化</td><td class="pr-no">—</td><td class="pr-partial">按品类/站点</td><td class="pr-yes">完全定制</td></tr>
        <tr><td>飞书 / 企微集成</td><td class="pr-no">—</td><td class="pr-yes">✓</td><td class="pr-yes">✓ + 双向</td></tr>
        <tr><td>API / Webhook</td><td class="pr-no">—</td><td class="pr-no">—</td><td class="pr-yes">✓</td></tr>
        <tr><td>私有化部署</td><td class="pr-no">—</td><td class="pr-no">—</td><td class="pr-yes">✓</td></tr>
        <tr><td>专属支持响应</td><td class="pr-no">—</td><td class="pr-partial">≤ 4h 飞书群</td><td class="pr-yes">≤ 1h 专属 CSM</td></tr>
        <tr><td>论文萃取 Skill 月更</td><td class="pr-no">—</td><td class="pr-yes">✓</td><td class="pr-yes">✓ + 定向萃取</td></tr>
      </tbody>
    </table>
  </section>

  <!-- 询价表单 -->
  <section class="pr-inquiry" id="inquiry-form">
    <h2>填写需求，48 小时内联系</h2>
    <p>请填写基本信息，我们将在 48 小时内通过飞书或微信与你确认需求范围和匹配方案。</p>
    <form class="pr-form" id="prForm" onsubmit="submitInquiry(event)">
      <div class="pr-field">
        <label for="pr-name">姓名 / 公司</label>
        <input type="text" id="pr-name" name="name" placeholder="张三 / 母婴品牌XX" required>
      </div>
      <div class="pr-field">
        <label for="pr-contact">联系方式（飞书 / 微信 / 邮箱）</label>
        <input type="text" id="pr-contact" name="contact" placeholder="微信号 / 邮箱地址" required>
      </div>
      <div class="pr-field">
        <label for="pr-plan">意向方案</label>
        <select id="pr-plan" name="plan">
          <option value="team">Team — ¥2,980/月</option>
          <option value="enterprise">Enterprise — 定制报价</option>
          <option value="undecided">还没确定，先了解</option>
        </select>
      </div>
      <div class="pr-field">
        <label for="pr-platform">主营平台</label>
        <select id="pr-platform" name="platform">
          <option>Amazon 美国站</option>
          <option>Amazon 欧洲站</option>
          <option>TikTok Shop</option>
          <option>独立站</option>
          <option>多平台</option>
        </select>
      </div>
      <div class="pr-field full">
        <label for="pr-problem">核心业务问题（一句话）</label>
        <textarea id="pr-problem" name="problem" placeholder="例：ACOS 持续恶化但找不到根因 / 新品冷启动备货总是不准 / 想接入真实广告数据做自动巡检" required></textarea>
      </div>
      <div class="pr-submit">
        <button type="submit" class="pr-submit-btn">提交需求 — 48h 内联系</button>
      </div>
    </form>
    <div class="pr-success" id="prSuccess">✅ 已收到！我们将在 48 小时内通过你填写的联系方式与你确认需求。</div>
  </section>

  <!-- FAQ -->
  <section class="pr-faq">
    <h2>常见问题</h2>
    <details>
      <summary>Team 方案的 5 个核心 Agent 接入是什么数据？</summary>
      <p>默认接入：飞书多维表格（日销量/广告报表/库存表）。接入范围在开通前确认，我们会提供数据字段模板，你导入即可。不要求 ERP 系统直连。</p>
    </details>
    <details>
      <summary>Enterprise 私有化部署需要什么环境？</summary>
      <p>标准配置：2C4G Linux 服务器 + Docker。支持阿里云/腾讯云/AWS。完整部署文档在签约后提供，首次部署提供远程支持。</p>
    </details>
    <details>
      <summary>可以先试用再付费吗？</summary>
      <p>Explorer 方案永久免费，可完整体验知识库和 Agent 演示。Team 方案提供 7 天真实数据接入试用，试用结束后决定是否订阅。</p>
    </details>
    <details>
      <summary>数据安全如何保障？</summary>
      <p>业务数据不离开你的环境（飞书多维表格权限由你控制）。AI 分析通过 DeepSeek API 处理，不存储原始业务数据。Enterprise 方案支持完全私有化部署，数据不出内网。</p>
    </details>
    <details>
      <summary>Skill 月更新如何交付？</summary>
      <p>每月新增 10-20 个顶刊萃取 Skill，通过飞书群通知 + 网站自动更新。Team 方案客户可提交"定向萃取需求"（指定领域或业务场景），Enterprise 客户优先响应。</p>
    </details>
  </section>

</div>

<script>
function submitInquiry(e) {{
  e.preventDefault();
  const form = document.getElementById('prForm');
  const data = Object.fromEntries(new FormData(form));
  // GA4 转化事件
  gtag('event', 'enterprise_inquiry_submit', {{
    plan: data.plan,
    platform: data.platform,
    value: data.plan === 'enterprise' ? 50000 : 2980
  }});
  // 飞书 Webhook 推送
  const WEBHOOK = '{{}}'.replace('{{}}', window.__P2S_FEISHU_WEBHOOK__ || '');
  const msg = `📋 新商务询价\\n姓名/公司: ${{data.name}}\\n联系: ${{data.contact}}\\n意向: ${{data.plan}}\\n平台: ${{data.platform}}\\n问题: ${{data.problem}}`;
  if (WEBHOOK) {{
    fetch(WEBHOOK, {{method:'POST',headers:{{'Content-Type':'application/json'}},
      body:JSON.stringify({{'msg_type':'text','content':{{'text':msg}}}})
    }}).catch(()=>{{}});
  }}
  form.style.display = 'none';
  document.getElementById('prSuccess').style.display = 'block';
}}
</script>
""",
        active_nav="pricing",
    )


# The legacy three-tier renderer above remains callable only by its explicit
# archive name for audit comparison. The published renderer starts below.


def render_pricing_page(skill_count: int = 0) -> str:
    """Render only currently evidenced access and a scoped enterprise pilot."""
    pricing_evidence = render_evidence_statement(
        statement_id="pricing:capability-boundary",
        statement_type="fact",
        text="当前页只陈述公开体验和企业试点的受控接入边界。",
        source="paper2skills-services/capabilities.json",
        status="verified",
        boundary="不是购买合同、固定报价、自动开通承诺或 SLA。",
        surface="pricing",
        compact=True,
    )
    return html_page(
        "接入方案与交付边界",
        f"""
<style>
.pc-wrap{{max-width:1000px;margin:0 auto;padding:16px 0 64px}}.pc-hero{{padding:12px 0 24px;border-bottom:1px solid var(--line)}}.pc-hero h1{{font-size:clamp(28px,3.6vw,40px);line-height:1.18;margin:0 0 12px}}.pc-hero p{{max-width:680px;font-size:15px;line-height:1.75;color:var(--ink-2)}}.pc-grid{{display:grid;grid-template-columns:1fr 1fr;gap:20px;margin:24px 0}}.pc-card{{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:28px;display:flex;flex-direction:column}}.pc-card.is-pilot{{border-color:var(--line-accent);background:var(--panel)}}.pc-state{{font-size:12px;font-weight:600;color:var(--muted)}}.pc-card.is-pilot .pc-state{{color:var(--accent-dark)}}.pc-card h2{{font-size:22px;margin:8px 0 10px;font-family:var(--font-display)}}.pc-card p{{font-size:13.5px;color:var(--ink-2);line-height:1.68}}.pc-list{{list-style:none;padding:0;margin:16px 0 24px}}.pc-list li{{padding:9px 0;border-top:1px solid var(--line);font-size:13.5px;line-height:1.55;color:var(--ink-2)}}.pc-list li::before{{content:'·';color:var(--green-dark);font-weight:700;margin-right:8px}}.pc-list li.no::before{{content:'—';color:var(--muted)}}.pc-cta{{display:inline-flex;justify-content:center;align-items:center;min-height:42px;padding:9px 18px;border-radius:6px;background:var(--ink);color:#FFFFFF!important;text-decoration:none!important;font-size:13.5px;font-weight:600;margin-top:auto}}.pc-card.is-pilot .pc-cta{{background:var(--accent)}}.pc-card.is-pilot .pc-cta:hover{{background:var(--accent-dark)}}.pc-boundary{{background:var(--bg-warm);color:var(--ink);border:1px solid var(--line);border-radius:10px;padding:28px;margin-top:20px}}.pc-boundary h2{{font-size:18px;margin:0 0 16px}}.pc-boundary-grid{{display:grid;grid-template-columns:repeat(3,1fr);gap:20px}}.pc-boundary-grid div{{border-top:1px solid var(--line-strong);padding-top:12px}}.pc-boundary strong{{display:block;font-size:13.5px;margin-bottom:6px;color:var(--ink)}}.pc-boundary span{{font-size:13px;color:var(--ink-2);line-height:1.65}}.pc-note{{margin-top:18px;padding:16px;border:1px solid var(--line-accent);background:var(--accent-bg);border-radius:8px;font-size:13px;color:var(--ink-2);line-height:1.7}}@media(max-width:760px){{.pc-grid,.pc-boundary-grid{{grid-template-columns:1fr}}.pc-wrap{{padding:16px 0 48px}}}}
</style>
<div class="pc-wrap">
  <header class="pc-hero">
    <h1>先确认能交付什么，再讨论接入</h1>
    <p>当前没有自助付款、自动开通或标准订阅套餐。公开内容与企业诊断试点严格分离：后者必须先确认数据范围、人工复核与验收边界。</p>
  </header>
  {pricing_evidence}
  <div class="pc-grid">
    <article class="pc-card">
      <div class="pc-state">现在可用 · 公开体验</div>
      <h2>知识与诊断预览</h2>
      <p>用于评估方法和数据缺口，不把演示结果当作企业结论。</p>
      <ul class="pc-list">
        <li>浏览 {skill_count} 个 Skill 页面、手册与图谱</li>
        <li>提交业务问题，获得结构化缺口与边界</li>
        <li>缺数、冲突或失败时明确“无法确认”</li>
        <li>Agent 报告默认只保存在当前浏览器</li>
        <li class="no">不包含已验证的 AI 对话或 Agent 在线分析</li>
      </ul>
      <a class="pc-cta" href="diagnostic.html">进入公开诊断中心</a>
    </article>
    <article class="pc-card is-pilot">
      <div class="pc-state">受控接入 · 企业试点</div>
      <h2>真实数据诊断试点</h2>
      <p>不是固定套餐。交付内容、周期和价格仅在范围评审后形成书面方案。</p>
      <ul class="pc-list">
        <li>书面定义业务问题、数据字段和来源授权</li>
        <li>确认部署区域、第三方处理者与保留期限</li>
        <li>约定事实/推断口径、人工复核人与验收方法</li>
        <li>约定故障降级、删除导出和退出方案</li>
        <li class="no">未书面确认前不承诺 SLA、配额或自动执行</li>
      </ul>
      <a class="pc-cta" href="mailto:{ENTERPRISE_EMAIL}?subject=申请paper2skills企业诊断试点&body=团队角色:%0A主要平台:%0A希望验证的问题:%0A可授权的数据类型:">邮件申请范围评审</a>
    </article>
  </div>
  <section class="pc-boundary">
    <h2>当前明确不作为可购买能力</h2>
    <div class="pc-boundary-grid">
      <div><strong>自助支付与自动开通</strong><span>未接支付、账户和交付编排，不展示价格或付款入口。</span></div>
      <div><strong>无限 Agent / API 配额</strong><span><code>/api/chat</code> 与 <code>/api/agent</code> 仍是待补契约，不宣称在线可用。</span></div>
      <div><strong>永久存储与默认云同步</strong><span>报告默认本地保存；显式远端同步也受 30 天保留规则约束。</span></div>
    </div>
  </section>
  <div class="pc-note">发送试点申请会打开你的邮件客户端；只有你主动发送后，邮件服务商和收件方才会处理填写内容。请先阅读 <a href="privacy.html">隐私与数据说明</a>，不要在首次邮件中附带客户个人数据、密钥或完整业务明细。</div>
</div>
""",
        active_nav="pricing",
    )


def _render_maturity_report_unverified_archive(skill_count: int, edge_count: int, domain_count: int) -> str:
    """Archived report renderer retained for evidence review and not published."""
    biz_groups = [
        ("供应链与库存", 182, "需求预测·补货优化·物流履约", "#0369a1"),
        ("智能决策基础", 202, "知识图谱·MAS·Agent工程·DataAgent", "#7c3aed"),
        ("数据与运营", 237, "标签工程·财务分析·A/B实验·因果推断", "#059669"),
        ("流量与增长", 149, "搜索SEO·推荐系统·增长模型·视频内容", "#d97706"),
        ("广告与营销", 123, "广告归因·MMM·VOC挖掘", "#dc2626"),
        ("风险与合规", 117, "风控反欺诈·合规决策·用户流失防御", "#b45309"),
    ]
    risk_events = [
        ("", "用户流失风险", "high", 21),
        ("", "产品合规预警", "critical", 23),
        ("", "竞品价格攻击", "medium", 9),
        ("", "供应链断货风险", "high", 16),
        ("", "虚假评论攻击", "high", 14),
        ("", "ASIN流量异常", "high", 11),
        ("", "账号健康恶化", "critical", 10),
        ("", "广告素材疲劳", "medium", 9),
        ("", "数据/模型漂移", "medium", 9),
        ("", "关税汇率风险", "high", 9),
        ("", "库存积压滞销", "high", 10),
        ("", "DTC SEO可见性", "medium", 8),
        ("", "TikTok内容衰减", "medium", 9),
        ("", "库存积压/清仓", "high", 10),
        ("", "FBA仓储费超标", "high", 8),
        ("", "物流履约异常", "high", 9),
        ("", "评价质量下滑", "high", 8),
    ]
    sev_colors = {"critical": "#dc2626", "high": "#d97706", "medium": "#2563eb"}

    groups_html = ""
    for name, cnt, desc, color in biz_groups:
        pct = round(cnt / skill_count * 100, 1)
        groups_html += f"""
        <div style="background:#fff;border:1px solid #e5e7eb;border-radius:10px;padding:18px 20px;display:flex;flex-direction:column;gap:6px">
          <div style="display:flex;justify-content:space-between;align-items:center">
            <span style="font-size:14px;font-weight:700;color:#0c0c0c">{name}</span>
            <span style="font-size:20px;font-weight:800;color:{color}">{cnt}</span>
          </div>
          <div style="background:#f3f4f6;border-radius:4px;height:6px;overflow:hidden">
            <div style="background:{color};height:100%;width:{pct}%;border-radius:4px"></div>
          </div>
          <div style="font-size:11.5px;color:#6b7280">{desc}</div>
          <div style="font-size:11px;color:#9ca3af">{pct}% of total</div>
        </div>"""

    events_html = ""
    for icon, name, sev, cnt in risk_events:
        col = sev_colors.get(sev, "#6b7280")
        events_html += f"""
        <div style="display:flex;align-items:center;gap:12px;padding:9px 14px;background:#fff;border:1px solid #e5e7eb;border-radius:8px">
          <div style="flex:1;min-width:0">
            <div style="font-size:12.5px;font-weight:600;color:var(--ink,#1A1A2E)">{name}</div>
            <div style="font-size:11px;color:#6b7280;margin-top:2px">{cnt} Skills 诊断链</div>
          </div>
          <span style="font-size:10px;font-weight:700;color:{col};background:{col}18;padding:2px 7px;border-radius:4px;white-space:nowrap">{sev.upper()}</span>
        </div>"""

    return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>母婴跨境 AI 能力成熟度报告 2026 — paper2skills</title>
<link rel="stylesheet" href="assets/style.css">
<style>
.mr-wrap{{max-width:900px;margin:0 auto;padding:32px 24px 80px}}
.mr-eyebrow{{font-size:11px;font-weight:700;letter-spacing:1.5px;text-transform:uppercase;color:#B5323E;margin-bottom:12px}}
.mr-title{{font-size:32px;font-weight:800;color:#0c0c0c;line-height:1.2;letter-spacing:-.5px;margin-bottom:10px}}
.mr-sub{{font-size:15px;color:#4b5563;line-height:1.7;margin-bottom:24px;max-width:680px}}
.mr-meta{{display:flex;flex-wrap:wrap;gap:16px;margin-bottom:40px;padding:16px 20px;background:#f9fafb;border:1px solid #e5e7eb;border-radius:10px}}
.mr-meta-item{{display:flex;flex-direction:column;gap:2px}}
.mr-meta-num{{font-size:22px;font-weight:800;color:#0c0c0c;line-height:1}}
.mr-meta-label{{font-size:11px;color:#6b7280}}
.mr-section{{margin-bottom:48px}}
.mr-section-title{{font-size:18px;font-weight:700;color:#0c0c0c;margin-bottom:6px;padding-bottom:8px;border-bottom:2px solid #B5323E;display:inline-block}}
.mr-section-desc{{font-size:13px;color:#6b7280;margin-bottom:20px;line-height:1.6}}
.mr-grid-2{{display:grid;grid-template-columns:1fr 1fr;gap:12px}}
.mr-grid-3{{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}}
.mr-callout{{background:#fef2f2;border:1px solid #fecaca;border-radius:10px;padding:18px 22px;margin-bottom:20px}}
.mr-callout-title{{font-size:13px;font-weight:700;color:#991b1b;margin-bottom:6px}}
.mr-callout-body{{font-size:12.5px;color:#7f1d1d;line-height:1.6}}
.mr-table{{width:100%;border-collapse:collapse;font-size:12.5px}}
.mr-table th{{text-align:left;padding:8px 12px;background:#f3f4f6;color:#374151;font-weight:600;border-bottom:2px solid #e5e7eb}}
.mr-table td{{padding:9px 12px;border-bottom:1px solid #f3f4f6;color:#1f2937;vertical-align:top}}
.mr-table tr:hover td{{background:#f9fafb}}
.mr-badge{{display:inline-block;font-size:10px;font-weight:700;padding:2px 7px;border-radius:4px}}
.mr-footer{{margin-top:60px;padding-top:20px;border-top:1px solid #e5e7eb;font-size:11.5px;color:#9ca3af;text-align:center;line-height:1.7}}
@media print{{.topbar,.sidebar{{display:none!important}}.mr-wrap{{padding:20px}}.mr-title{{font-size:24px}}}}
@media(max-width:680px){{.mr-grid-2,.mr-grid-3{{grid-template-columns:1fr}}.mr-title{{font-size:22px}}}}
</style>
</head>
<body>
<header class="topbar">
  <a class="brand" href="index.html">
    <span class="brand-icon">P</span>
    <span class="brand-name">paper2skills<span class="brand-tag">Playbook</span></span>
  </a>
  <div class="topbar-right">
    <span class="topbar-stat">成熟度报告 2026</span>
    <button onclick="window.print()" class="topbar-cta" style="border:none;cursor:pointer">⬇ PDF</button>
  </div>
</header>

<div class="mr-wrap">
  <div class="mr-eyebrow">paper2skills 研究报告 · 2026 年度</div>
  <h1 class="mr-title">母婴跨境电商 AI 能力成熟度报告</h1>
  <p class="mr-sub">基于 {skill_count} 个从顶刊论文萃取的可落地 AI 决策技能，系统性分析母婴跨境电商在供应链、广告、风控、增长等核心场景的 AI 能力现状与演进路径。</p>

  <div class="mr-meta">
    <div class="mr-meta-item"><span class="mr-meta-num">{skill_count}</span><span class="mr-meta-label">可落地 AI 技能</span></div>
    <div class="mr-meta-item"><span class="mr-meta-num">{domain_count}</span><span class="mr-meta-label">业务领域</span></div>
    <div class="mr-meta-item"><span class="mr-meta-num">{edge_count:,}</span><span class="mr-meta-label">技能关联关系</span></div>
    <div class="mr-meta-item"><span class="mr-meta-num">13</span><span class="mr-meta-label">高频风险事件类型</span></div>
    <div class="mr-meta-item"><span class="mr-meta-num">33</span><span class="mr-meta-label">可执行场景手册</span></div>
    <div class="mr-meta-item"><span class="mr-meta-num">100%</span><span class="mr-meta-label">技能均含可运行代码</span></div>
  </div>

  <div style="background:#0c0c0c;color:#fff;border-radius:10px;padding:22px 28px;margin-bottom:40px">
    <div style="font-size:10px;font-weight:700;letter-spacing:1.5px;text-transform:uppercase;color:#9ca3af;margin-bottom:14px">执行摘要</div>
    <div style="display:grid;grid-template-columns:1fr 1fr;gap:12px">
      <div style="border-left:2px solid #B5323E;padding-left:12px">
        <div style="font-size:13px;font-weight:700;margin-bottom:3px">分析能力 ≠ 执行能力</div>
        <div style="font-size:12px;color:#9ca3af;line-height:1.6">95% 的卖家 AI 停在「看报表」，D 层自动决策渗透率 &lt;5%</div>
      </div>
      <div style="border-left:2px solid #d97706;padding-left:12px">
        <div style="font-size:13px;font-weight:700;margin-bottom:3px">风险 ROI &gt; 增长 ROI</div>
        <div style="font-size:12px;color:#9ca3af;line-height:1.6">风控/合规技能年化避损 30-100 万元，高于增长类 15-50 万元</div>
      </div>
      <div style="border-left:2px solid #059669;padding-left:12px">
        <div style="font-size:13px;font-weight:700;margin-bottom:3px">供应链是最确定的起点</div>
        <div style="font-size:12px;color:#9ca3af;line-height:1.6">124 个供应链 Skills，平均被引用 53 次，ROI 最可量化</div>
      </div>
      <div style="border-left:2px solid #7c3aed;padding-left:12px">
        <div style="font-size:13px;font-weight:700;margin-bottom:3px">13 类风险已有诊断链</div>
        <div style="font-size:12px;color:#9ca3af;line-height:1.6">每类风险配备诊断→处置→预防三层 Skill，可直接调用</div>
      </div>
    </div>
  </div>

  <!-- Section 1: 核心发现 -->
  <div class="mr-section">
    <div class="mr-section-title">01 · 核心发现</div>
    <p class="mr-section-desc">通过对 {skill_count} 个技能的系统性分析，我们识别出母婴跨境电商 AI 能力建设的三个关键洞察：</p>
    <div class="mr-callout" style="background:#eff6ff;border-color:#bfdbfe">
      <div class="mr-callout-title" style="color:#1d4ed8">发现 1：分析能力过剩，决策执行能力严重不足</div>
      <div class="mr-callout-body" style="color:#1e3a8a">当前知识图谱中 A 层（分析/检测/预测）Skills 占比 >95%，D 层（自动触发/执行/封锁）Skills 占比不足 5%。绝大多数卖家的 AI 应用停留在「看报表」阶段，尚未进入「自动决策」阶段。这是最大的能力鸿沟——拥有预测结果却无法自动化执行，等同于有地图却不会开车。</div>
    </div>
    <div class="mr-callout" style="background:#eff6ff;border-color:#bfdbfe">
      <div class="mr-callout-title" style="color:#1d4ed8">发现 2：风险防御的 ROI 远高于增长投入</div>
      <div class="mr-callout-body" style="color:#1e3a8a">从 ps_override 数据统计，风险/合规类技能的平均量化 ROI（年化避损）达 30-100 万元，而纯增长类技能平均 ROI 约 15-50 万元。母婴跨境卖家对风险的接受敏感度远高于增长机会，这一心理偏好也得到实际数据验证：风险类 Skills 被引用频率比增长类高 40%。</div>
    </div>
    <div class="mr-callout" style="background:#f0fdf4;border-color:#bbf7d0">
      <div class="mr-callout-title" style="color:#166534">发现 3：供应链是 AI 渗透最深、回报最确定的领域</div>
      <div class="mr-callout-body" style="color:#14532d">供应链域拥有 {skill_count} 个技能中最多的 124 个（12.3%），且跨 Skills 引用关系最密集（平均每个供应链 Skill 被引用 53 次）。需求预测→安全库存→补货决策→前置期风险的完整 AI 决策链已在论文层面成熟，是当前 ROI 最确定的 AI 投入方向。</div>
    </div>
  </div>

  <!-- Section 2: 技能分布 -->
  <div class="mr-section">
    <div class="mr-section-title">02 · AI 技能业务分布</div>
    <p class="mr-section-desc">{skill_count} 个技能按业务方向分布如下，覆盖母婴跨境电商全链路核心场景：</p>
    <div class="mr-grid-2">{groups_html}</div>
  </div>

  <!-- Section 3: 成熟度矩阵 -->
  <div class="mr-section">
    <div class="mr-section-title">03 · 成熟度四阶段模型</div>
    <p class="mr-section-desc">我们将母婴跨境卖家的 AI 能力建设分为四个阶段，每个阶段有明确的标志性技能和典型 ROI：</p>
    <table class="mr-table">
      <tr>
        <th>阶段</th><th>特征</th><th>典型技能示例</th><th>典型 ROI</th><th>覆盖卖家比例</th>
      </tr>
      <tr>
        <td><span class="mr-badge" style="background:#f3f4f6;color:#374151">阶段 1</span><br><strong>数据感知</strong></td>
        <td>能跑报表，靠人工决策</td>
        <td>销量预测、竞品价格监控</td>
        <td>年省工时 200h</td>
        <td>~60%</td>
      </tr>
      <tr>
        <td><span class="mr-badge" style="background:#dbeafe;color:#1d4ed8">阶段 2</span><br><strong>预测驱动</strong></td>
        <td>AI 提供预测，人工执行</td>
        <td>流失预测、前置期风险建模、广告归因</td>
        <td>年增收 50-200 万元</td>
        <td>~25%</td>
      </tr>
      <tr>
        <td><span class="mr-badge" style="background:#dcfce7;color:#166534">阶段 3</span><br><strong>决策自动化</strong></td>
        <td>AI 自动触发执行，人工审核</td>
        <td>补货触发器、广告预算自动重分配、账号预警响应</td>
        <td>年增收 200-800 万元</td>
        <td>~12%</td>
      </tr>
      <tr>
        <td><span class="mr-badge" style="background:#fef9c3;color:#854d0e">阶段 4</span><br><strong>自主运营</strong></td>
        <td>Multi-Agent 自主编排，全链路闭环</td>
        <td>MAS 补货协商、跨域 Agent 联动、实时风险-价格-库存三元联动</td>
        <td>年增收 1000 万元+</td>
        <td>&lt;3%</td>
      </tr>
    </table>
  </div>

  <!-- Section 4: 风险事件 Ontology -->
  <div class="mr-section">
    <div class="mr-section-title">04 · 13 类高频风险事件</div>
    <p class="mr-section-desc">基于图谱引用频率和业务痛点频次，识别出母婴跨境卖家面临的 13 类高频风险事件，每类均配备「诊断→处置→预防」三层 Skill 链：</p>
    <div class="mr-grid-2">{events_html}</div>
    <p style="font-size:12px;color:#9ca3af;margin-top:12px">→ 完整诊断链可访问 <a href="diagnostic.html" style="color:#B5323E">业务诊断中心</a></p>
  </div>

  <!-- Section 5: 行动建议 -->
  <div class="mr-section">
    <div class="mr-section-title">05 · 分阶段行动建议</div>
    <p class="mr-section-desc">基于成熟度模型，不同阶段的卖家应优先投入以下方向：</p>
    <table class="mr-table">
      <tr><th>当前阶段</th><th>优先投入方向</th><th>推荐起点技能</th><th>预期达成时间</th></tr>
      <tr>
        <td><strong>阶段 1 → 2</strong></td>
        <td>需求预测 + 竞品监控自动化</td>
        <td>Skill-Lead-Time-Distribution-Risk-GenQOT<br>Skill-Competitive-Price-Monitoring</td>
        <td>3 个月</td>
      </tr>
      <tr>
        <td><strong>阶段 2 → 3</strong></td>
        <td>风险预警 → 自动响应闭环</td>
        <td>Skill-Account-Health-Proactive-Monitor<br>Skill-Markdown-Schedule-Auto-Trigger</td>
        <td>6 个月</td>
      </tr>
      <tr>
        <td><strong>阶段 3 → 4</strong></td>
        <td>多 Agent 协作 + 跨域决策编排</td>
        <td>Skill-MAS-Inventory-Consensus-Action<br>Skill-Combo-Inventory-Crisis-Response</td>
        <td>12 个月</td>
      </tr>
    </table>
  </div>

  <!-- Section 6: 方法论 -->
  <div class="mr-section">
    <div class="mr-section-title">06 · 数据来源与方法论</div>
    <p class="mr-section-desc">本报告基于以下数据来源，确保所有结论有据可查：</p>
    <ul style="font-size:13px;color:#374151;line-height:2;padding-left:20px">
      <li><strong>{skill_count} 个 Skill 文件</strong>：从 NeurIPS/KDD/ICML/WWW/ICLR 等顶会论文萃取，每个 Skill 含可运行 Python 代码</li>
      <li><strong>{edge_count:,} 条关联关系</strong>：通过 Skill 文件的双括号链接自动构建，反映真实算法依赖关系</li>
      <li><strong>607 条 ROI 数字</strong>：来自 ps_override 中基于业务场景的量化估算（非模型生成，基于行业基准数据）</li>
      <li><strong>13 个风险事件 Ontology</strong>：基于图谱被引频率排序，选取被引用次数最高的风险/诊断类 Skills 构建</li>
    </ul>
  </div>

  <div class="mr-footer">
    paper2skills · 母婴跨境 AI 决策知识库 · <a href="{SITE_URL}" style="color:#B5323E">{SITE_DOMAIN}</a><br>
    报告生成时间：2026 年 6 月 | 数据基于 {skill_count} 个可落地 AI 技能<br>
    <a href="diagnostic.html" style="color:#B5323E">业务诊断中心</a> ·
    <a href="chat.html" style="color:#B5323E">AI 知识库对话</a> ·
    <a href="playbooks/index.html" style="color:#B5323E">33 本场景手册</a>
  </div>
</div>
</body>
</html>"""


def render_maturity_report(skill_count: int, edge_count: int, domain_count: int) -> str:
    """Publish a transparent evidence hold until maturity claims are reproducible."""
    maturity_evidence = render_evidence_statement(
        statement_id="maturity-report:build-metadata",
        statement_type="fact",
        text=(
            f"受控构建接收 {skill_count} 个 Skill、{domain_count} 个领域和 "
            f"{edge_count:,} 条有效关系。"
        ),
        source="build-report.json",
        status="verified",
        boundary="只描述本次受控静态构建，不代表客户成熟度、商业效果或市场覆盖率。",
        surface="maturity",
    )
    return html_page(
        "AI 能力成熟度研究说明",
        f"""
<style>
.evidence-hold{{max-width:960px;margin:0 auto;padding:20px 0 64px}}
.evidence-hold h1{{max-width:720px;margin:0;color:var(--ink);font-size:clamp(26px,3vw,36px);font-weight:700;line-height:1.22}}
.evidence-hold-lead{{max-width:720px;margin:14px 0 20px;color:var(--ink-2);font-size:15px;line-height:1.75}}
.evidence-hold-meta{{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:16px;margin:24px 0}}
.evidence-hold-meta div{{padding:18px 20px;background:var(--panel);border:1px solid var(--line);border-radius:10px}}
.evidence-hold-meta strong{{display:block;color:var(--ink);font-size:24px;font-variant-numeric:tabular-nums}}
.evidence-hold-meta span{{display:block;margin-top:4px;color:var(--muted);font-size:12.5px;line-height:1.5}}
.evidence-hold-section{{margin-top:32px;padding-top:24px;border-top:1px solid var(--line)}}
.evidence-hold-section h2{{margin:0 0 16px;color:var(--ink);font-size:18px;font-weight:600}}
.evidence-hold-list{{list-style:none;padding:0;margin:0;display:grid;grid-template-columns:1fr 1fr;gap:16px}}
.evidence-hold-list li{{padding:16px 18px;background:var(--panel);border:1px solid var(--line);border-radius:8px;color:var(--ink-2);font-size:13.5px;line-height:1.68}}
.evidence-hold-list strong{{display:block;margin-bottom:4px;color:var(--ink);font-size:14px}}
.evidence-hold-actions{{display:flex;gap:12px;flex-wrap:wrap;margin-top:28px}}
@media(max-width:680px){{
  .evidence-hold-meta,.evidence-hold-list{{grid-template-columns:1fr}}
}}
</style>
<main class="evidence-hold">
  <h1>成熟度结论暂不发布</h1>
  <p class="evidence-hold-lead">原报告把构建规模、方法估算与行业判断混在一起，部分数字缺少样本、基线、时间窗和来源。复核完成前，本页仅保留构建元数据。</p>
  {maturity_evidence}

  <section class="evidence-hold-meta" aria-label="构建元数据">
    <div><strong>{skill_count}</strong><span>Skill 页面</span></div>
    <div><strong>{domain_count}</strong><span>技术与业务领域</span></div>
    <div><strong>{edge_count:,}</strong><span>已验证关联关系</span></div>
  </section>

  <section class="evidence-hold-section" aria-labelledby="release-gate-title">
    <h2 id="release-gate-title">恢复发布前的核验标准</h2>
    <ul class="evidence-hold-list">
      <li><strong>恢复可重现构建</strong>全部内容源可读取，完整构建退出 0，构建报告记录输入摘要和生成时间。</li>
      <li><strong>区分声明类型</strong>每条结论标注为事实、推断、假设或示例，并绑定来源和适用边界。</li>
      <li><strong>复核商业数字</strong>ROI、比例和时效必须附样本、基线、时间窗、计算方法和复核人。</li>
      <li><strong>完成独立复核</strong>内容、业务、数据与合规负责人确认后，再恢复成熟度结论和行动建议。</li>
    </ul>
  </section>

  <div class="evidence-hold-actions">
    <a class="btn-primary" href="diagnostic.html">进入业务诊断中心</a>
    <a class="btn-secondary" href="pricing.html">查看企业试点范围</a>
  </div>
</main>
""",
        active_nav="maturity",
    )

