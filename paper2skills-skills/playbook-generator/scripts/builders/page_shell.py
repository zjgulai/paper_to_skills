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
    ENTERPRISE_EMAIL,
    GA4_MEASUREMENT_ID,
    KNOWN_SKILL_IDS,
    PlaybookSkill,
    SKILL_HANDBOOK_MAP,
    SITE_DOMAIN,
    SITE_URL,
    capability_is_actionable,
    load_capability_truth,
)
from builders.evidence_audit import _contains_commercial_metric, render_evidence_statement
from builders.skill_parser import display_title, slugify
from builders.biz_axis_builder import render_skill_axis_strip

def render_auth_widget(suffix: str = "") -> str:
    """Render no login route unless the shared truth explicitly enables it."""
    if not capability_is_actionable("feishu_login"):
        return (
            f'<div id="p2s-auth-widget{suffix}" class="p2s-auth-boundary" '
            'style="margin-left:8px;display:flex;align-items:center;gap:6px;color:var(--muted,#6E5A5E);font-size:12px;white-space:nowrap" '
            'title="Portal 身份尚未映射到产品角色">'
            '<span>访客模式</span></div>'
        )
    return (
        f'<div id="p2s-auth-widget{suffix}" style="margin-left:8px;display:flex;align-items:center;gap:8px">'
        f'<span id="p2s-user-avatar{suffix}" style="width:22px;height:22px;border-radius:6px;display:none;align-items:center;justify-content:center;background:var(--ink);color:#fff;font-size:12px;font-weight:700;flex:0 0 auto"></span>'
        f'<span id="p2s-user-name{suffix}" style="font-size:12px;color:var(--muted);display:none;white-space:nowrap"></span>'
        f'<a id="p2s-login-btn{suffix}" href="/auth/login" style="font-size:12px;padding:5px 10px;background:var(--accent);color:#fff;border-radius:6px;text-decoration:none;white-space:nowrap">飞书登录</a>'
        '</div>'
    )


def render_auth_bootstrap(suffix: str = "") -> str:
    """Ship no auth request code while login is unavailable."""
    if not capability_is_actionable("feishu_login"):
        return ""
    return f"""
  fetch('/auth/me', {{credentials: 'include', cache: 'no-store'}}).then(function(r){{ return r.json(); }}).then(function(u){{
    if (u && u.name) {{
      var nameNode = document.getElementById('p2s-user-name{suffix}');
      var avatarNode = document.getElementById('p2s-user-avatar{suffix}');
      var loginNode = document.getElementById('p2s-login-btn{suffix}');
      if (nameNode) {{ nameNode.textContent = u.name; nameNode.style.display = 'inline'; }}
      if (avatarNode) {{ avatarNode.textContent = String(u.name).slice(0, 1); avatarNode.style.display = 'inline-flex'; avatarNode.title = u.name; }}
      if (loginNode) {{ loginNode.textContent = '退出'; loginNode.href = '#'; loginNode.onclick = function(){{ fetch('/auth/logout', {{method: 'POST', credentials: 'include'}}).then(function(){{ location.reload(); }}); return false; }}; }}
    }}
  }}).catch(function(){{}});
"""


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


def privacy_consent_bootstrap(nav: str = "") -> str:
    """Load optional analytics only after explicit consent."""
    privacy_url = f"{nav}privacy.html"
    return f"""
  <style>
  .p2s-consent{{position:fixed;z-index:10000;right:20px;bottom:20px;max-width:480px;padding:14px 18px;background:var(--panel,#FFFFFF);color:var(--ink,#23191B);border:1px solid var(--line-strong,#D5BDBB);border-radius:10px;box-shadow:0 12px 32px rgba(35,25,27,.10);display:none;align-items:center;gap:14px;font-size:12.5px;line-height:1.55}}
  .p2s-consent.is-visible{{display:flex}}
  body.p2s-consent-visible{{padding-bottom:var(--p2s-consent-reserve,0px);scroll-padding-bottom:var(--p2s-consent-reserve,0px)}}
  .p2s-consent p{{margin:0;flex:1;color:var(--ink-2,#4A3A3D)}}
  .p2s-consent a{{color:var(--accent-dark,#863445);font-weight:600;text-underline-offset:3px}}
  .p2s-consent-actions{{display:flex;gap:8px;flex-wrap:wrap;flex-shrink:0}}
  .p2s-consent button{{min-height:34px;padding:6px 12px;border-radius:6px;border:1px solid var(--line-strong,#D5BDBB);background:var(--panel-2,#F7EFEF);color:var(--ink,#23191B);font:inherit;font-size:12.5px;font-weight:600;cursor:pointer}}
  .p2s-consent button[data-consent='granted']{{background:var(--accent,#A8485B);border-color:var(--accent,#A8485B);color:#FFFFFF}}
  @media(max-width:640px){{.p2s-consent{{left:16px;right:16px;align-items:stretch;flex-direction:column}}.p2s-consent-actions button{{flex:1}}}}
  </style>
  <script>
  (function(){{
    const consentKey='p2s_analytics_consent';
    const consentBodyClass='p2s-consent-visible';
    const consentReserveProperty='--p2s-consent-reserve';
    const consentGap=16;
    let consentResizeObserver=null;
    let consentMeasureFrame=0;
    let consentLifecycleListenersInstalled=false;
    let consentVisualViewport=null;
    window.dataLayer=window.dataLayer||[];
    window.__p2sAnalyticsEnabled=false;
    window.gtag=window.gtag||function(){{
      if(window.__p2sAnalyticsEnabled) window.dataLayer.push(arguments);
    }};
    function enableAnalytics(){{
      if(window.__p2sAnalyticsEnabled) return;
      window.__p2sAnalyticsEnabled=true;
      const script=document.createElement('script');
      script.async=true;
      script.src='https://www.googletagmanager.com/gtag/js?id={GA4_MEASUREMENT_ID}';
      document.head.appendChild(script);
      window.dataLayer.push(['js',new Date()]);
      window.dataLayer.push(['config','{GA4_MEASUREMENT_ID}',{{anonymize_ip:true,allow_google_signals:false,allow_ad_personalization_signals:false}}]);
    }}
    function getVisibleConsentBanner(){{
      const banner=document.getElementById('p2s-consent');
      return banner&&banner.classList.contains('is-visible')?banner:null;
    }}
    function updateConsentReserve(){{
      const banner=getVisibleConsentBanner();
      if(!banner||!document.body) return;
      if(consentMeasureFrame) cancelAnimationFrame(consentMeasureFrame);
      consentMeasureFrame=requestAnimationFrame(function(){{
        consentMeasureFrame=0;
        if(!banner.isConnected||!banner.classList.contains('is-visible')) return;
        const rect=banner.getBoundingClientRect();
        const bottomOffset=Math.max(0,window.innerHeight-rect.bottom);
        const reserve=Math.ceil(rect.height+bottomOffset+consentGap);
        if(Number.isFinite(reserve)&&reserve>0){{
          document.body.style.setProperty(consentReserveProperty,reserve+'px');
        }}
      }});
    }}
    function installConsentLifecycleListeners(){{
      if(consentLifecycleListenersInstalled) return;
      window.addEventListener('resize',updateConsentReserve,{{passive:true}});
      window.addEventListener('orientationchange',updateConsentReserve);
      consentVisualViewport=window.visualViewport||null;
      if(consentVisualViewport) consentVisualViewport.addEventListener('resize',updateConsentReserve,{{passive:true}});
      document.addEventListener('focusin',keepFocusedContentVisible);
      consentLifecycleListenersInstalled=true;
    }}
    function removeConsentLifecycleListeners(){{
      if(!consentLifecycleListenersInstalled) return;
      window.removeEventListener('resize',updateConsentReserve);
      window.removeEventListener('orientationchange',updateConsentReserve);
      if(consentVisualViewport) consentVisualViewport.removeEventListener('resize',updateConsentReserve);
      document.removeEventListener('focusin',keepFocusedContentVisible);
      consentVisualViewport=null;
      consentLifecycleListenersInstalled=false;
    }}
    function showConsent(banner){{
      document.body.classList.add(consentBodyClass);
      installConsentLifecycleListeners();
      if(typeof ResizeObserver==='function'){{
        consentResizeObserver=new ResizeObserver(updateConsentReserve);
        consentResizeObserver.observe(banner);
      }}
      updateConsentReserve();
    }}
    function hideConsent(){{
      removeConsentLifecycleListeners();
      if(consentResizeObserver){{
        consentResizeObserver.disconnect();
        consentResizeObserver=null;
      }}
      if(consentMeasureFrame){{
        cancelAnimationFrame(consentMeasureFrame);
        consentMeasureFrame=0;
      }}
      if(document.body){{
        document.body.classList.remove(consentBodyClass);
        document.body.style.removeProperty(consentReserveProperty);
      }}
    }}
    function keepFocusedContentVisible(event){{
      const banner=getVisibleConsentBanner();
      const target=event.target;
      if(!banner||!(target instanceof Element)||banner.contains(target)) return;
      requestAnimationFrame(function(){{
        const currentBanner=getVisibleConsentBanner();
        if(!currentBanner||!target.isConnected) return;
        const targetRect=target.getBoundingClientRect();
        const bannerRect=currentBanner.getBoundingClientRect();
        const overlap=targetRect.bottom-(bannerRect.top-consentGap);
        if(overlap>0&&targetRect.top<bannerRect.bottom){{
          window.scrollBy({{top:Math.ceil(overlap),left:0,behavior:'auto'}});
        }}
      }});
    }}
    function setConsent(value){{
      localStorage.setItem(consentKey,value);
      const banner=document.getElementById('p2s-consent');
      if(banner) banner.classList.remove('is-visible');
      hideConsent();
      if(value==='granted') enableAnalytics();
    }}
    window.p2sSetAnalyticsConsent=setConsent;
    const saved=localStorage.getItem(consentKey);
    if(saved==='granted') enableAnalytics();
    document.addEventListener('DOMContentLoaded',function(){{
      if(saved) return;
      const banner=document.createElement('aside');
      banner.id='p2s-consent';
      banner.className='p2s-consent is-visible';
      banner.setAttribute('role','region');
      banner.setAttribute('aria-label','分析 Cookie 选择');
      banner.innerHTML='<p>本站仅在你明确允许后加载 Google Analytics。拒绝不影响核心功能。<a href="{privacy_url}">查看隐私与数据说明</a></p><div class="p2s-consent-actions"><button type="button" data-consent="denied">仅必要功能</button><button type="button" data-consent="granted">允许匿名分析</button></div>';
      banner.addEventListener('click',function(event){{
        const button=event.target.closest('button[data-consent]');
        if(button) setConsent(button.dataset.consent);
      }});
      document.body.appendChild(banner);
      showConsent(banner);
    }});
  }})();
  </script>"""


def html_page(title: str, body: str, nav: str = "", active_nav: str = "") -> str:
    def sidebar_link(href: str, label: str, key: str = "", icon: str = "") -> str:
        active = ' aria-current="page" class="active"' if key and key == active_nav else ""
        icon_html = f'<span class="sbl-icon">{icon}</span>' if icon else ""
        return f'<a href="{nav}{href}"{active}>{icon_html}<span class="sbl-text">{label}</span></a>'

    def sidebar_section(label: str, links: str) -> str:
        return f'<div class="sb-section"><p class="sb-label">{label}</p><div class="sb-links">{links}</div></div>'

    privacy_bootstrap = privacy_consent_bootstrap(nav)
    chart_snippet = '<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.umd.min.js"></script>' if "new Chart(" in body else ""
    auth_widget = render_auth_widget()
    auth_bootstrap = render_auth_bootstrap()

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
  <link rel="stylesheet" href="{nav}assets/style.css">{privacy_bootstrap}
  {chart_snippet}
</head>
<body>
  <header class="topbar">
    <button class="hamburger" id="hamburger" aria-label="菜单" aria-expanded="false">
      <span></span><span></span><span></span>
    </button>
    <a class="brand" href="{nav}index.html">
      <span class="brand-icon">P</span>
      <span class="brand-name">paper2skills<span class="brand-tag">Playbook</span></span>
    </a>
    <div class="topbar-right">
      <input id="global-search" placeholder="搜索技能 / 场景…" autocomplete="off" role="search" aria-label="搜索">
      <a href="{nav}diagnostic.html" class="topbar-cta{' active' if active_nav == 'diagnostic' else ''}">开始业务诊断</a>
      {auth_widget}
    </div>
  </header>
  <div id="search-results" class="search-results hidden" role="listbox"></div>
  <div class="mobile-nav-overlay" id="mobile-overlay"></div>
  <main class="layout">
    <aside class="sidebar" id="sidebar">
       <div class="sb-top">
         {sidebar_section('决策与诊断',
           sidebar_link('index.html', '首页诊断台', 'index', '') +
           sidebar_link('diagnostic.html', '业务诊断中心', 'diagnostic', '') +
           sidebar_link('chat.html', '知识库检索路由', 'chat', '')
         )}
         {sidebar_section('场景与方案',
           sidebar_link('playbooks/index.html', '场景执行手册', 'playbooks', '') +
           sidebar_link('solutions/index.html', '系统架构方案', 'solutions', '') +
           sidebar_link('agents.html', '智能体目录', 'agents', '') +
           sidebar_link('agent-report.html', '分析报告台', 'agent-report', '')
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
      <div class="sb-bottom">
        <a href="{nav}pricing.html" class="sb-upgrade-card">
          <span class="sb-upgrade-label">企业真实数据试点</span>
          <span class="sb-upgrade-title">书面确认范围与复核边界</span>
          <span class="sb-upgrade-sub">查看准入流程与交付规格</span>
        </a>
        <a href="{nav}settings.html" class="sb-settings-link{' active' if active_nav == 'settings' else ''}">
          <span class="sb-settings-icon"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><line x1="4" y1="21" x2="4" y2="14"/><line x1="4" y1="10" x2="4" y2="3"/><line x1="12" y1="21" x2="12" y2="12"/><line x1="12" y1="8" x2="12" y2="3"/><line x1="20" y1="21" x2="20" y2="16"/><line x1="20" y1="12" x2="20" y2="3"/></svg></span>
          <span>数据接入设置</span>
        </a>
        <a href="{nav}capabilities.html" class="sb-settings-link{' active' if active_nav == 'capabilities' else ''}">
          <span class="sb-settings-icon"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="9 11 12 14 22 4"/><path d="M21 12v7a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h11"/></svg></span>
          <span>能力与角色矩阵</span>
        </a>
        <a href="{nav}privacy.html" class="sb-settings-link{' active' if active_nav == 'privacy' else ''}">
          <span class="sb-settings-icon"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/></svg></span>
          <span>隐私与数据说明</span>
        </a>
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

  {auth_bootstrap}

  window.pbShareFeishu = function() {{ return false; }};
  </script>
</body>
</html>"""


def marketing_page(title: str, body: str, nav: str = "") -> str:
    """Render the conversion-focused homepage without the internal app sidebar."""
    privacy_bootstrap = privacy_consent_bootstrap(nav)

    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <meta name="description" content="paper2skills 为母婴跨境团队提供证据可追溯、边界可复核的 AI 业务诊断。">
  <title>{html.escape(title)} · paper2skills</title>
  <link rel="stylesheet" href="{nav}assets/style.css">{privacy_bootstrap}
</head>
<body class="commercial-home" data-commercial-landing="diagnostic-v1">
  <a class="commercial-skip-link" href="#commercial-main">跳到主要内容</a>
  <header class="commercial-nav" aria-label="主导航">
    <a class="commercial-brand" href="{nav}index.html" aria-label="paper2skills 首页">
      <span class="commercial-brand-mark" aria-hidden="true">P</span>
      <span class="commercial-brand-copy">paper2skills<small>PLAYBOOK</small></span>
    </a>
    <nav class="commercial-nav-links" id="commercial-nav-links" aria-label="产品导航">
      <a href="{nav}diagnostic.html" aria-current="page">业务诊断中心</a>
      <a href="{nav}playbooks/index.html">场景执行手册</a>
      <a href="{nav}agents.html">智能体目录</a>
      <a href="{nav}graph/overview.html">技能关系图谱</a>
      <a href="{nav}pricing.html">接入方案</a>
    </nav>
    <div class="commercial-nav-actions">
      <a class="commercial-login" href="#diagnosis-form">开始诊断</a>
      <a class="commercial-enterprise" href="mailto:{ENTERPRISE_EMAIL}?subject=申请企业诊断试点-paper2skills">
        申请诊断试点 <i class="ph-bold ph-arrow-right" aria-hidden="true"></i>
      </a>
      <button class="commercial-menu-button" id="commercial-menu-button" type="button" aria-label="打开导航" aria-expanded="false" aria-controls="commercial-nav-links">
        <i class="ph ph-list" aria-hidden="true"></i>
      </button>
    </div>
  </header>
  <main id="commercial-main">{body}</main>
  <footer style="padding:24px 48px;border-top:1px solid var(--line,#E8D8D6);background:var(--bg-warm,#F4ECE9);display:flex;justify-content:space-between;gap:16px;flex-wrap:wrap;font-size:12.5px;color:var(--muted,#6E5A5E)">
    <span>paper2skills · 母婴跨境电商证据型决策系统</span>
    <span><a href="{nav}capabilities.html" style="color:var(--ink-2,#4A3A3D)">能力与角色矩阵</a> · <a href="{nav}privacy.html" style="color:var(--ink-2,#4A3A3D)">隐私与数据说明</a> · <a href="mailto:{ENTERPRISE_EMAIL}?subject=paper2skills数据权利请求" style="color:var(--ink-2,#4A3A3D)">数据权利请求</a></span>
  </footer>
  <script>
  (function(){{
    const menuButton = document.getElementById('commercial-menu-button');
    const navLinks = document.getElementById('commercial-nav-links');
    if (!menuButton || !navLinks) return;
    function setMenu(open){{
      menuButton.setAttribute('aria-expanded', String(open));
      menuButton.setAttribute('aria-label', open ? '关闭导航' : '打开导航');
      menuButton.innerHTML = '<i class="ph ph-' + (open ? 'x' : 'list') + '" aria-hidden="true"></i>';
      navLinks.classList.toggle('is-open', open);
    }}
    menuButton.addEventListener('click', function(){{
      setMenu(menuButton.getAttribute('aria-expanded') !== 'true');
    }});
    navLinks.addEventListener('click', function(event){{
      if (event.target.closest('a')) setMenu(false);
    }});
    document.addEventListener('keydown', function(event){{
      if (event.key === 'Escape' && menuButton.getAttribute('aria-expanded') === 'true') {{
        setMenu(false);
        menuButton.focus();
      }}
    }});
  }})();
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
  <div class="sc-id" style="font-size:11px;color:var(--muted,#8a7f82);font-family:ui-monospace,SFMono-Regular,Menlo,monospace;margin:2px 0 0;letter-spacing:.01em;word-break:break-all">{html.escape(skill.skill_id)}</div>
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
    badge_color = "#266346" if total >= 85 else ("#945016" if total >= 75 else ("#A8323E" if total < 65 else "#7A544B"))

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

    return f"""<div class="skill-radar-panel" style="margin:12px 0;padding:16px;background:var(--panel-2);border:1px solid var(--line);border-radius:10px">
  <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:10px">
    <span style="font-size:13px;font-weight:600;color:var(--ink)">Skill 质量评估</span>
    <span style="font-size:12px;font-weight:600;padding:2px 10px;border-radius:4px;background:{badge_color};color:#FFFFFF">{quality} · {total:.0f}分</span>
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
    var colors=pcts.map(function(p){{return p<50?'rgba(168,50,62,0.8)':p<70?'rgba(148,80,22,0.8)':'rgba(38,99,70,0.8)';}});
    new Chart(c,{{
      type:'radar',
      data:{{
        labels:labels,
        datasets:[{{
          label:'得分率%',
          data:pcts,
          backgroundColor:'rgba(168,72,91,0.14)',
          borderColor:'rgba(168,72,91,0.8)',
          borderWidth:1.5,
          pointBackgroundColor:colors,
          pointRadius:3.5,
          pointHoverRadius:5
        }}]
      }},
      options:{{
        scales:{{r:{{min:0,max:100,ticks:{{display:false,stepSize:25}},grid:{{color:'rgba(35,25,27,0.08)'}},pointLabels:{{font:{{size:11}},color:'#4A3A3D'}}}}}},
        plugins:{{
          legend:{{display:false}},
          tooltip:{{callbacks:{{label:function(ctx){{
            var i=ctx.dataIndex;
            return scores[i]+'/'+maxes[i]+'分 ('+pcts[i]+'%)';
          }}}}}}
        }},
        responsive:false,
        animation:{{duration:400}}
      }}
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
            f"background:var(--accent);color:#FFFFFF;"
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
                f"background:var(--green-bg);border:1px solid rgba(38,99,70,.2);border-radius:10px'>"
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
    <p class="muted">论文链接用于核验方法来源，不自动证明本页商业结果。</p>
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
    if(typeof gtag!=='undefined')gtag('event','skill_code_copy',{{skill_id:'{html.escape(skill.skill_id)}',skill_domain:'{html.escape(skill.domain_dir)}'}});
    setTimeout(function() {{
      btn.textContent = '复制';
      btn.classList.remove('copied');
    }}, 2000);
  }}).catch(function() {{
    btn.textContent = '复制失败';
    setTimeout(function() {{ btn.textContent = '复制'; }}, 1500);
  }});
}}
if(typeof gtag!=='undefined')gtag('event','skill_view',{{skill_id:'{html.escape(skill.skill_id)}',skill_domain:'{html.escape(skill.domain_dir)}',skill_difficulty:'{html.escape(skill.difficulty or "")}'}});
// Conversion: Skill 深度阅读（停留 >30s）
setTimeout(function(){{if(typeof gtag!=='undefined')gtag('event','skill_deep_read',{{skill_id:'{html.escape(skill.skill_id)}',skill_domain:'{html.escape(skill.domain_dir)}'}});}},30000);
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


def render_paper_sources(items: list[str]) -> str:
    """Render paper references with authoritative arXiv links when an ID exists."""
    if not items:
        return "<p class='muted'>未自动抽取；请查看原始 Skill 卡片。</p>"
    rendered = []
    for item in items:
        safe_item = html.escape(item)
        match = re.search(r"(?<!\d)(\d{4}\.\d{4,5}(?:v\d+)?)(?!\d)", item)
        if match:
            paper_id = match.group(1)
            safe_id = html.escape(paper_id)
            link = (
                f"<a href='https://arxiv.org/abs/{safe_id}' "
                f"target='_blank' rel='noopener noreferrer'>{safe_id}</a>"
            )
            safe_item = safe_item.replace(safe_id, link, 1)
        rendered.append(f"<li>{_md_inline(safe_item)}</li>")
    return "<ul>" + "".join(rendered) + "</ul>"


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

