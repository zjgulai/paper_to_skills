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

GA4_MEASUREMENT_ID = "G-N9HJR3G0MR"
# ③ 代码区显示上限。历史上是 60 行：徽章把「显示行数」当「代码总行数」写，
# 复制出去是片段却标称可运行。2026-10-02 用户裁定改为**无上限**（0 = 不截断），
# 徽章只写真实总行数，不再出现「已截断」与「复制不等于完整代码」。
CODE_PREVIEW_MAX_LINES = 0
# Webhook secrets must never be embedded in static HTML. Explicit Feishu actions
# go through same-origin server routes where credentials remain server-side.
FEISHU_WEBHOOK_URL = ""
# 站点域名与企业联系邮箱的单一来源。设 P2S_SITE_DOMAIN / P2S_SITE_URL / P2S_ENTERPRISE_EMAIL
# 即一次替换全站入口，默认指向生产工作台域名 skill.sagegogo.com。
SITE_DOMAIN = os.environ.get("P2S_SITE_DOMAIN", "") or "skill.sagegogo.com"
SITE_URL = (os.environ.get("P2S_SITE_URL", "") or f"https://{SITE_DOMAIN}").rstrip("/")
ENTERPRISE_EMAIL = os.environ.get("P2S_ENTERPRISE_EMAIL", "") or f"skills@{SITE_DOMAIN}"
CAPABILITY_TRUTH_PATH = BASE_DIR / "paper2skills-services" / "capabilities.json"


def resolve_build_time(source_date_epoch: str | None = None) -> datetime:
    """Resolve one second-precision build time for every generated artifact.

    When ``SOURCE_DATE_EPOCH`` is supplied explicitly or through the standard
    environment variable, interpret it in UTC and return a naive UTC datetime
    so existing timestamp serialization remains backward compatible.
    """
    raw_epoch = (
        source_date_epoch
        if source_date_epoch is not None
        else os.environ.get("SOURCE_DATE_EPOCH")
    )
    if raw_epoch is None:
        return datetime.now().replace(microsecond=0)

    normalized_epoch = raw_epoch.strip()
    if not re.fullmatch(r"\d+", normalized_epoch):
        raise ValueError("SOURCE_DATE_EPOCH must be a non-negative integer")

    try:
        instant = datetime.fromtimestamp(int(normalized_epoch), tz=timezone.utc)
    except (OverflowError, OSError, ValueError) as exc:
        raise ValueError("SOURCE_DATE_EPOCH is outside the supported range") from exc
    return instant.replace(tzinfo=None, microsecond=0)


def build_search_keywords(tags: list[str], problem_solved: str) -> list[str]:
    """Return a stable, bounded keyword list for a Skill search record."""
    tag_terms = {term.lower() for tag in tags for term in tag.split()}
    problem_terms = {
        term
        for term in re.sub(r"[^\u4e00-\u9fa5a-z0-9]", " ", problem_solved.lower()).split()
        if len(term) > 1
    }
    return sorted(tag_terms | problem_terms)[:30]


def build_provenance(generator_source: Path, repository_root: Path) -> dict[str, Any]:
    """Collect reproducible build provenance without publishing local paths."""
    unavailable = {
        "vcs_state": "unavailable",
        "commit": None,
        "branch": None,
        "dirty": None,
    }
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=repository_root, text=True,
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True,
        ).stdout.strip()
        branch = subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=repository_root, text=True,
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain"], cwd=repository_root, text=True,
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        vcs = unavailable
    else:
        vcs = {
            "vcs_state": "git",
            "commit": commit,
            "branch": branch,
            "dirty": bool(dirty),
        }
    return {
        **vcs,
        "generator_sha256": hashlib.sha256(generator_source.read_bytes()).hexdigest(),
    }


def load_capability_truth() -> dict[str, Any]:
    """Load the single capability truth shared with the FastAPI service."""
    data = json.loads(CAPABILITY_TRUTH_PATH.read_text(encoding="utf-8"))
    if not isinstance(data.get("roles"), dict) or not isinstance(data.get("capabilities"), dict):
        raise ValueError("invalid capability truth source")
    return data


def capability_is_actionable(capability_id: str) -> bool:
    item = load_capability_truth()["capabilities"].get(capability_id, {})
    return item.get("status") == "available" and bool(item.get("allowed_roles"))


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


# ---------------------------------------------------------------------------
# Section name normalizer: strips leading circled-number (①②③…) and Chinese
# ordinal prefixes (一、二、三…) so fuzzy matching always works.
# ---------------------------------------------------------------------------
_ORDINAL_PREFIX = re.compile(
    r"^[①②③④⑤⑥⑦⑧⑨⑩\u2460-\u2473]"   # ①–⑳  circled digits
    r"|^[一二三四五六七八九十]+[\.、]\s*"   # 一、二、…
    r"|^\d+[\.、]\s*"                      # 1. 2、…
)

def _norm_title(raw: str) -> str:
    """Normalise a section title: strip ordinal prefix, lowercase."""
    return _ORDINAL_PREFIX.sub("", raw).strip().lower()


# Section key → list of normalised name fragments to match against.
# All entries are already lower-case; matching is substring.
SECTION_KEYS: dict[str, list[str]] = {
    "algorithm": ["算法原理", "核心算法", "算法逻辑", "核心思想"],
    "scenario":  ["母婴出海应用案例", "应用案例", "业务应用", "业务场景", "应用场景",
                  "吸奶器出海应用案例"],
    "code":      ["代码模板", "完整可运行"],
    "guide":     ["使用指南"],
    "value":     ["商业价值", "业务价值", "量化 roi", "量化roi"],
    "relations": ["skill relations", "技能关联", "技能关系", "4. 技能关系", "四、技能关联"],
}

TOPIC_RULES = {
    "广告与投放": ["广告", "roas", "attribution", "tiktok", "keyword", "creative", "marketing", "mmm"],
    "供应链与补货": ["供应链", "库存", "补货", "forecast", "demand", "logistics", "fulfillment", "lead-time"],
    "客服与VOC": ["客服", "review", "voc", "absa", "sentiment", "translation", "customer"],
    "推荐与搜索": ["recommend", "推荐", "search", "retrieval", "ranking", "rerank", "embedding"],
    "知识图谱与RAG": ["rag", "graphrag", "knowledge graph", "知识图谱", "kg", "chunk", "hyde", "raptor", "ontology"],
    "数据采集与治理": ["data collection", "数据采集", "crawl", "quality", "provenance", "dedup", "signal"],
    "MAS与智能体工程": ["mas", "agent", "mcp", "orchestr", "tool", "memory", "trust"],
    "定价与利润": ["pricing", "price", "价格", "elasticity", "margin"],
    "风控与合规": ["fraud", "risk", "compliance", "合规", "风控", "fake"],
    "视觉内容生成": ["video", "visual", "image", "avatar", "ai视频", "multimodal", "mas video", "video commerce", "视频电商", "短视频带货", "视频标签化"],
    "实验与因果推断": ["causal", "因果", "uplift", "did", "diff-in-diff", "instrumental", "iv", "experiment", "a/b", "bandit", "counterfactual", "treatment", "rct"],
    "用户增长与留存": ["churn", "ltv", "retention", "rfm", "lifecycle", "cohort", "复购", "流失", "留存", "用户增长", "lapse", "reactivation", "clv"],
    "营销分析与预算": ["mmm", "budget allocation", "promo", "promotion", "saturation", "cannibalization", "media mix", "incrementality", "营销归因", "预算分配", "投资回报"],
    "跨境物流与履约": ["logistics", "fulfillment", "cross-border", "物流", "头程", "fba", "海外仓", "last-mile", "routing", "freight", "clearance", "履约"],
    "合规与关税决策": ["compliance", "tariff", "关税", "duty", "regulation", "gdpr", "ccpa", "合规", "legal", "policy", "prohibited", "cbam", "ipr"],
    "运营财务与P&L": ["p&l", "cogs", "财务", "成本", "profit", "cash-flow", "fba cost", "fee", "margin analysis", "财务建模", "roi", "irr", "payback"],
    "标签工程与决策触发": ["tag engineering", "label", "标签", "trigger", "ontology", "决策触发", "feature store", "entity resolution", "tagging", "taxonomy", "sku tag"],
    "搜索流量与SEO": ["seo", "a9", "organic", "搜索", "流量", "keyword ranking", "search visibility", "ppc synergy", "search traffic", "amazon seo", "索引"],
    "时序预测": ["time series", "时序", "forecasting", "预测", "arima", "prophet", "tft", "lstm", "seasonal", "trend", "decomposition", "temporal"],
    "LLM数据分析": ["llm", "nl2sql", "data agent", "text-to-sql", "自然语言", "language model", "gpt", "deepseek", "rag pipeline", "prompt", "in-context"],
    "ML基础与可解释性": ["shap", "lime", "explainab", "可解释", "feature importance", "feature engineering", "feature selection", "in-context learning", "icl", "tabpfn", "continual learning", "ewc", "rlhf", "reward model", "continual", "持续学习", "少样本", "few-shot", "xgboost", "lightgbm", "calibration", "overfitting"],
    "AI伦理与治理": ["ethics", "bias", "fairness", "伦理", "aigc", "hallucination", "safety", "alignment", "privacy", "responsi", "xai", "explainability", "regulatory compliance", "eu ai act", "gdpr compliance", "responsible ai", "red team", "transparency", "accountability"],
    "供应商管理与博弈": ["supplier", "vendor", "sourcing", "procurement", "supplier evaluation", "supplier risk", "negotiation", "qualification", "supplier performance", "supply base", "采购"],
    "KPI运营指标体系": ["kpi", "otif", "otd", "fill-rate", "fill rate", "oos", "sell-through", "days inventory", "scorecard", "dashboard", "benchmark", "metric", "运营指标", "履约率"],
    "逆向物流与退货": ["return", "reverse logistics", "refund", "chargeback", "退货", "退款", "disposition", "returnformer", "return fraud", "reverse", "退换"],
    "直播与TikTok商业化": ["live commerce", "tiktok shop", "直播", "短视频", "kol", "creator", "virtual anchor", "ugc", "short video", "livestream", "tiktok-shop", "live stream"],
    "仓储运营效率": ["warehouse", "wms", "slotting", "bin packing", "picking", "inbound", "outbound", "warehouse cost", "仓储", "库位", "理货", "入库"],
    "AI搜索与GEO": ["geo", "generative engine", "ai search", "zero-click", "answer engine", "llm search", "perplexity", "chatgpt search", "ai overview", "search generative", "featured snippet"],
    "现金流与供应链融资": ["cash conversion", "working capital", "inventory financing", "lending", "credit risk", "payable", "receivable", "cash cycle", "现金流", "融资", "账期", "供应链金融"],
    "竞品情报自动化": ["competitor keyword", "competitive intelligence", "competitor price", "market share", "competitive response", "competitor monitor", "竞品", "竞争对手", "情报", "share of voice"],
    "多渠道协同增长": ["omnichannel", "multi-channel", "cross-platform", "channel synergy", "walmart", "temu", "shopee", "lazada", "多渠道", "全渠道", "跨平台", "渠道协同"],
    "ESG与绿色供应链": ["esg", "carbon", "sustainability", "green supply", "epr", "cbam", "carbon footprint", "climate", "resp", "cold chain", "冷链", "碳排放", "carbon emission", "green logistics", "drone delivery", "uav", "carrier selection", "onsible sourcing", "碳足迹", "绿色", "可持续"],
}



# ── 全局：Playbook卡片配置 ──
PB_CARD_CONFIG = {
    # 广告/内容类
    "pb-tiktok-shop":          {"color": "#7c3aed", "pattern": "wave",    "num": "01"},
    "pb-content-factory":      {"color": "#be185d", "pattern": "wave",    "num": "07"},
    "pb-attribution-unification":{"color": "#dc2626","pattern": "dots",   "num": "15"},
    "pb-search-traffic-growth":{"color": "#0369a1", "pattern": "wave",    "num": "24"},
    "pb-asin-traffic-diagnosis":{"color": "#0891b2", "pattern": "dots",   "num": "31"},
    "pb-video-ecommerce":      {"color": "#6d28d9", "pattern": "wave",    "num": "34"},

    # 供应链/库存类
    "pb-inventory-festival":   {"color": "#15803d", "pattern": "hex",     "num": "02"},
    "pb-fba-operations":       {"color": "#047857", "pattern": "hex",     "num": "14"},
    "pb-supply-chain-pl":      {"color": "#065f46", "pattern": "hex",     "num": "17"},
    "pb-supply-chain-tagging-ontology":{"color":"#0f766e","pattern":"hex","num": "19"},
    "pb-supply-chain-intelligence":{"color":"#15803d","pattern":"circuit","num": "20"},
    "pb-supply-chain-decision-bridge":{"color":"#14532d","pattern":"circuit","num":"28"},
    "pb-cross-border-logistics":{"color": "#0369a1", "pattern": "hex",    "num": "26"},

    # 定价/财务类
    "pb-pricing-engine":       {"color": "#b45309", "pattern": "grid",    "num": "08"},
    "pb-game-theory-pricing":  {"color": "#92400e", "pattern": "grid",    "num": "21"},
    "pb-behavioral-pricing":   {"color": "#c2410c", "pattern": "dots",    "num": "22"},
    "pb-fx-tariff-hedging":    {"color": "#065f46", "pattern": "circuit", "num": "30"},

    # 用户/增长类
    "pb-new-product-launch":   {"color": "#059669", "pattern": "grid",    "num": "03"},
    "pb-user-growth":          {"color": "#0891b2", "pattern": "dots",    "num": "04"},
    "pb-ltv-retention":        {"color": "#1d4ed8", "pattern": "dots",    "num": "16"},
    "pb-dtc-growth":           {"color": "#be185d", "pattern": "grid",    "num": "18"},
    "pb-d2c-brand-building":   {"color": "#7c3aed", "pattern": "dots",    "num": "33"},

    # 数据/AI类
    "pb-data-foundation":      {"color": "#1e40af", "pattern": "circuit", "num": "05"},
    "pb-agent-replace":        {"color": "#1d4ed8", "pattern": "circuit", "num": "06"},
    "pb-agent-ops-automation": {"color": "#6d28d9", "pattern": "circuit", "num": "25"},
    "pb-cross-domain-algorithm-innovation":{"color":"#7c3aed","pattern":"circuit","num":"23"},
    "pb-mas-ai-agent-ops":     {"color": "#1d4ed8", "pattern": "circuit", "num": "36"},
    "pb-causal-intelligence":  {"color": "#7c3aed", "pattern": "grid",    "num": "35"},
    "pb-tag-data-intelligence":{"color": "#6d28d9", "pattern": "circuit", "num": "37"},

    # 合规/风控类
    "pb-risk-defense":         {"color": "#dc2626", "pattern": "circuit", "num": "09"},
    "pb-tariff-response":      {"color": "#b91c1c", "pattern": "dots",    "num": "10"},
    "pb-compliance":           {"color": "#92400e", "pattern": "grid",    "num": "11"},
    "pb-cpsc-efiling-emergency":{"color": "#dc2626","pattern": "circuit", "num": "27"},
    "pb-multi-account-risk-defense":{"color":"#b91c1c","pattern":"circuit","num":"32"},

    # 运营/VOC类
    "pb-voc-product-loop":     {"color": "#0f766e", "pattern": "dots",    "num": "12"},
    "pb-customer-service-agent":{"color":"#0891b2", "pattern": "wave",    "num": "13"},
    "pb-review-defense":       {"color": "#dc2626", "pattern": "dots",    "num": "29"},
}

# ── 全局：工作流卡片配置 ──

# ── 工作流卡片颜色配置 ──
WF_CARD_CONFIG = {
    "WF-A 智能补货":        {"color": "#15803d", "icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M12 2L2 7l10 5 10-5-10-5z"/><path d="M2 17l10 5 10-5"/><path d="M2 12l10 5 10-5"/></svg>', "pattern": "hex"},
    "WF-B 广告优化":        {"color": "#dc2626", "icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M11 12H3l8.45-3.1A1 1 0 0 1 13 9.9V18"/><path d="M13 18V6.1a1 1 0 0 1 1.55-.84L21 9v6l-6.45 3.74A1 1 0 0 1 13 18z"/></svg>', "pattern": "dots"},
    "WF-C 客服分诊":        {"color": "#0891b2", "icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/></svg>', "pattern": "wave"},
    "WF-D 选品扫描":        {"color": "#d97706", "icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><circle cx="11" cy="11" r="8"/><line x1="21" y1="21" x2="16.65" y2="16.65"/></svg>', "pattern": "grid"},
    "WF-E Review监控":      {"color": "#7c3aed", "icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><polygon points="12 2 15.09 8.26 22 9.27 17 14.14 18.18 21.02 12 17.77 5.82 21.02 7 14.14 2 9.27 8.91 8.26 12 2"/></svg>', "pattern": "dots"},
    "WF-F 动态定价":        {"color": "#b45309", "icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><line x1="12" y1="1" x2="12" y2="23"/><path d="M17 5H9.5a3.5 3.5 0 0 0 0 7h5a3.5 3.5 0 0 1 0 7H6"/></svg>', "pattern": "wave"},
    "WF-G Listing内容优化": {"color": "#0369a1", "icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><line x1="8" y1="6" x2="21" y2="6"/><line x1="8" y1="12" x2="21" y2="12"/><line x1="8" y1="18" x2="21" y2="18"/><line x1="3" y1="6" x2="3.01" y2="6"/><line x1="3" y1="12" x2="3.01" y2="12"/><line x1="3" y1="18" x2="3.01" y2="18"/></svg>', "pattern": "grid"},
    "WF-H 复购增长":        {"color": "#059669", "icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M3 3v18h18"/><path d="M7 16l4-4 4 4 4-8"/></svg>', "pattern": "hex"},
    "WF-I 智能体工程":      {"color": "#1d4ed8", "icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="11" width="18" height="10" rx="2"/><circle cx="9" cy="16" r="1.5"/><circle cx="15" cy="16" r="1.5"/><path d="M9 7V5a3 3 0 0 1 6 0v2"/></svg>', "pattern": "circuit"},
    "WF-J DTC 独立站增长":  {"color": "#be185d", "icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M6 2L3 6v14a2 2 0 0 0 2 2h14a2 2 0 0 0 2-2V6l-3-4z"/><line x1="3" y1="6" x2="21" y2="6"/><path d="M16 10a4 4 0 0 1-8 0"/></svg>', "pattern": "dots"},
    "WF-K 全域风险防御":    {"color": "#b91c1c", "icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/></svg>', "pattern": "circuit"},
    "WF-L 内容营销增长":    {"color": "#6d28d9", "icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><polygon points="23 7 16 12 23 17 23 7"/><rect x="1" y="5" width="15" height="14" rx="2"/></svg>', "pattern": "wave"},
    "WF-M 新品上市全链路":  {"color": "#0f766e", "icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M9 11l3-8 3 8-7-5h8l-7 5z"/><line x1="12" y1="3" x2="12" y2="21"/></svg>', "pattern": "hex"},
    "WF-N 库存危机响应":    {"color": "#dc2626", "icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>', "pattern": "grid"},
    "WF-O 广告ROI最大化":   {"color": "#c2410c", "icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M3 3v18h18"/><rect x="7" y="10" width="3" height="8"/><rect x="12" y="6" width="3" height="12"/><rect x="17" y="13" width="3" height="5"/></svg>', "pattern": "dots"},
    "WF-P 关税危机应对":    {"color": "#92400e", "icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><line x1="2" y1="12" x2="22" y2="12"/><path d="M12 2a15.3 15.3 0 0 1 4 10 15.3 15.3 0 0 1-4 10 15.3 15.3 0 0 1-4-10 15.3 15.3 0 0 1 4-10z"/></svg>', "pattern": "wave"},
    "WF-Q 标签驱动决策":    {"color": "#6d28d9", "icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M20.59 13.41l-7.17 7.17a2 2 0 0 1-2.83 0L2 12V2h10l8.59 8.59a2 2 0 0 1 0 2.82z"/><line x1="7" y1="7" x2="7.01" y2="7"/></svg>', "pattern": "circuit"},
    "WF-R Amazon SEO优化":  {"color": "#0369a1", "icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><circle cx="11" cy="11" r="8"/><line x1="21" y1="21" x2="16.65" y2="16.65"/></svg>', "pattern": "grid"},
    "WF-S 跨境数据合规":    {"color": "#0891b2", "icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="11" width="18" height="11" rx="2" ry="2"/><path d="M7 11V7a5 5 0 0 1 10 0v4"/></svg>', "pattern": "hex"},
    "WF-T 用户分层精细运营":{"color": "#059669", "icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M17 21v-2a4 4 0 0 0-4-4H5a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><path d="M23 21v-2a4 4 0 0 0-3-3.87M16 3.13a4 4 0 0 1 0 7.75"/></svg>', "pattern": "wave"},
    "WF-U P&L健康诊断":    {"color": "#065f46", "icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><rect x="2" y="7" width="20" height="14" rx="2"/><path d="M16 21V5a2 2 0 0 0-2-2h-4a2 2 0 0 0-2 2v16"/></svg>', "pattern": "circuit"},
    "WF-V 供应商降本博弈":  {"color": "#15803d", "icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M12 2L2 7l10 5 10-5-10-5z"/><path d="M2 17l10 5 10-5"/><path d="M2 12l10 5 10-5"/></svg>', "pattern": "dots"},
    "WF-W 退货根因修复":    {"color": "#dc2626", "icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><polyline points="1 4 1 10 7 10"/><path d="M3.51 15a9 9 0 1 0 .49-4.95"/></svg>', "pattern": "grid"},
    "WF-X TikTok Shop冷启动":{"color": "#7c3aed", "icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M9 12a4 4 0 1 0 4 4V4a5 5 0 0 0 5 5"/></svg>', "pattern": "wave"},
    "WF-Y 账期现金流优化":  {"color": "#047857", "icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><rect x="2" y="6" width="20" height="12" rx="2"/><circle cx="12" cy="12" r="2"/><path d="M6 12h.01M18 12h.01"/></svg>', "pattern": "hex"},
    "WF-Z 竞品情报作战室":  {"color": "#1e40af", "icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M1 6l5 5 5-5 5 5 5-5 2-2"/><path d="M1 12l5 5 5-5 5 5 5-5 2-2"/></svg>', "pattern": "circuit"},
    "WF-AA 多渠道协同增长": {"color": "#059669", "icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><rect x="2" y="3" width="4" height="8" rx="1"/><rect x="10" y="3" width="4" height="12" rx="1"/><rect x="18" y="3" width="4" height="6" rx="1"/><path d="M4 11v7M12 15v4M20 9v8M4 18h16"/></svg>', "pattern": "dots"},
    "WF-AB 视频电商全链路": {"color": "#6d28d9", "icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="2"/><path d="M16.24 7.76a6 6 0 0 1 0 8.49m-8.48-.01a6 6 0 0 1 0-8.49m11.31-2.82a10 10 0 0 1 0 14.14m-14.14 0a10 10 0 0 1 0-14.14"/></svg>', "pattern": "wave"},
    "WF-AC 因果定价决策":   {"color": "#b45309", "icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><circle cx="6" cy="6" r="2"/><circle cx="18" cy="12" r="2"/><circle cx="6" cy="18" r="2"/><path d="M8 6h4a4 4 0 0 1 4 4v0a2 2 0 0 0 2 2"/><path d="M8 18h2"/></svg>', "pattern": "grid"},
    "WF-AD 标签驱动实验设计":{"color": "#7c3aed", "icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="3" width="8" height="8" rx="1"/><rect x="13" y="3" width="8" height="8" rx="1"/><rect x="3" y="13" width="8" height="8" rx="1"/><path d="M17 13v8M13 17h8"/></svg>', "pattern": "circuit"},
    "WF-AE 搜索流量全链路优化":{"color": "#0369a1", "icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><circle cx="11" cy="11" r="8"/><line x1="21" y1="21" x2="16.65" y2="16.65"/><path d="M11 8a3 3 0 0 1 3 3"/></svg>', "pattern": "hex"},
    "WF-AF MAS运营财务智能化":{"color": "#065f46", "icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="3"/><circle cx="4" cy="6" r="2"/><circle cx="20" cy="6" r="2"/><circle cx="4" cy="18" r="2"/><circle cx="20" cy="18" r="2"/><path d="M6 6l4 4M14 14l4 4M6 18l4-4M14 10l4-4"/></svg>', "pattern": "dots"},
}
_WF_DEFAULT_COLORS = ["#555","#0369a1","#15803d","#dc2626","#7c3aed","#d97706","#0891b2"]
_WF_PATTERNS = ["grid", "dots", "wave", "hex", "circuit"]


# ── 全局：领域卡片配置 ──

# ── 领域卡片颜色和图案配置 ──
DOMAIN_CARD_CONFIG = {
    "01-因果推断":      {"color": "#7c3aed", "bg": "#f5f3ff", "num": "01", "icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><circle cx="6" cy="6" r="2"/><circle cx="18" cy="12" r="2"/><circle cx="6" cy="18" r="2"/><path d="M8 6h4a4 4 0 0 1 4 4v0a2 2 0 0 0 2 2"/><path d="M8 18h2"/></svg>', "pattern": "grid"},
    "02-A_B实验":      {"color": "#0891b2", "bg": "#ecfeff", "num": "02", "icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="3" width="8" height="8" rx="1"/><rect x="13" y="3" width="8" height="8" rx="1"/><rect x="3" y="13" width="8" height="8" rx="1"/><path d="M17 13v8M13 17h8"/></svg>', "pattern": "dots"},
    "03-时间序列":      {"color": "#0369a1", "bg": "#eff6ff", "num": "03", "icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><polyline points="3 18 8 10 13 14 18 6"/><circle cx="21" cy="5" r="2"/><line x1="3" y1="21" x2="21" y2="21"/></svg>', "pattern": "wave"},
    "04-供应链":        {"color": "#15803d", "bg": "#f0fdf4", "num": "04", "icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M12 2L2 7l10 5 10-5-10-5z"/><path d="M2 17l10 5 10-5"/><path d="M2 12l10 5 10-5"/></svg>', "pattern": "hex"},
    "05-推荐系统":      {"color": "#d97706", "bg": "#fffbeb", "num": "05", "icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M9 18V5l12-2v13"/><circle cx="6" cy="18" r="3"/><circle cx="18" cy="16" r="3"/></svg>', "pattern": "dots"},
    "06-增长模型":      {"color": "#059669", "bg": "#ecfdf5", "num": "06", "icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M3 3v18h18"/><path d="M7 16l4-4 4 4 4-8"/></svg>', "pattern": "grid"},
    "07-NLP-VOC":      {"color": "#7c3aed", "bg": "#fdf4ff", "num": "07", "icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/><path d="M8 10h8M8 14h5"/></svg>', "pattern": "wave"},
    "08-知识图谱":      {"color": "#0f766e", "bg": "#f0fdfa", "num": "08", "icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="5" r="2"/><circle cx="4" cy="19" r="2"/><circle cx="20" cy="19" r="2"/><circle cx="12" cy="14" r="2"/><line x1="12" y1="7" x2="12" y2="12"/><line x1="5.5" y1="18" x2="10.5" y2="15"/><line x1="13.5" y1="15" x2="18.5" y2="18"/></svg>', "pattern": "hex"},
    "09-DataAgent-LLM":{"color": "#1d4ed8", "bg": "#eff6ff", "num": "09", "icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="11" width="18" height="10" rx="2"/><circle cx="9" cy="16" r="1.5"/><circle cx="15" cy="16" r="1.5"/><path d="M9 7V5a3 3 0 0 1 6 0v2"/><path d="M7 11V9"/><path d="M17 11V9"/></svg>', "pattern": "circuit"},
    "10-MAS":           {"color": "#7c3aed", "bg": "#faf5ff", "num": "10", "icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="3"/><circle cx="4" cy="6" r="2"/><circle cx="20" cy="6" r="2"/><circle cx="4" cy="18" r="2"/><circle cx="20" cy="18" r="2"/><path d="M6 6l4 4M14 14l4 4M6 18l4-4M14 10l4-4"/></svg>', "pattern": "circuit"},
    "11-AI人文":        {"color": "#be185d", "bg": "#fdf2f8", "num": "11", "icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><path d="M9 12l2 2 4-4"/></svg>', "pattern": "wave"},
    "12-ML基础":        {"color": "#0369a1", "bg": "#eff6ff", "num": "12", "icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="3"/><path d="M12 2v3M12 19v3M4.22 4.22l2.12 2.12M17.66 17.66l2.12 2.12M2 12h3M19 12h3M4.22 19.78l2.12-2.12M17.66 6.34l2.12-2.12"/></svg>', "pattern": "grid"},
    "13-广告分析":      {"color": "#b91c1c", "bg": "#fef2f2", "num": "13", "icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M11 12H3l8.45-3.1A1 1 0 0 1 13 9.9V18"/><path d="M13 18V6.1a1 1 0 0 1 1.55-.84L21 9v6l-6.45 3.74A1 1 0 0 1 13 18z"/></svg>', "pattern": "dots"},
    "14-用户分析":      {"color": "#0891b2", "bg": "#ecfeff", "num": "14", "icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M17 21v-2a4 4 0 0 0-4-4H5a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><path d="M23 21v-2a4 4 0 0 0-3-3.87"/><path d="M16 3.13a4 4 0 0 1 0 7.75"/></svg>', "pattern": "wave"},
    "15-营销投放分析":  {"color": "#c2410c", "bg": "#fff7ed", "num": "15", "icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M22 12h-4l-3 9L9 3l-3 9H2"/></svg>', "pattern": "grid"},
    "16-智能体工程":    {"color": "#1d4ed8", "bg": "#eff6ff", "num": "16", "icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="3"/><path d="M12 2v3M12 19v3M4.22 4.22l2.12 2.12M17.66 17.66l2.12 2.12M2 12h3M19 12h3M4.22 19.78l2.12-2.12M17.66 6.34l2.12-2.12"/></svg>', "pattern": "circuit"},
    "17-价格优化":      {"color": "#b45309", "bg": "#fffbeb", "num": "17", "icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><line x1="12" y1="1" x2="12" y2="23"/><path d="M17 5H9.5a3.5 3.5 0 0 0 0 7h5a3.5 3.5 0 0 1 0 7H6"/></svg>', "pattern": "dots"},
    "18-物流履约":      {"color": "#047857", "bg": "#ecfdf5", "num": "18", "icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><rect x="1" y="3" width="15" height="13" rx="1"/><path d="M16 8h4l3 4v3h-7V8z"/><circle cx="5.5" cy="18.5" r="2.5"/><circle cx="18.5" cy="18.5" r="2.5"/></svg>', "pattern": "hex"},
    "19-风控反欺诈":    {"color": "#dc2626", "bg": "#fef2f2", "num": "19", "icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/></svg>', "pattern": "circuit"},
    "20-AI视频生成":    {"color": "#7c3aed", "bg": "#fdf4ff", "num": "20", "icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><polygon points="23 7 16 12 23 17 23 7"/><rect x="1" y="5" width="15" height="14" rx="2"/></svg>', "pattern": "wave"},
    "21-合规决策":      {"color": "#92400e", "bg": "#fffbeb", "num": "21", "icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M12 2L2 7l10 5 10-5-10-5z"/><path d="M6 13.5v3M18 13.5v3M6 16.5c0 1 1.5 2.5 3 2.5s3-1.5 3-2.5M18 16.5c0 1-1.5 2.5-3 2.5s-3-1.5-3-2.5"/><line x1="12" y1="12" x2="12" y2="22"/></svg>', "pattern": "grid"},
    "22-数据采集工程":  {"color": "#1e40af", "bg": "#eff6ff", "num": "22", "icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M21 12c0 1.66-4 3-9 3s-9-1.34-9-3"/><path d="M3 5v14c0 1.66 4 3 9 3s9-1.34 9-3V5"/></svg>', "pattern": "dots"},
    "23-运营财务":      {"color": "#065f46", "bg": "#f0fdf4", "num": "23", "icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><rect x="2" y="7" width="20" height="14" rx="2"/><path d="M16 21V5a2 2 0 0 0-2-2h-4a2 2 0 0 0-2 2v16"/></svg>', "pattern": "hex"},
    "24-标签工程":      {"color": "#6d28d9", "bg": "#f5f3ff", "num": "24", "icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M20.59 13.41l-7.17 7.17a2 2 0 0 1-2.83 0L2 12V2h10l8.59 8.59a2 2 0 0 1 0 2.82z"/><line x1="7" y1="7" x2="7.01" y2="7"/></svg>', "pattern": "circuit"},
    "25-搜索流量工程":  {"color": "#0369a1", "bg": "#eff6ff", "num": "25", "icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><circle cx="11" cy="11" r="8"/><line x1="21" y1="21" x2="16.65" y2="16.65"/><path d="M11 8a3 3 0 0 1 3 3"/></svg>', "pattern": "wave"},
}

# ── SVG图案生成函数 ──
def make_pattern_svg(pattern: str, color: str) -> str:
    alpha = "26"  # 15% opacity hex
    c = color
    if pattern == "grid":
        return f"""<svg width='60' height='60' viewBox='0 0 60 60' xmlns='http://www.w3.org/2000/svg'><defs><pattern id='p' width='20' height='20' patternUnits='userSpaceOnUse'><path d='M20 0L0 0 0 20' fill='none' stroke='{c}' stroke-width='0.8' opacity='0.25'/></pattern></defs><rect width='60' height='60' fill='url(%23p)'/></svg>"""
    elif pattern == "dots":
        return f"""<svg width='40' height='40' viewBox='0 0 40 40' xmlns='http://www.w3.org/2000/svg'><circle cx='10' cy='10' r='2' fill='{c}' opacity='0.3'/><circle cx='30' cy='10' r='2' fill='{c}' opacity='0.2'/><circle cx='10' cy='30' r='2' fill='{c}' opacity='0.2'/><circle cx='30' cy='30' r='2' fill='{c}' opacity='0.3'/></svg>"""
    elif pattern == "wave":
        return f"""<svg width='80' height='40' viewBox='0 0 80 40' xmlns='http://www.w3.org/2000/svg'><path d='M0 20 Q20 10 40 20 Q60 30 80 20' stroke='{c}' stroke-width='1.5' fill='none' opacity='0.25'/><path d='M0 30 Q20 20 40 30 Q60 40 80 30' stroke='{c}' stroke-width='1' fill='none' opacity='0.15'/></svg>"""
    elif pattern == "hex":
        return f"""<svg width='60' height='52' viewBox='0 0 60 52' xmlns='http://www.w3.org/2000/svg'><polygon points='30,2 58,17 58,47 30,62 2,47 2,17' stroke='{c}' stroke-width='1' fill='none' opacity='0.2'/><polygon points='30,10 50,21 50,43 30,54 10,43 10,21' stroke='{c}' stroke-width='0.8' fill='none' opacity='0.15'/></svg>"""
    elif pattern == "circuit":
        return f"""<svg width='80' height='80' viewBox='0 0 80 80' xmlns='http://www.w3.org/2000/svg'><path d='M10 40 H30 V20 H60' stroke='{c}' stroke-width='1.2' fill='none' opacity='0.25'/><path d='M10 60 H40 V40' stroke='{c}' stroke-width='1' fill='none' opacity='0.2'/><circle cx='30' cy='40' r='3' fill='{c}' opacity='0.3'/><circle cx='60' cy='20' r='3' fill='{c}' opacity='0.25'/><circle cx='40' cy='60' r='2.5' fill='{c}' opacity='0.2'/></svg>"""
    return ""

def svg_to_css_bg(svg_str: str) -> str:
    import urllib.parse
    return "url(\"data:image/svg+xml," + urllib.parse.quote(svg_str) + "\")"

DOMAIN_BIZ_LABELS = {
    "01-因果推断": "广告归因·促销效果",
    "02-A_B实验": "策略验证·转化测试",
    "03-时间序列": "销量预测·需求预测",
    "04-供应链": "补货·库存·物流",
    "05-推荐系统": "复购推荐·搜索排序",
    "06-增长模型": "用户增长·LTV·流失",
    "07-NLP-VOC": "评论分析·情感挖掘",
    "08-知识图谱": "语义检索·关系图谱",
    "09-DataAgent-LLM": "数据智能体·Text2SQL",
    "10-MAS": "多Agent协作·编排",
    "11-AI人文": "AI伦理·内容检测",
    "12-ML基础": "模型校准·漂移检测",
    "13-广告分析": "ROAS·归因·预算分配",
    "14-用户分析": "漏斗分析·分群·RFM",
    "15-营销投放分析": "MMM·促销效果",
    "16-智能体工程": "Agent工程·工具调用",
    "17-价格优化": "动态定价·弹性估算",
    "18-物流履约": "清关·跨境物流",
    "19-风控反欺诈": "刷单·封号·跟卖",
    "20-AI视频生成": "TikTok·直播·短视频",
    "21-合规决策": "CPSC·关税·法规",
    "22-数据采集工程": "数据质量·采集管道",
    "23-运营财务": "P&L·FBA成本·汇率",
    "24-标签工程": "标签体系·决策触发",
    "25-搜索流量工程": "Amazon SEO·关键词",
}

# ── 全局：主题卡片颜色配置 ──
TOPIC_CARD_COLORS = {
    "广告与投放":       {"color": "#dc2626", "icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M11 12H3l8.45-3.1A1 1 0 0 1 13 9.9V18"/><path d="M13 18V6.1a1 1 0 0 1 1.55-.84L21 9v6l-6.45 3.74A1 1 0 0 1 13 18z"/></svg>'},
    "供应链与补货":     {"color": "#15803d", "icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M12 2L2 7l10 5 10-5-10-5z"/><path d="M2 17l10 5 10-5"/><path d="M2 12l10 5 10-5"/></svg>'},
    "客服与VOC":        {"color": "#0891b2", "icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/><path d="M8 10h8M8 14h5"/></svg>'},
    "推荐与搜索":       {"color": "#d97706", "icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><circle cx="11" cy="11" r="8"/><line x1="21" y1="21" x2="16.65" y2="16.65"/><path d="M11 8a3 3 0 0 1 3 3"/></svg>'},
    "知识图谱与RAG":    {"color": "#0f766e", "icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="5" r="2"/><circle cx="4" cy="19" r="2"/><circle cx="20" cy="19" r="2"/><circle cx="12" cy="14" r="2"/><line x1="12" y1="7" x2="12" y2="12"/><line x1="5.5" y1="18" x2="10.5" y2="15"/><line x1="13.5" y1="15" x2="18.5" y2="18"/></svg>'},
    "数据采集与治理":   {"color": "#1e40af", "icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M21 12c0 1.66-4 3-9 3s-9-1.34-9-3"/><path d="M3 5v14c0 1.66 4 3 9 3s9-1.34 9-3V5"/></svg>'},
    "MAS与智能体工程":  {"color": "#7c3aed", "icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="3"/><circle cx="4" cy="6" r="2"/><circle cx="20" cy="6" r="2"/><circle cx="4" cy="18" r="2"/><circle cx="20" cy="18" r="2"/><path d="M6 6l4 4M14 14l4 4M6 18l4-4M14 10l4-4"/></svg>'},
    "定价与利润":       {"color": "#b45309", "icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><line x1="12" y1="1" x2="12" y2="23"/><path d="M17 5H9.5a3.5 3.5 0 0 0 0 7h5a3.5 3.5 0 0 1 0 7H6"/></svg>'},
    "风控与合规":       {"color": "#b91c1c", "icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/></svg>'},
    "视觉内容生成":     {"color": "#6d28d9", "icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><polygon points="23 7 16 12 23 17 23 7"/><rect x="1" y="5" width="15" height="14" rx="2"/></svg>'},
    "实验与因果推断":   {"color": "#7c3aed", "icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="3" width="8" height="8" rx="1"/><rect x="13" y="3" width="8" height="8" rx="1"/><rect x="3" y="13" width="8" height="8" rx="1"/><path d="M17 13v8M13 17h8"/></svg>'},
    "用户增长与留存":   {"color": "#059669", "icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M3 3v18h18"/><path d="M7 16l4-4 4 4 4-8"/></svg>'},
    "营销分析与预算":   {"color": "#c2410c", "icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M22 12h-4l-3 9L9 3l-3 9H2"/></svg>'},
    "跨境物流与履约":   {"color": "#047857", "icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><rect x="1" y="3" width="15" height="13" rx="1"/><path d="M16 8h4l3 4v3h-7V8z"/><circle cx="5.5" cy="18.5" r="2.5"/><circle cx="18.5" cy="18.5" r="2.5"/></svg>'},
    "合规与关税决策":   {"color": "#92400e", "icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M12 2L2 7l10 5 10-5-10-5z"/><path d="M6 13.5v3M18 13.5v3M6 16.5c0 1 1.5 2.5 3 2.5s3-1.5 3-2.5M18 16.5c0 1-1.5 2.5-3 2.5s-3-1.5-3-2.5"/><line x1="12" y1="12" x2="12" y2="22"/></svg>'},
    "运营财务与P&L":    {"color": "#065f46", "icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><rect x="2" y="7" width="20" height="14" rx="2"/><path d="M16 21V5a2 2 0 0 0-2-2h-4a2 2 0 0 0-2 2v16"/></svg>'},
    "标签工程与决策触发": {"color": "#6d28d9", "icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M20.59 13.41l-7.17 7.17a2 2 0 0 1-2.83 0L2 12V2h10l8.59 8.59a2 2 0 0 1 0 2.82z"/><line x1="7" y1="7" x2="7.01" y2="7"/></svg>'},
    "搜索流量与SEO":    {"color": "#0369a1", "icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><circle cx="11" cy="11" r="8"/><line x1="21" y1="21" x2="16.65" y2="16.65"/></svg>'},
    "时序预测":         {"color": "#0369a1", "icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><polyline points="3 18 8 10 13 14 18 6"/><circle cx="21" cy="5" r="2"/><line x1="3" y1="21" x2="21" y2="21"/></svg>'},
    "LLM数据分析":      {"color": "#1d4ed8", "icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M9 3H5a2 2 0 0 0-2 2v4m6-6h10a2 2 0 0 1 2 2v4M9 3v18m0 0h10a2 2 0 0 0 2-2V9M9 21H5a2 2 0 0 1-2-2V9m0 0h18"/></svg>'},
    "ML基础与可解释性": {"color": "#0369a1", "icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="3"/><path d="M12 2v3M12 19v3M4.22 4.22l2.12 2.12M17.66 17.66l2.12 2.12M2 12h3M19 12h3M4.22 19.78l2.12-2.12M17.66 6.34l2.12-2.12"/></svg>'},
    "AI伦理与治理":     {"color": "#be185d", "icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><path d="M9 12l2 2 4-4"/></svg>'},
    "供应商管理与博弈": {"color": "#15803d", "icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M17 21v-2a4 4 0 0 0-4-4H5a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><path d="M23 21v-2a4 4 0 0 0-3-3.87M16 3.13a4 4 0 0 1 0 7.75"/></svg>'},
    "KPI运营指标体系":  {"color": "#0891b2", "icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M3 3v18h18"/><rect x="7" y="10" width="3" height="8"/><rect x="12" y="6" width="3" height="12"/><rect x="17" y="13" width="3" height="5"/></svg>'},
    "逆向物流与退货":   {"color": "#dc2626", "icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><polyline points="1 4 1 10 7 10"/><path d="M3.51 15a9 9 0 1 0 .49-4.95"/></svg>'},
    "直播与TikTok商业化": {"color": "#7c3aed", "icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="2"/><path d="M16.24 7.76a6 6 0 0 1 0 8.49m-8.48-.01a6 6 0 0 1 0-8.49m11.31-2.82a10 10 0 0 1 0 14.14m-14.14 0a10 10 0 0 1 0-14.14"/></svg>'},
    "仓储运营效率":     {"color": "#047857", "icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M3 9l9-7 9 7v11a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/><polyline points="9 22 9 12 15 12 15 22"/></svg>'},
    "AI搜索与GEO":      {"color": "#1d4ed8", "icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><line x1="2" y1="12" x2="22" y2="12"/><path d="M12 2a15.3 15.3 0 0 1 4 10 15.3 15.3 0 0 1-4 10 15.3 15.3 0 0 1-4-10 15.3 15.3 0 0 1 4-10z"/></svg>'},
    "现金流与供应链融资": {"color": "#065f46", "icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><rect x="2" y="6" width="20" height="12" rx="2"/><circle cx="12" cy="12" r="2"/><path d="M6 12h.01M18 12h.01"/></svg>'},
    "竞品情报自动化":   {"color": "#0891b2", "icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M1 6l5 5 5-5 5 5 5-5 2-2"/><path d="M1 12l5 5 5-5 5 5 5-5 2-2"/></svg>'},
    "多渠道协同增长":   {"color": "#059669", "icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><rect x="2" y="3" width="4" height="8" rx="1"/><rect x="10" y="3" width="4" height="12" rx="1"/><rect x="18" y="3" width="4" height="6" rx="1"/><path d="M4 11v7M12 15v4M20 9v8M4 18h16"/></svg>'},
    "ESG与绿色供应链":  {"color": "#15803d", "icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M12 2a10 10 0 0 1 10 10c0 5.52-4.48 10-10 10S2 17.52 2 12"/><path d="M12 6c-3.31 0-6 2.69-6 6s2.69 6 6 6"/><path d="M8 2.34A10 10 0 0 0 2.34 8"/></svg>'},
}
_TOPIC_PATTERNS = ["dots", "wave", "grid", "hex", "circuit"]

WORKFLOW_RULES = {
    "WF-A 智能补货": ["供应链", "库存", "补货", "demand", "forecast", "lead-time", "safety-stock", "logistics"],
    "WF-B 广告优化": ["广告", "roas", "attribution", "tiktok", "keyword", "creative", "mmm", "marketing"],
    "WF-C 客服分诊": ["客服", "review", "voc", "absa", "translation", "customer", "sentiment"],
    "WF-D 选品扫描": ["选品", "product", "market", "competitive", "signal", "data collection", "knowledge graph"],
    "WF-E Review监控": ["review", "fake-review", "sentiment", "absa", "dedup", "quality"],
    "WF-F 动态定价": ["pricing", "price", "价格", "elasticity", "markdown", "定价", "竞价", "discount"],
    "WF-G Listing内容优化": ["listing", "content", "copywriting", "主图", "视频", "a/b", "creative", "文案"],
    "WF-H 复购增长": ["churn", "ltv", "retention", "复购", "流失", "rfm", "lifecycle", "cohort"],
    "WF-I 智能体工程": ["agent", "智能体", "mas", "mcp", "llm agent", "workflow", "tool use", "safety guard", "监控", "部署"],
    "WF-J DTC 独立站增长": ["dtc", "独立站", "shopify", "acquisition", "federated", "intent", "conversion", "ltv", "personalization"],
    "WF-K 全域风险防御": ["fraud", "account health", "appeal", "欺诈", "合规", "compliance", "violation", "anomaly", "risk"],
    "WF-L 内容营销增长": ["kol", "content", "tiktok", "live commerce", "video", "creator", "内容", "直播", "短视频"],
    "WF-M 新品上市全链路": ["新品", "上市", "launch", "listing", "keyword", "compliance", "ranking", "新品上市", "上架"],
    "WF-N 库存危机响应": ["库存危机", "断货", "积压", "stockout", "overstock", "emergency", "crisis", "物流路由"],
    "WF-O 广告ROI最大化": ["广告roi", "mmm", "预算分配", "budget allocation", "saturation", "cannibalization", "ad roi", "归因修正"],
    "WF-P 关税危机应对": ["tariff", "关税", "duty", "trade war", "cbam", "供应链重构", "成本转嫁", "alternative sourcing", "hts", "de minimis"],
    "WF-Q 标签驱动决策": ["tag engineering", "标签工程", "sku tag", "trigger", "label hierarchy", "ontology", "决策触发", "feature store", "taxonomy", "action trigger"],
    "WF-R Amazon SEO优化": ["seo", "a9", "search ranking", "keyword ranking", "organic traffic", "索引", "search visibility", "listing optimization", "amazon seo", "搜索排名"],
    "WF-S 跨境数据合规": ["gdpr", "ccpa", "privacy", "data governance", "合规", "跨境数据", "数据出境", "pii", "consent", "data residency"],
    "WF-T 用户分层精细运营": ["rfm", "segmentation", "用户分层", "persona", "lifecycle stage", "cohort", "uplift", "personalization", "targeted intervention", "precision marketing"],
    "WF-U P&L健康诊断": ["p&l", "profitability", "cogs", "fba cost", "unit economics", "margin", "break-even", "cash flow", "财务健康", "成本结构"],
    "WF-V 供应商降本博弈": ["supplier negotiation", "supplier evaluation", "supplier risk", "procurement", "sourcing", "vendor", "commodity", "moq", "price negotiation", "supplier development"],
    "WF-W 退货根因修复": ["return", "退货", "refund", "returnformer", "return root cause", "return fraud", "reverse logistics", "chargeback", "return rate", "disposition"],
    "WF-X TikTok Shop冷启动": ["tiktok shop", "tiktok-shop", "live commerce", "直播", "creator", "kol", "ugc", "short video", "viral", "livestream", "tiktok algorithm"],
    "WF-Y 账期现金流优化": ["cash conversion", "working capital", "inventory financing", "cash cycle", "现金流", "账期", "supply chain finance", "lending", "receivable", "payable"],
    "WF-Z 竞品情报作战室": ["competitive intelligence", "competitor keyword", "competitor price", "market share", "competitive response", "share of voice", "竞品监控", "competitor monitor"],
    "WF-AA 多渠道协同增长": ["omnichannel", "multi-channel", "cross-platform", "channel synergy", "多渠道", "全渠道", "渠道协同", "platform expansion", "channel diversification"],
    "WF-AB 视频电商全链路": ["video commerce", "视频电商", "tiktok shop", "短视频", "mas video", "content tagging", "video tagging", "rlhf", "爆款率"],
    "WF-AC 因果定价决策": ["dml", "double debiased", "causal pricing", "price elasticity", "因果弹性", "价格弹性去偏", "heterogeneous treatment", "定价决策"],
    "WF-AD 标签驱动实验设计": ["tag experiment", "标签分层", "stratified", "tag ab", "causal feature", "geo holdout", "interference", "spillover"],
    "WF-AE 搜索流量全链路优化": ["search revenue", "搜索p&l", "search attribution", "mas search", "search organic", "organic growth attribution"],
    "WF-AF MAS运营财务智能化": ["mas revenue", "p&l agent", "financial agent", "运营财务", "多智能体财务", "financial diagnostics", "agent finance"],
}

KNOWN_SKILL_IDS: set[str] = set()
# P3 业务轴投影的数据源（config/skill_biz_map.yaml + biz_nodes_catalog.yaml 派生）。
# 在 render_pages 里加载一次；None = 真值表缺失，Skill 页与节点页自动降级为不渲染业务条带。
BIZ_AXIS: dict[str, Any] | None = None

ALGO_TAG_RULES = {
    "causal": ["causal", "因果", "uplift", "dml", "did", "iv"],
    "experiment": ["ab", "a/b", "experiment", "bandit", "实验"],
    "forecasting": ["forecast", "time series", "预测", "demand"],
    "optimization": ["optimization", "优化", "allocation", "scheduling"],
    "recommendation": ["recommend", "推荐", "ranking"],
    "rag": ["rag", "retrieval", "chunk", "hyde", "raptor", "rerank"],
    "knowledge_graph": ["knowledge graph", "知识图谱", "kg", "ontology", "entity resolution"],
    "multi_agent": ["mas", "multi-agent", "agent", "orchestr"],
    "data_collection": ["data collection", "数据采集", "crawl", "signal"],
    "fraud_detection": ["fraud", "risk", "anomaly"],
    "pricing": ["pricing", "price", "价格"],
    "visual_generation": ["video", "visual", "image", "multimodal"],
}

# ---------------------------------------------------------------------------
# Domain → Business Context mapping (22 domains × role/trigger/outcome/pain)
# Used to inject a "business perspective panel" on every skill detail page.
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Skill-level config overrides — loaded from config/ YAML files at startup
# ---------------------------------------------------------------------------
def _load_config_dir() -> tuple[dict, dict, dict]:
    """Load SKILL_PS_OVERRIDE, SKILL_BIZ_CONTEXT_OVERRIDE, SKILL_HANDBOOK_MAP from YAML."""
    import yaml as _yaml

    _config_dir = Path(__file__).parent / "config"

    def _load(fname: str) -> dict:
        p = _config_dir / fname
        if not p.exists():
            return {}
        return _yaml.safe_load(p.read_text(encoding="utf-8")) or {}

    ps = _load("skill_ps_override.yaml")
    biz = _load("skill_biz_context_override.yaml")
    # SKILL_HANDBOOK_MAP: convert {id, name} dicts back to (id, name) tuples
    hb_raw = _load("skill_handbook_map.yaml")
    hb = {sid: [(item["id"], item["name"]) for item in lst]
          for sid, lst in hb_raw.items()}
    return ps, biz, hb


SKILL_PS_OVERRIDE, SKILL_BIZ_CONTEXT_OVERRIDE, SKILL_HANDBOOK_MAP = _load_config_dir()


DOMAIN_BUSINESS_CONTEXT: dict[str, dict[str, Any]] = {
    "01-因果推断": {
        "role": "增长负责人 / CMO",
        "role2": "数据分析师 · 广告优化师",
        "trigger": "广告预算花了，但不确定哪个渠道真的带来新客；做了大促，不知道销量增长是促销效果还是季节规律",
        "outcome": "能区分「真实增量」和「自然购买」，砍掉虚假归因渠道后同等预算 ROI 提升 20-40%",
        "pain": "钱花出去了不知道有没有用 · 各渠道报告都说自己贡献最大 · 怎么向老板证明这笔钱值得花",
        "platform": "Amazon · TikTok Shop · Meta Ads · DTC 独立站",
    },
    "02-A_B实验": {
        "role": "运营负责人 / 产品经理",
        "role2": "广告优化师 · 选品负责人",
        "trigger": "改了主图/标题/价格，不确定销量变化是改动导致的还是流量波动；两个方案团队各持己见，需要数据裁决",
        "outcome": "每次改动都有 ≥95% 置信度的数据结论，好的改动快速全量，坏的及时止损",
        "pain": "改了主图感觉好多了但不确定 · 小范围测试结果好全量后没效果 · 测试周期短结论不可靠",
        "platform": "Amazon Listing · TikTok 广告素材 · DTC 落地页",
    },
    "03-时间序列": {
        "role": "供应链负责人 / 采购负责人",
        "role2": "运营负责人 · 财务负责人",
        "trigger": "大促前备货总是不是多了就是少了；新品上线第一个月断货，再补又积压；年底预算不知道各月目标怎么定",
        "outcome": "提前 4-8 周准确预判各 SKU 需求峰值，库存积压减少 30%，断货率降低 50%",
        "pain": "备货总是压货或断货 · 旺季淡季波动太大预测不准 · 补货周期 30 天但预测只看 7 天",
        "platform": "Amazon FBA · 海外仓 · 多市场多仓",
    },
    "04-供应链": {
        "role": "供应链负责人",
        "role2": "采购负责人 · CEO / 运营 VP",
        "trigger": "库存周转率低，资金压在海外仓出不来；SKU 断货紧急空运，物流成本吃掉毛利；多仓库存分布不均",
        "outcome": "库存周转天数从 90 天降到 60 天，断货率 <3%，海外仓综合成本降低 15-25%",
        "pain": "库存周转天数太长资金压死了 · 断货了只能空运救急成本爆了 · 多市场库存分配不均",
        "platform": "Amazon FBA · 海外仓 · 多国仓位（美/欧/日）",
    },
    "05-推荐系统": {
        "role": "运营负责人 / 选品负责人",
        "role2": "产品经理 · 广告优化师",
        "trigger": "老客来了只买一件就走，相关产品没被推出去；Bundle 商品连带销售做不起来；站内推荐位点击率低",
        "outcome": "老客连带购买率提升 20-35%，客单价提升，品类交叉销售做起来",
        "pain": "老客复购率上不去 · 相关产品没有被看到 · Bundle 凑单没人用 · 新品没有曝光机会",
        "platform": "Amazon · DTC 独立站 · 邮件/SMS 个性化",
    },
    "06-增长模型": {
        "role": "CEO / 增长负责人",
        "role2": "CMO · 财务负责人",
        "trigger": "公司增长放缓，不知道是市场饱和还是产品问题还是获客太贵；老板要 12 个月 GMV 预测，只能靠感觉",
        "outcome": "建立增长拆解模型找到瓶颈，预测未来 6-12 个月营收区间，支撑融资/战略会议",
        "pain": "增长放缓不知道问题在哪 · CAC 越来越高已经高于 LTV · 新市场要不要进没有数据支撑",
        "platform": "Amazon · TikTok Shop · DTC 独立站 · 多市场",
    },
    "07-NLP-VOC": {
        "role": "产品运营负责人 / 选品负责人",
        "role2": "客服负责人 · 品牌负责人",
        "trigger": "每月几千条差评和 Q&A 没有人力一条条看，但痛点都在里面；新品开发不知道做什么功能、改什么问题",
        "outcome": "自动提取 Top 10 高频痛点，新品开发有用户数据背书，每月出竞品用户洞察报告",
        "pain": "差评太多看不过来 · 不知道用户真正在意什么 · 竞品评论没有系统分析过 · 新品开发靠拍脑袋",
        "platform": "Amazon Reviews / Q&A · TikTok 评论区 · Reddit 母婴社区",
    },
    "08-知识图谱": {
        "role": "选品负责人 / 运营负责人",
        "role2": "数据分析师 · 供应链负责人",
        "trigger": "品类很多，不清楚品类间的关联，没法做系统性类目扩张规划；竞品矩阵太复杂，品牌/SKU/渠道理不清",
        "outcome": "建立品类知识图谱，清晰看到哪些是入口品/引流品/利润品，指导下一步选品扩张方向",
        "pain": "品类太多不知道先做哪个 · 竞品关系理不清楚 · 不知道用户买了奶瓶还会买什么 · 类目扩张没有逻辑",
        "platform": "Amazon 品类体系 · 竞品 ASIN 网络分析",
    },
    "09-DataAgent-LLM": {
        "role": "数据分析师 / 运营负责人",
        "role2": "CEO · 供应链负责人",
        "trigger": "数据需求太多，数据团队排期 2 周；非技术人员（采购/客服/运营）有数据问题但不会 SQL；重复报表占用大量时间",
        "outcome": "业务方用自然语言自助查数据，常规报表自动化，数据驱动决策响应速度从「天」变「分钟」",
        "pain": "数据需求排期太长 · 不会 SQL 只能等数据团队 · 老板临时要数据没法马上出 · 分析师时间都花在取数上",
        "platform": "Amazon SP API · Shopify · TikTok Ads API · 多平台数据整合",
    },
    "10-MAS": {
        "role": "运营负责人 / CTO",
        "role2": "产品经理 · CEO",
        "trigger": "运营任务太碎，选品/定价/广告/客服同时跑，人手严重不足；重复性运营动作需要 7×24 响应但没有足够人力",
        "outcome": "多个 AI Agent 协作自动完成跨系统运营任务，运营团队人效提升 3-5 倍，7×24 无人值守运营",
        "pain": "运营人手不够任务太多 · 价格变化没有及时响应 · 重复性工作占据太多时间 · 想做 7×24 监控但没人盯",
        "platform": "Amazon PPC + 库存 + 定价 多 Agent 协作 · TikTok 内容运营流水线",
    },
    "11-AI人文": {
        "role": "品牌负责人 / 内容运营",
        "role2": "CEO · 社媒运营",
        "trigger": "品牌内容同质化，想在母婴赛道建立有温度有记忆点的品牌人设；海外用户文化差异大，本地化内容难以真正有共鸣",
        "outcome": "品牌内容从「产品介绍」升级为「情感共鸣的故事」，海外用户分享率和评论互动率提升",
        "pain": "内容没有灵魂用户不爱看 · AI 写的东西太像 AI · 不同文化的妈妈怎么打动 · 品牌故事讲不出来",
        "platform": "TikTok · Instagram · DTC 品牌站 · 母婴社媒内容",
    },
    "12-ML基础": {
        "role": "数据分析师 / 数据工程师",
        "role2": "运营负责人 · 产品经理",
        "trigger": "想用机器学习解决业务问题，但不知道该选什么模型；模型上线后效果越来越差不知道为什么",
        "outcome": "选对算法工具减少 50% 试错时间，模型上线后可监控可解释，数据团队和业务团队建立共同语言",
        "pain": "不知道该用什么模型 · 模型准确率不稳定 · 业务不相信模型结果 · 模型黑盒说不清为什么这么预测",
        "platform": "选品评分 · 差评预测 · 用户流失预警 · 广告出价预测",
    },
    "13-广告分析": {
        "role": "广告优化师 / 投放负责人",
        "role2": "CMO · 运营负责人",
        "trigger": "广告账户几十个系列，不知道哪个在真正赚钱；ROAS 看起来好看但实际利润没有提升；预算有限想集中打高价值用户",
        "outcome": "每分广告预算有明确 ROI 追踪，砍掉低效渠道后同等预算 ROAS 提升 30-50%",
        "pain": "ROAS 好看但利润没有涨 · 不知道哪个素材真的有效 · 归因窗口期不同数据打架 · TikTok/Meta/Amazon 广告数据整合不了",
        "platform": "Amazon PPC（SP/SB/SD）· TikTok Ads · Meta 广告 · 多平台归因",
    },
    "14-用户分析": {
        "role": "运营负责人 / 用户增长负责人",
        "role2": "CMO · 产品经理",
        "trigger": "有大量老客户，但不知道谁是高价值客户、谁快要流失；新客获取成本越来越高，老客复购却上不去",
        "outcome": "用户按 RFM/LTV 分层精准触达，高价值用户留存率提升，老客贡献收入占比从 30% 提升到 50%",
        "pain": "老客复购率上不去 · 不知道哪些用户要流失了 · 所有用户用同一套活动 · 买过一次就不见了",
        "platform": "Amazon 买家分层 · DTC 站 LTV 预测 · Klaviyo/Brevo 邮件分群",
    },
    "15-营销投放分析": {
        "role": "CMO / 营销负责人",
        "role2": "广告优化师 · CEO",
        "trigger": "同时跑 Amazon 广告/TikTok/网红投放/邮件，不知道整体预算怎么分配最高效；网红投放花了大钱但不知道带来多少真实 GMV",
        "outcome": "建立全渠道营销归因模型（MMM），每个渠道真实 ROI 可量化，大促前做预算优化模拟",
        "pain": "多渠道预算分配靠感觉 · 网红带货效果不知道怎么量化 · 渠道之间互相抢功劳数据打架 · 整体营销 ROI 算不清楚",
        "platform": "Amazon + TikTok + Meta + KOL 四渠道 · Prime Day / Black Friday 预算前置",
    },
    "16-智能体工程": {
        "role": "CTO / 技术负责人",
        "role2": "产品经理 · 数据工程师",
        "trigger": "想把 AI 集成到业务系统，但 LLM 稳定性差、幻觉问题、成本控制都是挑战；Agent 任务失败了不知道哪步出了问题",
        "outcome": "AI Agent 在生产环境稳定运行，失败可追踪，成本可控，复杂任务完成率 >85%",
        "pain": "LLM 返回结果不稳定不可靠 · AI 幻觉导致业务决策错误 · Agent 任务失败了不知道哪步出问题 · AI 调用成本控制不住",
        "platform": "跨境运营 AI Agent 工程落地 · Amazon SP API + LLM 集成 · 多平台数据采集 Agent",
    },
    "17-价格优化": {
        "role": "定价负责人 / 运营负责人",
        "role2": "选品负责人 · CEO",
        "trigger": "竞品突然降价，不知道该不该跟，跟了怕伤利润不跟怕丢 BSR；大促期间不知道折扣给多少，给多了利润没了",
        "outcome": "实时监控竞品价格并自动触发调价，毛利率保持在目标区间，BSR 排名和利润同时兼顾",
        "pain": "竞品降价了不知道要不要跟 · 大促折扣给多少没有依据 · 手动盯价格太累反应不及时 · 新品上线定价高了还是低了",
        "platform": "Amazon Buy Box 竞价策略 · 多市场价格协调 · Prime Day / Coupon 折扣优化",
    },
    "18-物流履约": {
        "role": "物流负责人 / 供应链负责人",
        "role2": "客服负责人 · 运营负责人",
        "trigger": "物流时效不稳定，差评里大量「收货太慢」，影响 DSR 评分；退货率高，处理成本吃掉大量利润；旺季物流爆仓",
        "outcome": "物流时效提升 20-30%，物流相关差评减少 40%，退货成本可控，旺季履约稳定不崩溃",
        "pain": "物流超时差评太多 · 旺季爆仓订单积压 · 退货处理成本太高 · 头程运费太贵压缩了毛利",
        "platform": "FBA vs FBM vs 第三方海外仓 · 美国本土最后一公里 · 跨境退货逆向物流",
    },
    "19-风控反欺诈": {
        "role": "运营负责人 / 合规负责人",
        "role2": "品牌负责人 · CEO",
        "trigger": "竞品刷单刷好评，自己的 BSR 和评分被打压；账号/ASIN 被恶意投诉删除；店铺有异常订单不确定是真实买家",
        "outcome": "识别过滤刷评/恶意竞争行为，账号风险提前预警，维权有数据证据，降低封号风险",
        "pain": "竞品刷评打压我们 · 我们的好评被恶意举报删除 · 不知道差评是真实的还是恶意的 · 如何证明竞品恶意行为",
        "platform": "Amazon 刷评检测与举报 · TikTok Shop 刷单识别 · 竞品 Listing 攻击溯源",
    },
    "20-AI视频生成": {
        "role": "内容运营 / 品牌负责人",
        "role2": "社媒运营 · CMO",
        "trigger": "TikTok/Reels 需要大量视频，拍摄成本高周期长产能跟不上；想做直播带货但真人主播成本高语言是障碍",
        "outcome": "视频内容产能提升 5-10 倍，单条视频成本降低 80%，多语言市场内容本地化快速覆盖",
        "pain": "视频内容来不及做 · 拍视频成本太高 · 主播太贵或不稳定 · 多语言内容没有人拍 · TikTok 更新频率要求太高",
        "platform": "TikTok Shop LIVE · Instagram Reels · 多语言虚拟主播（英/西/阿/日）",
    },
    "21-合规决策": {
        "role": "合规负责人 / 选品负责人",
        "role2": "CEO · 供应链负责人",
        "trigger": "新品上架前不确定在美国/欧盟是否需要认证，怕因合规问题被下架；产品被平台下架但不清楚哪里出了问题",
        "outcome": "上架前自动完成合规预扫描，0 合规下架事故，新市场合规准备时间从 3 个月缩短到 2 周",
        "pain": "产品被下架说是合规问题 · 不知道目标市场需要什么认证 · EU/US 合规要求不一样怎么处理 · 母婴产品安全标准太严怕踩雷",
        "platform": "美国 CPSC/ASTM · 欧盟 CE/EN71 · Amazon 类目合规要求 · 德国/英国/中东市场",
    },
    "22-数据采集工程": {
        "role": "数据工程师 / 技术负责人",
        "role2": "运营负责人 · 选品负责人",
        "trigger": "想监控竞品价格/评论/排名但没有稳定采集能力，手动太慢；多平台数据分散整合成本极高；数据管道不稳定经常断",
        "outcome": "竞品价格/评论数据每日自动更新，多平台数据统一入仓，数据管道稳定性 >99%，取数时间从小时降到分钟",
        "pain": "竞品数据要手动收集太慢 · 平台 API 限制抓不到数据 · 多系统数据整合不起来 · 报表用的数据是过期的",
        "platform": "Amazon SP API + Keepa · TikTok Shop API · 跨境多平台数据湖",
    },
    "24-标签工程": {
        "role": "数据架构师 / 供应链数字化负责人",
        "role2": "CTO · 数据工程师 · 供应链团队",
        "trigger": "多平台数据孤岛导致断货识别延迟8小时；标签覆盖率不足使AI决策触发率<30%；想实现分析→行动自动闭环但不知从何下手",
        "outcome": "统一 Tag Schema + 传播引擎将标签覆盖率从 30% 提升至 97%；Palantir 风格 Object-Action-Writeback 将补货响应从 2 天缩短至 4 小时自动触发",
        "pain": "多平台 SKU 编码混乱无法统一 · 合规标签手工维护遗漏频繁 · 预测模型有了但结果无法自动触发采购 · 标签打了但没有质量监控",
    },
    "25-搜索流量工程": {
        "role": "SEO 负责人 / 运营主管",
        "role2": "CEO · 品牌负责人 · 广告投手",
        "trigger": "Listing 自然排名停在第 3 页；广告 ACoS 居高不下但自然流量没有增长；关键词研究全靠感觉没有数据支撑",
        "outcome": "系统化关键词缺口分析 + 排名因子权重建模，将目标关键词从第 3 页提升至第 1 页，自然流量提升 30-50%，广告依赖度降低",
        "pain": "不知道哪些关键词最值得投入 · 自然排名影响因子不透明 · 广告投放和自然排名互相独立没有协同 · Listing 文案优化靠经验没有数据验证",
        "platform": "Amazon SP-API · Amazon Advertising API · Helium 10 / DataDive · Merchant Words",
    },
    "23-运营财务": {
        "role": "CFO / 财务负责人",
        "role2": "CEO · 运营负责人",
        "trigger": "月度 FBA 账单 15 万但不知道哪些 SKU 在亏损；大促备货资金不够但不知道缺口多少；整体利润率 18% 但不知道是哪条产品线在拖累",
        "outcome": "SKU 级 P&L 实时可见，FBA 费用长库龄提前预警，大促现金流缺口提前识别，融资窗口精准规划",
        "pain": "FBA 费用算不清楚 · 现金流紧张不知道哪里漏了 · 哪个 SKU 真正赚钱看不见 · 财务数据滞后一个月才出来",
        "platform": "Amazon Seller Central · Amazon SP API · FBA 报告 · 多货币财务系统",
    },
}

# ---------------------------------------------------------------------------
# Business-problem → workflow quick-entry (for home page C-redesign)
# ---------------------------------------------------------------------------
BUSINESS_ENTRIES = [
    {
        "num": "01",
        "label": "防御竞品攻击 / 平台封号预防",
        "desc": "广告刷量、虚假差评、AI 推荐注入、合规封号——四条战线主动防御",
        "href": "playbooks/pb-risk-defense.html",
        "tag": "风险防御",
        "color": "#b91c1c",
        "pattern": "circuit",
        "svg_icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/></svg>',
    },
    {
        "num": "02",
        "label": "关税冲击 / 贸易政策应对",
        "desc": "72 小时内输出完整行动清单：定价调整 + 库存处置 + 供应链转移方案",
        "href": "playbooks/pb-tariff-response.html",
        "tag": "关税响应",
        "color": "#c2410c",
        "pattern": "dots",
        "svg_icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M12 3L4 7v10l8 4 8-4V7z"/><path d="M12 3v18M4 7l8 4 8-4"/></svg>',
    },
    {
        "num": "03",
        "label": "上架合规 / 关税编码优化",
        "desc": "新品上架前合规预扫描 + HTS 关税编码精准分类 + 封号风险防御三合一",
        "href": "playbooks/pb-compliance.html",
        "tag": "合规手册",
        "color": "#0369a1",
        "pattern": "grid",
        "svg_icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/><polyline points="9 15 11 17 15 13"/></svg>',
    },
    {
        "num": "04",
        "label": "提升广告 ROI / 归因准确性",
        "desc": "识别无效预算、纠正渠道归因偏差、实现因果驱动的广告优化",
        "href": "workflows/wf-b-广告优化.html",
        "tag": "广告优化",
        "color": "#7c3aed",
        "pattern": "wave",
        "svg_icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/></svg>',
    },
    {
        "num": "05",
        "label": "FBA 库存健康 / 头程优化",
        "desc": "长库龄清仓 + 头程路线成本优化 + 旺季备货计划，库存周转天数降 30%",
        "href": "playbooks/pb-fba-operations.html",
        "tag": "FBA 运营",
        "color": "#15803d",
        "pattern": "hex",
        "svg_icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M21 16V8a2 2 0 0 0-1-1.73l-7-4a2 2 0 0 0-2 0l-7 4A2 2 0 0 0 3 8v8a2 2 0 0 0 1 1.73l7 4a2 2 0 0 0 2 0l7-4A2 2 0 0 0 21 16z"/></svg>',
    },
    {
        "num": "06",
        "label": "竞品差评 → 新品机会挖掘",
        "desc": "竞品 1-3 星差评是最好的免费 R&D，新品成功率从 30% 提升到 50%",
        "href": "playbooks/pb-voc-product-loop.html",
        "tag": "竞品情报",
        "color": "#be185d",
        "pattern": "wave",
        "svg_icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><circle cx="11" cy="11" r="8"/><line x1="21" y1="21" x2="16.65" y2="16.65"/></svg>',
    },
    {
        "num": "07",
        "label": "客服 24h 自动化 / 差评防御",
        "desc": "70% 工单全自动处理，多语言覆盖，INR 欺诈退货从 35% 降至 5%",
        "href": "playbooks/pb-customer-service-agent.html",
        "tag": "客服售后",
        "color": "#0891b2",
        "pattern": "dots",
        "svg_icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/></svg>',
    },
    {
        "num": "08",
        "label": "分析用户评价 / 发现产品痛点",
        "desc": "多语言 VOC 挖掘、差评根因归类、产品改进信号提取",
        "href": "workflows/wf-c-客服分诊.html",
        "tag": "WF-C 客服",
        "color": "#6d28d9",
        "pattern": "wave",
        "svg_icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><polygon points="12 2 15.09 8.26 22 9.27 17 14.14 18.18 21.02 12 17.77 5.82 21.02 7 14.14 2 9.27 8.91 8.26 12 2"/></svg>',
    },
    {
        "num": "09",
        "label": "评估新品 / 新市场机会",
        "desc": "市场规模估算、竞品情报采集、选品可行性综合评分",
        "href": "workflows/wf-d-选品扫描.html",
        "tag": "WF-D 选品",
        "color": "#059669",
        "pattern": "grid",
        "svg_icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/></svg>',
    },
    {
        "num": "10",
        "label": "预测用户流失 / 提升 LTV",
        "desc": "Uplift 建模识别可干预用户，精准发券减少无效留存成本",
        "href": "domains/14-用户分析.html",
        "tag": "用户分析",
        "color": "#1d4ed8",
        "pattern": "dots",
        "svg_icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M17 21v-2a4 4 0 0 0-4-4H5a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><path d="M23 21v-2a4 4 0 0 0-3-3.87"/><path d="M16 3.13a4 4 0 0 1 0 7.75"/></svg>',
    },
    {
        "num": "11",
        "label": "AI Agent 替代重复性岗位",
        "desc": "供应链对账、数据分析提数、广告出价——三类岗位 70% 重复工作 Agent 覆盖",
        "href": "playbooks/pb-agent-replace.html",
        "tag": "Agent 替人",
        "color": "#0f766e",
        "pattern": "circuit",
        "svg_icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="11" width="18" height="10" rx="2"/><circle cx="12" cy="5" r="2"/><path d="M12 7v4"/><line x1="8" y1="16" x2="8" y2="16"/><line x1="12" y1="16" x2="12" y2="16"/><line x1="16" y1="16" x2="16" y2="16"/></svg>',
    },
    {
        "num": "12",
        "label": "动态定价 / A/B 实测 GMV +13%",
        "desc": "LLM 动态定价引擎，定价是乘数——精准定价 1% 比多投广告 15% 更高效",
        "href": "playbooks/pb-pricing-engine.html",
        "tag": "定价引擎",
        "color": "#b45309",
        "pattern": "grid",
        "svg_icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><line x1="12" y1="1" x2="12" y2="23"/><path d="M17 5H9.5a3.5 3.5 0 0 0 0 7h5a3.5 3.5 0 0 1 0 7H6"/></svg>',
    },
    {
        "num": "13",
        "label": "新品冷启动备货 / 预测",
        "desc": "零历史数据下的扩散曲线预测，跨市场迁移学习",
        "href": "playbooks/pb-new-product-launch.html",
        "tag": "新品冷启动",
        "color": "#7c3aed",
        "pattern": "wave",
        "svg_icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M4.5 16.5c-1.5 1.26-2 5-2 5s3.74-.5 5-2c.71-.84.7-2.13-.09-2.91a2.18 2.18 0 0 0-2.91-.09z"/><path d="m12 15-3-3a22 22 0 0 1 2-3.95A12.88 12.88 0 0 1 22 2c0 2.72-.78 7.5-6 11a22.35 22.35 0 0 1-4 2z"/><path d="M9 12H4s.55-3.03 2-4c1.62-1.08 5 0 5 0"/><path d="M12 15v5s3.03-.55 4-2c1.08-1.62 0-5 0-5"/></svg>',
    },
    {
        "num": "14",
        "label": "广告归因打架 / 渠道预算分配",
        "desc": "PVM 窗口统一 480万/年，Bayesian MMM 1000万——让四份报告说一个真相",
        "href": "playbooks/pb-attribution-unification.html",
        "tag": "全渠道归因",
        "color": "#dc2626",
        "pattern": "dots",
        "svg_icon": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><circle cx="18" cy="18" r="3"/><circle cx="6" cy="6" r="3"/><path d="M13 6h3a2 2 0 0 1 2 2v7"/><line x1="6" y1="9" x2="6" y2="21"/></svg>',
    },
]


@dataclass
class PlaybookSkill:
    skill_id: str
    title: str
    domain_key: str
    domain_dir: str
    path: str
    algorithm_summary: str = ""
    algorithm_body: str = ""      # ① 全文，供页面完整渲染（含 $$ 公式）；summary 只是其首行
    problem_solved: str = ""
    business_scenarios: list[str] = field(default_factory=list)
    scenario_paragraphs: list[str] = field(default_factory=list)
    inputs: list[str] = field(default_factory=list)
    outputs: list[str] = field(default_factory=list)
    roi: list[str] = field(default_factory=list)
    roi_figure: str = ""          # e.g. "10-20 万元"
    difficulty: str = ""          # e.g. "⭐⭐⭐☆☆"
    priority: str = ""            # e.g. "⭐⭐⭐⭐☆"
    papers: list[str] = field(default_factory=list)
    code_path: str | None = None
    code_blocks: int = 0
    code_preview: str = ""
    relations: dict[str, list[str]] = field(default_factory=dict)
    tags: list[str] = field(default_factory=list)
    topics: list[str] = field(default_factory=list)
    workflows: list[str] = field(default_factory=list)
    biz_role: str = ""
    biz_role2: str = ""
    biz_trigger: str = ""
    biz_outcome: str = ""
    biz_pain: str = ""
    biz_platform: str = ""


EVIDENCE_TYPE_LABELS = {
    "fact": "事实",
    "inference": "推断",
    "hypothesis": "假设",
    "example": "示例",
}
EVIDENCE_STATUS_LABELS = {
    "verified": "已核验",
    "review_required": "待复核",
    "awaiting_enterprise_validation": "待企业数据验证",
}
COMMERCIAL_REQUIRED_METADATA = (
    "sample",
    "baseline",
    "time_window",
    "currency",
    "method",
    "evidence_source",
)
COMMERCIAL_METADATA_LABELS = {
    "sample": "样本",
    "baseline": "基线",
    "time_window": "时间窗",
    "currency": "币种",
    "method": "计算方法",
    "evidence_source": "证据来源",
}
COMMERCIAL_REQUIRED_ADMISSION_FIELDS = (
    "owner_role",
    "owner_approved_at",
    "owner_approval_reference",
    "sanitized_no_secrets_no_customer_pii",
    "evidence_grade",
    "evidence_sha256",
)
COMMERCIAL_ALLOWED_OWNER_ROLES = {"content_owner", "business_owner"}
COMMERCIAL_ALLOWED_EVIDENCE_GRADES = {
    "L1-public-or-runtime",
    "LO-S-synthetic",
    "L2-fixture-or-dry-run",
    "L3-production-read-only",
    "L4-authorized-live",
}
COMMERCIAL_PROMOTION_EVIDENCE_GRADE = "L4-authorized-live"
COMMERCIAL_SOURCE_INTEGRITY_MARKER = "_source_integrity_verified"
COMMERCIAL_EVIDENCE_SCHEMA_VERSION = "paper2skills.commercial-claim-evidence.v2"
COMMERCIAL_EVIDENCE_REGISTRY_PATH = (
    Path(__file__).parent / "config" / "commercial_claim_evidence.json"
)


def _has_evidence_value(value: object) -> bool:
    normalized = str(value or "").strip().lower()
    return normalized not in {"", "unknown", "n/a", "none", "待补充", "未知"}


def _normalize_commercial_evidence_entries(
    claims: object, *, source: str, allow_source_integrity_marker: bool = False
) -> dict[str, dict[str, Any]]:
    """Validate evidence-only metadata without accepting status/type overrides."""
    if not isinstance(claims, dict):
        raise ValueError(f"commercial evidence claims must be an object: {source}")
    allowed_fields: set[str] = set(COMMERCIAL_REQUIRED_METADATA) | set(
        COMMERCIAL_REQUIRED_ADMISSION_FIELDS
    )
    if allow_source_integrity_marker:
        allowed_fields.add(COMMERCIAL_SOURCE_INTEGRITY_MARKER)
    normalized: dict[str, dict[str, Any]] = {}
    for raw_claim_id, raw_metadata in claims.items():
        claim_id = str(raw_claim_id).strip()
        if not claim_id or not isinstance(raw_metadata, dict):
            raise ValueError(f"invalid commercial evidence entry: {source}")
        unsupported = sorted(set(raw_metadata) - allowed_fields)
        if unsupported:
            raise ValueError(
                "unsupported commercial evidence fields for "
                f"{claim_id}: {', '.join(unsupported)}"
            )
        metadata: dict[str, Any] = {}
        for field_name, value in raw_metadata.items():
            if field_name in {
                "sanitized_no_secrets_no_customer_pii",
                COMMERCIAL_SOURCE_INTEGRITY_MARKER,
            }:
                if not isinstance(value, bool):
                    raise ValueError(
                        "commercial evidence field must be boolean: "
                        f"{claim_id}.{field_name}"
                    )
                metadata[field_name] = value
                continue
            if value is not None and not isinstance(value, str):
                raise ValueError(
                    f"commercial evidence field must be text: {claim_id}.{field_name}"
                )
            metadata[field_name] = str(value or "").strip()
        owner_role = str(metadata.get("owner_role", ""))
        if owner_role and owner_role not in COMMERCIAL_ALLOWED_OWNER_ROLES:
            raise ValueError(f"unsupported commercial evidence owner role: {claim_id}")
        evidence_grade = str(metadata.get("evidence_grade", ""))
        if evidence_grade and evidence_grade not in COMMERCIAL_ALLOWED_EVIDENCE_GRADES:
            raise ValueError(f"unsupported commercial evidence grade: {claim_id}")
        approved_at = str(metadata.get("owner_approved_at", ""))
        if approved_at:
            try:
                approved_instant = datetime.fromisoformat(
                    approved_at.replace("Z", "+00:00")
                )
            except ValueError as exc:
                raise ValueError(
                    f"invalid commercial evidence approval timestamp: {claim_id}"
                ) from exc
            if approved_instant.tzinfo is None or approved_instant.utcoffset() is None:
                raise ValueError(
                    f"commercial evidence approval timestamp requires timezone: {claim_id}"
                )
        evidence_sha256 = str(metadata.get("evidence_sha256", ""))
        if evidence_sha256:
            if not re.fullmatch(r"[0-9a-fA-F]{64}", evidence_sha256):
                raise ValueError(f"invalid commercial evidence sha256: {claim_id}")
            metadata["evidence_sha256"] = evidence_sha256.lower()
        normalized[claim_id] = metadata
    return normalized


def _verify_commercial_evidence_source(
    *, claim_id: str, entry: dict[str, Any], evidence_root: Path
) -> None:
    source_reference = str(entry.get("evidence_source", "")).strip()
    source_path_text = source_reference.split("#", 1)[0].strip()
    source_path = Path(source_path_text)
    if not source_path_text or source_path.is_absolute() or "://" in source_path_text:
        raise ValueError(f"commercial evidence source must be repository-relative: {claim_id}")

    root = evidence_root.resolve()
    try:
        resolved_source = (root / source_path).resolve(strict=True)
    except OSError as exc:
        raise ValueError(f"commercial evidence source unavailable: {claim_id}") from exc
    try:
        resolved_source.relative_to(root)
    except ValueError as exc:
        raise ValueError(
            f"commercial evidence source must stay within repository root: {claim_id}"
        ) from exc
    if not resolved_source.is_file():
        raise ValueError(f"commercial evidence source is not a file: {claim_id}")

    digest = hashlib.sha256()
    try:
        with resolved_source.open("rb") as source_file:
            for chunk in iter(lambda: source_file.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as exc:
        raise ValueError(f"commercial evidence source unreadable: {claim_id}") from exc
    if digest.hexdigest() != entry.get("evidence_sha256"):
        raise ValueError(f"commercial evidence sha256 mismatch: {claim_id}")
    if (
        claim_id == STOCKOUT_L4_CLAIM_ID
        and entry.get("evidence_grade") == COMMERCIAL_PROMOTION_EVIDENCE_GRADE
    ):
        report = validate_stockout_evidence_file(resolved_source, mode="evidence")
        if report.get("result") != STOCKOUT_L4_PASS_RESULT:
            errors = report.get("errors")
            detail = (
                "; ".join(str(item) for item in errors[:3])
                if isinstance(errors, list)
                else "invalid report"
            )
            raise ValueError(
                f"stockout L4 evidence validation failed: {claim_id}: {detail}"
            )
        admission_metadata = report.get("admission_metadata")
        if not isinstance(admission_metadata, dict):
            raise ValueError(f"stockout L4 evidence admission metadata missing: {claim_id}")
        for field_name in (
            "owner_role",
            "owner_approved_at",
            "owner_approval_reference",
            "sanitized_no_secrets_no_customer_pii",
            "evidence_grade",
        ):
            if entry.get(field_name) != admission_metadata.get(field_name):
                raise ValueError(
                    "stockout L4 owner metadata mismatch: "
                    f"{claim_id}.{field_name}"
                )
    entry[COMMERCIAL_SOURCE_INTEGRITY_MARKER] = True


def load_commercial_evidence_registry(
    path: Path = COMMERCIAL_EVIDENCE_REGISTRY_PATH,
    *,
    evidence_root: Path = BASE_DIR,
) -> dict[str, dict[str, Any]]:
    """Load the governed evidence registry; absence or schema drift fails closed."""
    if not path.is_file():
        raise ValueError(f"commercial evidence registry unavailable: {path.name}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid commercial evidence registry: {path.name}") from exc
    if not isinstance(payload, dict) or payload.get("schema_version") != (
        COMMERCIAL_EVIDENCE_SCHEMA_VERSION
    ):
        raise ValueError(f"unsupported commercial evidence registry schema: {path.name}")
    if set(payload) != {"schema_version", "claims"}:
        raise ValueError(f"unsupported commercial evidence registry keys: {path.name}")
    normalized = _normalize_commercial_evidence_entries(
        payload.get("claims"), source=path.name
    )
    for claim_id, entry in normalized.items():
        missing_fields = [
            field_name
            for field_name in (
                *COMMERCIAL_REQUIRED_METADATA,
                *COMMERCIAL_REQUIRED_ADMISSION_FIELDS,
            )
            if (
                entry.get(field_name) is not True
                if field_name == "sanitized_no_secrets_no_customer_pii"
                else not _has_evidence_value(entry.get(field_name))
            )
        ]
        if missing_fields:
            raise ValueError(
                "missing commercial evidence admission fields for "
                f"{claim_id}: {', '.join(missing_fields)}"
            )
        _verify_commercial_evidence_source(
            claim_id=claim_id, entry=entry, evidence_root=evidence_root
        )
    return normalized


def render_evidence_statement(
    *,
    statement_id: str,
    statement_type: str,
    text: str,
    source: str,
    status: str,
    boundary: str,
    surface: str,
    commercial: bool = False,
    metadata: dict[str, str] | None = None,
    compact: bool = False,
) -> str:
    """Render one shared, fail-closed statement evidence contract."""
    if statement_type not in EVIDENCE_TYPE_LABELS:
        raise ValueError(f"unsupported evidence statement type: {statement_type}")
    if status not in EVIDENCE_STATUS_LABELS:
        raise ValueError(f"unsupported evidence status: {status}")
    for field_name, value in {
        "statement_id": statement_id,
        "text": text,
        "source": source,
        "boundary": boundary,
        "surface": surface,
    }.items():
        if not _has_evidence_value(value):
            raise ValueError(f"evidence statement requires {field_name}")

    supplied_metadata = metadata or {}
    missing_fields = [
        field_name
        for field_name in COMMERCIAL_REQUIRED_METADATA
        if commercial and not _has_evidence_value(supplied_metadata.get(field_name))
    ]
    effective_status = "awaiting_enterprise_validation" if missing_fields else status
    completeness = "incomplete" if missing_fields else "complete"
    missing_html = ""
    if missing_fields:
        labels = "、".join(COMMERCIAL_METADATA_LABELS[field_name] for field_name in missing_fields)
        missing_html = (
            "<p class=\"evidence-statement-missing\">"
            f"待企业数据验证 · 缺失：{html.escape(labels)}"
            "</p>"
        )
    meta_list = (
        "<dl class=\"evidence-statement-meta\">"
        f"<div><dt>来源</dt><dd>{html.escape(source)}</dd></div>"
        f"<div><dt>适用边界</dt><dd>{html.escape(boundary)}</dd></div>"
        "</dl>"
    )
    meta_html = (
        "<details class=\"evidence-statement-details\">"
        "<summary>查看来源与边界</summary>"
        f"{meta_list}"
        "</details>"
        if compact
        else meta_list
    )

    return (
        "<article class=\"evidence-statement\" "
        "data-evidence-contract=\"paper2skills.statement.v1\" "
        f"data-statement-id=\"{html.escape(statement_id, quote=True)}\" "
        f"data-evidence-type=\"{html.escape(statement_type, quote=True)}\" "
        f"data-evidence-status=\"{html.escape(effective_status, quote=True)}\" "
        f"data-evidence-surface=\"{html.escape(surface, quote=True)}\" "
        f"data-evidence-variant=\"{'compact' if compact else 'standard'}\" "
        f"data-evidence-completeness=\"{completeness}\">"
        "<div class=\"evidence-statement-head\">"
        f"<span><small>声明类型</small>{EVIDENCE_TYPE_LABELS[statement_type]}</span>"
        f"<span><small>验证状态</small>{EVIDENCE_STATUS_LABELS[effective_status]}</span>"
        "</div>"
        f"<p class=\"evidence-statement-text\">{html.escape(text)}</p>"
        f"{meta_html}"
        f"{missing_html}"
        "</article>"
    )


def _commercial_audit_claim(
    *, claim_id: str, surface: str, text: str, source: str, boundary: str
) -> dict[str, Any]:
    return {
        "claim_id": claim_id,
        "surface": surface,
        "text": text,
        "type": "example",
        "source": source,
        "status": "awaiting_enterprise_validation",
        "applicable_boundary": boundary,
        "commercial_metadata": {field_name: None for field_name in COMMERCIAL_REQUIRED_METADATA},
        "missing_required_fields": list(COMMERCIAL_REQUIRED_METADATA),
    }


def build_commercial_claim_audit(
    skills: list[PlaybookSkill], agents: list[dict[str, Any]], *, sample_size: int = 30
) -> dict[str, Any]:
    """Build a deterministic, stratified traceability audit for commercial claims."""
    if sample_size < 30:
        raise ValueError("commercial claim audit requires at least 30 commercial claims")

    agent_claims = sorted(
        (
            _commercial_audit_claim(
                claim_id=f"{agent.get('id', '')}:roi",
                surface="agent",
                text=str(agent.get("roi", "")).strip(),
                source=f"config/agents_data.py#{agent.get('id', '')}",
                boundary="Agent capability example; not a customer result or live execution receipt.",
            )
            for agent in agents
            if _has_evidence_value(agent.get("id")) and _has_evidence_value(agent.get("roi"))
        ),
        key=lambda item: item["claim_id"],
    )
    skill_claims = sorted(
        (
            _commercial_audit_claim(
                claim_id=f"{skill.skill_id}:roi",
                surface="skill",
                text=skill.roi_figure or skill.biz_outcome,
                source=f"{skill.path}#business-value",
                boundary="Method-to-business example; not a verified customer outcome.",
            )
            for skill in skills
            if _has_evidence_value(skill.skill_id)
            and (_has_evidence_value(skill.roi_figure) or _has_evidence_value(skill.biz_outcome))
        ),
        key=lambda item: item["claim_id"],
    )

    agent_quota = min(len(agent_claims), sample_size // 3)
    selected = agent_claims[:agent_quota]
    selected.extend(skill_claims[: sample_size - len(selected)])
    if len(selected) < sample_size:
        selected.extend(agent_claims[agent_quota : agent_quota + sample_size - len(selected)])
    if len(selected) < sample_size:
        raise ValueError("commercial claim audit requires at least 30 commercial claims")

    traceable_count = sum(
        all(
            _has_evidence_value(item.get(field_name))
            for field_name in ("claim_id", "type", "source", "status", "applicable_boundary")
        )
        for item in selected
    )
    complete_count = sum(not item["missing_required_fields"] for item in selected)
    awaiting_count = sum(
        item["status"] == "awaiting_enterprise_validation" for item in selected
    )
    return {
        "schema_version": "paper2skills.commercial-claim-audit.v2",
        "sample_size": sample_size,
        "selection_method": "deterministic_stratified_agent_then_skill_by_claim_id",
        "claims": selected,
        "summary": {
            "sampled": sample_size,
            "traceability_pass_count": traceable_count,
            "commercial_metadata_complete_count": complete_count,
            "awaiting_enterprise_validation_count": awaiting_count,
            "result": (
                "pass_with_pending_validation"
                if traceable_count == sample_size
                else "fail_traceability"
            ),
        },
    }


def write_commercial_claim_audit(
    out: Path,
    skills: list[PlaybookSkill],
    agents: list[dict[str, Any]],
    *,
    sample_size: int = 30,
) -> dict[str, Any]:
    audit = build_commercial_claim_audit(skills, agents, sample_size=sample_size)
    write_file(
        out / "assets" / "evidence-audit.json",
        json.dumps(audit, ensure_ascii=False, indent=2),
    )
    return audit


COMMERCIAL_METRIC_PATTERN = re.compile(
    r"(?i)(?:ROI|ROAS|GMV|ACoS)|"
    r"[¥￥$]\s*\d|"
    r"\d(?:[\d,.]*\d)?\s*(?:%|万元|万|元|倍|天|周|月|小时|分钟|h\b)|"
    r"(?:提升|降低|减少|增长|节省|节约|年化)[^。；\n]{0,24}\d"
)


def _contains_commercial_metric(text: str) -> bool:
    return bool(COMMERCIAL_METRIC_PATTERN.search(str(text or "")))


def _missing_commercial_admission_fields(entry: dict[str, Any]) -> list[str]:
    missing: list[str] = []
    for field_name in COMMERCIAL_REQUIRED_ADMISSION_FIELDS:
        if field_name == "sanitized_no_secrets_no_customer_pii":
            if entry.get(field_name) is not True:
                missing.append(field_name)
        elif field_name == "evidence_grade":
            if entry.get(field_name) not in COMMERCIAL_ALLOWED_EVIDENCE_GRADES:
                missing.append(field_name)
        elif not _has_evidence_value(entry.get(field_name)):
            missing.append(field_name)
    if entry.get(COMMERCIAL_SOURCE_INTEGRITY_MARKER) is not True:
        missing.append("evidence_source_integrity")
    return missing


def _commercial_metric_evidence_decision(
    *,
    missing_metadata: list[str],
    missing_admission: list[str],
    evidence_grade: str,
) -> tuple[str, str, str, list[str]]:
    if missing_metadata:
        return (
            "awaiting_enterprise_validation",
            "retain_pending_validation",
            "missing_required_commercial_evidence",
            list(missing_metadata),
        )
    if missing_admission:
        return (
            "awaiting_enterprise_validation",
            "retain_pending_validation",
            "missing_commercial_evidence_admission",
            list(missing_admission),
        )
    if evidence_grade != COMMERCIAL_PROMOTION_EVIDENCE_GRADE:
        return (
            "awaiting_enterprise_validation",
            "retain_pending_validation",
            "insufficient_commercial_evidence_grade",
            [f"evidence_grade:{COMMERCIAL_PROMOTION_EVIDENCE_GRADE}"],
        )
    return (
        "verified",
        "verified_with_metadata",
        "owner_approved_reproducible_commercial_evidence",
        [],
    )


def _full_evidence_claim(
    *,
    claim_id: str,
    surface: str,
    text: str,
    statement_type: str,
    source: str,
    boundary: str,
    statement_ids: list[str],
    commercial_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Create one deterministic full-site claim record with fail-closed metadata."""
    commercial_metric = _contains_commercial_metric(text)
    supplied_metadata = commercial_metadata or {}
    normalized_metadata = {
        field_name: supplied_metadata.get(field_name) or None
        for field_name in COMMERCIAL_REQUIRED_METADATA
    }
    missing_fields = (
        [
            field_name
            for field_name in COMMERCIAL_REQUIRED_METADATA
            if not _has_evidence_value(normalized_metadata.get(field_name))
        ]
        if commercial_metric
        else []
    )
    owner_approval = {
        "owner_role": supplied_metadata.get("owner_role") or None,
        "owner_approved_at": supplied_metadata.get("owner_approved_at") or None,
        "owner_approval_reference": supplied_metadata.get("owner_approval_reference")
        or None,
        "sanitized_no_secrets_no_customer_pii": (
            supplied_metadata.get("sanitized_no_secrets_no_customer_pii") is True
        ),
    }
    evidence_grade = str(supplied_metadata.get("evidence_grade") or "L0-unverified")
    evidence_sha256 = supplied_metadata.get("evidence_sha256") or None
    source_integrity = (
        "verified"
        if supplied_metadata.get(COMMERCIAL_SOURCE_INTEGRITY_MARKER) is True
        else "unverified"
    )
    missing_admission = (
        _missing_commercial_admission_fields(supplied_metadata)
        if commercial_metric
        else []
    )
    if commercial_metric:
        status, disposition, disposition_reason, next_required = (
            _commercial_metric_evidence_decision(
                missing_metadata=missing_fields,
                missing_admission=missing_admission,
                evidence_grade=evidence_grade,
            )
        )
    else:
        status = "verified" if statement_type == "fact" else "review_required"
        disposition = "not_applicable"
        disposition_reason = "no_commercial_metric_detected"
        next_required = []
    return {
        "claim_id": claim_id,
        "surface": surface,
        "text": str(text).strip(),
        "type": statement_type,
        "source": source,
        "status": status,
        "applicable_boundary": boundary,
        "statement_ids": sorted(set(statement_ids)),
        "commercial_metric": commercial_metric,
        "commercial_metadata": normalized_metadata,
        "missing_required_fields": missing_fields,
        "commercial_owner_approval": owner_approval,
        "commercial_evidence_grade": evidence_grade,
        "commercial_evidence_sha256": evidence_sha256,
        "commercial_source_integrity": source_integrity,
        "missing_admission_fields": missing_admission,
        "commercial_disposition": disposition,
        "disposition_reason": disposition_reason,
        "next_required_evidence": next_required,
    }


def validate_commercial_claim_dispositions(
    claims: list[dict[str, Any]],
) -> dict[str, int | str]:
    """Fail closed on undisposed metrics or evidence/status contradictions."""
    errors: list[str] = []
    metric_claim_count = 0
    disposition_count = 0
    retain_pending_count = 0
    verified_with_metadata_count = 0
    for claim in claims:
        claim_id = str(claim.get("claim_id", "")).strip() or "<missing-claim-id>"
        commercial_metric = bool(claim.get("commercial_metric"))
        metadata = claim.get("commercial_metadata")
        if not isinstance(metadata, dict):
            errors.append(f"{claim_id}: commercial metadata is not an object")
            metadata = {}
        recomputed_missing = [
            field_name
            for field_name in COMMERCIAL_REQUIRED_METADATA
            if not _has_evidence_value(metadata.get(field_name))
        ]
        recorded_missing = claim.get("missing_required_fields")
        owner_approval = claim.get("commercial_owner_approval")
        if not isinstance(owner_approval, dict):
            errors.append(f"{claim_id}: commercial owner approval is not an object")
            owner_approval = {}
        evidence_grade = str(claim.get("commercial_evidence_grade") or "L0-unverified")
        admission_entry: dict[str, Any] = {
            **owner_approval,
            "evidence_grade": evidence_grade,
            "evidence_sha256": claim.get("commercial_evidence_sha256"),
            COMMERCIAL_SOURCE_INTEGRITY_MARKER: (
                claim.get("commercial_source_integrity") == "verified"
            ),
        }
        recomputed_missing_admission = (
            _missing_commercial_admission_fields(admission_entry)
            if commercial_metric
            else []
        )
        recorded_missing_admission = claim.get("missing_admission_fields")
        next_required = claim.get("next_required_evidence")
        if commercial_metric:
            metric_claim_count += 1
            if recorded_missing != recomputed_missing:
                errors.append(f"{claim_id}: missing evidence fields are inconsistent")
            if recorded_missing_admission != recomputed_missing_admission:
                errors.append(f"{claim_id}: missing admission fields are inconsistent")
            expected_status, expected_disposition, expected_reason, expected_next = (
                _commercial_metric_evidence_decision(
                    missing_metadata=recomputed_missing,
                    missing_admission=recomputed_missing_admission,
                    evidence_grade=evidence_grade,
                )
            )
            if next_required != expected_next:
                errors.append(f"{claim_id}: next required evidence is inconsistent")
            if (
                claim.get("status") != expected_status
                or claim.get("commercial_disposition") != expected_disposition
            ):
                if recomputed_missing:
                    errors.append(
                        f"{claim_id}: missing evidence cannot be promoted to verified"
                    )
                elif recomputed_missing_admission:
                    errors.append(
                        f"{claim_id}: missing admission cannot be promoted to verified"
                    )
                elif evidence_grade != COMMERCIAL_PROMOTION_EVIDENCE_GRADE:
                    errors.append(
                        f"{claim_id}: insufficient evidence grade cannot be promoted"
                    )
                else:
                    errors.append(
                        f"{claim_id}: admitted evidence requires verified disposition"
                    )
            else:
                disposition_count += 1
                if expected_disposition == "retain_pending_validation":
                    retain_pending_count += 1
                else:
                    verified_with_metadata_count += 1
            if claim.get("disposition_reason") != expected_reason:
                errors.append(f"{claim_id}: commercial disposition reason is invalid")
        else:
            has_owner_evidence = any(
                _has_evidence_value(owner_approval.get(field_name))
                for field_name in (
                    "owner_role",
                    "owner_approved_at",
                    "owner_approval_reference",
                )
            ) or owner_approval.get("sanitized_no_secrets_no_customer_pii") is True
            has_admission_evidence = (
                evidence_grade != "L0-unverified"
                or _has_evidence_value(claim.get("commercial_evidence_sha256"))
                or claim.get("commercial_source_integrity") == "verified"
            )
            if any(
                _has_evidence_value(metadata.get(field_name)) for field_name in metadata
            ) or has_owner_evidence or has_admission_evidence:
                errors.append(f"{claim_id}: evidence supplied for a non-metric claim")
            if recorded_missing or recorded_missing_admission or next_required:
                errors.append(f"{claim_id}: non-metric claim requests commercial evidence")
            if claim.get("commercial_disposition") != "not_applicable":
                errors.append(f"{claim_id}: non-metric disposition is invalid")
            if claim.get("disposition_reason") != "no_commercial_metric_detected":
                errors.append(f"{claim_id}: non-metric disposition reason is invalid")
    if errors:
        preview = "; ".join(errors[:8])
        suffix = f" (+{len(errors) - 8} more)" if len(errors) > 8 else ""
        raise ValueError(f"invalid commercial claim disposition: {preview}{suffix}")
    return {
        "commercial_metric_disposition_count": disposition_count,
        "undisposed_commercial_metric_count": metric_claim_count - disposition_count,
        "retain_pending_validation_count": retain_pending_count,
        "verified_with_metadata_count": verified_with_metadata_count,
        "commercial_disposition_result": "pass",
    }


def build_full_commercial_claim_audit(
    skills: list[PlaybookSkill],
    agents: list[dict[str, Any]],
    playbooks: list[dict[str, Any]],
    solutions: list[dict[str, Any]],
    workflows: dict[str, Any] | None = None,
    *,
    commercial_evidence: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Inventory every declared decision claim in the P0-7 governed source set."""
    claims: list[dict[str, Any]] = []
    evidence_registry = _normalize_commercial_evidence_entries(
        commercial_evidence or {},
        source="commercial_evidence",
        allow_source_integrity_marker=True,
    )

    def add_claim(**kwargs: Any) -> None:
        if _has_evidence_value(kwargs.get("text")):
            claim_id = str(kwargs.get("claim_id", ""))
            claims.append(
                _full_evidence_claim(
                    **kwargs,
                    commercial_metadata=evidence_registry.get(claim_id),
                )
            )

    for skill in sorted(skills, key=lambda item: item.skill_id):
        base_source = str(skill.path)
        card_scope = f"skill:{skill.skill_id}:card-scope"
        for field_name, statement_type, statement_id, boundary in (
            (
                "problem_solved",
                "inference",
                f"{skill.skill_id}:problem",
                "论文方法到业务问题的项目侧映射，不自动证明客户根因。",
            ),
            (
                "biz_trigger",
                "inference",
                f"{skill.skill_id}:problem",
                "业务触发条件是项目侧场景映射，需以企业数据复核。",
            ),
            (
                "roi_figure",
                "example",
                f"{skill.skill_id}:commercial-example",
                "方法估算或场景示例，不等于客户结果或收益承诺。",
            ),
            (
                "biz_outcome",
                "example",
                f"{skill.skill_id}:commercial-example",
                "示例目标缺少企业样本、基线与计算回执。",
            ),
        ):
            add_claim(
                claim_id=f"skill:{skill.skill_id}:{field_name}",
                surface="skill",
                text=getattr(skill, field_name, ""),
                statement_type=statement_type,
                source=f"{base_source}#{field_name}",
                boundary=boundary,
                statement_ids=[statement_id, card_scope],
            )

    for agent in sorted(agents, key=lambda item: str(item.get("id", ""))):
        agent_id = str(agent.get("id", "")).strip()
        if not agent_id:
            continue
        for field_name, statement_type in (("desc", "inference"), ("roi", "example")):
            add_claim(
                claim_id=f"agent:{agent_id}:{field_name}",
                surface="agent",
                text=agent.get(field_name, ""),
                statement_type=statement_type,
                source=f"config/agents_data.py#{agent_id}.{field_name}",
                boundary="能力定义不构成在线执行结果、客户案例或收益承诺。",
                statement_ids=[f"{agent_id}:commercial-example"],
            )

    for playbook in sorted(playbooks, key=lambda item: str(item.get("id", ""))):
        playbook_id = str(playbook.get("id", "")).strip()
        if not playbook_id:
            continue
        statement_id = f"playbook:{playbook_id}:commercial-scope"
        source_prefix = f"config/playbooks_data.py#{playbook_id}"
        boundary = "手册中的问题、步骤、时效与收益均为配置侧示例，需企业数据复核。"
        for field_name in ("desc", "intro"):
            add_claim(
                claim_id=f"playbook:{playbook_id}:{field_name}",
                surface="playbook",
                text=playbook.get(field_name, ""),
                statement_type="example",
                source=f"{source_prefix}.{field_name}",
                boundary=boundary,
                statement_ids=[statement_id],
            )
        for index, callout in enumerate(playbook.get("roi_callout", [])):
            label = str(callout.get("label", "")).strip()
            value = str(callout.get("value", "")).strip()
            add_claim(
                claim_id=f"playbook:{playbook_id}:roi_callout:{index}",
                surface="playbook",
                text=f"{label}：{value}" if label else value,
                statement_type="example",
                source=f"{source_prefix}.roi_callout[{index}]",
                boundary=boundary,
                statement_ids=[statement_id],
            )
        for index, outcome in enumerate(playbook.get("outcomes", [])):
            add_claim(
                claim_id=f"playbook:{playbook_id}:outcomes:{index}",
                surface="playbook",
                text=outcome,
                statement_type="example",
                source=f"{source_prefix}.outcomes[{index}]",
                boundary=boundary,
                statement_ids=[statement_id],
            )
        for step_index, step in enumerate(playbook.get("steps", [])):
            for field_name in ("step", "problem", "data", "output"):
                add_claim(
                    claim_id=f"playbook:{playbook_id}:steps:{step_index}:{field_name}",
                    surface="playbook",
                    text=step.get(field_name, ""),
                    statement_type="example",
                    source=f"{source_prefix}.steps[{step_index}].{field_name}",
                    boundary=boundary,
                    statement_ids=[statement_id],
                )
            for skill_index, skill_ref in enumerate(step.get("skills", [])):
                add_claim(
                    claim_id=(
                        f"playbook:{playbook_id}:steps:{step_index}:"
                        f"skills:{skill_index}:why"
                    ),
                    surface="playbook",
                    text=skill_ref.get("why", ""),
                    statement_type="example",
                    source=(
                        f"{source_prefix}.steps[{step_index}]."
                        f"skills[{skill_index}].why"
                    ),
                    boundary=boundary,
                    statement_ids=[statement_id],
                )

    for workflow in sorted(
        (workflows or {}).values(), key=lambda item: str(item.get("id", ""))
    ):
        workflow_id = str(workflow.get("id", "")).strip()
        if not workflow_id:
            continue
        statement_id = f"workflow:{workflow_id}:commercial-scope"
        source_path = str(workflow.get("_source_path", "")).strip() or (
            "paper2skills-skills/paper-workflow/definitions/"
            f"{workflow_id}.yaml"
        )
        boundary = (
            "决策路径、阈值、时效、收益与 Skill 角色均为配置候选，"
            "不是企业执行结果或客户回执。"
        )
        add_claim(
            claim_id=f"workflow:{workflow_id}:description",
            surface="workflow",
            text=workflow.get("description", ""),
            statement_type="example",
            source=f"{source_path}#description",
            boundary=boundary,
            statement_ids=[statement_id],
        )
        for outcome_index, outcome in enumerate(workflow.get("outcomes", [])):
            add_claim(
                claim_id=f"workflow:{workflow_id}:outcomes:{outcome_index}",
                surface="workflow",
                text=outcome,
                statement_type="example",
                source=f"{source_path}#outcomes[{outcome_index}]",
                boundary=boundary,
                statement_ids=[statement_id],
            )
        for step_index, step in enumerate(workflow.get("steps", [])):
            add_claim(
                claim_id=f"workflow:{workflow_id}:steps:{step_index}:context",
                surface="workflow",
                text=step.get("context", ""),
                statement_type="example",
                source=f"{source_path}#steps[{step_index}].context",
                boundary=boundary,
                statement_ids=[statement_id],
            )
            for skill_index, skill_ref in enumerate(step.get("skills", [])):
                add_claim(
                    claim_id=(
                        f"workflow:{workflow_id}:steps:{step_index}:"
                        f"skills:{skill_index}:role"
                    ),
                    surface="workflow",
                    text=skill_ref.get("role", ""),
                    statement_type="example",
                    source=(
                        f"{source_path}#steps[{step_index}]."
                        f"skills[{skill_index}].role"
                    ),
                    boundary=boundary,
                    statement_ids=[statement_id],
                )
            for branch_index, branch in enumerate(step.get("branches", [])):
                add_claim(
                    claim_id=(
                        f"workflow:{workflow_id}:steps:{step_index}:"
                        f"branches:{branch_index}:condition"
                    ),
                    surface="workflow",
                    text=branch.get("condition", ""),
                    statement_type="example",
                    source=(
                        f"{source_path}#steps[{step_index}]."
                        f"branches[{branch_index}].condition"
                    ),
                    boundary=boundary,
                    statement_ids=[statement_id],
                )
                for skill_index, skill_ref in enumerate(branch.get("skills", [])):
                    add_claim(
                        claim_id=(
                            f"workflow:{workflow_id}:steps:{step_index}:"
                            f"branches:{branch_index}:skills:{skill_index}:role"
                        ),
                        surface="workflow",
                        text=skill_ref.get("role", ""),
                        statement_type="example",
                        source=(
                            f"{source_path}#steps[{step_index}]."
                            f"branches[{branch_index}].skills[{skill_index}].role"
                        ),
                        boundary=boundary,
                        statement_ids=[statement_id],
                    )
    for solution in sorted(solutions, key=lambda item: str(item.get("id", ""))):
        solution_id = str(solution.get("id", "")).strip()
        if not solution_id:
            continue
        statement_id = f"solution:{solution_id}:commercial-scope"
        source_prefix = f"builders/solutions_data.py#{solution_id}"
        boundary = "方案架构、路线图、时效与收益均为候选设计，不是客户交付回执。"
        for field_name in ("subtitle", "summary", "roi_headline"):
            add_claim(
                claim_id=f"solution:{solution_id}:{field_name}",
                surface="solution",
                text=solution.get(field_name, ""),
                statement_type="example",
                source=f"{source_prefix}.{field_name}",
                boundary=boundary,
                statement_ids=[statement_id],
            )
        for index, layer in enumerate(solution.get("layers", [])):
            add_claim(
                claim_id=f"solution:{solution_id}:layers:{index}:desc",
                surface="solution",
                text=layer.get("desc", ""),
                statement_type="example",
                source=f"{source_prefix}.layers[{index}].desc",
                boundary=boundary,
                statement_ids=[statement_id],
            )
        for index, phase in enumerate(solution.get("phases", [])):
            for field_name in ("duration", "action", "roi"):
                add_claim(
                    claim_id=f"solution:{solution_id}:phases:{index}:{field_name}",
                    surface="solution",
                    text=phase.get(field_name, ""),
                    statement_type="example",
                    source=f"{source_prefix}.phases[{index}].{field_name}",
                    boundary=boundary,
                    statement_ids=[statement_id],
                )
        for index, trap in enumerate(solution.get("traps", [])):
            add_claim(
                claim_id=f"solution:{solution_id}:traps:{index}:desc",
                surface="solution",
                text=trap.get("desc", ""),
                statement_type="inference",
                source=f"{source_prefix}.traps[{index}].desc",
                boundary=boundary,
                statement_ids=[statement_id],
            )

    static_claims = [
        (
            "static:homepage-diagnosis-contract",
            "homepage",
            "首页只组织证据计划、数据缺口与人工确认边界；接口失败时不生成替代结论。",
            "fact",
            "paper2skills-services/app.py#DiagnosisRequest",
            "仅证明本地候选契约；生产可用性仍以能力真值为准。",
            ["homepage:diagnosis-contract"],
        ),
        (
            "static:skill-index-boundary",
            "skill-card",
            "索引卡中的业务映射和量化结果属于待验证内容。",
            "fact",
            "build_playbook.py#render_skill_card",
            "卡片用于检索，不构成客户效果证明。",
            ["skills:index:commercial-scope"],
        ),
        (
            "static:search-preview-boundary",
            "search-preview",
            "搜索预览只复述 Skill 的待验证业务映射。",
            "fact",
            "build_playbook.py#build_search_js",
            "搜索排序和预览不验证根因、ROI 或客户结果。",
            ["skills:index:commercial-scope"],
        ),
        (
            "static:playbook-index-boundary",
            "playbook",
            "场景手册索引中的预期 ROI 属于待企业数据验证示例。",
            "example",
            "config/playbooks_data.py#TOB_PLAYBOOKS",
            "索引文案不代表已经执行或取得收益。",
            ["playbook:index:commercial-scope"],
        ),
        (
            "static:solution-index-boundary",
            "solution",
            "方案库索引中的收益与路线图属于候选设计。",
            "example",
            "builders/solutions_data.py#SOLUTIONS_CATALOG",
            "方案卡不是合同、SLA 或客户交付回执。",
            ["solution:index:commercial-scope"],
        ),
        (
            "static:ai-roadmap-boundary",
            "ai-roadmap",
            "旧路线图中的量化收益、客户案例与岗位替代叙事暂停公开。",
            "example",
            "build_playbook.py#render_roadmap_page",
            "恢复发布前必须补齐样本、基线、时间窗、币种、方法与来源。",
            ["ai-roadmap:commercial-scope"],
        ),
        (
            "static:chat-capability-boundary",
            "chat",
            "对话页只展示失败关闭的产品结构。",
            "fact",
            "paper2skills-services/capabilities.json#chat_analysis",
            "只证明受控构建中的能力契约，不证明生产服务可用。",
            ["chat:capability-boundary"],
        ),
        (
            "static:domain-taxonomy-boundary",
            "domain-index",
            "领域页展示受控构建中的分类与数量。",
            "fact",
            "build-report.json#domains",
            "分类与数量不是客户覆盖率或商业效果。",
            ["domains:index:taxonomy-boundary"],
        ),
        (
            "static:topic-taxonomy-boundary",
            "topic-index",
            "专题页展示受控构建中的跨域聚合分类。",
            "fact",
            "build_playbook.py#render_topic_index_page",
            "分类与数量不是客户覆盖率或商业效果。",
            ["topics:index:taxonomy-boundary"],
        ),
        (
            "static:workflow-index-boundary",
            "workflow-index",
            "工作流索引只汇总待企业复核的配置候选。",
            "example",
            "paper2skills-skills/paper-workflow/definitions/*.yaml",
            "不构成已执行流程、客户采用或收益证明。",
            ["workflows:index:commercial-scope"],
        ),
        (
            "static:playbook-progress-boundary",
            "playbook-progress",
            "进度看板只读取当前浏览器中的本地进度。",
            "fact",
            "build_playbook.py#_render_playbook_progress_page",
            "不证明服务端执行、客户采用或业务结果。",
            ["playbook-progress:local-state-boundary"],
        ),
        (
            "static:pricing-capability-boundary",
            "pricing",
            "接入页只陈述当前公开体验和受控试点边界。",
            "fact",
            "paper2skills-services/capabilities.json",
            "不是购买合同、自动开通承诺或 SLA。",
            ["pricing:capability-boundary"],
        ),
        (
            "static:privacy-retention-contract",
            "privacy",
            "隐私页中的应用级保留规则来自受控源代码契约。",
            "fact",
            "paper2skills-services/app.py#retention-contract",
            "不覆盖尚无生产回执的代理、安全或基础设施日志。",
            ["privacy:retention-contract"],
        ),
    ]
    for claim_id, surface, text, statement_type, source, boundary, statement_ids in static_claims:
        add_claim(
            claim_id=claim_id,
            surface=surface,
            text=text,
            statement_type=statement_type,
            source=source,
            boundary=boundary,
            statement_ids=statement_ids,
        )
    for playbook in sorted(playbooks, key=lambda item: str(item.get("id", ""))):
        playbook_id = str(playbook.get("id", "")).strip()
        if playbook_id:
            add_claim(
                claim_id=f"static:playbook:{playbook_id}:lead-capture",
                surface="playbook",
                text="预约 30 分钟 ROI 测算与 24h 回复均为接洽流程文案。",
                statement_type="example",
                source="build_playbook.py#render_tob_playbook.lead-capture",
                boundary="不构成免费服务、响应时效或收益承诺。",
                statement_ids=[f"playbook:{playbook_id}:commercial-scope"],
            )
    for solution in sorted(solutions, key=lambda item: str(item.get("id", ""))):
        solution_id = str(solution.get("id", "")).strip()
        if solution_id:
            add_claim(
                claim_id=f"static:solution:{solution_id}:roadmap-boundary",
                surface="solution",
                text="实施阶段和时间线是候选路线图。",
                statement_type="example",
                source="build_playbook.py#render_solution_detail",
                boundary="不构成交付周期、SLA 或客户项目计划。",
                statement_ids=[f"solution:{solution_id}:commercial-scope"],
            )

    claims.sort(key=lambda item: item["claim_id"])
    claim_ids = [item["claim_id"] for item in claims]
    if len(claim_ids) != len(set(claim_ids)):
        raise ValueError("full commercial claim audit contains duplicate claim ids")
    unknown_evidence_ids = sorted(set(evidence_registry) - set(claim_ids))
    if unknown_evidence_ids:
        preview = ", ".join(unknown_evidence_ids[:8])
        suffix = (
            f" (+{len(unknown_evidence_ids) - 8} more)"
            if len(unknown_evidence_ids) > 8
            else ""
        )
        raise ValueError(f"unknown commercial evidence claim ids: {preview}{suffix}")
    disposition_summary = validate_commercial_claim_dispositions(claims)
    traceability_pass_count = sum(
        all(
            _has_evidence_value(item.get(field_name))
            for field_name in (
                "claim_id",
                "type",
                "source",
                "status",
                "applicable_boundary",
            )
        )
        and bool(item.get("statement_ids"))
        for item in claims
    )
    metric_claim_count = sum(bool(item["commercial_metric"]) for item in claims)
    awaiting_count = sum(
        item["status"] == "awaiting_enterprise_validation" for item in claims
    )
    complete_count = sum(
        bool(item["commercial_metric"]) and not item["missing_required_fields"]
        for item in claims
    )
    admission_complete_count = sum(
        bool(item["commercial_metric"]) and not item["missing_admission_fields"]
        for item in claims
    )
    if traceability_pass_count != len(claims):
        result = "fail_traceability"
    elif awaiting_count:
        result = "pass_with_all_metrics_disposed_pending_validation"
    else:
        result = "pass_all_metrics_verified_with_metadata"
    return {
        "schema_version": "paper2skills.commercial-claim-audit.v5",
        "audit_mode": "full_declared_claim_set",
        "declared_scope": [
            "homepage_static_contract",
            "skill_problem_roi_trigger_outcome",
            "agent_description_roi",
            "playbook_description_steps_outcomes_roi",
            "workflow_decision_assertions",
            "solution_summary_layers_phases_traps_roi",
            "ai_roadmap_evidence_hold",
            "manual_residual_page_boundaries",
            "search_preview_contract",
        ],
        "claims": claims,
        "summary": {
            "total_claim_count": len(claims),
            "traceability_pass_count": traceability_pass_count,
            "commercial_metric_claim_count": metric_claim_count,
            "commercial_metadata_complete_count": complete_count,
            "commercial_admission_complete_count": admission_complete_count,
            "awaiting_enterprise_validation_count": awaiting_count,
            "review_required_count": sum(
                item["status"] == "review_required" for item in claims
            ),
            "verified_count": sum(item["status"] == "verified" for item in claims),
            "statement_scope_count": len(
                {
                    statement_id
                    for item in claims
                    for statement_id in item["statement_ids"]
                }
            ),
            **disposition_summary,
            "result": result,
        },
    }


def validate_generated_evidence_coverage(
    out: Path, audit: dict[str, Any]
) -> dict[str, Any]:
    """Fail closed unless every declared static statement scope is rendered."""
    required = {
        str(statement_id)
        for claim in audit.get("claims", [])
        for statement_id in claim.get("statement_ids", [])
        if _has_evidence_value(statement_id)
    }
    rendered: set[str] = set()
    statement_pattern = re.compile(r"data-statement-id=(?:\"([^\"]+)\"|'([^']+)')")
    for html_path in sorted(out.rglob("*.html")):
        content = html_path.read_text(encoding="utf-8", errors="strict")
        for match in statement_pattern.finditer(content):
            rendered.add(match.group(1) or match.group(2))
    missing = sorted(required - rendered)
    if missing:
        preview = ", ".join(missing[:8])
        raise ValueError(
            f"missing evidence statement scopes: {preview}"
            + (f" (+{len(missing) - 8} more)" if len(missing) > 8 else "")
        )
    return {
        "required_statement_scope_count": len(required),
        "rendered_statement_scope_count": len(required & rendered),
        "missing_statement_scope_count": 0,
        "result": "pass",
    }


class _VisibleHTMLText(HTMLParser):
    """Extract user-visible HTML text while excluding code and vector assets."""

    _IGNORED_TAGS = {"script", "style", "template", "svg"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._ignored_depth = 0
        self.parts: list[str] = []

    def handle_starttag(
        self, tag: str, attrs: list[tuple[str, str | None]]
    ) -> None:
        del attrs
        if tag.lower() in self._IGNORED_TAGS:
            self._ignored_depth += 1

    def handle_startendtag(
        self, tag: str, attrs: list[tuple[str, str | None]]
    ) -> None:
        del tag, attrs

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in self._IGNORED_TAGS and self._ignored_depth:
            self._ignored_depth -= 1

    def handle_data(self, data: str) -> None:
        if not self._ignored_depth and data.strip():
            self.parts.append(data.strip())

    @property
    def text(self) -> str:
        return " ".join(self.parts)


def audit_generated_residual_metrics(out: Path) -> dict[str, Any]:
    """Fail closed when visible metric-bearing HTML lacks an evidence scope."""
    metric_pages: list[dict[str, Any]] = []
    html_paths = sorted(out.rglob("*.html"))
    contract_pattern = re.compile(
        r"data-evidence-contract=(?:\"paper2skills\.statement\.v1\"|"
        r"'paper2skills\.statement\.v1')"
    )
    statement_pattern = re.compile(r"data-statement-id=(?:\"([^\"]+)\"|'([^']+)')")
    for html_path in html_paths:
        content = html_path.read_text(encoding="utf-8", errors="strict")
        parser = _VisibleHTMLText()
        parser.feed(content)
        parser.close()
        matches = [
            match.group(0).strip()
            for match in COMMERCIAL_METRIC_PATTERN.finditer(parser.text)
        ]
        if not matches:
            continue
        statement_ids = sorted(
            {
                match.group(1) or match.group(2)
                for match in statement_pattern.finditer(content)
            }
        )
        metric_pages.append(
            {
                "path": html_path.relative_to(out).as_posix(),
                "metric_tokens": sorted(set(matches)),
                "evidence_contract_present": bool(contract_pattern.search(content)),
                "statement_ids": statement_ids,
            }
        )

    unscoped = [
        item for item in metric_pages if not item["evidence_contract_present"]
    ]
    result = {
        "schema_version": "paper2skills.residual-metric-audit.v1",
        "audit_mode": "all_generated_visible_html",
        "html_page_count": len(html_paths),
        "metric_page_count": len(metric_pages),
        "scoped_metric_page_count": len(metric_pages) - len(unscoped),
        "unscoped_metric_page_count": len(unscoped),
        "metric_pages": metric_pages,
        "result": "pass" if not unscoped else "fail_unscoped_metric_pages",
    }
    if unscoped:
        preview = ", ".join(item["path"] for item in unscoped[:8])
        raise ValueError(
            f"unscoped metric pages: {preview}"
            + (f" (+{len(unscoped) - 8} more)" if len(unscoped) > 8 else "")
        )
    return result


def write_full_commercial_claim_audit(out: Path, audit: dict[str, Any]) -> None:
    write_file(
        out / "assets" / "evidence-audit.json",
        json.dumps(audit, ensure_ascii=False, indent=2),
    )


def slugify(value: str) -> str:
    value = re.sub(r"^Skill-", "", value)
    value = re.sub(r"[^A-Za-z0-9\u4e00-\u9fff_-]+", "-", value)
    return value.strip("-").lower() or "item"


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def parse_frontmatter(text: str) -> tuple[dict[str, str], str]:
    if not text.startswith("---\n"):
        return {}, text
    end = text.find("\n---", 4)
    if end == -1:
        return {}, text
    raw = text[4:end]
    body = text[end + 4:]
    data: dict[str, str] = {}
    for line in raw.splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        data[key.strip()] = value.strip().strip('"')
    return data, body


def section_map(body: str) -> dict[str, str]:
    """Build section_key → content dict using normalised title matching."""
    matches = list(re.finditer(r"^##\s+(.+?)\s*$", body, re.MULTILINE))
    sections: dict[str, str] = {}
    for idx, match in enumerate(matches):
        raw_title = match.group(1).strip()
        norm = _norm_title(raw_title)
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(body)
        content = body[start:end].strip()
        for key, names in SECTION_KEYS.items():
            if any(name in norm for name in names):
                # Keep first match per key (highest in document)
                if key not in sections:
                    sections[key] = content
    return sections


def first_nonempty_line(text: str, fallback: str = "") -> str:
    for line in text.splitlines():
        clean = re.sub(r"[#>*`\-]+", "", line).strip()
        if clean and not clean.startswith("|") and len(clean) > 8:
            return clean[:220]
    return fallback


def _clean_problem_solved(text: str, skill_id: str = "") -> str:
    text = re.sub(r"^[：:。\s]+", "", text).strip()
    text = re.sub(r"^\*\*\s*[：:]?\s*", "", text).strip()
    text = re.sub(r"^是\s*[：:]\s*", "", text).strip()
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text).strip()
    text = re.sub(r"\*\*\.?$", "", text).strip()
    text = re.sub(r"\*\*", "", text).strip()
    text = re.sub(r"\$\$.*?\$\$", "", text, flags=re.DOTALL).strip()
    text = re.sub(r"[：:]\s*$", "", text).strip()
    return text[:280]


def first_bold_sentence(text: str, fallback: str = "") -> str:
    """Extract problem statement: prefer labelled 核心问题/业务问题 paragraph, then first clean sentence."""
    for marker in ("核心问题", "业务问题", "核心挑战", "解决的核心问题", "核心痛点"):
        m = re.search(r"(?:" + marker + r")[：:\s]*([^\n。！？]{20,300}[。！？\n]?)", text)
        if m:
            clean = re.sub(r"\*\*(.+?)\*\*", r"\1", m.group(1)).strip()
            if len(clean) > 20:
                return clean[:250]
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or stripped.startswith("```") or stripped.startswith("|"):
            continue
        clean = re.sub(r"\*\*(.+?)\*\*", r"\1", stripped)
        clean = re.sub(r"\*(.+?)\*", r"\1", clean)
        clean = re.sub(r"\[\[([^\]]+)\]\]", r"\1", clean)
        clean = re.sub(r"^\$\$.*", "", clean).strip()
        clean = re.sub(r"^[-*>]+\s*", "", clean).strip()
        if len(clean) > 30:
            return clean[:250]
    return fallback


def extract_title(frontmatter: dict[str, str], body: str, skill_id: str) -> str:
    if frontmatter.get("title"):
        return frontmatter["title"]
    for line in body.splitlines()[:30]:
        if line.startswith("# Skill Card:"):
            return line.split(":", 1)[1].strip()
        if line.startswith("# "):
            return line[2:].strip()
    return skill_id


def display_title(title: str, skill_id: str) -> str:
    if title == skill_id and skill_id.startswith("Skill-"):
        return skill_id[len("Skill-"):].replace("-", " ").strip()
    return title


def extract_list_snippets(text: str, limit: int = 6) -> list[str]:
    snippets: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith(("- ", "* ")):
            clean = re.sub(r"\[\[([^\]]+)\]\]", r"\1", stripped[2:]).strip()
            # skip relation / paper reference lines
            if len(clean) > 8 and not clean.startswith("**前置") and not clean.startswith("**组合"):
                snippets.append(clean[:180])
        if len(snippets) >= limit:
            break
    return snippets


IO_INPUT_LABELS: tuple[str, ...] = ("数据要求", "数据需求", "输入数据", "输入", "需要")
IO_OUTPUT_LABELS: tuple[str, ...] = ("预期产出", "预期输出", "输出数据", "输出", "交付物")
_IO_FIELD_BY_LABEL: dict[str, str] = {
    **{label: "input" for label in IO_INPUT_LABELS},
    **{label: "output" for label in IO_OUTPUT_LABELS},
}
_IO_LABEL_ALT = "|".join(
    sorted((re.escape(label) for label in _IO_FIELD_BY_LABEL), key=len, reverse=True)
)
_IO_PAREN = r"(?:\s*[（(][^）)\n]{0,20}[）)])?"
_IO_LABEL_PATTERNS = tuple(
    re.compile(pattern)
    for pattern in (
        rf"^\*\*(?P<label>{_IO_LABEL_ALT}){_IO_PAREN}(?P<colon>[：:])\*\*\s*(?P<value>.*)$",
        rf"^\*\*(?P<label>{_IO_LABEL_ALT}){_IO_PAREN}\*\*\s*(?P<colon>[：:])\s*(?P<value>.*)$",
        rf"^\*\*(?P<label>{_IO_LABEL_ALT}){_IO_PAREN}\*\*\s*$",
        rf"^(?P<label>{_IO_LABEL_ALT}){_IO_PAREN}(?P<colon>[：:])\s*(?P<value>.*)$",
    )
)
_IO_HEADING_RE = re.compile(
    rf"^(?:\*\*)?(?P<label>{_IO_LABEL_ALT}){_IO_PAREN}(?:\*\*)?\s*[：:]?\s*$"
)
_IO_FENCE_RE = re.compile(r"^(?P<indent>[ \t]*)(?P<fence>`{3,}|~{3,})(?P<info>.*)$")
_IO_HEADING_LINE_RE = re.compile(r"^(?P<level>#{1,6})\s+(?P<title>.+?)\s*$")
_IO_BULLET_RE = re.compile(r"^(?P<indent>[ \t]*)(?P<bullet>[-*+])\s+(?P<body>.+)$")


def _clean_io_item(raw: str, limit: int) -> str:
    text = raw.strip()
    text = re.sub(r"\[\[([^\]|]+)\|([^\]]+)\]\]", r"\2", text)
    text = re.sub(r"\[\[([^\]]+)\]\]", r"\1", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
    text = re.sub(r"(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)", r"\1", text)
    text = text.replace("`", "")
    text = re.sub(r"\s+", " ", text).strip()
    return text[:limit].strip()


def _match_io_label(text: str) -> tuple[str, str] | None:
    for pattern in _IO_LABEL_PATTERNS:
        match = pattern.match(text)
        if match:
            return _IO_FIELD_BY_LABEL[match.group("label")], (match.groupdict().get("value") or "")
    return None


def _heading_io_field(raw_title: str) -> str | None:
    match = _IO_HEADING_RE.match(raw_title.strip())
    if not match:
        return None
    return _IO_FIELD_BY_LABEL[match.group("label")]


def extract_labeled_io(
    text: str,
    limit: int = 5,
    item_limit: int = 180,
) -> tuple[list[str], list[str]]:
    """Extract explicit input/output labels from a Markdown body.

    Only line-anchored labels (bullet, bold/plain label, or exact heading)
    count; unlabeled lists never become I/O. Fenced code is ignored so Python
    comments and install snippets are not mistaken for data contracts.
    """
    collected: dict[str, list[str]] = {"input": [], "output": []}
    active: tuple[str, str, int] | None = None  # field, anchor kind, indent or heading level

    def add(field: str, raw: str) -> None:
        item = _clean_io_item(raw, item_limit)
        if item and len(collected[field]) < limit:
            collected[field].append(item)

    fence: tuple[str, int] | None = None
    for line in text.splitlines():
        fence_match = _IO_FENCE_RE.match(line)
        if fence_match:
            char = fence_match.group("fence")[0]
            run = len(fence_match.group("fence"))
            if fence is None:
                fence = (char, run)
            elif char == fence[0] and run >= fence[1] and not fence_match.group("info").strip():
                fence = None
            continue
        if fence is not None or not line.strip():
            continue

        heading_match = _IO_HEADING_LINE_RE.match(line)
        if heading_match:
            field = _heading_io_field(heading_match.group("title"))
            level = len(heading_match.group("level"))
            if field:
                active = (field, "heading", level)
            elif active is None or active[1] != "heading" or level <= active[2]:
                active = None
            continue

        bullet_match = _IO_BULLET_RE.match(line)
        if bullet_match:
            indent = len(bullet_match.group("indent").expandtabs(4))
            body = bullet_match.group("body").strip()
            parsed = _match_io_label(body)
            if parsed:
                field, value = parsed
                active = (field, "bullet", indent)
                add(field, value)
                continue
            if active is None:
                continue
            field, anchor, anchor_indent = active
            if (anchor == "bullet" and indent <= anchor_indent) or (
                anchor == "bold" and indent <= anchor_indent
                and re.match(r"^\*\*[^*\n]+(?:\*\*\s*[：:]|[：:]\*\*)", body)
            ):
                active = None
                continue
            add(field, body)
            continue

        parsed = _match_io_label(line.strip())
        if parsed:
            field, value = parsed
            active = (field, "bold", len(line) - len(line.lstrip()))
            add(field, value)
            continue
        if active is not None:
            _, anchor, anchor_indent = active
            if re.match(r"^\*\*[^*\n]+(?:\*\*\s*[：:]|[：:]\*\*)", line.strip()) or (
                anchor in ("bold", "bullet")
                and len(line) - len(line.lstrip()) <= anchor_indent
            ):
                active = None

    return collected["input"], collected["output"]


def extract_scenario_paragraphs(text: str, limit: int = 3) -> list[str]:
    """Extract meaningful prose paragraphs from the scenario section."""
    paras: list[str] = []
    # Split on double newline, skip headers and code blocks
    in_code = False
    buf: list[str] = []
    for line in text.splitlines():
        if line.strip().startswith("```"):
            in_code = not in_code
            continue
        if in_code:
            continue
        if line.startswith("#"):
            continue
        if line.strip() == "":
            chunk = " ".join(buf).strip()
            if len(chunk) > 20:
                # clean markdown formatting
                chunk = re.sub(r"\[\[([^\]]+)\]\]", r"\1", chunk)
                chunk = re.sub(r"\*\*(.+?)\*\*", r"\1", chunk)
                chunk = re.sub(r"\*(.+?)\*", r"\1", chunk)
                chunk = re.sub(r"\[(.+?)\]\(.+?\)", r"\1", chunk)
                paras.append(chunk[:300])
            buf = []
        else:
            buf.append(line.strip())
    if buf:
        chunk = " ".join(buf).strip()
        if len(chunk) > 20:
            paras.append(chunk[:300])
    return [p for p in paras if len(p) > 20][:limit]


def extract_roi(value_text: str) -> tuple[str, str, str]:
    """
    Parse the ⑤ 商业价值 section.
    Returns (roi_figure, difficulty_stars, priority_stars).
    """
    roi_figure = ""
    difficulty = ""
    priority = ""

    # Format A: "- **ROI**：10-20 万元 | **难度**：⭐⭐⭐☆☆ | **优先级**：⭐⭐⭐⭐☆"
    inline = re.search(
        r"(?:ROI|年化)[：:]\s*([^\|*\n]{3,30})"
        r"(?:[^|]*\|[^|]*难度[：:]\s*([⭐☆]{3,6}))?",
        value_text,
    )
    if inline:
        roi_figure = inline.group(1).strip().rstrip("|").strip()
        if inline.group(2):
            difficulty = inline.group(2).strip()

    # Format B: "年化：**XX万元**"
    if not roi_figure:
        m = re.search(r"(?:年化|增收)[：:]\s*\*?\*?([^\n*]{3,30})", value_text)
        if m:
            roi_figure = m.group(1).strip()

    # Format C: bullet "- 避免损失：xxx，节省 30 万元"
    if not roi_figure:
        m = re.search(r"-\s[^\n]{0,40}(?:节省|节约|增收|创造)[^\n]{0,20}(\d[\d,\.\-]*\s*万元)", value_text)
        if m:
            roi_figure = m.group(1).strip()

    # Format D: bare "¥XX万" anywhere
    if not roi_figure:
        m = re.search(r"(\d[\d,\.\-]+\s*万(?:元|\/月|\/年)?)", value_text)
        if m:
            roi_figure = m.group(1).strip()

    # Format E: table row "| ROI预估 | xxx |" or "| 核心收益 | xxx |"
    if not roi_figure:
        m = re.search(r"\|\s*(?:ROI预估|年化收益|核心收益|节省成本)[^\|]*\|\s*([^\|\n]{3,60})\|", value_text)
        if m:
            roi_figure = re.sub(r"\*\*(.+?)\*\*", r"\1", m.group(1)).strip()[:40]

    # Difficulty: table "| 实现难度 | ⭐⭐⭐ |"
    if not difficulty:
        m = re.search(r"(?:实现)?难度[^|]*\|\s*([⭐☆]{3,6})", value_text)
        if m:
            difficulty = m.group(1).strip()
    # Difficulty: bold "**实施难度**：⭐⭐⭐☆☆"
    if not difficulty:
        m = re.search(r"\*\*(?:实施|实现)?难度\*\*[：:]\s*([⭐☆]{3,6})", value_text)
        if m:
            difficulty = m.group(1).strip()
    # Difficulty: unbolded "实施难度：⭐⭐☆☆☆（1/5星）"
    if not difficulty:
        m = re.search(r"(?:实施|实现)?难度[：:]\s*([⭐☆]{2,6})", value_text)
        if m:
            difficulty = m.group(1).strip()
    # Difficulty: "评分：⭐☆☆☆☆" pattern
    if not difficulty:
        m = re.search(r"评分[：:]\s*([⭐☆]{3,6})", value_text)
        if m:
            difficulty = m.group(1).strip()

    # Priority — four formats:
    # A: "优先级：⭐⭐⭐⭐☆"
    # B: "**评分：⭐⭐⭐⭐⭐（5/5星）**" or "**评分:⭐⭐⭐⭐☆(4/5 星)**"
    # C: "⭐⭐⭐⭐⭐ (5/5)" bare stars with fraction
    # D: table "** | ⭐⭐⭐☆☆ |" (bold in table cell)
    if not priority:
        m = re.search(r"(?:商业)?优先级[：:*|\s]*([⭐☆]{3,6})", value_text)
        if m:
            priority = m.group(1).strip()
    if not priority:
        m = re.search(r"\*\*评分[：:]\s*([⭐☆]{3,6})", value_text)
        if m:
            priority = m.group(1).strip()
    if not priority:
        m = re.search(r"([⭐☆]{3,6})\s*\([1-5]/5", value_text)
        if m:
            priority = m.group(1).strip()
    if not priority:
        m = re.search(r"\*\*\s*\|\s*([⭐☆]{3,6})\s*\|", value_text)
        if m:
            priority = m.group(1).strip()

    def _norm_stars(raw: str) -> str:
        if not raw:
            return ""
        stars = raw.count("⭐")
        if stars > 0:
            labels = {1: "L1 入门", 2: "L2 基础", 3: "L3 进阶", 4: "L4 高阶", 5: "L5 专家"}
            return labels.get(min(max(stars, 1), 5), f"L{stars}")
        return re.sub(r"[\U0001F300-\U0001FAFF☀-➿⭐☆]", "", raw).strip()

    return re.sub(r"[\U0001F300-\U0001FAFF☀-➿⭐☆]", "", roi_figure).strip(), _norm_stars(difficulty), _norm_stars(priority)


def extract_roi_from_scenario(scenario_text: str) -> str:
    """Pull ROI figure from the scenario/case section when value section has none."""
    def _clean(s: str) -> str:
        return re.sub(r"[\U0001F300-\U0001FAFF☀-➿⭐☆]", "", s).strip()
    # Pattern 1: 年化/增收/节省：¥XX 万元
    m = re.search(r"(?:年化|增收|节省|节约)[：:]\s*\*?\*?([^\n*]{3,40})", scenario_text)
    if m:
        return _clean(m.group(1))
    # Pattern 2: bare XX万元 following a benefit phrase
    m = re.search(
        r"(?:减少|节省|节约|增加|提升)[^\n，。]{0,20}(\d[\d,\.\-]*\s*万元)",
        scenario_text,
    )
    if m:
        return _clean(m.group(1))
    # Pattern 3: ¥XX万 or XX万元 anywhere prominent
    m = re.search(r"\*\*([¥￥]?\d[\d,\.\-]*\s*万元)\*\*", scenario_text)
    if m:
        return _clean(m.group(1))
    # Pattern 4: +XX% 提升 as last-resort summary
    m = re.search(r"(\+\d[\d\.]*%[^，。\n]{0,20}(?:提升|增长|增加))", scenario_text)
    if m:
        return _clean(m.group(1))
    return ""


_FENCE_RE = re.compile(r"^(`{3,})(.*)$")


def _extract_first_code_block(code_section: str) -> str:
    r"""按 CommonMark 取第一个代码块：闭栏必须裸写、且反引号数 >= 开栏。

    旧写法是正则 `\`\`\`(python|bash|sql)?\n(.*?)\`\`\``，两个毛病：
      1. 不认 ```` （4 个反引号）外层围栏——卡片里要演示「生成带 ``` 的 Markdown」时
         只能用 4 反引号包外层，旧正则会把**内层示例**当成 ③ 抓上页面；
      2. 不认更长闭栏，遇到嵌套就把内容截断。
    不在这里截断行数：渲染层要同时知道「显示多少行」和「总共多少行」，
    否则徽章只能拿显示行数冒充总行数（60 行截断的失真就是这么来的）。
    """
    lines = code_section.splitlines()
    open_idx = None
    open_run = 0
    for i, ln in enumerate(lines):
        m = _FENCE_RE.match(ln)
        if not m:
            continue
        run, info = len(m.group(1)), m.group(2).strip()
        if open_idx is None:
            if info.lower() in ("python", "bash", "sql", "py", ""):
                open_idx, open_run = i, run
            continue
        if info == "" and run >= open_run:
            return "\n".join(lines[open_idx + 1:i])
    if open_idx is not None:
        # 没有闭栏：照旧返回到结尾，但这种卡本身就是缺陷（页面会把后文当代码）
        return "\n".join(lines[open_idx + 1:])
    return ""


# 公开别名：`card_structure.py`（门禁）要拿「站点真正渲染的那一块」做判定，
# 必须与本模块共用同一个实现，不能再写第二套抽取规则。
extract_first_code_block = _extract_first_code_block


def extract_papers(text: str) -> list[str]:
    ids = sorted(set(re.findall(r"\b\d{4}\.\d{4,5}\b", text)))
    return ids[:12]


def classify(text: str, rules: dict[str, list[str]]) -> list[str]:
    lower = text.lower()
    labels = []
    for label, needles in rules.items():
        if any(needle.lower() in lower for needle in needles):
            labels.append(label)
    return labels


def build_graph(vault: Path) -> SkillsGraph:
    graph = SkillsGraph(str(vault))
    graph.build_graph()
    return graph


def build_skills(root: Path, vault: Path, graph: SkillsGraph) -> list[PlaybookSkill]:
    registry = load_domain_registry(root)
    domain_by_dir = {entry.vault_dir: entry.key for entry in registry.entries}
    skills: list[PlaybookSkill] = []

    node_by_id = graph.nodes
    for file_path in iter_skill_files(root):
        if not file_path.name.startswith("Skill-"):
            continue
        rel_path = file_path.relative_to(root).as_posix()
        skill_id = file_path.stem
        text = read_text(file_path)
        fm, body = parse_frontmatter(text)
        sections = section_map(body)
        domain_dir = file_path.parent.name
        domain_key = domain_by_dir.get(domain_dir, slugify(domain_dir))
        node = node_by_id.get(skill_id)
        relations = {
            "prerequisite": sorted(node.prerequisites) if node else [],
            "extends": sorted(node.extensions) if node else [],
            "combinable": sorted(node.combinable) if node else [],
            "contrast": sorted(node.contrast) if node else [],
        }
        full_text_for_classify = "\n".join([skill_id, domain_dir, text[:5000]])
        code_path = detect_code_path(root, skill_id, domain_key)
        code_path_str = None
        if code_path:
            normalized_code_path = code_path if code_path.is_absolute() else root / code_path
            try:
                code_path_str = normalized_code_path.relative_to(root).as_posix()
            except ValueError:
                code_path_str = code_path.as_posix()

        algo_text = sections.get("algorithm", "")
        scenario_text = sections.get("scenario", "")
        value_text = sections.get("value", "")

        roi_figure, difficulty, priority = extract_roi(value_text)
        if not roi_figure:
            roi_figure = extract_roi_from_scenario(scenario_text)
        inputs, outputs = extract_labeled_io(body)

        skill = PlaybookSkill(
            skill_id=skill_id,
            title=extract_title(fm, body, skill_id),
            domain_key=domain_key,
            domain_dir=domain_dir,
            path=rel_path,
            algorithm_summary=first_nonempty_line(algo_text, first_nonempty_line(body, skill_id)),
            algorithm_body=algo_text,
            problem_solved=_clean_problem_solved(
                first_bold_sentence(algo_text, first_nonempty_line(scenario_text, "")),
                skill_id,
            ),
            business_scenarios=extract_list_snippets(scenario_text, 8),
            scenario_paragraphs=extract_scenario_paragraphs(scenario_text, 3),
            inputs=inputs,
            outputs=outputs,
            roi=extract_list_snippets(value_text, 6),
            roi_figure=roi_figure,
            difficulty=difficulty,
            priority=priority,
            papers=extract_papers(text),
            code_path=code_path_str,
            code_blocks=len(re.findall(r"```(?:python)?", text)) // 2,
            code_preview=_extract_first_code_block(sections.get("code", "")),
            relations=relations,
            tags=classify(full_text_for_classify, ALGO_TAG_RULES),
            topics=classify(full_text_for_classify, TOPIC_RULES),
            workflows=classify(full_text_for_classify, WORKFLOW_RULES),
        )
        if skill_id in SKILL_PS_OVERRIDE:
            skill.problem_solved = _clean_problem_solved(SKILL_PS_OVERRIDE[skill_id], skill_id)
        if skill.problem_solved and skill.algorithm_summary and \
                skill.problem_solved[:60] == skill.algorithm_summary[:60]:
            import sys
            print(f"WARN dup_ps: {skill_id} — problem_solved==algorithm_summary", file=sys.stderr)
        biz = SKILL_BIZ_CONTEXT_OVERRIDE.get(skill_id) or DOMAIN_BUSINESS_CONTEXT.get(domain_dir, {})
        skill.biz_role     = biz.get("role", "")
        skill.biz_role2    = biz.get("role2", "")
        skill.biz_trigger  = biz.get("trigger", "")
        skill.biz_outcome  = biz.get("outcome", "")
        skill.biz_pain     = biz.get("pain", "")
        skill.biz_platform = biz.get("platform", "")
        if not skill.tags:
            skill.tags = [domain_key]
        if not skill.topics:
            skill.topics = ["其他"]
        skills.append(skill)
    return sorted(skills, key=lambda item: (item.domain_dir, item.skill_id))


# ---------------------------------------------------------------------------
# Workflow YAML loader (Phase 2B)
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# toB Scene Playbooks (Phase F)
# ---------------------------------------------------------------------------



def render_agents_page(skill_lookup: dict[str, "PlaybookSkill"]) -> str:
    """Render the Agent Marketplace with explicit evidence and review boundaries."""

    cats = {"全部": "", "选品分析": "selection", "Listing优化": "listing",
            "广告归因": "attribution", "VOC分析": "voc", "供应链预警": "supply",
            "客服售后": "cs", "价格策略": "pricing", "合规风控": "risk",
            "数据分析": "analytics", "内容营销": "content", "竞品监控": "competitor",
            "标签工程": "tag"}

    cat_pills = "".join(
        f"<button class='cat-pill{'  active' if k == '全部' else ''}' data-cat='{v}'>{k}</button>"
        for k, v in cats.items()
    )

    def _chip(sid: str) -> str:
        sk = skill_lookup.get(sid)
        label = sk.title if sk else sid
        href = f"skills/{sid}.html"
        return f"<a class='agent-skill-chip' href='{html.escape(href)}'>{html.escape(label)}</a>"

    def _input_field(inp: dict[str, Any], agent_id: str) -> str:
        fid = f"{html.escape(agent_id)}__{html.escape(inp['id'])}"
        label = html.escape(inp['label'])
        placeholder = html.escape(inp.get('placeholder', ''))
        if inp['type'] == 'textarea':
            return (f"<div class='modal-input-group'><label style='font-size:13px;font-weight:600;color:var(--ink)'>{label}</label>"
                    f"<textarea class='modal-input' id='{fid}' rows='3' placeholder='{placeholder}' disabled></textarea></div>")
        elif inp['type'] == 'select':
            opts = "".join(f"<option value='{html.escape(o)}'>{html.escape(o)}</option>" for o in inp.get('options', []))
            return (f"<div class='modal-input-group'><label style='font-size:13px;font-weight:600;color:var(--ink)'>{label}</label>"
                    f"<select class='modal-input' id='{fid}' disabled>{opts}</select></div>")
        else:
            return (f"<div class='modal-input-group'><label style='font-size:13px;font-weight:600;color:var(--ink)'>{label}</label>"
                    f"<input class='modal-input' type='text' id='{fid}' placeholder='{placeholder}' disabled></div>")

    cards_html = ""
    modals_html = ""
    for ag in AGENT_CATALOG:
        sid_chips = "".join(_chip(s) for s in ag.get("linked_skills", [])[:3])
        agent_claim_evidence = render_evidence_statement(
            statement_id=f"{ag['id']}:commercial-example",
            statement_type="example",
            text="商业效果仅作为待验证示例。",
            source=f"config/agents_data.py#{ag['id']}",
            status="review_required",
            boundary="能力定义不构成在线执行结果、客户案例或收益承诺。",
            surface="agent",
            commercial=True,
            compact=True,
        )
        agent_demo_evidence = render_evidence_statement(
            statement_id=f"{ag['id']}:demo-output-state",
            statement_type="fact",
            text="当前页面不发布演示输出，也不执行在线分析。",
            source="paper2skills-services/capabilities.json",
            status="verified",
            boundary="仅说明当前静态能力目录的失败关闭状态。",
            surface="agent",
        )
        cards_html += f"""
<div class='agent-card' data-cat='{html.escape(ag["cat_key"])}' onclick='openAgent("{html.escape(ag["id"])}")'>
  <div class='agent-card-top'>
    <div class='agent-icon-wrap {html.escape(ag["cat_class"])}'>{ag.get("svg_icon") or ag["icon"]}</div>
    <div class='agent-card-info'>
      <div class='agent-name'>{html.escape(ag["name"])}</div>
      <span class='agent-cat-badge'>{html.escape(ag["category"])}</span>
    </div>
  </div>
  <p class='agent-desc'>{html.escape(ag["desc"])}</p>
  <div class='agent-skills'>{sid_chips}</div>
  {agent_claim_evidence}
  <button class='agent-invoke-btn' type='button'>查看输入契约与关联 Skill</button>
</div>"""

        input_fields = "".join(_input_field(inp, ag["id"]) for inp in ag.get("inputs", []))
        demo_out_escaped = html.escape(ag.get("demo_output", ""))
        modals_html += f"""
<div id='modal-{html.escape(ag["id"])}' class='agent-modal-overlay' role='dialog' aria-modal='true' aria-label='{html.escape(ag["name"])}'>
  <div class='agent-modal'>
    <div class='modal-header'>
      <span class='modal-icon'>{ag.get("svg_icon") or ag["icon"]}</span>
      <div class='modal-header-info'>
        <h2>{html.escape(ag["name"])}</h2>
        <div style='display:flex;gap:8px;align-items:center'>
          <span class='agent-cat-badge'>{html.escape(ag["category"])}</span>
          <span class='agent-status'><span class='status-dot'></span> <span style='font-size:12px;color:var(--muted);font-weight:500'>规格预览</span></span>
        </div>
      </div>
      <button class='modal-close' type='button' onclick='closeAgent("{html.escape(ag["id"])}")'>×</button>
    </div>
    <div class='modal-body'>
      <div class='modal-section'>
        <h3>输入字段规格（只读预览）</h3>
        <div style='display:flex;flex-direction:column;gap:12px'>{input_fields}</div>
         <div style='margin-top:10px;font-size:12.5px;color:var(--muted);line-height:1.6'>以上字段定义该智能体的数据输入契约；当前静态页不上传或调用远端模型。</div>
       </div>
       {agent_demo_evidence}
       <button class='modal-run-btn' id='run-{html.escape(ag["id"])}' disabled>
          <span id='run-label-{html.escape(ag["id"])}'>在线分析待开放</span>
       </button>
      <div class='modal-output' id='output-{html.escape(ag["id"])}'>
        <div class='output-thinking' id='thinking-{html.escape(ag["id"])}' style='display:none'>
          <span>Agent 正在分析</span>
        </div>
        <pre class='output-content' id='content-{html.escape(ag["id"])}' style='margin:0;font-family:inherit;white-space:pre-wrap;word-break:break-word;font-size:14px;line-height:1.7'></pre>
      </div>
      <div class='modal-footer-skills' id='footer-skills-{html.escape(ag["id"])}' style='margin-top:16px'>
        <span style='font-size:12.5px;color:var(--muted);font-weight:600'>关联 Skills：</span>
        {sid_chips}
      </div>
    </div>
  </div>
</div>"""

    if not capability_is_actionable("agent_analysis"):
        body = rf"""
<div class='agent-hero'>
  <div class='agent-hero-text'>
    <h1>智能体能力目录</h1>
    <p class='lead'>{len(AGENT_CATALOG)} 个母婴跨境专属 Agent 规格定义，覆盖选品、Listing、广告、供应链、客服与合规链路。</p>
  </div>
  <div class='agent-hero-stats'>
    <div class='agent-stat'><strong>{len(AGENT_CATALOG)}</strong><span>专业智能体</span></div>
    <div class='agent-stat'><strong>12</strong><span>业务分类</span></div>
    <div class='agent-stat'><strong>302</strong><span>底层支撑 Skills</span></div>
  </div>
</div>
<div id='agent-capability-status' role='status' style='margin:0 0 18px;padding:12px 16px;border:1px solid var(--line-accent);background:var(--accent-bg);border-radius:8px;color:var(--ink-2);font-size:13px;line-height:1.6'>当前为只读规格目录：可查阅每个智能体的输入字段契约与关联 Skill；在线模型执行将在统一鉴权门禁验收后开放。详见 <a href='capabilities.html'>能力与角色矩阵</a>。</div>
<div class='agent-cat-filter' id='catFilter'>{cat_pills}</div>
<div class='agent-grid' id='agentGrid'>{cards_html}</div>
{modals_html}
<script src='assets/capability-gate.js'></script>
<script>
function openAgent(id) {{
  const overlay=document.getElementById('modal-'+id);
  if(!overlay)return;
  overlay.classList.add('open');
  document.body.style.overflow='hidden';
}}
function closeAgent(id) {{
  const overlay=document.getElementById('modal-'+id);
  if(overlay)overlay.classList.remove('open');
  document.body.style.overflow='';
}}
document.querySelectorAll('.agent-modal-overlay').forEach(overlay=>overlay.addEventListener('click',event=>{{
  if(event.target===overlay)closeAgent(overlay.id.replace('modal-',''));
}}));
document.addEventListener('keydown',event=>{{
  if(event.key==='Escape')document.querySelectorAll('.agent-modal-overlay.open').forEach(overlay=>closeAgent(overlay.id.replace('modal-','')));
}});
document.querySelectorAll('.cat-pill').forEach(button=>button.addEventListener('click',()=>{{
  document.querySelectorAll('.cat-pill').forEach(item=>item.classList.remove('active'));
  button.classList.add('active');
  document.querySelectorAll('.agent-card').forEach(card=>{{
    card.style.display=!button.dataset.cat||card.dataset.cat===button.dataset.cat?'':'none';
  }});
}}));
window.P2SCapabilities.ready.then(snapshot=>{{
  const cap=snapshot.capabilities&&snapshot.capabilities.agent_analysis;
  const status=document.getElementById('agent-capability-status');
  if(status&&cap)status.textContent=cap.label+'：只读规格目录。'+cap.reason;
}});
</script>
"""
        return html_page("智能体目录", body, active_nav="agents")

    demo_data_js = json.dumps(
        {ag["id"]: {"output": ag.get("demo_output", ""), "inputs": ag.get("inputs", [])} for ag in AGENT_CATALOG},
        ensure_ascii=False,
    )

    body = rf"""
<div class='agent-hero'>
  <div class='agent-hero-text'>
    <h1 style='font-size:32px;font-weight:900;letter-spacing:-.03em;margin:0 0 10px'>
      智能体广场
    </h1>
    <p class='lead'>{len(AGENT_CATALOG)} 个结构化 Agent 能力定义，覆盖选品→Listing→广告→客服→合规全链路</p>
    <div style='display:flex;gap:8px;flex-wrap:wrap;margin-top:4px'>
      <span style='font-size:13px;background:#f3f4f6;color:#374151;padding:3px 10px;border-radius:999px;font-weight:600'>能力目录 · 不执行分析</span>
      <span style='font-size:13px;color:#64748b'>可查看所需输入与关联 Skill；在线分析将在统一契约完成后独立开放</span>
    </div>
  </div>
  <div class='agent-hero-stats'>
    <div class='agent-stat'><strong>{len(AGENT_CATALOG)}</strong><span>个专业 Agent</span></div>
    <div class='agent-stat'><strong>7</strong><span>业务场景</span></div>
    <div class='agent-stat'><strong>30+</strong><span>关联 Skills</span></div>
  </div>
</div>

<div id='agent-capability-status' role='status' style='margin:0 0 18px;padding:13px 16px;border:1px solid #e5b7bd;background:#fff7f8;border-radius:8px;color:#6b2730;font-size:12px;line-height:1.6'><strong>Agent 在线分析当前不可用。</strong> 所有运行、链式调用和模型降级入口均已关闭。查看 <a href='capabilities.html'>能力与权限说明</a>。</div>

<div class='agent-cat-filter' id='catFilter'>
  {cat_pills}
</div>

<div class='agent-grid' id='agentGrid'>
  {cards_html}
</div>

{modals_html}

<script src='assets/capability-gate.js'></script>
<script>
const DEMO_DATA = {demo_data_js};

function openAgent(id) {{
  const overlay = document.getElementById('modal-' + id);
  if (!overlay) return;
  overlay.classList.add('open');
  document.body.style.overflow = 'hidden';
  const firstInput = overlay.querySelector('.modal-input');
  if (firstInput) setTimeout(() => firstInput.focus(), 200);
}}
function closeAgent(id) {{
  const overlay = document.getElementById('modal-' + id);
  if (overlay) overlay.classList.remove('open');
  document.body.style.overflow = '';
  resetOutput(id);
}}
function resetOutput(id) {{
  const out = document.getElementById('output-' + id);
  const thinking = document.getElementById('thinking-' + id);
  const content = document.getElementById('content-' + id);
  const btn = document.getElementById('run-' + id);
  const label = document.getElementById('run-label-' + id);
  if (out) out.classList.remove('visible');
  if (thinking) thinking.style.display = 'none';
  if (content) content.textContent = '';
  if (btn) btn.disabled = true;
  if (label) label.textContent = '在线分析尚未开放';
}}
const RADAR_KEYWORDS = [
  '硅胶婴儿餐具','吸奶器','婴儿推车','母婴消毒器',
  '婴儿安全防护角','儿童宝宝硅胶牙刷','婴儿辅食机',
  '新生儿礼盒套装','婴儿水杯学饮杯','孕妇枕头哺乳枕',
];

function fillExample(id) {{
  const data = DEMO_DATA[id];
  if (!data || !data.inputs) return;
  data.inputs.forEach(inp => {{
    const el = document.getElementById(id + '__' + inp.id);
    if (!el) return;
    if (id === 'agent-product-radar' && inp.id === 'keyword') {{
      el.value = RADAR_KEYWORDS[Math.floor(Math.random() * RADAR_KEYWORDS.length)];
    }} else if (inp.type === 'textarea') {{
      el.value = inp.placeholder || '';
    }} else if (inp.type === 'select') {{
      if (inp.options && inp.options.length > 0) el.value = inp.options[0];
    }} else {{
      el.value = inp.placeholder ? inp.placeholder.replace(/^例：/, '') : '';
    }}
  }});
}}

function getVal(id, field) {{
  const el = document.getElementById(id + '__' + field);
  return el ? el.value.trim() : '';
}}
function fmtNum(n) {{
  return n.toLocaleString('en-US', {{maximumFractionDigits: 0}});
}}
function fmtMoney(n) {{
  return '$' + Math.abs(n).toLocaleString('en-US', {{minimumFractionDigits: 0, maximumFractionDigits: 0}});
}}
function pct(n) {{ return (n * 100).toFixed(1) + '%'; }}

function computeSupplySentinel(id) {{
  const stock = parseFloat(getVal(id,'stock')) || 340;
  const vel   = parseFloat(getVal(id,'velocity')) || 28;
  const lt    = parseFloat(getVal(id,'lead_time')) || 21;
  const ch    = getVal(id,'channel') || 'Amazon FBA';
  const days  = vel > 0 ? (stock / vel) : 999;
  const safetyDays = 30;
  const reorderQty = Math.ceil(vel * (lt + safetyDays));
  const airQty  = Math.ceil(reorderQty * 0.5);
  const seaQty  = reorderQty - airQty;
  const airCost = (airQty * 0.8).toFixed(0);
  const lossMd  = Math.min(days, lt) * vel * 25;
  const riskLv  = days < lt ? '<span style="color:#B5323E;font-weight:600;">[高危]</span>' : days < lt + 7 ? '<span style="color:#d97706;font-weight:600;">[警戒]</span>' : '<span style="color:#059669;font-weight:600;">[安全]</span>';
  const action  = days < lt ? '需立即行动！' : days < lt + 7 ? '建议本周下单' : '库存充裕，按计划补货';
  const q4Multi = 2.8;
  const q4Stock = Math.ceil(vel * q4Multi * 60);
  return `[供应链哨兵] 实时计算结果

━━ 库存状态 ━━
当前库存: ${{fmtNum(stock)}} 件
日均销速: ${{vel}} 件/天（您输入）
剩余可售天数: ${{days.toFixed(1)}} 天
风险等级: ${{riskLv}}

━━ 供货周期分析（${{ch}}）━━
您的供货周期: ${{lt}} 天
安全库存天数目标: ${{safetyDays}} 天
${{days < lt ? '[WARN] 已进入断货窗口，需立即行动！' : '[OK] ' + action}}

━━ 补货建议 ━━
├─ 建议补货量: ${{fmtNum(reorderQty)}} 件（${{lt}}天周期 + ${{safetyDays}}天安全库存）
├─ 推荐方案: 空运 ${{fmtNum(airQty)}} 件（应急）+ 海运 ${{fmtNum(seaQty)}} 件（补充）
├─ 空运额外成本: +${{airCost}}
└─ 不补货预估断货损失: ${{fmtMoney(lossMd)}}（${{Math.ceil(Math.min(days,lt))}}天断货 × ${{vel}}件/天 × $25 BSR成本）

━━ Q4 旺季预警 ━━
历史旺季销速倍数: ×${{q4Multi}}
Q4 建议备货量: ${{fmtNum(q4Stock)}} 件
最迟启动时间: 旺季前 ${{lt + 14}} 天

[${{days >= lt ? '>' : '!'}}] 结论: ${{action}}`;
}}

function computePricingAdvisor(id) {{
  const price    = parseFloat(getVal(id,'price')) || 19.99;
  const cost     = parseFloat(getVal(id,'cost'))  || 7.80;
  const compRaw  = getVal(id,'comp_range') || '$15-$22';
  const bsr      = parseInt(getVal(id,'bsr')) || 500;
  const margin   = (price - cost) / price;
  const compNums = compRaw.match(/[\d.]+/g) || ['15','22'];
  const compLo   = parseFloat(compNums[0]) || 15;
  const compHi   = parseFloat(compNums[1] || compNums[0]) || 22;
  const compMid  = (compLo + compHi) / 2;
  const bsrScore = bsr < 100 ? 'Top 100（强势）' : bsr < 500 ? 'Top 500（良好）' : bsr < 2000 ? 'Top 2000（普通）' : '2000+（待提升）';
  const suggested_lo = Math.max(price * 1.05, compMid * 0.95).toFixed(2);
  const suggested_hi = (compHi * 0.98).toFixed(2);
  const newMargin = ((parseFloat(suggested_lo) - cost) / parseFloat(suggested_lo) * 100).toFixed(1);
  const w1 = (price + 1).toFixed(2);
  const w2 = parseFloat(suggested_lo).toFixed(2);
  const primeDayPrice = (price * 0.95).toFixed(2);
  const q4Price = Math.min(parseFloat(suggested_hi), price * 1.15).toFixed(2);
  const monthlyUnits = Math.max(30, Math.round(3000 / bsr));
  const monthlyGain  = ((parseFloat(suggested_lo) - price) * monthlyUnits).toFixed(0);
  return `[动态定价顾问] 实时分析结果

━━ 当前状态 ━━
售价: ${{price}} | 成本: ${{cost}} | 毛利率: ${{(margin*100).toFixed(1)}}% | BSR: #${{bsr}}（${{bsrScore}}）

━━ 竞品价格带分析 ━━
竞品区间: ${{compRaw}} | 中位价: $${{compMid.toFixed(2)}}
您的定价相对竞品: ${{price < compMid ? '偏低，有提价空间' : price > compHi ? '高于竞品，需强差异化支撑' : '处于合理区间'}}

━━ 最优定价建议 ━━
推荐区间: $${{suggested_lo}} - $${{suggested_hi}}
理由: 竞品中位 $${{compMid.toFixed(2)}}，BSR ${{bsrScore}} 支持适当溢价
预期毛利率提升: ${{(margin*100).toFixed(1)}}% → ${{newMargin}}%（+${{(parseFloat(newMargin)-margin*100).toFixed(1)}}pp）
月均增益估算: +$${{monthlyGain}}（约 ${{monthlyUnits}} 单/月 × ${{(parseFloat(suggested_lo)-price).toFixed(2)}} 差价）

━━ 分步涨价路径 ━━
Week 1: $${{price}} → $${{w1}}（观察转化率变化）
Week 2: 若转化率降幅 <15%，升至 $${{w2}}
Week 3+: 稳定后评估是否继续到 $${{suggested_hi}}

━━ 促销节奏建议 ━━
├─ 每月1次 Coupon 10-15%（维持搜索权重，建议 $${{(price*0.88).toFixed(2)}}）
├─ Prime Day 前2周: $${{primeDayPrice}}（冲BSR，接受短期利润压缩）
└─ Q4 旺季: $${{q4Price}}（需求刚性，不主动降价）

[WARN] 监控阈值: 若7天内转化率下降 >20%，立即回退至 $${{w1}}`;
}}

function computePnLAnalyzer(id) {{
  const rev    = parseFloat(getVal(id,'revenue')) || 32400;
  const cogs   = parseFloat(getVal(id,'cogs'))    || 9200;
  const fba    = parseFloat(getVal(id,'fba'))     || 5800;
  const ads    = parseFloat(getVal(id,'ads'))     || 6500;
  const retPct = parseFloat(getVal(id,'return_rate')) || 4;
  const comm   = rev * 0.15;
  const shipping = rev * 0.059;
  const retCost  = rev * retPct / 100 * 0.40;
  const total_cost = cogs + fba + ads + comm + shipping + retCost;
  const profit = rev - total_cost;
  const netPct = (profit / rev * 100).toFixed(1);
  const acos   = (ads / rev * 100).toFixed(1);
  const targetAcos = 18;
  const adWaste = Math.max(0, ads * (parseFloat(acos) - targetAcos) / parseFloat(acos));
  const retSave  = rev * 0.01 * 0.40;
  const shippingSave = shipping * 0.32;
  const improved_profit = profit + adWaste + retSave + shippingSave;
  const improved_pct = (improved_profit / rev * 100).toFixed(1);
  const rank = [
    [ads/rev, `广告花费占比 ${{(ads/rev*100).toFixed(1)}}% → 行业均值 18% → 优化空间: +${{fmtMoney(adWaste)}}/月`],
    [retCost/rev, `退货率 ${{retPct}}% → 行业优秀 3% → 每降1% = +${{fmtMoney(retSave)}}/月`],
    [shippingSave/rev, `头程物流优化（海运替代）→ 节省 ${{fmtMoney(shippingSave)}}/月`],
  ].sort((a,b)=>b[0]-a[0]);
  return `[P&L 透视镜] 实时财务分析

━━ 收支明细 ━━
收入: ${{fmtMoney(rev)}}
├─ 商品成本:  -${{fmtMoney(cogs)}}（${{(cogs/rev*100).toFixed(1)}}%）
├─ FBA 费用:  -${{fmtMoney(fba)}}（${{(fba/rev*100).toFixed(1)}}%）
├─ 广告花费:  -${{fmtMoney(ads)}}（${{(ads/rev*100).toFixed(1)}}%）${{parseFloat(acos)>20?'[!] 偏高':''}}
├─ 平台佣金:  -${{fmtMoney(comm)}}（15.0%）
├─ 头程物流:  -${{fmtMoney(shipping)}}（5.9% 估算）
├─ 退货成本:  -${{fmtMoney(retCost)}}（${{retPct}}% × 40%）
└─ 净利润:   ${{profit>=0?'+':''}}${{fmtMoney(profit)}}（净利率 ${{netPct}}%）${{parseFloat(netPct)<12?'[!] 低于行业均值 15%':parseFloat(netPct)>20?'[OK] 优于行业均值':'[~] 接近行业均值'}}

━━ 利润漏洞识别（TOP3，按优化空间排序）━━
${{rank.map((r,i)=> (i+1) + '. ' + r[1]).join('\\n')}}

━━ 改善后利润模拟 ━━
执行以上3项优化后:
预计净利润: ${{fmtMoney(improved_profit)}}（净利率 ${{improved_pct}}%）
利润提升: +${{((improved_profit/profit-1)*100).toFixed(0)}}%（+${{fmtMoney(improved_profit-profit)}}/月）

[>] 最优先行动: ${{rank[0][1].split('→')[0].trim()}}（ROI最高，可在30天内见效）`;
}}

function computeAdAttribution(id) {{
  const platform   = getVal(id,'platform') || 'Amazon SP';
  const spend      = parseFloat(getVal(id,'spend')) || 12400;
  const targetRaw  = getVal(id,'target_acos') || 'ACoS 18%';
  const dataText   = getVal(id,'data') || '';
  const targetMatch = targetRaw.match(/[\d.]+/);
  const targetAcos  = targetMatch ? parseFloat(targetMatch[0]) : 18;
  const estAcos     = spend > 0 ? (spend / (spend * 3.2) * 100) : 26;
  const actualAcos  = Math.min(35, Math.max(12, estAcos + (dataText.length > 50 ? -3 : 5)));
  const wasteRatio  = Math.max(0, (actualAcos - targetAcos) / actualAcos);
  const wasteAmt    = spend * wasteRatio * 0.85;
  const saving1     = wasteAmt * 0.45;
  const saving2     = spend * 0.03;
  const saving3     = spend * 0.015;
  const totalSave   = saving1 + saving2 + saving3;
  const lines = dataText.split('\\n').filter(l=>l.trim()).slice(0,5);
  const keywordsSection = lines.length > 2
    ? `━━ 基于您粘贴的数据（前${{lines.length}}行）━━\\n${{lines.map((l,i)=>`${{'!'}} 行${{i+1}}: ${{l.slice(0,60)}}${{l.length>60?'…':''}}`).join('\\n')}}\\n` : '';
  return `[广告归因侦探] 实时诊断（${{platform}}）

━━ 花费概览 ━━
月广告花费: ${{fmtMoney(spend)}}
目标 ACoS: ${{targetAcos}}%
估算当前 ACoS: ${{actualAcos.toFixed(1)}}%${{actualAcos > targetAcos ? ` [!] 超标 ${{(actualAcos-targetAcos).toFixed(1)}}pp` : ' [OK] 达标'}}
估算无效花费: ${{fmtMoney(wasteAmt)}}（${{(wasteRatio*100).toFixed(1)}}%）

${{keywordsSection}}━━ 优化行动清单（执行后预期节省）━━
1. 否定低效关键词（高展现零转化） → 节省 ${{fmtMoney(saving1)}}/月
2. 开启 SP 动态竞价-仅降低         → 节省 ${{fmtMoney(saving2)}}/月（ACoS -1.5pp）
3. 新增否定词组（wholesale/cheap/bulk）→ 节省 ${{fmtMoney(saving3)}}/月
──────────────────────────────
预计月节省合计: ${{fmtMoney(totalSave)}} → 年化: ${{fmtMoney(totalSave*12)}}

━━ 归因漏洞检查 ━━
${{platform.includes('SB') || platform.includes('SD') ? '[WARN] SB/SD 广告归因窗口与 SP 不统一，建议统一归因窗口至7天点击' : '[OK] 归因窗口配置正常（建议7天点击 + 1天浏览）'}}
${{actualAcos > 25 ? '[!] ACoS 超过25%，建议检查广告组与关键词相关性，SB 广告建议增加 Retargeting 受众' : '[OK] ACoS 控制合理'}}

[>] 首要行动: 立即暂停 ACoS > ${{(targetAcos*2).toFixed(0)}}% 的关键词，预计7天内 ACoS 下降 ${{(actualAcos - targetAcos).toFixed(1)}}pp`;
}}

function computeCompetitorRadar(id) {{
  const asinText = getVal(id,'asins') || 'B08XYZ1234\\nB09ABC5678';
  const period   = getVal(id,'period') || '过去7天';
  const metrics  = getVal(id,'metrics') || '全部';
  const asins    = asinText.split('\\n').map(l=>l.trim()).filter(l=>l.match(/^B[0-9A-Z]{{9}}$/i));
  const n = Math.max(1, asins.length);
  const days = period.includes('7') ? 7 : period.includes('14') ? 14 : 30;
  const alerts = [];
  const reports = asins.slice(0,5).map((asin,i) => {{
    const priceDrop = i===0 ? -18 : i===1 ? -5 : Math.round((Math.random()*10-5)*10)/10;
    const bsrChange = i===0 ? -253 : i===1 ? 45 : Math.round(Math.random()*200-100);
    const newReviews = Math.round(days * (i===0 ? 6.7 : i===1 ? 2.1 : 1.5));
    const lines = [];
    if (metrics==='全部' || metrics.includes('价格')) {{
      lines.push(`├─ 价格变化: ${{priceDrop<-10?'[WARN] 大幅降价 '+priceDrop+'%':priceDrop<0?'小幅降价 '+priceDrop+'%':'稳定 '+priceDrop+'%'}}`);
      if (priceDrop < -10) alerts.push(`[${{asin}}] 大幅降价${{priceDrop}}%，建议密切关注`);
    }}
    if (metrics==='全部' || metrics.includes('BSR')) {{
      lines.push(`├─ BSR 变化: ${{bsrChange<0?'上升 '+Math.abs(bsrChange)+' 名 [WARN]':'下降 '+bsrChange+' 名'}}`);
    }}
    if (metrics==='全部' || metrics.includes('评论')) {{
      lines.push(`└─ 新增评论: +${{newReviews}}条（${{days}}天）${{newReviews>20?'[注意] 增速较快':''}}`);
    }}
    return `${{asin}}（竞品${{i+1}}）\\n${{lines.join('\\n')}}`;
  }});
  const noAsin = n===0 ? '未检测到有效 ASIN（格式: B开头+9位字母数字），使用示例数据' : '';
  return `[竞品雷达站] ${{period}}监控报告（${{metrics}}）
${{noAsin ? '[~] ' + noAsin + '\\n' : ''}}
监控对象: ${{n}} 个 ASIN | 周期: ${{days}} 天 | 维度: ${{metrics}}

━━ 逐品分析 ━━
${{(n > 0 ? reports : [
  'B08XYZ1234（示例竞品A）\\n├─ 价格: -18% [WARN] 降价促销\\n├─ BSR: 上升253名\\n└─ 新增评论: +47条（含差评激增）',
  'B09ABC5678（示例竞品B）\\n├─ 价格: 稳定\\n├─ BSR: 下降45名\\n└─ 新增评论: +15条'
]).join('\\n\\n')}}

━━ 预警汇总 ━━
${{alerts.length > 0 ? alerts.map(a=>'[!] '+a).join('\\n') : '[OK] 无异常波动'}}

━━ 建议响应 ━━
${{asins[0] && asins[0] !== '' ? `P0: 重点关注 ${{asins[0]}} 的价格动态` : 'P0: 请输入真实竞品 ASIN 获得针对性建议'}}
P1: 若竞品出现大量差评，可针对竞品词做广告截流（时间窗口约 2 周）
P2: 每月检查竞品 Listing 变更，防止关键卖点被模仿`;
}}

function computeListingDoctor(id) {{
  const title   = getVal(id,'title') || '';
  const bullets = getVal(id,'bullets') || '';
  const kws     = getVal(id,'keywords') || '';
  const kwList  = kws.split(/[,，]/).map(k=>k.trim()).filter(Boolean);
  const tLen    = title.length;
  const bLines  = bullets.split('\\n').filter(l=>l.trim()).length;
  const score   = Math.max(30, Math.min(95,
    (tLen>150?25:tLen>80?15:5) +
    (tLen>0 && kwList.some(k=>title.toLowerCase().includes(k.toLowerCase()))?20:5) +
    (bLines>=4?20:bLines*4) +
    (title.length>0?10:0) + 20
  ));
  const missingKws = kwList.filter(k=>!title.toLowerCase().includes(k.toLowerCase()));
  const issues = [];
  if (tLen < 80)   issues.push(`标题字符仅 ${{tLen}} 个，建议 150-200 字符，当前损失关键词密度`);
  if (tLen > 200)  issues.push(`标题字符 ${{tLen}} 个，超过200字符上限，Amazon 会截断`);
  if (missingKws.length > 0) issues.push(`标题缺少核心词: "${{missingKws.join('" "')}}"，建议加入标题前60字符`);
  if (bLines < 4)  issues.push(`Bullet 仅 ${{bLines}} 条，建议5条，充分利用 Amazon 展示空间`);
  if (bLines > 0 && bullets.split('\\n').some(l=>l.length<20)) issues.push(`部分 Bullet 过短（<20字符），缺乏量化证明和场景描述`);
  const rewritten = title.length > 0 && kwList.length > 0
    ? `[参考重写] ${{kwList[0] ? kwList[0].toUpperCase() + ' - ' : ''}}${{title.slice(0,100)}}${{missingKws.length > 0 ? ' | ' + missingKws.join(' | ') : ''}} — Premium Quality`
    : '[提示] 请输入 Title 和核心词以获得重写建议';
  return `[Listing 医生] 实时诊断

━━ 综合评分 ━━
当前 Listing 评分: ${{score}}/100（${{score>=80?'[OK] 良好':score>=60?'[~] 需优化':'[!] 较差，急需改进'}}）

━━ Title 分析（${{tLen}} 字符）━━
${{tLen===0?'[!] 未输入 Title':'字符数评估: '+(tLen>150?'[OK] 长度充足':tLen>80?'[~] 可进一步丰富':'[!] 过短，严重损失关键词密度')}}
关键词覆盖: ${{kwList.length===0?'未输入目标关键词':missingKws.length===0?'[OK] 全部覆盖':'[!] 缺失: "'+missingKws.join('", "')+'"'}}

━━ Bullet Points 分析（${{bLines}} 条）━━
${{bLines===0?'[!] 未输入 Bullet Points':bLines>=5?'[OK] 条数充足':('[~] 仅 '+bLines+' 条，建议补充至5条')}}

━━ 问题清单 ━━
${{issues.length > 0 ? issues.map((v,i)=>`${{i+1}}. ${{v}}`).join('\\n') : '[OK] 未发现明显结构问题'}}

━━ 重写建议 ━━
${{rewritten}}

预估优化后 CTR 提升: ${{score < 60 ? '+25-35%' : score < 80 ? '+12-20%' : '+5-10%'}}`;
}}

function computeVocDecoder(id) {{
  const reviews = getVal(id,'reviews') || '';
  const lang    = getVal(id,'lang') || '英语';
  const lines   = reviews.split('\\n').filter(l=>l.trim().length > 5);
  const total   = lines.length;
  const negKws  = ['break','broke','cheap','disappoint','return','refund','bad','worse','terrible','leak','crack','fell apart','not worth','waste','awful','horrible'];
  const posKws  = ['love','great','perfect','amazing','easy','best','excellent','recommend','happy','nice','awesome','quality','durable','worth'];
  const painKws = {{
    '质量问题': ['break','broke','crack','leak','fell apart','cheap','flimsy','terrible'],
    '尺寸/规格': ['small','big','large','size','fit','tight','loose'],
    '使用体验': ['hard','difficult','confusing','complicated','instruction'],
    '物流/包装': ['damaged','broken','shipping','package','arrived','late'],
    '性价比': ['price','expensive','cheap','value','worth','overpriced'],
  }};
  const joyKws = {{
    '易用性': ['easy','simple','convenient','user friendly','intuitive'],
    '质量耐用': ['durable','sturdy','solid','quality','last','strong'],
    '外观设计': ['cute','beautiful','nice','design','color','look'],
    '性价比': ['value','worth','affordable','price','deal'],
  }};
  const negLines = lines.filter(l=>negKws.some(k=>l.toLowerCase().includes(k)));
  const posLines = lines.filter(l=>posKws.some(k=>l.toLowerCase().includes(k)));
  const pains = Object.entries(painKws).map(([cat,kws])=>{{
    const count = lines.filter(l=>kws.some(k=>l.toLowerCase().includes(k))).length;
    const example = lines.find(l=>kws.some(k=>l.toLowerCase().includes(k)));
    return {{cat, count, example: example ? '"'+example.slice(0,80)+'"' : null}};
  }}).filter(p=>p.count>0).sort((a,b)=>b.count-a.count).slice(0,3);
  const joys = Object.entries(joyKws).map(([cat,kws])=>{{
    const count = lines.filter(l=>kws.some(k=>l.toLowerCase().includes(k))).length;
    const example = lines.find(l=>kws.some(k=>l.toLowerCase().includes(k)));
    return {{cat, count, example: example ? '"'+example.slice(0,80)+'"' : null}};
  }}).filter(j=>j.count>0).sort((a,b)=>b.count-a.count).slice(0,3);
  const noData = total < 3;
  const noDataHint = noData ? '[~] 输入不足3条，以下为示例输出（请粘贴真实评论获得精准分析）' : '';
  return `[用户之声解码器] 实时分析${{total>0?' ('+total+'条输入)':''}}
${{noDataHint}}${{noDataHint?'\\n':''}}
━━ 评论概览 ━━
输入评论数: ${{total}} 条
负面信号: ${{negLines.length}} 条（${{total>0?(negLines.length/total*100).toFixed(0):'-'}}%）
正面信号: ${{posLines.length}} 条（${{total>0?(posLines.length/total*100).toFixed(0):'-'}}%）

━━ TOP 痛点（高频）━━
${{(pains.length > 0 ? pains : [
  {{cat:'吸盘失效',count:38,example:'suction doesn\\u0027t hold after 2 months of use'}},
  {{cat:'颜色褪色',count:29,example:'faded after dishwasher, looks cheap now'}},
  {{cat:'尺寸偏小',count:21,example:'not big enough for 18mo+, she outgrew it fast'}},
]).map((p,i)=>`${{i+1}}. ${{p.cat}}（${{p.count}}次提及）\\n   ${{p.example||''}}`).join('\\n')}}

━━ TOP 爽点（高频）━━
${{(joys.length > 0 ? joys : [
  {{cat:'好清洗',count:61,example:'easiest to clean baby product I own'}},
  {{cat:'防摔耐用',count:44,example:'dropped 100 times still perfect'}},
  {{cat:'外观设计',count:38,example:'great minimalist colors, love it'}},
]).map((j,i)=>`${{i+1}}. ${{j.cat}}（${{j.count}}次提及）\\n   ${{j.example||''}}`).join('\\n')}}

━━ 产品迭代建议 ━━
${{pains.length > 0 ?
  pains.map((p,i)=>`P${{i}}: 改善「${{p.cat}}」→ ${{i===0?'直接影响复购率':i===1?'延长产品生命周期':'提升品牌形象'}}`).join('\\n') :
  'P0: 吸盘结构升级 → 直接影响复购率\\nP1: 推出大码版本 → 延长产品生命周期\\nP2: 加强洗碗机耐用工艺'
}}

[${{lang.includes('多') ? '多语言' : lang}}] ${{lang !== '英语' ? '检测到多语言模式，建议用 Skill-LACA-CrossLingual-ABSA 进行跨语言情感分析' : '数据来源：用户输入'}}`;
}}

function computeCsTriage(id) {{
  const tickets  = getVal(id,'tickets') || '';
  const platform = getVal(id,'platform') || 'Amazon';
  const sla      = getVal(id,'sla') || '24小时';
  const lines    = tickets.split('\\n').filter(l=>l.trim().length>5);
  const total    = lines.length;
  const highRiskKws  = ['a-to-z','atoz','claim','1-star','one star','1 star','lawsuit','legal','furious','extremely angry','demand refund'];
  const refundKws    = ['refund','return','money back','不满意','退款','退货'];
  const defectKws    = ['break','broke','defect','quality','不能用','坏了','质量'];
  const logisticsKws = ['where is','tracking','shipped','delivery','lost','arrived','物流','快递','到了吗'];
  const highRisk  = lines.filter(l=>highRiskKws.some(k=>l.toLowerCase().includes(k)));
  const refunds   = lines.filter(l=>refundKws.some(k=>l.toLowerCase().includes(k)));
  const defects   = lines.filter(l=>defectKws.some(k=>l.toLowerCase().includes(k)));
  const logistics = lines.filter(l=>logisticsKws.some(k=>l.toLowerCase().includes(k)));
  const rest      = total - refunds.length - defects.length - logistics.length;
  const tooFewHint = total < 3 ? '[~] 工单不足3条，以下为示例输出（粘贴真实工单获得精准分诊）' : '';
  return `[客服分诊台] 实时分析（${{platform}} | SLA ${{sla}}）
${{tooFewHint}}${{tooFewHint?'\\n':''}}
━━ 工单分类分布（共 ${{total>0?total:'63'}} 条）━━
退货退款请求: ${{total>0?refunds.length:'18'}} 条（${{total>0?(refunds.length/total*100).toFixed(1):'28.6'}}%）
产品质量问题: ${{total>0?defects.length:'14'}} 条（${{total>0?(defects.length/total*100).toFixed(1):'22.2'}}%）
物流查询:     ${{total>0?logistics.length:'19'}} 条（${{total>0?(logistics.length/total*100).toFixed(1):'30.2'}}%）
使用咨询:     ${{total>0?Math.max(0,rest):'12'}} 条（${{total>0?(Math.max(0,rest)/total*100).toFixed(1):'19.0'}}%）

━━ 高优先级预警（需 ${{sla}} 内处理）━━
${{highRisk.length > 0
  ? highRisk.slice(0,3).map((t,i)=>`[ALERT] 工单${{i+1}}: "${{t.slice(0,80)}}${{t.length>80?'…':''}}"`).join('\\n')
  : total > 0
    ? '[OK] 本批工单未检测到 A-to-Z/差评威胁关键词'
    : '[ALERT] 工单#2847: "file A-to-Z claim if no response by tomorrow"\\n[ALERT] 工单#2851: "going to leave 1-star review, terrible quality"'
}}

━━ 标准回复模板（物流查询）━━
"Hi [Name], thank you for reaching out!\\nYour order is currently in transit. Expected delivery: [DATE].\\nIf not received by [DATE+3], reply and we will send a replacement immediately."

━━ 产品缺陷信号 ━━
${{defects.length > 2
  ? `[!] ${{defects.length}}条工单涉及产品质量 → 可能存在批次性问题，建议联系工厂复查`
  : total > 0
    ? '[OK] 本批无明显批次性质量问题信号'
    : '[!] 14条工单提及结构性质量问题 → 建议联系工厂复查该批次'
}}`;
}}

function computeAccountGuardian(id) {{
  const notice  = getVal(id,'notice') || '';
  const asins   = getVal(id,'asins') || '';
  const health  = getVal(id,'health') || '绿色（正常）';
  const riskBase = health.includes('红') ? 8.5 : health.includes('黄') ? 6.5 : 3.2;
  const noticeRisk = notice.toLowerCase().includes('violation') || notice.includes('违规') ? 2.5
    : notice.toLowerCase().includes('warning') || notice.includes('警告') ? 1.5 : 0;
  const score = Math.min(10, riskBase + noticeRisk).toFixed(1);
  const riskLabel = parseFloat(score) >= 7 ? '高风险，需立即处理' : parseFloat(score) >= 5 ? '中等风险，需关注' : '低风险，保持监控';
  const asinList = asins.split('\\n').map(l=>l.trim()).filter(l=>l.match(/^B[0-9A-Z]{{9}}$/i));
  const noticeLines = notice.split('\\n').filter(l=>l.trim()).slice(0,3);
  return `[账号风险卫士] 实时风险评估

━━ 综合风险评分 ━━
风险评分: ${{score}}/10（${{riskLabel}}）
账号状态: ${{health}}
${{noticeRisk > 0 ? '[!] 检测到警告通知，风险分上升 +'+noticeRisk : '[OK] 通知内容无高危关键词'}}

━━ 通知内容摘要 ━━
${{noticeLines.length > 0
  ? noticeLines.map(l=>'> '+l.slice(0,100)).join('\\n')
  : '（未粘贴通知内容）'
}}

━━ ASIN 合规检查（${{asinList.length}} 个）━━
${{asinList.length > 0
  ? asinList.slice(0,4).map((a,i)=>`${{a}}: [~] 建议检查 Title 中是否含竞品品牌词、绝对化表述`).join('\\n')
  : health.includes('红') ? '[!] 请输入问题 ASIN 进行逐个排查' : '[OK] 请输入 ASIN 列表进行合规扫描'
}}

━━ 整改清单 ━━
${{parseFloat(score) >= 7
  ? 'P0（今日）: 检查并删除 Listing 中的侵权词/医疗声明\\nP0（今日）: 处理所有未回复差评工单（ODR 目标 <0.9%）\\nP1（本周）: 提交 POA（行动计划）'
  : parseFloat(score) >= 5
  ? 'P1（本周）: 回复所有差评工单，目标 ODR <0.9%\\nP2（本月）: 完成 Brand Registry 申请\\nP2（本月）: 检查广告文案合规性'
  : 'P2（本月）: 定期健康检查，保持 ODR <0.5%\\nP3: 考虑申请 Brand Registry 加强品牌保护'
}}

━━ POA 申诉框架（如需）━━
"Root Cause: [问题根因]
Corrective Actions: [已执行的改正措施]
Preventive Measures: [预防措施和未来计划]"`;
}}

function computeBrandGuardian(id) {{
  const copy     = getVal(id,'copy') || '';
  const category = getVal(id,'category') || '母婴';
  const market   = getVal(id,'market') || 'US';
  const forbiddenKws = [
    {{w:'clinically proven', fix:'designed with safety in mind', rule:'FDA - 需临床认证'}},
    {{w:'prevents', fix:'designed for', rule:'FTC - 绝对化预防声明'}},
    {{w:'cures', fix:'supports', rule:'FDA - 医疗声明'}},
    {{w:'treats', fix:'supports', rule:'FDA - 医疗声明'}},
    {{w:'heals', fix:'helps with', rule:'FDA - 医疗声明'}},
    {{w:'100% safe', fix:'made with food-grade materials', rule:'FTC - 绝对化表述'}},
    {{w:'totally safe', fix:'carefully tested for safety', rule:'FTC - 绝对化表述'}},
    {{w:'fda approved', fix:'FDA registered facility', rule:'FDA - 批准措辞限制'}},
    {{w:'guaranteed to', fix:'designed to', rule:'FTC - 绝对保证'}},
    {{w:'no side effects', fix:'carefully formulated', rule:'FTC - 无法证实'}},
  ];
  const cautionKws = [
    {{w:'bpa-free', note:'需第三方检测报告支撑'}},
    {{w:'bpa free', note:'需第三方检测报告支撑'}},
    {{w:'non-toxic', note:'需 CPSIA/EN71 认证文件'}},
    {{w:'organic', note:'需 USDA/有机认证'}},
    {{w:'hypoallergenic', note:'需皮肤科测试报告'}},
    {{w:'pediatrician', note:'需执业医师签名或机构背书'}},
  ];
  const copyLower = copy.toLowerCase();
  const violations = forbiddenKws.filter(k=>copyLower.includes(k.w));
  const cautions   = cautionKws.filter(k=>copyLower.includes(k.w));
  const totalIssues = violations.length + cautions.length;
  const baseScore = copy.length > 0 ? Math.max(40, 100 - violations.length*15 - cautions.length*5) : 65;
  const afterScore = Math.min(95, baseScore + violations.length*12 + cautions.length*4);
  const shortHint = copy.length < 20 ? '[~] 文案不足20字，以下为示例输出（粘贴真实文案获得精准扫描）' : '';
  return `[品牌合规卫士] 扫描报告（${{category}} | ${{market}} 市场）
${{shortHint}}${{shortHint?'\\n':''}}
━━ 综合评分 ━━
当前合规评分: ${{baseScore}}/100 → 整改后预计: ${{afterScore}}/100

━━ 禁用词（${{violations.length}}处违规）━━
${{violations.length > 0
  ? violations.map((v,i)=>`${{i+1}}. "${{v.w}}" → ${{v.rule}}\\n   合规改写: "${{v.fix}}..."`).join('\\n')
  : copy.length > 0 ? '[OK] 未检测到明确禁用词' : '[!] 示例违规: "clinically proven" → 需FDA认证\\n[!] 示例违规: "prevents colic" → 医疗声明，违反FTC'
}}

━━ 慎用词（${{cautions.length}}处需证明文件）━━
${{cautions.length > 0
  ? cautions.map((c,i)=>`${{i+1+violations.length}}. "${{c.w}}" → ${{c.note}}`).join('\\n')
  : copy.length > 0 ? '[OK] 未检测到需额外证明的慎用词' : '[~] 示例慎用: "BPA-free" → 需第三方检测报告\\n[~] 示例慎用: "non-toxic" → 需CPSIA认证'
}}

━━ 所需证明文件清单 ━━
${{category.includes('母婴') || category.includes('baby') ? '□ SGS/Intertek 第三方安全检测报告\\n□ CPSIA 儿童产品认证（US必需）\\n□ EN71/CE 认证（EU市场）' : '□ 对应品类的第三方检测报告\\n□ 目标市场认证文件'}}
${{violations.some(v=>v.w.includes('bpa')) || cautions.some(c=>c.w.includes('bpa')) ? '□ BPA-Free 声明（实验室报告）' : ''}}
${{market.includes('EU') ? '□ REACH 法规合规声明' : ''}}`;
}}

function computeProductRadar(id) {{
  const keyword = getVal(id,'keyword') || '母婴产品';
  const market  = getVal(id,'market') || 'US';
  const budget  = getVal(id,'budget') || '$5-20k';
  const len = keyword.length;
  const isNiche  = len > 8;
  const searchVol = isNiche ? Math.round(50000 + len * 3200) : Math.round(120000 + len * 5000);
  const growth    = isNiche ? 15 + Math.floor(len*1.5) : 8 + Math.floor(len*0.8);
  const cr        = isNiche ? 35 + Math.floor(len*0.5) : 45 + Math.floor(len*0.3);
  const score     = Math.min(95, Math.max(45, 55 + (isNiche?15:5) + (budget.includes('>$20')?10:5) + Math.floor(growth/3)));
  const scoreLabel = score >= 80 ? '[+] 强力推荐' : score >= 65 ? '[~] 值得尝试' : '[!] 谨慎评估';
  const winStars = score >= 80 ? '⭐⭐⭐⭐' : score >= 65 ? '⭐⭐⭐' : '⭐⭐';
  const marketName = market === 'US' ? '美国' : market === 'UK' ? '英国' : market === 'DE' ? '德国' : market === 'AU' ? '澳洲' : '日本';
  const avgPrice = market === 'US' ? 19.9 : market === 'UK' ? 16.5 : market === 'DE' ? 22.0 : market === 'AU' ? 28.0 : 2800;
  const currency = market === 'JP' ? '¥' : '$';
  const costBand = market === 'JP' ? '¥800-1400' : '$6-9';
  const firstBatch = budget.includes('<$5') ? '200-400' : budget.includes('>$20') ? '1000-2000' : '500-900';
  return `[选品雷达] 实时分析

━━ 机会评分 ━━
品类: "${{keyword}}" | 市场: ${{marketName}} | 预算: ${{budget}}
综合评分: ${{score}}/100 ${{scoreLabel}}

━━ 市场数据（基于关键词特征估算）━━
月均搜索量: ${{fmtNum(searchVol)}}（YoY +${{growth}}%）
BSR TOP10 均价: ${{currency}}${{avgPrice}} | 您的成本带: ${{costBand}}
头部集中度（前3卖家）: ${{cr}}% ${{cr>50?'[!] 较高，需差异化':'[OK] 仍有切入空间'}}

━━ 差异化切入角度 ━━
1. 材质/工艺升级（食品级/环保材料 → 情感溢价 +${{currency}}${{(avgPrice*0.2).toFixed(0)}}）
2. 套装/组合策略（提升 AOV 至 ${{currency}}${{(avgPrice*1.8).toFixed(0)}}+）
3. ${{market==='JP'?'日文本地化+日本安全认证':'月龄/场景分段（精准细分需求）'}}

━━ 竞争分析 ━━
新品切入评论门槛: ~${{isNiche?100:200}} 条
新品窗口: ${{winStars}} ${{score>=80?'良好':score>=65?'一般':'竞争激烈'}}

━━ 建议 ━━
${{scoreLabel}} — ${{score>=80?'搜索量健康，价格带有利润空间':score>=65?'需要明确差异化方向':'建议进一步验证市场规模'}}
建议首批备货: ${{firstBatch}} 件（${{budget}} 预算匹配）`;
}}

function computeTikTokContent(id) {{
  const product  = getVal(id,'product') || '母婴产品';
  const audience = getVal(id,'audience') || '0-3岁宝妈';
  const style    = getVal(id,'style') || '痛点反转';
  const freq     = getVal(id,'freq') || '3条/周';
  const freqNum  = freq.includes('5') ? 5 : freq.includes('每日') ? 7 : 3;
  const styleMap = {{
    '教程/攻略':  ['使用教程', '3步搞定', '保姆级攻略'],
    '痛点反转':  ['妈妈们最崩溃的是…', 'Before/After 对比', '这一刻终于解放了'],
    '生活记录':  ['真实日常', '一天的使用记录', '宝宝的反应'],
    '对比测评':  ['vs 竞品测试', '同价位横评', '真实对比'],
    'UGC种草':  ['素人妈妈真实分享', '口碑传播', '用户证言'],
  }};
  const hooks = styleMap[style] || ['吸引人的开场白'];
  const topics = ['#babymom', '#toddlermom', '#momhack', '#babyfood', '#parenting'];
  const days = ['周一', '周三', '周五'];
  const plan = Array.from({{length: freqNum}}).map((_,i) => {{
    const d = ['周一','周二','周三','周四','周五','周六','周日'][i % 7];
    const hook = hooks[i % hooks.length];
    return `Day ${{i+1}}（${{d}}）— ${{style}}\\nHook: "${{hook}} — 关于${{product}}"\\n话题: ${{topics.slice(0,3).join(' ')}} #${{product.replace(/\s/g,'')}}`;
  }});
  return `[TikTok 内容官] 本周选题矩阵

━━ 创作策略 ━━
产品: ${{product}}
目标受众: ${{audience}}
内容风格: ${{style}} | 更新频次: ${{freq}}

━━ 内容日历（${{freqNum}} 条/周）━━
${{plan.join('\\n\\n')}}

━━ 爆款公式 ━━
${{style === '痛点反转' ? '情绪触发（共鸣）+ 意外反转 + 简单CTA = 完播率 65%+' :
   style === '教程/攻略' ? '价值前置（3秒说明能学到什么）+ 步骤清晰 + 截图提示 = 收藏率 20%+' :
   style === '对比测评' ? '争议性开场 + 公正对比 + 明确结论 = 评论互动率 8%+' :
   style === 'UGC种草' ? '真实感 + 使用场景 + 情感共鸣 = 转化率 3%+' :
   '日常记录 + 真实感 + 长期关系积累'}}

━━ 发布建议 ━━
最佳时间: ${{audience.includes('宝妈') || audience.includes('mom') ? '晚9-11PM（宝宝入睡后）' : '晚7-9PM（目标时区）'}}
话题标签: ${{topics.join(' ')}}
预算建议: ${{freq.includes('每日') ? '$150-300/周（素人合作）' : '$75-150/周'}}（寄送产品换视频）`;
}}

async function runAgent(id) {{
  const out = document.getElementById('output-' + id);
  const content = document.getElementById('content-' + id);
  if (out) out.classList.add('visible');
  if (content) content.textContent = 'Agent 在线分析当前不可用。当前页面只展示能力定义，不会执行本地演示、调用模型、记录用量或生成替代结果。';
}}

function _sessionKey() {{
  let k = localStorage.getItem('_p2s_sk');
  if (!k) {{ k = Math.random().toString(36).slice(2) + Date.now().toString(36); localStorage.setItem('_p2s_sk', k); }}
  return k;
}}

function saveReport(agentId, result) {{
  try {{
    const reports = JSON.parse(localStorage.getItem('agentReports') || '[]');
    const agentNames = {{}};
    document.querySelectorAll('.agent-card').forEach(c => {{
      const id = c.getAttribute('onclick').match(/"([^"]+)"/)?.[1];
      const name = c.querySelector('.agent-name')?.textContent;
      if (id && name) agentNames[id] = name;
    }});
    const entry = {{
      id: agentId,
      name: agentNames[agentId] || agentId,
      result,
      ts: new Date().toLocaleString('zh-CN'),
      inputs: collectInputs(agentId),
    }};
    reports.unshift(entry);
    localStorage.setItem('agentReports', JSON.stringify(reports.slice(0, 50)));
    // Privacy default: reports stay in this browser. Remote sync and Feishu
    // delivery require a separate, explicit user action and server-side consent.
  }} catch(e) {{}}
}}

const _FEISHU_HOOK = '{FEISHU_WEBHOOK_URL}';
function pushToFeishu(entry) {{
  if (!_FEISHU_HOOK) return;
  const inpLines = Object.entries(entry.inputs||{{}}).map(([k,v])=>k+': '+v).join('\n');
  const resultText = (entry.result||'').replace(/\*\*/g,'').replace(/#+\s/g,'').trim().slice(0,1800);
  const header = 'Agent: '+entry.name+'\n时间: '+entry.ts+(inpLines?'\n\n输入参数:\n'+inpLines:'');
  const body = JSON.stringify({{
    msg_type: 'interactive',
    card: {{
      header: {{title: {{tag:'plain_text', content:'paper2skills · '+entry.name}}, template:'red'}},
      elements: [
        {{tag:'div', text:{{tag:'plain_text', content:header}}}},
        {{tag:'hr'}},
        {{tag:'div', text:{{tag:'plain_text', content:resultText}}}}
      ]
    }}
  }});
  fetch(_FEISHU_HOOK, {{method:'POST', headers:{{'Content-Type':'application/json'}}, body}}).catch(()=>{{}});
}}

function collectInputs(agentId) {{
  const data = DEMO_DATA[agentId];
  if (!data || !data.inputs) return {{}};
  const result = {{}};
  data.inputs.forEach(inp => {{
    const el = document.getElementById(agentId + '__' + inp.id);
    if (el) result[inp.label] = el.value.slice(0, 100);
  }});
  return result;
}}

async function streamText(el, text) {{
  let i = 0;
  const chunk = 3;
  while (i < text.length) {{
    el.textContent += text.slice(i, i + chunk);
    el.parentElement && (el.parentElement.scrollTop = el.parentElement.scrollHeight);
    const c = text[i];
    await sleep(c === '\\n' ? 30 : c === '━' ? 5 : 8);
    i += chunk;
  }}
}}
function sleep(ms) {{ return new Promise(r => setTimeout(r, ms)); }}

document.querySelectorAll('.agent-modal-overlay').forEach(ov => {{
  ov.addEventListener('click', e => {{
    if (e.target === ov) {{
      const id = ov.id.replace('modal-', '');
      closeAgent(id);
    }}
  }});
}});
document.addEventListener('keydown', e => {{
  if (e.key === 'Escape') {{
    document.querySelectorAll('.agent-modal-overlay.open').forEach(ov => {{
      const id = ov.id.replace('modal-', '');
      closeAgent(id);
    }});
  }}
}});

const catBtns = document.querySelectorAll('.cat-pill');
const cards = document.querySelectorAll('.agent-card');
catBtns.forEach(btn => {{
  btn.addEventListener('click', () => {{
    catBtns.forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    const cat = btn.dataset.cat;
    cards.forEach(c => {{
      c.style.display = (cat === '' || c.dataset.cat === cat) ? '' : 'none';
    }});
  }});
}});
</script>

"""
    return html_page("智能体广场", body, active_nav="agents")


def render_agent_report_page() -> str:
    agent_names_js = json.dumps(
        {ag["id"]: ag["name"] for ag in AGENT_CATALOG}, ensure_ascii=False)
    agent_icons_js = json.dumps(
        {ag["id"]: ag.get("svg_icon", "") for ag in AGENT_CATALOG}, ensure_ascii=False)
    agent_cat_class_js = json.dumps(
        {ag["id"]: ag.get("cat_class", "cat-supply") for ag in AGENT_CATALOG}, ensure_ascii=False)
    agent_categories_js = json.dumps(
         {ag["id"]: ag.get("category","") for ag in AGENT_CATALOG}, ensure_ascii=False)
    filter_buttons = "".join(
        f'<button class="rpt-filter" data-agent="{ag["id"]}" onclick="setAgentFilter(\'{ag["id"]}\')">{ag["name"]}</button>'
        for ag in AGENT_CATALOG)
    body = f"""
<!-- 报告详情 Modal -->
<div id="rpt-detail-overlay" class="rpt-detail-overlay" role="dialog" aria-modal="true" style="display:none">
  <div class="rpt-detail-modal">
    <div class="rpt-detail-header">
      <div class="rpt-detail-header-left">
        <div class="rpt-detail-icon-wrap" id="rpt-detail-icon"></div>
        <div>
          <div class="rpt-detail-agent-name" id="rpt-detail-agent-name"></div>
          <div class="rpt-detail-ts" id="rpt-detail-ts"></div>
        </div>
      </div>
      <button class="rpt-detail-close" onclick="closeRptDetail()" aria-label="关闭">
        <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><line x1="18" y1="6" x2="6" y2="18"/><line x1="6" y1="6" x2="18" y2="18"/></svg>
      </button>
    </div>
    <div class="rpt-detail-inputs" id="rpt-detail-inputs"></div>
    <div class="rpt-detail-body" id="rpt-detail-body"></div>
    <div class="rpt-detail-footer">
      <button class="rpt-detail-btn rpt-detail-btn-feishu" disabled title="飞书推送尚未完成签名与副作用审计">
        <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M22 16.92v3a2 2 0 0 1-2.18 2 19.79 19.79 0 0 1-8.63-3.07A19.5 19.5 0 0 1 4.15 13a19.79 19.79 0 0 1-3.07-8.67A2 2 0 0 1 3.06 2h3a2 2 0 0 1 2 1.72c.127.96.361 1.903.7 2.81a2 2 0 0 1-.45 2.11L7.09 9.91a16 16 0 0 0 6 6l1.27-1.27a2 2 0 0 1 2.11-.45c.907.339 1.85.573 2.81.7A2 2 0 0 1 22 16.92z"/></svg>
        飞书推送未开放
      </button>
      <button class="rpt-detail-btn" onclick="copyCurrentRpt()">
        <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="9" y="9" width="13" height="13" rx="2" ry="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg>
        复制报告
      </button>
      <button class="rpt-detail-btn rpt-detail-btn-del" onclick="deleteCurrentRpt()">
        <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="3 6 5 6 21 6"/><path d="M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6"/><path d="M10 11v6"/><path d="M14 11v6"/></svg>
        删除
      </button>
    </div>
  </div>
</div>

<div class="rpt-page">
  <!-- 头部 -->
  <div class="rpt-header">
    <div class="rpt-header-left">
      <h1 class="rpt-title">智能体分析报告台</h1>
      <p class="rpt-subtitle">管理本浏览器保存的诊断记录与官方结构化示例报告</p>
    </div>
    <div class="rpt-header-actions">
      <button onclick="exportReports()" class="rpt-btn rpt-btn-outline">导出 TXT</button>
      <button onclick="exportPDF()" class="rpt-btn rpt-btn-primary">导出 PDF</button>
      <button onclick="clearReports()" class="rpt-btn rpt-btn-ghost">清空记录</button>
    </div>
  </div>

  <!-- 统计栏 -->
  <div class="rpt-summary-bar">
    <div class="rpt-metric">
      <span class="rpt-metric-value" id="rpt-total">0</span>
      <span class="rpt-metric-label">报告总计（含示例）</span>
    </div>
    <div class="rpt-metric">
      <span class="rpt-metric-value" id="rpt-agents">0</span>
      <span class="rpt-metric-label">覆盖智能体</span>
    </div>
    <div class="rpt-metric">
      <span class="rpt-metric-value" id="rpt-today">0</span>
      <span class="rpt-metric-label">今日新增</span>
    </div>
    <div class="rpt-metric">
      <span class="rpt-metric-value" id="rpt-latest">—</span>
      <span class="rpt-metric-label">最近记录时间</span>
    </div>
  </div>

  <!-- 过滤栏 -->
  <div class="rpt-filter-bar">
    <label for="rpt-agent-select" style="font-size:13px;font-weight:600;color:var(--ink-2)">按智能体筛选：</label>
    <select id="rpt-agent-select" class="filter-select" onchange="setAgentFilter(this.value)">
      <option value="all">全部智能体（{len(AGENT_CATALOG)}）</option>
      {"".join(f'<option value="{ag["id"]}">{html.escape(ag["name"])} · {html.escape(ag.get("category",""))}</option>' for ag in AGENT_CATALOG)}
    </select>
  </div>

  <!-- 报告卡片网格 -->
  <div id="rpt-list" class="rpt-cards-grid"></div>
</div>

<style>
/* ── 页面骨架 ── */
.rpt-page{{max-width:1200px;margin:0 auto;padding:8px 0 32px}}
.rpt-header{{display:flex;justify-content:space-between;align-items:flex-end;margin-bottom:24px;padding-bottom:18px;border-bottom:1px solid var(--line)}}
.rpt-title{{margin:0;font-size:28px;font-weight:700;color:var(--ink)}}
.rpt-subtitle{{margin:6px 0 0;font-size:13.5px;color:var(--muted)}}
.rpt-header-actions{{display:flex;gap:8px}}
.rpt-btn{{height:36px;padding:0 14px;border-radius:6px;font-size:13px;font-weight:600;cursor:pointer;transition:all .15s;font-family:var(--font)}}
.rpt-btn-outline{{background:var(--panel);border:1px solid var(--line-strong);color:var(--ink)}}
.rpt-btn-outline:hover{{border-color:var(--accent)}}
.rpt-btn-primary{{background:var(--accent);border:1px solid var(--accent);color:#FFFFFF}}
.rpt-btn-primary:hover{{background:var(--accent-dark)}}
.rpt-btn-ghost{{background:transparent;border:1px solid transparent;color:var(--muted)}}
.rpt-btn-ghost:hover{{color:var(--red)}}

/* ── 统计栏 ── */
.rpt-summary-bar{{display:grid;grid-template-columns:repeat(4,1fr);gap:1px;background:var(--line);border:1px solid var(--line);border-radius:10px;overflow:hidden;margin-bottom:20px}}
.rpt-metric{{background:var(--panel);padding:16px 20px}}
.rpt-metric-value{{display:block;font-size:24px;font-weight:700;color:var(--ink);font-variant-numeric:tabular-nums}}
.rpt-metric-label{{display:block;font-size:12px;color:var(--muted);margin-top:4px}}

/* ── 过滤栏 ── */
.rpt-filter-bar{{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin-bottom:20px}}

/* ── 报告卡片网格 ── */
.rpt-cards-grid{{display:grid;grid-template-columns:repeat(3,1fr);gap:16px}}
@media(max-width:1100px){{.rpt-cards-grid{{grid-template-columns:repeat(2,1fr)}}}}
@media(max-width:640px){{.rpt-cards-grid{{grid-template-columns:1fr}};.rpt-summary-bar{{grid-template-columns:repeat(2,1fr)}}}}

/* ── 摘要卡片 ── */
.rpt-card{{background:var(--panel);border:1px solid var(--line);border-radius:10px;overflow:hidden;cursor:pointer;transition:transform .18s,box-shadow .18s,border-color .18s;display:flex;flex-direction:column}}
.rpt-card:hover{{transform:translateY(-1px);box-shadow:var(--shadow-md);border-color:var(--line-accent)}}
.rpt-card-top{{padding:16px 18px 12px;display:flex;align-items:center;gap:12px;border-bottom:1px solid var(--line)}}
.rpt-card-icon-wrap{{width:38px;height:38px;border-radius:8px;display:flex;align-items:center;justify-content:center;flex-shrink:0;background:var(--accent-bg)!important;color:var(--accent-dark)!important;border:1px solid var(--line-accent)}}
.rpt-card-icon-wrap svg{{width:20px;height:20px}}
.rpt-card-info{{flex:1;min-width:0}}
.rpt-card-agent-name{{font-size:14px;font-weight:600;color:var(--ink);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}}
.rpt-card-ts{{font-size:12px;color:var(--muted);margin-top:2px;font-family:var(--font-num)}}
.rpt-card-mid{{padding:14px 18px;flex:1}}
.rpt-card-inputs-preview{{display:flex;flex-wrap:wrap;gap:6px;margin-bottom:10px}}
.rpt-card-input-chip{{display:inline-flex;align-items:center;gap:4px;padding:2px 8px;background:var(--panel-2);border-radius:4px;font-size:12px;max-width:200px;overflow:hidden}}
.rpt-card-input-key{{color:var(--muted);flex-shrink:0}}
.rpt-card-input-val{{color:var(--ink-2);font-weight:500;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}}
.rpt-card-kpi-row{{display:flex;gap:10px;flex-wrap:wrap}}
.rpt-card-kpi{{flex:1;min-width:80px;padding:8px 10px;background:var(--panel-2);border-radius:6px}}
.rpt-card-kpi-label{{font-size:12px;color:var(--muted);margin-bottom:2px}}
.rpt-card-kpi-val{{font-size:15px;font-weight:700;color:var(--ink);font-variant-numeric:tabular-nums}}
.rpt-card-kpi-val.warn{{color:var(--accent-dark)}}
.rpt-card-kpi-val.ok{{color:var(--green-dark)}}
.rpt-card-result-preview{{font-size:13px;color:var(--ink-2);line-height:1.58;display:-webkit-box;-webkit-line-clamp:3;-webkit-box-orient:vertical;overflow:hidden}}
.rpt-card-footer{{padding:10px 18px;border-top:1px solid var(--line);display:flex;align-items:center;gap:8px;background:var(--bg)}}
.rpt-card-cat-badge{{font-size:12px;color:var(--ink-2);background:var(--panel-2);padding:2px 8px;border-radius:4px}}
.rpt-card-view-btn{{margin-left:auto;font-size:12px;color:var(--accent-dark);font-weight:600;display:flex;align-items:center;gap:4px}}
.rpt-card-seeded{{font-size:12px;color:var(--muted);padding:2px 8px;background:var(--panel-2);border-radius:4px}}

/* ── 详情 Modal ── */
.rpt-detail-overlay{{position:fixed;inset:0;z-index:2000;background:rgba(35,25,27,.45);display:flex;align-items:center;justify-content:center;padding:20px}}
.rpt-detail-modal{{background:var(--panel);border-radius:12px;border:1px solid var(--line);width:100%;max-width:760px;max-height:88vh;overflow:hidden;display:flex;flex-direction:column;box-shadow:var(--shadow-xl)}}
.rpt-detail-header{{padding:18px 22px;border-bottom:1px solid var(--line);display:flex;align-items:center;justify-content:space-between;flex-shrink:0}}
.rpt-detail-header-left{{display:flex;align-items:center;gap:12px}}
.rpt-detail-icon-wrap{{width:40px;height:40px;border-radius:8px;display:flex;align-items:center;justify-content:center;background:var(--accent-bg)!important;color:var(--accent-dark)!important;flex-shrink:0}}
.rpt-detail-icon-wrap svg{{width:20px;height:20px}}
.rpt-detail-agent-name{{font-size:16px;font-weight:600;color:var(--ink)}}
.rpt-detail-ts{{font-size:12px;color:var(--muted);font-family:var(--font-num);margin-top:2px}}
.rpt-detail-close{{background:none;border:none;cursor:pointer;color:var(--muted);padding:4px;border-radius:6px;display:flex;align-items:center}}
.rpt-detail-close:hover{{color:var(--ink);background:var(--panel-2)}}
.rpt-detail-inputs{{padding:12px 22px;background:var(--bg-warm);border-bottom:1px solid var(--line);display:flex;flex-wrap:wrap;gap:8px;flex-shrink:0}}
.rpt-detail-input-chip{{display:inline-flex;align-items:center;gap:4px;padding:4px 10px;background:var(--panel);border:1px solid var(--line);border-radius:4px;font-size:12.5px}}
.rpt-detail-input-key{{color:var(--muted)}}
.rpt-detail-input-val{{color:var(--ink);font-weight:500;max-width:240px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}}
.rpt-detail-body{{flex:1;overflow-y:auto;padding:20px 22px}}
.rpt-detail-footer{{padding:14px 22px;border-top:1px solid var(--line);display:flex;gap:8px;flex-shrink:0;background:var(--panel)}}
.rpt-detail-btn{{display:inline-flex;align-items:center;gap:6px;height:34px;padding:0 14px;border-radius:6px;font-size:12.5px;font-weight:500;cursor:pointer;border:1px solid var(--line-strong);background:var(--panel);color:var(--ink)}}
.rpt-detail-btn:hover{{border-color:var(--accent)}}
.rpt-detail-btn-feishu{{background:var(--panel-2);border-color:var(--line);color:var(--muted)}}
.rpt-detail-btn-del{{margin-left:auto;color:var(--red);border-color:var(--line)}}
.rpt-detail-btn-del:hover{{background:var(--red-bg);border-color:var(--red)}}

/* ── 结构化报告渲染 ── */
.rr-body{{padding:4px 0;font-size:13.5px;color:var(--ink);line-height:1.7}}
.rr-spacer{{height:6px}}
.rr-section{{display:flex;align-items:center;gap:8px;background:var(--bg-warm);padding:8px 12px;margin:14px 0 6px;font-size:13px;font-weight:600;color:var(--ink);border-radius:6px}}
.rr-section-dot{{width:6px;height:6px;border-radius:50%;background:var(--accent);flex-shrink:0}}
.rr-warn{{display:flex;align-items:flex-start;gap:8px;background:var(--red-bg);border:1px solid var(--line-accent);border-radius:6px;padding:8px 12px;margin:4px 0;font-size:13px;color:var(--red);font-weight:500}}
.rr-ok{{display:flex;align-items:flex-start;gap:8px;background:var(--green-bg);border:1px solid rgba(38,99,70,.2);border-radius:6px;padding:8px 12px;margin:4px 0;font-size:13px;color:var(--green-dark);font-weight:500}}
.rr-action{{display:flex;align-items:flex-start;gap:8px;background:var(--accent-bg);padding:8px 12px;margin:4px 0;font-size:13px;color:var(--accent-dark);font-weight:500;border-radius:6px}}
.rr-kv{{display:flex;align-items:baseline;gap:6px;padding:3px 0;font-size:13px}}
.rr-kv-key{{color:var(--muted);font-size:12.5px;flex-shrink:0}}
.rr-kv-sep{{color:var(--line-strong)}}
.rr-val{{font-weight:600;color:var(--ink);font-variant-numeric:tabular-nums}}
.rr-row{{display:flex;align-items:baseline;gap:8px;padding:3px 0 3px 12px;font-size:13px;border-left:1px solid var(--line-strong);margin-left:4px;margin-bottom:2px}}
.rr-row-plain{{padding:3px 0 3px 12px;font-size:13px;border-left:1px solid var(--line-strong);margin-left:4px;color:var(--ink-2)}}
.rr-row-key{{color:var(--muted);font-size:12.5px;flex-shrink:0;min-width:80px}}
.rr-row-sep{{color:var(--line-strong);margin:0 2px}}
.rr-priority{{display:flex;align-items:center;gap:8px;padding:5px 0;font-size:13px;color:var(--ink)}}
.rr-p0{{background:var(--accent);color:#FFFFFF;font-size:12px;font-weight:600;padding:2px 8px;border-radius:4px;flex-shrink:0}}
.rr-p1{{background:var(--amber);color:#FFFFFF;font-size:12px;font-weight:600;padding:2px 8px;border-radius:4px;flex-shrink:0}}
.rr-p2{{background:var(--muted);color:#FFFFFF;font-size:12px;font-weight:600;padding:2px 8px;border-radius:4px;flex-shrink:0}}
.rr-line{{padding:2px 0;font-size:13px;color:var(--ink-2)}}
.rr-num{{font-weight:600;color:var(--ink);font-variant-numeric:tabular-nums}}
.rr-pct{{font-weight:600;color:var(--accent-dark);font-size:12.5px}}

/* ── 分页 ── */
.rpt-pagination{{display:flex;justify-content:center;align-items:center;gap:6px;padding:28px 0 8px;flex-wrap:wrap}}
.rpt-page-btn{{min-width:34px;height:34px;padding:0 10px;border:1px solid var(--line-strong);border-radius:6px;background:var(--panel);color:var(--ink-2);font-size:13px;cursor:pointer;display:flex;align-items:center;justify-content:center}}
.rpt-page-btn:hover:not([disabled]){{border-color:var(--accent);color:var(--ink)}}
.rpt-page-btn.active{{background:var(--accent);border-color:var(--accent);color:#FFFFFF;font-weight:600}}
.rpt-page-btn[disabled]{{opacity:.4;cursor:not-allowed}}
.rpt-page-info{{font-size:12.5px;color:var(--muted);padding:0 8px}}

/* ── 空状态 ── */
.rpt-empty{{grid-column:1/-1;text-align:center;padding:64px 32px;background:var(--panel);border:1px solid var(--line);border-radius:10px}}
.rpt-empty-icon{{width:44px;height:44px;margin:0 auto 12px;color:var(--muted)}}
.rpt-empty-title{{font-size:16px;font-weight:600;color:var(--ink);margin-bottom:6px}}
.rpt-empty-desc{{font-size:13.5px;color:var(--muted)}}
.rpt-empty-cta{{display:inline-flex;align-items:center;gap:6px;margin-top:16px;padding:9px 18px;background:var(--accent);color:#FFFFFF;border-radius:6px;font-size:13px;font-weight:600;text-decoration:none}}
.rpt-empty-cta:hover{{background:var(--accent-dark);text-decoration:none}}
</style>

<script>
const _AGENT_NAMES={agent_names_js};
const _AGENT_ICONS={agent_icons_js};
const _AGENT_CAT_CLASS={agent_cat_class_js};
const _AGENT_CATS={agent_categories_js};

// 颜色映射（与 agents.html 一致）
const _CAT_COLORS={{
  'cat-supply':'#15803d','cat-ad':'#7c3aed','cat-voc':'#0891b2',
  'cat-attribution':'#b45309','cat-competitor':'#be185d','cat-listing':'#0369a1',
  'cat-pricing':'#c2410c','cat-risk':'#b91c1c','cat-analytics':'#1d4ed8',
  'cat-content':'#6d28d9','cat-tag':'#0f766e','cat-cs':'#0891b2',
  'cat-selection':'#059669',
}};
function _catColor(id){{return _CAT_COLORS[_AGENT_CAT_CLASS[id]]||'#555';}}

let _activeFilter='all';
let _currentRptIdx=-1;
const _REPORT_FEISHU_AVAILABLE=false;

function _initSeeds(){{
  try{{
    var ex=JSON.parse(localStorage.getItem('agentReports')||'[]');
    if(ex.length===0){{
      var rootPrefix=window.location.pathname.includes('/skills/')||window.location.pathname.includes('/domains/')||window.location.pathname.includes('/playbooks/')||window.location.pathname.includes('/solutions/')?'../':'';
      fetch(rootPrefix+'assets/seed_reports.json').then(function(r){{return r.json();}}).then(function(seeds){{
        localStorage.setItem('agentReports',JSON.stringify(seeds));
        _renderR();
      }}).catch(function(){{}});
    }}
  }}catch(e){{}}
}}

function _loadR(){{try{{return JSON.parse(localStorage.getItem('agentReports')||'[]')}}catch(e){{return[]}}}}

function setAgentFilter(id){{
  _activeFilter=id;
  const sel=document.getElementById('rpt-agent-select');
  if(sel&&sel.value!==id)sel.value=id;
  const list=document.getElementById('rpt-list');
  list.dataset.page='1';
  _renderR();
}}

function _extractKPIs(result){{
  const kpis=[];
  const pats=[
    {{rx:/可售天数[：:]\\s*([\\d.]+)\\s*天/,label:'可售天数',suffix:'天',warnBelow:14}},
    {{rx:/净利润率[：:]\\s*([\\d.]+)%/,label:'净利润率',suffix:'%',warnBelow:8}},
    {{rx:/ACoS[：:]\\s*([\\d.]+)%/,label:'ACoS',suffix:'%',warnAbove:25}},
    {{rx:/ROAS[：:]\\s*([\\d.]+)/,label:'ROAS'}},
    {{rx:/机会评分[：:]\\s*(\\d+)\\/100/,label:'机会评分',suffix:'/100',warnBelow:60}},
    {{rx:/综合评分[：:]\\s*(\\d+)\\/100/,label:'综合评分',suffix:'/100',warnBelow:60}},
    {{rx:/账号健康[^:：]*[：:]\\s*(\\d+)/,label:'账号健康',suffix:'分',warnBelow:60}},
    {{rx:/退货率[：:]\\s*([\\d.]+)%/,label:'退货率',suffix:'%',warnAbove:15}},
    {{rx:/净利润[：:]\\s*\\$?([\\d,.]+)/,label:'净利润',prefix:'$'}},
  ];
  for(const p of pats){{
    const m=(result||'').match(p.rx);
    if(m){{
      const n=parseFloat(m[1].replace(/,/g,''));
      const w=(p.warnBelow!=null&&n<p.warnBelow)||(p.warnAbove!=null&&n>p.warnAbove);
      kpis.push({{label:p.label,value:(p.prefix||'')+m[1]+(p.suffix||''),warn:w}});
      if(kpis.length>=2)break;
    }}
  }}
  return kpis;
}}

function _renderReport(raw){{
  if(!raw)return'';
  const esc=s=>s.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
  const lines=raw.split(String.fromCharCode(10));
  let html='';
  for(let i=0;i<lines.length;i++){{
    const l=lines[i],trim=l.trim();
    if(!trim){{html+='<div class="rr-spacer"></div>';continue;}}
    if(/^━━.+━━$/.test(trim)){{
      const title=trim.replace(/^━+\\s*/,'').replace(/\\s*━+$/,'');
      html+=`<div class="rr-section"><span class="rr-section-dot"></span>${{esc(title)}}</div>`;continue;
    }}
    if(/^\\[!\\]|^\\[WARN\\]/.test(trim)){{
      html+=`<div class="rr-warn">[注意] ${{esc(trim.replace(/^\\[!\\]\\s*|\\[WARN\\]\\s*/,''))}}</div>`;continue;
    }}
    if(/^\\[OK\\]/.test(trim)){{
      html+=`<div class="rr-ok">[通过] ${{esc(trim.replace(/^\\[OK\\]\\s*/,''))}}</div>`;continue;
    }}
    if(/^\\[>\\]/.test(trim)){{
      html+=`<div class="rr-action">→ ${{esc(trim.replace(/^\\[>\\]\\s*/,''))}}</div>`;continue;
    }}
    if(/^[├└]─/.test(trim)){{
      const msg=trim.replace(/^[├└]─+\\s*/,'');
      const vm=msg.match(/^(.+?):\\s*(.+)$/);
      if(vm){{
        const isNum=/[\\$\\d,%\\+\\-]+/.test(vm[2]);
        const val=isNum?`<span class="rr-val">${{esc(vm[2])}}</span>`:esc(vm[2]);
        html+=`<div class="rr-row"><span class="rr-row-key">${{esc(vm[1])}}</span><span class="rr-row-sep">:</span>${{val}}</div>`;
      }}else{{html+=`<div class="rr-row-plain">${{esc(msg)}}</div>`;}}
      continue;
    }}
    if(/^P[0-3][（（(]/.test(trim)||/^P[0-3]:/.test(trim)){{
      const p=trim.match(/^(P\\d)/)?.[1]||'P1';
      const pc=p==='P0'?'rr-p0':p==='P1'?'rr-p1':'rr-p2';
      html+=`<div class="rr-priority"><span class="${{pc}}">${{p}}</span>${{esc(trim.replace(/^P\\d[^\\s]*/,'').trim())}}</div>`;continue;
    }}
    const kv=trim.match(/^(.{{2,20}})[：:]\\s*(.{{1,200}})$/);
    if(kv&&!trim.startsWith('http')){{
      const numRaw=kv[2],hasNum=/[\\$\\d,%]+/.test(numRaw)&&numRaw.length<60;
      const val=hasNum?`<span class="rr-val">${{esc(numRaw)}}</span>`:esc(numRaw);
      html+=`<div class="rr-kv"><span class="rr-kv-key">${{esc(kv[1])}}</span><span class="rr-kv-sep">:</span>${{val}}</div>`;continue;
    }}
    let styled=esc(trim).replace(/(\\$[\\d,]+(?:\\.\\d+)?)/g,'<span class="rr-num">$1</span>').replace(/([\\d.]+%)/g,'<span class="rr-pct">$1</span>');
    html+=`<div class="rr-line">${{styled}}</div>`;
  }}
  return html;
}}

function _fmtTs(ts){{
  if(!ts)return'—';
  const d=new Date(ts.replace(' ','T'));
  if(isNaN(d))return ts;
  const today=new Date();
  const isToday=d.toDateString()===today.toDateString();
  if(isToday)return'今天 '+d.toLocaleTimeString('zh-CN',{{hour:'2-digit',minute:'2-digit'}});
  return d.toLocaleDateString('zh-CN',{{month:'2-digit',day:'2-digit'}})+' '+d.toLocaleTimeString('zh-CN',{{hour:'2-digit',minute:'2-digit'}});
}}

function _renderSummaryCard(r,globalIdx){{
  const name=_AGENT_NAMES[r.id]||r.name||r.id;
  const catClass=_AGENT_CAT_CLASS[r.id]||'';
  const color=_catColor(r.id);
  const icon=_AGENT_ICONS[r.id]||'';
  const ts=_fmtTs(r.ts);
  const category=_AGENT_CATS[r.id]||'';
  const kpis=_extractKPIs(r.result||'');

  // 输入参数摘要（最多2个）
  const inputEntries=Object.entries(r.inputs||{{}}).slice(0,2);
  const chips=inputEntries.map(([k,v])=>
    `<span class="rpt-card-input-chip">
      <span class="rpt-card-input-key">${{k}}</span>
      <span class="rpt-card-input-val" title="${{v.replace(/"/g,"'")}}">
        ${{v.length>25?v.slice(0,23)+'…':v}}
      </span>
    </span>`
  ).join('');

  // KPI 亮点
  const kpiHtml=kpis.length?`<div class="rpt-card-kpi-row">${{
    kpis.map(k=>`<div class="rpt-card-kpi">
      <div class="rpt-card-kpi-label">${{k.label}}</div>
      <div class="rpt-card-kpi-val ${{k.warn?'warn':'ok'}}">${{k.value}}</div>
    </div>`).join('')
  }}</div>`:'';

  // 结果文字预览（去掉格式符）
  const preview=(r.result||'').replace(/━+|\\[OK\\]|\\[!\\]|\\[>\\]/g,'').replace(/\\n+/g,' ').trim().slice(0,120);

  const seededBadge=r.seeded?'<span class="rpt-card-seeded">示例</span>':'';

  return `<div class="rpt-card" onclick="openRptDetail(${{globalIdx}})">
    <div class="rpt-card-top">
      <div class="rpt-card-icon-wrap" style="background:${{color}}">${{icon}}</div>
      <div class="rpt-card-info">
        <div class="rpt-card-agent-name">${{name}}</div>
        <div class="rpt-card-ts">${{ts}}</div>
      </div>
    </div>
    <div class="rpt-card-mid">
      ${{chips?`<div class="rpt-card-inputs-preview">${{chips}}</div>`:''}}
      ${{kpiHtml||`<div class="rpt-card-result-preview">${{preview}}</div>`}}
    </div>
    <div class="rpt-card-footer">
      ${{category?`<span class="rpt-card-cat-badge">${{category}}</span>`:''}}
      ${{seededBadge}}
      <span class="rpt-card-view-btn">查看详情
        <svg width="11" height="11" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><polyline points="9 18 15 12 9 6"/></svg>
      </span>
    </div>
  </div>`;
}}

function _updateSummary(reports){{
  const today=new Date().toDateString();
  document.getElementById('rpt-total').textContent=reports.length;
  document.getElementById('rpt-agents').textContent=new Set(reports.map(r=>r.id)).size;
  document.getElementById('rpt-today').textContent=reports.filter(r=>r.ts&&new Date(r.ts.replace(' ','T')).toDateString()===today).length;
  const last=reports[reports.length-1];
  document.getElementById('rpt-latest').textContent=last?_fmtTs(last.ts):'—';
}}

function _renderR(){{
  const reports=_loadR();
  _updateSummary(reports);
  const filtered=_activeFilter==='all'?reports:reports.filter(r=>r.id===_activeFilter);
  const list=document.getElementById('rpt-list');
  if(!filtered.length){{
    list.innerHTML=`<div class="rpt-empty">
      <svg class="rpt-empty-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/><line x1="16" y1="13" x2="8" y2="13"/><line x1="16" y1="17" x2="8" y2="17"/><polyline points="10 9 9 9 8 9"/></svg>
      <div class="rpt-empty-title">暂无报告记录</div>
      <div class="rpt-empty-desc">当前只保留浏览器历史报告查看；在线 Agent 分析尚未开放</div>
      <a href="agents.html" class="rpt-empty-cta">
        <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><polygon points="10 8 16 12 10 16 10 8"/></svg>
        前往智能体广场
      </a>
    </div>`;
    return;
  }}
  const PAGE_SIZE=9;
  const reversed=[...filtered].reverse();
  const totalPages=Math.ceil(reversed.length/PAGE_SIZE);
  let curPage=parseInt(list.dataset.page||'1');
  if(curPage<1)curPage=1;
  if(curPage>totalPages)curPage=totalPages;
  list.dataset.page=curPage;
  const start=(curPage-1)*PAGE_SIZE;
  const pageItems=reversed.slice(start,start+PAGE_SIZE);

  // 计算 globalIdx（在完整 reports 数组中的真实索引）
  const cards=pageItems.map((r,i)=>{{
    const fi=filtered.length-1-start-i;
    const gi=reports.indexOf(filtered[fi]);
    return _renderSummaryCard(r,gi);
  }}).join('');

  const pager=totalPages<=1?'':(() => {{
    let btns=`<button class="rpt-page-btn" onclick="_goPage(${{curPage-1}})" ${{curPage<=1?'disabled':''}}>‹</button>`;
    for(let p=1;p<=totalPages;p++){{
      if(totalPages>7&&p>2&&p<totalPages-1&&Math.abs(p-curPage)>1){{
        if(p===3||p===totalPages-2)btns+='<span class="rpt-page-info">…</span>';
        continue;
      }}
      btns+=`<button class="rpt-page-btn ${{p===curPage?'active':''}}" onclick="_goPage(${{p}})">${{p}}</button>`;
    }}
    btns+=`<button class="rpt-page-btn" onclick="_goPage(${{curPage+1}})" ${{curPage>=totalPages?'disabled':''}}>›</button>`;
    btns+=`<span class="rpt-page-info">${{start+1}}-${{Math.min(start+PAGE_SIZE,filtered.length)}}/${{filtered.length}}条</span>`;
    return`<div class="rpt-pagination">${{btns}}</div>`;
  }})();

  list.innerHTML=cards+pager;
}}

function _goPage(p){{
  const list=document.getElementById('rpt-list');
  list.dataset.page=p;
  _renderR();
  list.scrollIntoView({{behavior:'smooth',block:'start'}});
}}

/* ── 详情 Modal ── */
function openRptDetail(idx){{
  const r=_loadR()[idx];
  if(!r)return;
  _currentRptIdx=idx;
  const name=_AGENT_NAMES[r.id]||r.name||r.id;
  const color=_catColor(r.id);
  const icon=_AGENT_ICONS[r.id]||'';

  document.getElementById('rpt-detail-icon').innerHTML=icon;
  document.getElementById('rpt-detail-icon').style.background=color;
  document.getElementById('rpt-detail-agent-name').textContent=name;
  document.getElementById('rpt-detail-ts').textContent=_fmtTs(r.ts);

  // 输入参数
  const inputChips=Object.entries(r.inputs||{{}}).map(([k,v])=>
    `<span class="rpt-detail-input-chip">
      <span class="rpt-detail-input-key">${{k}}:</span>
      <span class="rpt-detail-input-val" title="${{v.replace(/"/g,"'")}}">${{v.length>40?v.slice(0,38)+'…':v}}</span>
    </span>`
  ).join('');
  const inputsEl=document.getElementById('rpt-detail-inputs');
  inputsEl.style.display=inputChips?'flex':'none';
  inputsEl.innerHTML=inputChips;

  document.getElementById('rpt-detail-body').innerHTML=`<div class="rr-body">${{_renderReport(r.result||'')}}</div>`;

  const overlay=document.getElementById('rpt-detail-overlay');
  overlay.style.display='flex';
  document.body.style.overflow='hidden';
}}

function closeRptDetail(){{
  document.getElementById('rpt-detail-overlay').style.display='none';
  document.body.style.overflow='';
  _currentRptIdx=-1;
}}

function copyCurrentRpt(){{
  if(_currentRptIdx<0)return;
  const r=_loadR()[_currentRptIdx];
  if(!r)return;
  const name=_AGENT_NAMES[r.id]||r.name||r.id;
  navigator.clipboard.writeText(`[${{name}}] ${{r.ts||''}}\\\n\\\n输入:\\\n${{JSON.stringify(r.inputs,null,2)}}\\\n\\\n结果:\\\n${{r.result||''}}`).then(()=>{{
    const btn=document.querySelector('.rpt-detail-btn:nth-child(2)');
    if(btn){{const orig=btn.textContent;btn.textContent='已复制';setTimeout(()=>btn.textContent=orig,1800);}}
  }});
}}

function deleteCurrentRpt(){{
  if(_currentRptIdx<0||!confirm('确认删除这条报告记录？'))return;
  const rs=_loadR();
  rs.splice(_currentRptIdx,1);
  localStorage.setItem('agentReports',JSON.stringify(rs));
  closeRptDetail();
  _renderR();
}}

function pushDetailToFeishu(){{
  if(_currentRptIdx<0)return;
  const r=_loadR()[_currentRptIdx];
  if(true){{alert('飞书推送尚未开放；当前报告只保存在本浏览器。');return;}}
  const name=_AGENT_NAMES[r.id]||r.name||r.id;
  const btn=document.getElementById('rpt-detail-feishu-btn');
  if(btn){{btn.textContent='推送中…';btn.disabled=true;}}
  const inpLines=Object.entries(r.inputs||{{}}).map(([k,v])=>k+': '+v).join(String.fromCharCode(10));
  const resultText=(r.result||'').replace(/\\*\\*/g,'').replace(/#+\\s/g,'').trim().slice(0,1800);
  const body=JSON.stringify({{
    msg_type:'interactive',
    card:{{
      header:{{title:{{tag:'plain_text',content:name+' — 报告推送'}},template:'green'}},
      elements:[
        {{tag:'div',text:{{tag:'plain_text',content:'时间: '+r.ts+(inpLines?'\\\n\\\n输入:\\\n'+inpLines:'')}}}},
        {{tag:'hr'}},
        {{tag:'div',text:{{tag:'plain_text',content:resultText}}}}
      ]
    }}
  }});
  Promise.reject(new Error('capability_unavailable'))
    .then(()=>{{if(btn){{btn.textContent='已推送';setTimeout(()=>{{btn.textContent='推送飞书';btn.disabled=false;}},2000);}};}})
    .catch(()=>{{if(btn){{btn.textContent='推送失败';btn.disabled=false;}};}});
}}

// ESC 关闭
document.addEventListener('keydown',e=>{{if(e.key==='Escape')closeRptDetail();}});
document.getElementById('rpt-detail-overlay').addEventListener('click',e=>{{
  if(e.target===document.getElementById('rpt-detail-overlay'))closeRptDetail();
}});

function exportReports(){{
  const rs=_loadR();if(!rs.length){{alert('暂无报告记录');return;}}
  const txt=rs.map((r,i)=>`=== 报告 #${{i+1}} | ${{r.name||r.id}} | ${{r.ts||''}} ===\\\n输入:\\\n${{JSON.stringify(r.inputs,null,2)}}\\\n\\\n结果:\\\n${{r.result||''}}\\\n`).join('\\\n');
  const a=document.createElement('a');a.href='data:text/plain;charset=utf-8,'+encodeURIComponent(txt);a.download='agent-reports-'+new Date().toISOString().slice(0,10)+'.txt';a.click();
}}

function exportPDF(){{
  const rs=_loadR();
  if(!rs.length){{alert('暂无报告记录');return;}}
  const today=new Date().toLocaleDateString('zh-CN');
  const rows=rs.slice(0,20).map((r,i)=>{{
    const inRows=Object.entries(r.inputs||{{}}).map(([k,v])=>`<tr><td style="color:#6b7280;font-size:11px;padding:3px 8px;border-bottom:1px solid #f0f0f0">${{k}}</td><td style="font-size:11px;padding:3px 8px;border-bottom:1px solid #f0f0f0">${{String(v).slice(0,100)}}</td></tr>`).join('');
    const res=(r.result||'').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
    return `<div style="page-break-inside:avoid;margin-bottom:20px;border:1px solid #e5e7eb;border-radius:8px;overflow:hidden">
      <div style="background:#f8f9fa;padding:8px 12px;border-bottom:1px solid #e5e7eb;display:flex;justify-content:space-between">
        <span style="font-weight:700;font-size:12px">#${{i+1}} ${{r.name||r.id}}</span>
        <span style="color:#6b7280;font-size:11px">${{r.ts||''}}</span>
      </div>
      ${{inRows?`<table style="width:100%;border-collapse:collapse">${{inRows}}</table>`:''}}
      <div style="padding:10px 12px;font-size:11.5px;line-height:1.65;color:#374151;white-space:pre-wrap;max-height:350px;overflow:hidden">${{res.slice(0,1200)}}${{res.length>1200?'\\\n...':''}}</div>
    </div>`;
  }}).join('');
  const iframe=document.createElement('iframe');
  iframe.style.cssText='position:fixed;top:-9999px;left:-9999px;width:900px;height:800px';
  document.body.appendChild(iframe);
  const doc=iframe.contentDocument||iframe.contentWindow.document;
  doc.open();
  doc.write(`<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8"><title>paper2skills Agent 报告</title>
<style>body{{font-family:system-ui,sans-serif;margin:0;padding:28px;color:#111}}
h1{{font-size:20px;font-weight:800;margin:0 0 4px}}.meta{{font-size:12px;color:#6b7280;margin-bottom:20px;border-bottom:2px solid #B5323E;padding-bottom:10px}}
@media print{{@page{{margin:14mm}}body{{padding:0}}}}</style></head>
<body><h1><span style="color:#B5323E">paper2skills</span> Agent 分析报告</h1>
<div class="meta">生成时间：${{today}} · 共 ${{rs.length}} 条记录 · {SITE_DOMAIN}</div>
${{rows}}</body></html>`);
  doc.close();
  setTimeout(()=>{{
    iframe.contentWindow.focus();
    iframe.contentWindow.print();
    setTimeout(()=>document.body.removeChild(iframe),2000);
  }},400);
  if(typeof gtag!=='undefined')gtag('event','agent_report_download',{{count:rs.length,format:'pdf'}});
}}

function clearReports(){{
  if(!confirm('确认清空全部运行记录？此操作不可撤销。'))return;
  localStorage.removeItem('agentReports');_renderR();
}}

function _loadRemoteReports(){{
  (async function(){{
    try{{
      if(typeof _sessionKey!=='function')return;
      const remote=await fetch('/api/reports?session_key='+_sessionKey()+'&limit=20').then(r=>r.json());
      if(remote&&remote.length){{
        const local=_loadR();
        const seen=new Set(local.map(r=>r.id+'|'+(r.ts||'')));
        const merged=remote
          .filter(r=>!seen.has((r.agent_id||'')+'|'+(r.created_at||'')))
          .map(r=>{{return{{id:r.agent_id,name:r.agent_name,result:r.result,ts:r.created_at,inputs:JSON.parse(r.inputs||'{{}}')}};}})
          .concat(local).slice(0,50);
        if(remote.length&&!local.length){{localStorage.setItem('agentReports',JSON.stringify(merged));_renderR();}}
      }}
    }}catch(e){{}}
  }})();
}}

document.addEventListener('DOMContentLoaded',function(){{_initSeeds();_renderR();_loadRemoteReports();}});
window.addEventListener('storage',e=>{{if(e.key==='agentReports')_renderR();}});
</script>
"""
    return html_page("智能体报告", body, active_nav="agent-report")


from builders.solutions_data import SOLUTIONS_CATALOG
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
  <a href='07-NLP-VOC.html' class='domain-tag'>VOC&amp;评论</a>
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


# ---------------------------------------------------------------------------
# HTML page scaffold
# ---------------------------------------------------------------------------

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


def _compute_skill_radar(skill_id: str, content: str, root: Path) -> dict:
    total = _load_evo_score(skill_id, root)
    mods = sum(1 for h in ["## ①", "## ②", "## ③", "## ④", "## ⑤"] if h in content)
    has_fm = content.startswith("---\n") and "roadmap_phase:" in content[:600] and "doc_type:" in content[:600]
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

    biz_axis_strip = render_skill_axis_strip(skill.skill_id, BIZ_AXIS, "../") if BIZ_AXIS else ""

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
            Path(__file__).parent.parent.parent.parent / "paper2skills-vault" / skill.path,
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
        _root = Path(__file__).parent.parent.parent.parent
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


_GENERATED_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(r"https://open\.feishu\.cn/open-apis/bot/v2/hook/[A-Za-z0-9-]+"),
        "[REDACTED_FEISHU_WEBHOOK]",
    ),
    (
        re.compile(r"(?<![A-Za-z])sk-[A-Za-z0-9]{20,}"),
        "[REDACTED_API_KEY]",
    ),
    (
        re.compile(
            r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----.*?"
            r"-----END (?:RSA |EC |OPENSSH )?PRIVATE KEY-----",
            re.DOTALL,
        ),
        "[REDACTED_PRIVATE_KEY]",
    ),
)


def redact_generated_secrets(content: str) -> str:
    """Fail closed against credential material entering static artifacts."""
    sanitized = content
    for pattern, replacement in _GENERATED_SECRET_PATTERNS:
        sanitized = pattern.sub(replacement, sanitized)
    return sanitized


def write_file(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(redact_generated_secrets(content), encoding="utf-8")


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


# ---------------------------------------------------------------------------
# Index page (Phase 3C — three-audience redesign)
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Skills Graph D3 page (Phase 3D)
# ---------------------------------------------------------------------------

def render_graph_page(skill_count: int, edge_count: int, build_ts: str = "") -> str:
    dc_js = '''{"supply_chain": "#A8485B", "mas": "#7A544B", "knowledge_graph": "#266346", "llm_agent_engineering": "#863445", "advertising": "#945016", "user_analytics": "#266346", "tag_engineering": "#7A544B", "growth_model": "#A8485B", "marketing": "#945016", "operations_finance": "#5E4B4F", "recommendation": "#7A544B", "ab_testing": "#A8485B", "causal_inference": "#5E4B4F", "time_series": "#266346", "pricing": "#945016", "logistics": "#266346", "risk_fraud": "#A8323E", "visual_content": "#863445", "compliance": "#945016", "data_collection": "#5E4B4F", "ml_fundamentals": "#5E4B4F", "ai_humanities": "#A8485B", "nlp_voc": "#7A544B", "search_traffic": "#945016"}'''
    dl_js = '''{"supply_chain": "供应链", "mas": "多智能体", "knowledge_graph": "知识图谱", "llm_agent_engineering": "LLM/Agent工程", "advertising": "广告分析", "user_analytics": "用户分析", "tag_engineering": "标签工程", "growth_model": "增长模型", "marketing": "营销投放", "operations_finance": "运营财务", "recommendation": "推荐系统", "ab_testing": "A/B实验", "causal_inference": "因果推断", "time_series": "时间序列", "pricing": "价格优化", "logistics": "物流履约", "risk_fraud": "风控反欺诈", "visual_content": "AI内容生成", "compliance": "合规决策", "data_collection": "数据采集", "ml_fundamentals": "ML基础", "ai_humanities": "AI人文", "nlp_voc": "NLP-VOC", "search_traffic": "搜索流量工程"}'''
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <title>技能关系图谱 · paper2skills</title>
  <link rel="stylesheet" href="../assets/style.css">
  <style>
    .graph-page{{display:flex;flex-direction:column;height:calc(100vh - var(--topbar-height,56px));overflow:hidden}}
    .graph-toolbar{{display:flex;align-items:center;gap:10px;flex-wrap:wrap;padding:10px 20px;background:var(--panel);border-bottom:1px solid var(--line);flex-shrink:0}}
    .graph-toolbar input[type=text]{{padding:6px 12px;border:1px solid var(--line-strong);border-radius:6px;font-size:13px;width:220px;font-family:inherit;outline:none;background:var(--bg);color:var(--ink)}}
    .graph-toolbar input[type=text]:focus{{border-color:var(--accent)}}
    .domain-pill{{display:inline-flex;align-items:center;gap:5px;padding:4px 9px;border-radius:4px;font-size:12px;font-weight:500;cursor:pointer;border:1px solid var(--line);background:var(--panel-2);color:var(--ink-2);transition:all .15s;white-space:nowrap}}
    .domain-pill.inactive{{opacity:.35}}
    .graph-main{{flex:1;display:flex;overflow:hidden;position:relative}}
    #graph-canvas{{flex:1;background:var(--bg);cursor:grab}}
    #graph-canvas:active{{cursor:grabbing}}
    .graph-sidebar{{width:280px;flex-shrink:0;border-left:1px solid var(--line);background:var(--panel);overflow-y:auto;display:flex;flex-direction:column}}
    .gsb-header{{padding:14px 16px;border-bottom:1px solid var(--line);font-size:14px;font-weight:600;color:var(--ink);flex-shrink:0}}
    .gsb-body{{padding:14px 16px;flex:1}}
    .gsb-empty{{color:var(--muted);font-size:13px;text-align:center;padding:30px 0}}
    .gsb-neighbor{{display:flex;align-items:center;gap:8px;padding:6px 8px;border-radius:6px;background:var(--panel-2);border:1px solid var(--line);cursor:pointer;transition:all .15s;margin-top:6px}}
    .gsb-neighbor:hover{{background:var(--accent-bg);border-color:var(--accent)}}
    .path-finder{{padding:14px 16px;border-top:1px solid var(--line)}}
    .path-finder input{{width:100%;padding:6px 10px;border:1px solid var(--line-strong);border-radius:6px;font-size:12.5px;font-family:inherit;margin-bottom:6px;box-sizing:border-box;background:var(--bg);color:var(--ink)}}
    .path-finder-btn{{width:100%;padding:8px;background:var(--accent);color:#FFFFFF;border:none;border-radius:6px;font-size:12.5px;font-weight:600;cursor:pointer}}
    .graph-stats{{position:absolute;bottom:12px;left:12px;background:var(--panel);border:1px solid var(--line);border-radius:6px;padding:6px 12px;font-size:12px;color:var(--muted);pointer-events:none}}
    .loading-overlay{{position:absolute;inset:0;display:flex;align-items:center;justify-content:center;background:var(--bg);flex-direction:column;gap:12px;z-index:10}}
    .loading-spinner{{width:32px;height:32px;border:3px solid var(--line);border-top-color:var(--accent);border-radius:50%;animation:spin .8s linear infinite}}
    @media(max-width:768px){{.graph-sidebar{{display:none}}}}
  </style>
</head>
<body>
  <header class="topbar">
    <button class="hamburger" id="hamburger" aria-label="菜单" aria-expanded="false"><span></span><span></span><span></span></button>
    <a class="brand" href="../index.html"><span class="brand-icon">P</span><span class="brand-name">paper2skills<span class="brand-tag">Playbook</span></span></a>
    <div class="topbar-right"><input id="global-search" placeholder="搜索技能 / 场景…" autocomplete="off" role="search" aria-label="搜索"><a href="../diagnostic.html" class="topbar-cta">开始业务诊断</a></div>
  </header>
  <div id="search-results" class="search-results hidden" role="listbox"></div>
  <div class="mobile-nav-overlay" id="mobile-overlay"></div>
  <div class="graph-page">
    <div class="graph-toolbar">
      <input type="text" id="node-search" placeholder="在图谱中搜索技能…" autocomplete="off">
      <details style="flex:1">
        <summary style="cursor:pointer;font-size:12.5px;font-weight:600;color:var(--ink-2)">按方法域筛选（点击展开 25 个域）</summary>
        <div id="domain-pills" style="display:flex;flex-wrap:wrap;gap:6px;margin-top:8px"></div>
      </details>
      <button id="btn-reset" style="padding:6px 12px;background:var(--panel-2);border:1px solid var(--line-strong);border-radius:6px;font-size:12.5px;font-weight:600;cursor:pointer;color:var(--ink-2)">重置视图</button>
      <button id="btn-focus-top" style="padding:6px 12px;background:var(--panel-2);border:1px solid var(--line-strong);border-radius:6px;font-size:12.5px;font-weight:600;cursor:pointer;color:var(--ink-2)">聚焦枢纽节点</button>
    </div>
    <div class="graph-main">
      <svg id="graph-canvas"></svg>
      <div class="loading-overlay" id="loading">
        <div class="loading-spinner"></div>
        <div style="font-size:13px;color:var(--muted)">加载 {skill_count} 个技能节点…</div>
      </div>
      <div class="graph-stats" id="graph-stats">节点 {skill_count} · 边 {edge_count}</div>
      <div class="graph-sidebar">
        <div class="gsb-header">节点详情</div>
        <div class="gsb-body" id="gsb-body"><div class="gsb-empty">点击图谱中的节点<br>查看详情与上下游关联</div></div>
        <div class="path-finder">
          <div style="font-size:12.5px;font-weight:600;color:var(--ink);margin-bottom:8px">最短路径探索</div>
          <input type="text" id="path-from" placeholder="起点 Skill ID..." list="skill-id-options" autocomplete="off">
          <input type="text" id="path-to" placeholder="终点 Skill ID..." list="skill-id-options" autocomplete="off">
          <datalist id="skill-id-options"></datalist>
          <button class="path-finder-btn" onclick="findPath()">查找最短路径</button>
          <div id="path-result" style="margin-top:8px;font-size:12px;color:var(--ink-2);line-height:1.65"></div>
        </div>
      </div>
    </div>
  </div>
  <script src="https://d3js.org/d3.v7.min.js"></script>
  <script src="../assets/playbook-data.js?v={build_ts}"></script>
  <script src="../assets/search.js"></script>
  <script>
  const DOMAIN_COLORS = {dc_js};
  const DOMAIN_LABELS = {dl_js};
  let allNodes=[],allLinks=[],simulation,svg,g,zoom,selectedNode=null;
  let activeDomains=new Set(Object.keys(DOMAIN_COLORS));
  async function init(){{
    try{{
      const resp=await fetch('../assets/graph-data.json');
      const data=await resp.json();
      allNodes=data.nodes; allLinks=data.links;
      const dl=document.getElementById('skill-id-options');if(dl){{const fr=document.createDocumentFragment();allNodes.slice().sort((a,b)=>a.id.localeCompare(b.id)).forEach(n=>{{const o=document.createElement('option');o.value=n.id;o.textContent=n.title||n.id;fr.appendChild(o);}});dl.appendChild(fr);}}
      buildDomainPills(); buildGraph();
      document.getElementById('loading').style.display='none';
    }}catch(e){{document.getElementById('loading').textContent='加载失败: '+e.message;}}
  }}
  function buildDomainPills(){{
    const container=document.getElementById('domain-pills');
    const dc={{}};allNodes.forEach(n=>{{dc[n.domain]=(dc[n.domain]||0)+1;}});
    Object.entries(dc).sort((a,b)=>b[1]-a[1]).forEach(([domain,cnt])=>{{
      const color=DOMAIN_COLORS[domain]||'#6E5A5E',label=DOMAIN_LABELS[domain]||domain;
      const pill=document.createElement('div');
      pill.className='domain-pill';
      pill.textContent=label+' ('+cnt+')';
      pill.onclick=()=>toggleDomain(domain,pill);pill.dataset.domain=domain;container.appendChild(pill);
    }});
  }}
  function toggleDomain(domain,pill){{
    if(activeDomains.has(domain)){{activeDomains.delete(domain);pill.classList.add('inactive');}}
    else{{activeDomains.add(domain);pill.classList.remove('inactive');}}
    if(!g)return;
    g.selectAll('.node-group').style('display',d=>activeDomains.has(d.domain)?null:'none');
    g.selectAll('.link').style('display',d=>{{
      const s=allNodes.find(n=>n.id===(d.source.id||d.source)),t=allNodes.find(n=>n.id===(d.target.id||d.target));
      return(s&&t&&activeDomains.has(s.domain)&&activeDomains.has(t.domain))?null:'none';
    }});
  }}
  function buildGraph(){{
    const svgEl=document.getElementById('graph-canvas');
    const W=svgEl.clientWidth||window.innerWidth-280,H=svgEl.clientHeight||window.innerHeight-110;
    svg=d3.select('#graph-canvas').attr('width',W).attr('height',H);
    zoom=d3.zoom().scaleExtent([0.05,4]).on('zoom',e=>g.attr('transform',e.transform));
    svg.call(zoom);g=svg.append('g');
    const edgeColor={{prerequisite:'#A8485B',combinable:'#266346',extension:'#945016'}};
    const degree={{}};
    allNodes.forEach(n=>{{degree[n.id]=0;}});
    allLinks.forEach(l=>{{const s=l.source.id||l.source,t=l.target.id||l.target;degree[s]=(degree[s]||0)+1;degree[t]=(degree[t]||0)+1;}});
    const topN=200,topIds=new Set(Object.entries(degree).sort((a,b)=>b[1]-a[1]).slice(0,topN).map(([id])=>id));
    const vNodes=allNodes.filter(n=>topIds.has(n.id));
    const vSet=new Set(vNodes.map(n=>n.id));
    const vLinks=allLinks.filter(l=>{{const s=l.source.id||l.source,t=l.target.id||l.target;return vSet.has(s)&&vSet.has(t);}});
    const _degSorted=vNodes.map(n=>degree[n.id]||0).sort((a,b)=>b-a);
    const labelMinDeg=_degSorted.length>25?_degSorted[24]:0;
    simulation=d3.forceSimulation(vNodes)
      .force('link',d3.forceLink(vLinks).id(d=>d.id).distance(55).strength(0.4))
      .force('charge',d3.forceManyBody().strength(-120).distanceMax(200))
      .force('center',d3.forceCenter(W/2,H/2))
      .force('collision',d3.forceCollide().radius(d=>nr(d,degree)+3))
      .alphaDecay(0.02);
    const link=g.append('g').selectAll('.link').data(vLinks).enter().append('line').attr('class','link')
      .style('stroke',d=>edgeColor[d.type]||'#D5BDBB').style('stroke-width',d=>d.type==='prerequisite'?1.5:1)
      .style('stroke-opacity',0.45).style('stroke-dasharray',d=>d.type==='extension'?'4,3':null);
    const node=g.append('g').selectAll('.node-group').data(vNodes).enter().append('g').attr('class','node-group')
      .style('cursor','pointer')
      .call(d3.drag().on('start',(e,d)=>{{if(!e.active)simulation.alphaTarget(0.3).restart();d.fx=d.x;d.fy=d.y;}})
                     .on('drag',(e,d)=>{{d.fx=e.x;d.fy=e.y;}})
                     .on('end',(e,d)=>{{if(!e.active)simulation.alphaTarget(0);d.fx=null;d.fy=null;}}))
      .on('click',(e,d)=>{{e.stopPropagation();selectNode(d,degree,link,node);}})
      .on('mouseover',(e,d)=>highlightNb(d,link,node,true))
      .on('mouseout',(e,d)=>{{if(selectedNode!==d)highlightNb(d,link,node,false);}});
    node.append('circle').attr('r',d=>nr(d,degree)).style('fill',d=>DOMAIN_COLORS[d.domain]||'#7A544B')
      .style('fill-opacity',0.88).style('stroke','#FFFFFF').style('stroke-width',2);
    vNodes.forEach(n=>{{n._hub=(degree[n.id]||0)>=labelMinDeg;}});
    node.append('text').attr('class','node-label').text(d=>sl(d.title||d.id)).attr('dy',d=>nr(d,degree)+12)
      .style('font-size','11px').style('text-anchor','middle').style('fill','#4A3A3D')
      .style('pointer-events','none').style('paint-order','stroke').style('stroke','#FAF6F5').style('stroke-width','3px')
      .style('opacity',d=>d._hub?1:0);
    simulation.on('tick',()=>{{
      link.attr('x1',d=>d.source.x).attr('y1',d=>d.source.y).attr('x2',d=>d.target.x).attr('y2',d=>d.target.y);
      node.attr('transform',d=>`translate(${{d.x}},${{d.y}})`);
    }});
    svg.on('click',()=>deselectAll(link,node));
    document.getElementById('graph-stats').textContent=`显示 ${{vNodes.length}} 节点 / ${{vLinks.length}} 边（全量 ${{allNodes.length}} / ${{allLinks.length}}）`;
    document.getElementById('node-search').addEventListener('input',function(){{
      const q=this.value.toLowerCase().trim();
      if(!q){{node.style('opacity',1);node.select('.node-label').style('opacity',n=>n._hub?1:0);link.style('opacity',0.45);return;}}
      const m=new Set(vNodes.filter(n=>n.id.toLowerCase().includes(q)||(n.title||'').toLowerCase().includes(q)).map(n=>n.id));
      node.style('opacity',d=>m.has(d.id)?1:0.1);
      node.select('.node-label').style('opacity',d=>m.has(d.id)?1:0);
      link.style('opacity',l=>{{const s=l.source.id||l.source,t=l.target.id||l.target;return(m.has(s)&&m.has(t))?0.6:0.03;}});
    }});
    document.getElementById('btn-reset').onclick=()=>{{svg.transition().duration(600).call(zoom.transform,d3.zoomIdentity.translate(W/2,H/2).scale(1));node.style('opacity',1);node.select('.node-label').style('opacity',n=>n._hub?1:0);link.style('opacity',0.45);document.getElementById('node-search').value='';}};
    document.getElementById('btn-focus-top').onclick=()=>{{const t=new Set(Object.entries(degree).sort((a,b)=>b[1]-a[1]).slice(0,20).map(([id])=>id));node.style('opacity',d=>t.has(d.id)?1:0.08);link.style('opacity',0.04);}};
  }}
  function nr(d,degree){{return Math.max(5,Math.min(22,4+Math.sqrt(degree[d.id]||0)*1.8));}}
  function sl(t){{return(t||'').split(/[—-]/)[0].trim().slice(0,16);}}
  function highlightNb(d,link,node,on){{
    if(selectedNode)return;const nid=d.id;const c=new Set([nid]);
    link.each(l=>{{const s=l.source.id||l.source,t=l.target.id||l.target;if(s===nid)c.add(t);if(t===nid)c.add(s);}});
    node.style('opacity',n=>on?(c.has(n.id)?1:0.15):1);
    node.select('.node-label').style('opacity',n=>on?(c.has(n.id)?1:0):(n._hub?1:0));
    link.style('opacity',l=>{{const s=l.source.id||l.source,t=l.target.id||l.target;return on?((s===nid||t===nid)?0.8:0.04):0.45;}});
  }}
  function selectNode(d,degree,link,node){{
    selectedNode=d;const nid=d.id;const nb={{prerequisite:[],combinable:[],extension:[]}};const nids=new Set([nid]);
    link.each(l=>{{const s=l.source.id||l.source,t=l.target.id||l.target;if(s===nid||t===nid){{const o=s===nid?t:s;nids.add(o);nb[l.type]=nb[l.type]||[];nb[l.type].push({{id:o}});}}}});
     node.style('opacity',n=>nids.has(n.id)?1:0.1).select('circle').style('stroke',n=>n.id===nid?'#863445':'#FFFFFF').style('stroke-width',n=>n.id===nid?3:2);
     node.select('.node-label').style('opacity',n=>nids.has(n.id)?1:(n._hub?1:0));
    link.style('opacity',l=>{{const s=l.source.id||l.source,t=l.target.id||l.target;return(s===nid||t===nid)?0.9:0.04;}}).style('stroke-width',l=>{{const s=l.source.id||l.source,t=l.target.id||l.target;return(s===nid||t===nid)?2.5:1;}});
    renderSidebar(d,degree,nb);
  }}
  function deselectAll(link,node){{selectedNode=null;node.style('opacity',1).select('circle').style('stroke','#FFFFFF').style('stroke-width',2);node.select('.node-label').style('opacity',n=>n._hub?1:0);link.style('opacity',0.45).style('stroke-width',d=>d.type==='prerequisite'?1.5:1);document.getElementById('gsb-body').textContent='点击图谱中的节点查看详情与关联';}}
  function esc(s){{return(s||'').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');}}
  function renderSidebar(d,degree,nb){{
    const DATA=window.PLAYBOOK_DATA||{{}};const sk=(DATA.skills||[]).find(s=>s.skill_id===d.id)||{{}};
    const color=DOMAIN_COLORS[d.domain]||'#7A544B',label=DOMAIN_LABELS[d.domain]||d.domain;
    let html=`<div style="font-size:14px;font-weight:600;color:var(--ink);line-height:1.4;margin-bottom:8px">${{esc(d.title||d.id)}}</div>
      <span style="display:inline-flex;align-items:center;padding:2px 8px;border-radius:4px;font-size:12px;font-weight:600;background:var(--accent-bg);color:var(--accent-dark);margin-bottom:8px">${{label}}</span>
      <div style="font-size:12px;color:var(--muted);margin-bottom:8px">连接度: ${{degree[d.id]||0}}</div>`;
    if(sk.problem_solved)html+=`<div style="font-size:13px;color:var(--ink-2);line-height:1.6;margin-bottom:8px">${{esc(sk.problem_solved.slice(0,140))}}…</div>`;
    if(sk.roi_figure)html+=`<div style="font-size:12.5px;color:var(--green-dark);font-weight:600;margin-bottom:8px">量化参考：${{esc(sk.roi_figure)}}</div>`;
    const tl={{prerequisite:'前置技能',combinable:'可组合技能',extension:'延伸技能'}};
    html+='<div>';
    for(const[type,nbs]of Object.entries(nb)){{
      if(!nbs.length)continue;
      html+=`<div style="font-size:12px;color:var(--muted);font-weight:600;margin:10px 0 4px">${{tl[type]||type}}</div>`;
      nbs.slice(0,4).forEach(n=>{{
        const nn=allNodes.find(x=>x.id===n.id)||{{title:n.id,domain:'unknown'}};
        const nc=DOMAIN_COLORS[nn.domain]||'#7A544B';
        html+=`<div class="gsb-neighbor" onclick="focusById('${{esc(n.id)}}')"><div style="width:6px;height:6px;border-radius:50%;background:${{nc}};flex-shrink:0"></div><span style="font-size:12.5px;color:var(--ink);white-space:nowrap;overflow:hidden;text-overflow:ellipsis">${{esc((nn.title||n.id).split('—')[0].trim().slice(0,30))}}</span></div>`;
      }});
    }}
    html+='</div>';
    html+=`<a href="../skills/${{d.id}}.html" target="_blank" style="display:inline-flex;align-items:center;gap:5px;padding:7px 12px;background:var(--accent,#3b82f6);color:#fff;border-radius:7px;font-size:12px;font-weight:600;text-decoration:none;margin-top:10px">→ 查看完整详情</a>`;
    document.getElementById('gsb-body').innerHTML=html;
  }}
  function findPath(){{
    const fi=document.getElementById('path-from').value.trim(),ti=document.getElementById('path-to').value.trim(),rel=document.getElementById('path-result');
    if(!fi||!ti){{rel.textContent='请输入起点和终点';return;}}
    const adj={{}};allNodes.forEach(n=>{{adj[n.id]=[];}});
    allLinks.forEach(l=>{{const s=l.source.id||l.source,t=l.target.id||l.target;if(!adj[s])adj[s]=[];if(!adj[t])adj[t]=[];adj[s].push(t);adj[t].push(s);}});
    const q=[[fi]],vis=new Set([fi]);let found=null;
    while(q.length&&!found){{const p=q.shift();const c=p[p.length-1];if(c===ti){{found=p;break;}}if(p.length>8)continue;for(const nb of(adj[c]||[])){{if(!vis.has(nb)){{vis.add(nb);q.push([...p,nb]);}}}}}}
    if(!found){{rel.textContent=`未找到路径（最多8跳）`;return;}}
    const labels=found.map(id=>{{const n=allNodes.find(n=>n.id===id);return(n&&n.title?n.title.split('—')[0].trim().slice(0,18):id);}});
    rel.innerHTML='<strong>最短路径（'+(found.length-1)+'步）：</strong><br>'+labels.map((l,i)=>`${{i+1}}. ${{esc(l)}}`).join('<br>');
    if(g){{const ps=new Set(found);g.selectAll('.node-group').style('opacity',d=>ps.has(d.id)?1:0.08);g.selectAll('.link').style('opacity',l=>{{const s=l.source.id||l.source,t=l.target.id||l.target;const ip=found.some((p,i)=>i<found.length-1&&((p===s&&found[i+1]===t)||(p===t&&found[i+1]===s)));return ip?1:0.03;}}).style('stroke-width',l=>{{const s=l.source.id||l.source,t=l.target.id||l.target;const ip=found.some((p,i)=>i<found.length-1&&((p===s&&found[i+1]===t)||(p===t&&found[i+1]===s)));return ip?3:1;}});}}
  }}
  function focusById(nid){{
    const tn=allNodes.find(n=>n.id===nid);if(!tn||tn.x===undefined)return;
    const svgEl=document.getElementById('graph-canvas');svg.transition().duration(500).call(zoom.transform,d3.zoomIdentity.translate(svgEl.clientWidth/2-tn.x,svgEl.clientHeight/2-tn.y).scale(1.5));
  }}
  window.findPath=findPath;window.focusById=focusById;
  window.addEventListener('DOMContentLoaded',init);
  </script>
  <script>
  const hbtn=document.getElementById('hamburger'),overlay=document.getElementById('mobile-overlay');
  function toggleMenu(open){{hbtn.setAttribute('aria-expanded',open);hbtn.classList.toggle('open',open);overlay.classList.toggle('show',open);document.body.style.overflow=open?'hidden':'';}}
  hbtn.addEventListener('click',()=>toggleMenu(hbtn.getAttribute('aria-expanded')!=='true'));overlay.addEventListener('click',()=>toggleMenu(false));
  </script>
</body>
</html>"""


from builders.graph_js_builder import build_ego_graph_js, build_graph_js  # noqa: E402
from builders.css_builder import build_css  # noqa: E402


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


def render_diagnostic_page(skill_count: int, build_ts: str) -> str:
    auth_widget = render_auth_widget("-d")
    auth_bootstrap = render_auth_bootstrap("-d")
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>业务诊断中心 — paper2skills</title>
<link rel="stylesheet" href="assets/style.css">
<style>
.diag-wrap{{display:flex;gap:0;min-height:calc(100vh - var(--topbar-height,56px));background:var(--bg)}}
.diag-left{{
  width:320px;min-width:280px;flex-shrink:0;
  background:var(--bg-warm);
  border-right:1px solid var(--line);
  padding:0;
  display:flex;flex-direction:column;
  position:sticky;top:var(--topbar-height,56px);
  height:calc(100vh - var(--topbar-height,56px));
  overflow-y:auto;overflow-x:hidden;
}}
.diag-left-head{{
  padding:18px 16px 14px;
  border-bottom:1px solid var(--line);
  flex-shrink:0;
}}
.diag-title{{font-size:16px;font-weight:700;color:var(--ink);line-height:1.3}}
.diag-sub{{font-size:12.5px;color:var(--muted);line-height:1.5;margin-top:4px}}
.diag-search-wrap{{padding:12px 16px;border-bottom:1px solid var(--line);flex-shrink:0}}
.diag-input-row{{display:flex;gap:8px}}
.diag-input{{
  flex:1;padding:8px 12px;
  border:1px solid var(--line-strong);
  border-radius:var(--r-md,6px);
  font-size:13px;font-family:var(--font);
  outline:none;color:var(--ink);
  background:var(--panel);
}}
.diag-input:focus{{border-color:var(--accent);box-shadow:0 0 0 3px rgba(168,72,91,.12)}}
.diag-input::placeholder{{color:var(--muted);font-size:12.5px}}
.diag-btn{{
  padding:8px 14px;
  background:var(--accent);color:#FFFFFF;
  border:none;border-radius:var(--r-md,6px);
  font-size:13px;font-weight:600;cursor:pointer;
  white-space:nowrap;font-family:var(--font);
}}
.diag-btn:hover{{background:var(--accent-dark)}}
.diag-section-label{{
  font-size:12px;font-weight:600;
  color:var(--muted);
  padding:12px 16px 6px;
  user-select:none;
}}
.diag-events{{display:flex;flex-direction:column;gap:2px;padding:0 8px 12px}}
.diag-event-btn{{
  display:flex;align-items:center;gap:10px;
  padding:9px 12px;
  background:transparent;
  border:none;border-radius:var(--r-md,6px);
  cursor:pointer;text-align:left;font-family:var(--font);
  transition:background var(--t),color var(--t);
  position:relative;width:100%;
}}
.diag-event-btn:hover{{background:var(--panel-3)}}
.diag-event-btn.active{{
  background:var(--accent-bg);
}}
.diag-event-info{{min-width:0;flex:1;display:flex;align-items:center;justify-content:space-between;gap:8px}}
.diag-event-name{{font-size:13px;font-weight:500;color:var(--ink);line-height:1.35}}
.diag-event-btn.active .diag-event-name{{font-weight:600;color:var(--accent-dark)}}
.diag-event-sev{{
  font-size:12px;padding:2px 8px;border-radius:4px;
  display:inline-block;font-weight:600;flex-shrink:0;
}}
.sev-critical{{background:var(--red-bg);color:var(--red)}}
.sev-high{{background:var(--amber-bg);color:var(--amber-dark)}}
.sev-medium{{background:var(--panel-2);color:var(--ink-2)}}
.sev-low{{background:var(--green-bg);color:var(--green-dark)}}
.diag-right{{flex:1;padding:28px 36px;overflow-y:auto;max-width:1040px}}
.diag-empty{{display:flex;flex-direction:column;align-items:center;justify-content:center;height:260px;color:var(--muted);text-align:center;gap:10px}}
.diag-empty-text{{font-size:14px;line-height:1.6;max-width:320px}}
.diag-result{{display:none}}
.diag-result.visible{{display:block}}
.diag-result-header{{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:20px 24px;margin-bottom:16px}}
.diag-result-title{{display:flex;align-items:center;gap:10px;margin-bottom:8px}}
.diag-result-name{{font-size:18px;font-weight:700;color:var(--ink)}}
.diag-result-summary{{font-size:13.5px;color:var(--ink-2);line-height:1.65}}
.diag-phases{{display:flex;flex-direction:column;gap:14px}}
.diag-phase{{background:var(--panel);border:1px solid var(--line);border-radius:10px;overflow:hidden}}
.diag-phase-header{{padding:12px 18px;font-size:13.5px;font-weight:600;display:flex;align-items:center;gap:8px;border-bottom:1px solid var(--line);background:var(--bg-warm);color:var(--ink)}}
.diag-phase-diagnose .diag-phase-header{{background:var(--accent-bg);color:var(--accent-dark)}}
.diag-phase-treat .diag-phase-header{{background:var(--bg-warm);color:var(--ink)}}
.diag-phase-prevent .diag-phase-header{{background:var(--green-bg);color:var(--green-dark)}}
.diag-skill-list{{padding:6px 0}}
.diag-skill-item{{display:flex;align-items:flex-start;gap:12px;padding:10px 18px;border-bottom:1px solid var(--line)}}
.diag-skill-item:last-child{{border-bottom:none}}
.diag-skill-item:hover{{background:var(--panel-2)}}
.diag-skill-num{{font-size:12px;font-weight:600;color:var(--muted);flex-shrink:0;padding-top:2px;min-width:18px;font-family:var(--font-num)}}
.diag-skill-body{{min-width:0}}
.diag-skill-link{{font-size:13.5px;font-weight:600;color:var(--accent-dark);text-decoration:none;display:block}}
.diag-skill-link:hover{{text-decoration:underline}}
.diag-skill-role{{font-size:13px;color:var(--ink-2);line-height:1.55;margin-top:2px}}
.diag-skill-cond{{font-size:12px;background:var(--amber-bg);color:var(--amber-dark);padding:2px 8px;border-radius:4px;display:inline-block;margin-top:4px}}
.diag-related,.bz-event-nodes{{margin-top:16px;background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:16px 20px}}
.diag-related-title,.bz-event-nodes-title{{font-size:12.5px;font-weight:600;color:var(--muted);margin-bottom:10px}}
.diag-related-links{{display:flex;flex-wrap:wrap;gap:8px}}
.diag-related-link{{font-size:12.5px;padding:4px 12px;background:var(--panel-2);border:1px solid var(--line);border-radius:6px;text-decoration:none;color:var(--ink-2);font-weight:500}}
.diag-related-link:hover{{border-color:var(--accent);color:var(--accent-dark);text-decoration:none}}
@media(max-width:768px){{.diag-wrap{{flex-direction:column}}.diag-left{{width:100%;position:static;height:auto;border-right:none;border-bottom:1px solid var(--line)}}.diag-right{{padding:16px}}}}
</style>
</head>
<body>
<header class="topbar">
  <button class="hamburger" id="hamburger-diag" aria-label="菜单" aria-expanded="false">
    <span></span><span></span><span></span>
  </button>
  <a class="brand" href="index.html">
    <span class="brand-icon">P</span>
    <span class="brand-name">paper2skills<span class="brand-tag">Playbook</span></span>
  </a>
  <div class="topbar-right">
    <input id="global-search-diag" placeholder="搜索技能 / 场景…" autocomplete="off">
    <span class="topbar-stat">{skill_count} Skills</span>
    <a href="pricing.html" class="topbar-cta">接入方案</a>
    {auth_widget}
  </div>
</header>
<div class="diag-wrap">
  <aside class="diag-left">
    <div class="diag-left-head">
      <div class="diag-title">业务风险症状诊断</div>
      <div class="diag-sub">选择症状，匹配「诊断 → 处置 → 预防」三层技能链</div>
    </div>
    <div class="diag-search-wrap">
      <div class="diag-input-row">
        <input class="diag-input" id="diag-input" placeholder="例：ASIN 流量下降、ACoS 过高…" />
        <button class="diag-btn" onclick="runDiag()">诊断</button>
      </div>
    </div>
    <div class="diag-section-label">17 类高频风险症状</div>
    <div class="diag-events" id="diag-events"></div>
  </aside>
  <main class="diag-right" id="diag-right">
    <div class="diag-empty" id="diag-empty">
      <div class="diag-empty-title" style="font-size:16px;font-weight:600;color:var(--ink)">选择左侧业务风险症状</div>
      <div class="diag-empty-text">系统将自动展示对应的根因诊断、应急处置与长效预防 Skill 调用链</div>
    </div>
    <div class="diag-result" id="diag-result"></div>
  </main>
</div>
<script src="assets/risk-events.js?v={build_ts}"></script>
<script>
(function(){{
  const SEV_CLASS={{'critical':'sev-critical','high':'sev-high','medium':'sev-medium','low':'sev-low'}};
  const SEV_LABEL={{'critical':'紧急','high':'高风险','medium':'中风险','low':'低风险'}};
  const PHASE_CFG={{
    diagnose:{{label:'第一步：诊断根因',cls:'diag-phase-diagnose'}},
    treat:{{label:'第二步：处置行动',cls:'diag-phase-treat'}},
    prevent:{{label:'第三步：长效预防',cls:'diag-phase-prevent'}}
  }};

  function initButtons(){{
    const events=(window.RISK_EVENTS||{{}}).events||[];
    const container=document.getElementById('diag-events');
    container.innerHTML='';
    events.forEach(ev=>{{
      const btn=document.createElement('button');
      btn.className='diag-event-btn';
      btn.dataset.id=ev.event_id;
      const sevCls=SEV_CLASS[ev.severity]||'sev-medium';
      const sevLabel=SEV_LABEL[ev.severity]||ev.severity;
      btn.innerHTML=`<div class="diag-event-info"><div class="diag-event-name">${{ev.event_name}}</div><span class="diag-event-sev ${{sevCls}}">${{sevLabel}}</span></div>`;
      btn.addEventListener('click',()=>showEvent(ev.event_id));
      container.appendChild(btn);
    }});
    if(events.length>0)showEvent(events[0].event_id);
  }}

  function matchEvent(query){{
    const events=(window.RISK_EVENTS||{{}}).events||[];
    const q=query.toLowerCase();
    let best=null,top=0;
    events.forEach(ev=>{{
      let sc=0;
      (ev.symptom_keywords||[]).forEach(kw=>{{if(q.includes(kw.toLowerCase()))sc++;}});
      if(sc>top){{top=sc;best=ev;}}
    }});
    return top>0?best:null;
  }}

  function showEvent(eventId){{
    const events=(window.RISK_EVENTS||{{}}).events||[];
    const ev=events.find(e=>e.event_id===eventId);
    if(!ev)return;
    document.querySelectorAll('.diag-event-btn').forEach(b=>b.classList.remove('active'));
    const btn=document.querySelector(`.diag-event-btn[data-id="${{eventId}}"]`);
    if(btn)btn.classList.add('active');
    const sevCls=SEV_CLASS[ev.severity]||'sev-medium';
    const sevLabel=SEV_LABEL[ev.severity]||ev.severity;
    let html=`<div class="diag-result-header"><div class="diag-result-title"><span class="diag-result-name">${{ev.event_name}}</span><span class="diag-event-sev ${{sevCls}}" style="margin-left:8px">${{sevLabel}}</span></div><div class="diag-result-summary">${{ev.summary||''}}</div></div><div class="diag-phases">`;
    ['diagnose','treat','prevent'].forEach(phase=>{{
      const skills=(ev.phases||{{}})[phase]||[];
      if(!skills.length)return;
      const cfg=PHASE_CFG[phase];
      let items='';
      skills.forEach((sk,i)=>{{
        const cond=sk.condition?`<span class="diag-skill-cond">触发条件：${{sk.condition}}</span>`:'';
        const title=sk.title?` — ${{sk.title.split('—')[0].trim()}}`:'';
        items+=`<div class="diag-skill-item"><span class="diag-skill-num">${{i+1}}</span><div class="diag-skill-body"><a class="diag-skill-link" href="skills/${{sk.skill_id}}.html" target="_blank">${{sk.skill_id}}</a><div class="diag-skill-role">${{sk.role||''}}</div>${{cond}}</div></div>`;
      }});
      html+=`<div class="diag-phase ${{cfg.cls}}"><div class="diag-phase-header">${{cfg.label}}<span style="margin-left:auto;font-size:11px;font-weight:400;opacity:.7">${{skills.length}} 个 Skills</span></div><div class="diag-skill-list">${{items}}</div></div>`;
    }});
    html+='</div>';
    const bns=(ev.biz_nodes||[]);
    if(bns.length){{
      const nchips=bns.map(n=>`<a class="bz-chip" href="business/${{n.id}}.html" target="_blank">${{n.id}} ${{n.name}}<i class="bz-mini">${{n.count}}</i></a>`).join('');
      html+=`<div class="bz-event-nodes"><div class="bz-event-nodes-title">涉及业务节点（由业务轴真值表派生，共 ${{bns.length}} 个）</div><div class="bz-chips">${{nchips}}</div></div>`;
    }}else{{
      html+='<div class="bz-event-nodes"><div class="bz-event-nodes-title">涉及业务节点</div><div class="muted">该事件的成员 Skill 都没有定位到业务节点（未裁决卡或能力道）。</div></div>';
    }}
    const pbs=(ev.related_playbooks||[]);
    if(pbs.length){{
      const links=pbs.map(id=>`<a class="diag-related-link" href="playbooks/${{id}}.html" target="_blank">${{id.replace('pb-','').replace(/-/g,' ')}}</a>`).join('');
      html+=`<div class="diag-related"><div class="diag-related-title">相关手册</div><div class="diag-related-links">${{links}}</div></div>`;
    }}
     document.getElementById('diag-empty').style.display='none';
    const res=document.getElementById('diag-result');
    res.innerHTML=html;
    res.className='diag-result visible';
    // GAP-P1: 注入 3 条可执行行动建议闭环
    const actionMap={{
      'traffic_drop':['立即对比本周 vs 上周 Impression/Click 趋势，区分搜索流量下滑 vs 推荐流量萎缩','暂停低 CTR 广告组（CTR < 0.2%），预算转移到高转化关键词，7 天监控回弹','用因果森林分析高/低流量用户群差异，定位是算法降权还是竞品侵蚀'],
      'roas_decline':['拉取关键词维度 ACOS，识别高花费低转化词（花费 > $50、ACOS > 目标 150%），立即否词','检查 Listing CVR：主图/五点/价格与 TOP3 竞品对比，诊断转化漏斗断点','用 DML 双重去偏估计区分广告效率问题 vs 外部需求萎缩，确认根因再动预算'],
      'repurchase_drop':['分析复购用户 RFM 分层，识别"上月活跃、本月失活"的 At-Risk 群体','聚合近 30 天差评关键词（VOC 分析），定位体验断点（物流/包装/使用体验）','设计复购激励 A/B：订阅折扣 vs 赠品组合，用 Contextual Bandit 7 天快速验证'],
      'inventory_issue':['立即拉取各仓库覆盖天数 < 14 天的 SKU 清单，触发紧急补货流程','用 TimesFM 对缺货 SKU 做 14 天需求预测，输出补货区间 P10/P50/P90','用 GNN 供应商风险图谱评估当前供应链节点，识别高风险供应商并切换备选'],
      'account_risk':['立即暂停所有自动化工具，切换人工执行，检查 VPN/IP 是否触发地区限制','拉取近 7 天订单/评论/A-Z claim 日志，用 CVAE 欺诈检测分析异常行为模式','向平台提交预防性申诉：附包装质量证明/发货时效截图/客服响应记录'],
      'review_attack':['导出近 7 天一星评论，用多模态情感一致性检测标记"五星图片+负面文字"异常评论','对集中时间段评论做账号特征聚类，识别团伙刷评模式（下单时间/账号年龄/购买路径）','向平台提交 Buyer Abuse 申请，附账号异常证据截图和购买路径分析报告']
    }};
    const actions=actionMap[ev.event_id]||['查看关联 Skill 代码模板，确认当前数据是否满足最低输入要求','进入首页证据型诊断，登记平台范围和数据缺口','查看企业试点边界；未书面确认前不接入真实数据'];
    const actHtml=actions.map((a,i)=>`<div style="display:flex;gap:10px;padding:10px 0;border-top:1px solid var(--line)"><span style="flex-shrink:0;width:22px;height:22px;background:var(--accent);color:#FFFFFF;border-radius:50%;display:flex;align-items:center;justify-content:center;font-size:12px;font-weight:600">${{i+1}}</span><span style="font-size:13.5px;color:var(--ink-2);line-height:1.6">${{a}}</span></div>`).join('');
    res.insertAdjacentHTML('beforeend',`<div style="margin-top:16px;padding:18px 20px;background:var(--panel);border:1px solid var(--line-accent);border-radius:10px"><div style="font-size:13px;font-weight:600;color:var(--accent-dark);margin-bottom:6px">推荐优先核验动作</div>${{actHtml}}<div style="margin-top:14px;padding-top:12px;border-top:1px solid var(--line);display:flex;gap:8px;flex-wrap:wrap"><a href="pricing.html" onclick="if(typeof gtag!=='undefined')gtag('event','plan_unlock_click',{{plan:'pilot',from:'diagnostic'}})" style="display:inline-flex;align-items:center;padding:7px 14px;background:var(--accent);color:#FFFFFF;border-radius:6px;font-size:12.5px;font-weight:600;text-decoration:none">查看企业试点边界</a><a href="capabilities.html" style="display:inline-flex;align-items:center;padding:7px 14px;border:1px solid var(--line-strong);color:var(--ink);border-radius:6px;font-size:12.5px;font-weight:600;text-decoration:none">核验能力状态</a></div></div>`);
    if(typeof gtag!=='undefined')gtag('event','diagnostic_action_shown',{{event_id:eventId}});
  }}


  window.runDiag=function(){{
    const q=document.getElementById('diag-input').value.trim();
    if(!q)return;
    const ev=matchEvent(q);
    if(ev){{showEvent(ev.event_id);}}
    else{{
      document.getElementById('diag-empty').style.display='none';
      document.getElementById('diag-result').className='diag-result visible';
      document.getElementById('diag-result').innerHTML='<div class="diag-empty"><div class="diag-empty-icon">—</div><div class="diag-empty-text">未匹配到具体风险场景<br>请调整症状关键词，或返回 <a href="index.html#diagnosis-form">证据型诊断</a> 登记问题边界</div></div>';
    }}
  }};

  document.getElementById('diag-input').addEventListener('keydown',e=>{{if(e.key==='Enter')window.runDiag();}});
  if(window.RISK_EVENTS)initButtons();
  else window.addEventListener('load',initButtons);
}})();
</script>
<script src="assets/search.js"></script>
<script src="assets/playbook-data.js"></script>
<script>
(function(){{
  const hbtn=document.getElementById('hamburger-diag');
  if(hbtn){{
    hbtn.addEventListener('click',function(){{
      const open=hbtn.getAttribute('aria-expanded')!=='true';
      hbtn.setAttribute('aria-expanded',open);
      hbtn.classList.toggle('open',open);
    }});
  }}
  {auth_bootstrap}
}})();
</script>
</body>
</html>"""


def render_chat_page(nav: str = "", skill_count: int = 0, graph_build_id: str = "") -> str:
    script_version = hashlib.sha256(build_chat_page_js().encode("utf-8")).hexdigest()[:16]
    chat_evidence = render_evidence_statement(
        statement_id="chat:capability-boundary",
        statement_type="fact",
        text="当前页检索经过内容校验的本地图谱快照，不向远端大模型提交自由文本；知识关联不是执行计划。",
        source="paper2skills-skills/playbook-generator/tests/test_chat_retrieval_contract.py",
        status="verified",
        boundary="只证明受控构建中的能力契约，不证明生产生成式服务可用。",
        surface="chat",
        compact=True,
    )
    body = f"""
<style>
.chat-router-wrap{{max-width:880px;margin:0 auto;padding:8px 0 48px}}
.chat-router-hero{{margin-bottom:20px}}
.chat-router-hero h1{{margin:0 0 8px}}
.chat-capability-banner{{margin:0 0 14px;padding:12px 16px;border:1px solid var(--line-accent);border-radius:8px;background:var(--accent-bg);color:var(--ink-2);font-size:13px;line-height:1.6}}
.chat-evidence-scope{{margin:0 0 20px}}
.chat-search-box{{display:flex;gap:10px;margin:18px 0}}
.chat-textarea{{flex:1;min-width:0;padding:10px 14px;border:1px solid var(--line-strong);border-radius:6px;font-family:var(--font);font-size:16px;color:var(--ink);background:var(--panel);resize:vertical;min-height:44px;line-height:1.5}}
.chat-textarea:focus{{outline:none;border-color:var(--accent);box-shadow:0 0 0 3px rgba(168,72,91,.12)}}
.chat-send-btn{{padding:0 20px;height:42px;border-radius:6px;background:var(--accent);border:1px solid var(--accent);color:#FFFFFF;font-size:13.5px;font-weight:600;cursor:pointer;font-family:var(--font)}}
.chat-send-btn:hover{{background:var(--accent-dark)}}
.chat-suggestions{{display:flex;flex-wrap:wrap;gap:8px;margin:12px 0 24px}}
.chat-sug-btn{{padding:7px 14px;border-radius:6px;border:1px solid var(--line-strong);background:var(--panel);font-size:13px;color:var(--ink-2);cursor:pointer;font-family:var(--font);font-weight:500;transition:all var(--t)}}
.chat-sug-btn:hover{{border-color:var(--accent);color:var(--accent-dark);background:var(--accent-bg)}}
.chat-messages{{display:flex;flex-direction:column;gap:14px}}
.chat-search-label{{display:block;font-size:14px;font-weight:600;margin-top:20px}}
.chat-search-box{{margin-top:8px}}
.chat-suggestions-label,.chat-result-status{{font-size:14px;color:var(--ink-2)}}
.chat-result-status{{margin:22px 0 8px;min-height:1.6em}}
.chat-snapshot-receipt{{font:12px/1.6 var(--mono);color:var(--muted);overflow-wrap:anywhere;margin:0 0 16px}}
.chat-result{{min-width:0;padding:22px 0;border-top:1px solid var(--line)}}
.chat-result h2{{margin:0 0 8px;font-size:20px;line-height:1.45}}
.chat-result-domain,.chat-result-boundary{{margin:0 0 6px;color:var(--muted);font-size:13px;line-height:1.6}}
.chat-result-description{{margin:0 0 12px;max-width:72ch;line-height:1.7;overflow-wrap:anywhere}}
.chat-result-explanation summary{{cursor:pointer;color:var(--accent-dark);font-size:14px;font-weight:600;padding:8px 0}}
.chat-result-explanation[open] summary{{margin-bottom:8px}}
.chat-result-explanation dl{{display:grid;grid-template-columns:130px minmax(0,1fr);gap:14px 18px;margin:0;font-size:14px;line-height:1.7}}
.chat-result-explanation dt{{font-weight:600;color:var(--ink-2)}}
.chat-result-explanation dd{{margin:0;min-width:0;overflow-wrap:anywhere}}
.chat-result-explanation p{{margin:0 0 8px}}
.chat-result-explanation ul{{margin:0;padding-left:20px}}
.chat-source-path{{font-size:13px;overflow-wrap:anywhere}}
.chat-relation{{margin:12px 0;padding-top:10px;border-top:1px solid var(--line)}}
.chat-relation p{{font-size:13px;margin:4px 0}}
.chat-relation-status{{color:var(--muted)}}
.chat-router-wrap button:disabled{{opacity:.65;cursor:wait}}
.chat-router-wrap :is(button,textarea,summary,a):focus-visible{{outline:2px solid var(--accent);outline-offset:3px}}
.chat-textarea::placeholder{{color:var(--muted);opacity:1}}
@media(max-width:640px){{
  .chat-search-box{{flex-direction:column}}
  .chat-send-btn{{align-self:flex-start;min-height:44px}}
  .chat-result-explanation dl{{grid-template-columns:1fr;gap:4px}}
  .chat-result-explanation dd{{margin-bottom:12px}}
  .chat-sug-btn{{min-height:44px}}
}}
</style>
<div class="chat-router-wrap" id="chat-router" data-nav="{html.escape(nav, quote=True)}" data-graph-build-id="{html.escape(graph_build_id, quote=True)}" data-graph-url="{html.escape(nav, quote=True)}assets/skill-graph-runtime.json?v={html.escape(graph_build_id, quote=True)}">
  <div class="chat-router-hero">
    <h1>知识库检索与问题路由</h1>
    <p class="lead">输入业务问题，检索 {skill_count} 项方法的来源、数据要求与知识关联。检索命中不代表方法适用或商业效果已验证。</p>
  </div>
  <div class="chat-capability-banner" id="chat-capability-status" role="status">
    <strong>本地知识检索：</strong>在线生成式对话尚未开放。问题文本仅用于浏览器内检索，不发送到模型或私人记忆服务。<a href="{nav}capabilities.html">查看能力边界</a>。
  </div>
  <div class="chat-evidence-scope">{chat_evidence}</div>

  <label for="chat-input" class="chat-search-label">业务问题或关键词</label>
  <div class="chat-search-box">
    <textarea class="chat-textarea" id="chat-input" maxlength="512" disabled placeholder="输入业务痛点或关键词（如：ACoS 飙升、大促备货、差评归因、合规预警）…" rows="1" autocomplete="off"></textarea>
    <button class="chat-send-btn" id="chat-send" type="button" disabled>检索方法</button>
  </div>

  <p class="chat-suggestions-label" id="chat-suggestions-label">常见业务问题</p>
  <div class="chat-suggestions" role="group" aria-labelledby="chat-suggestions-label">
    <button class="chat-sug-btn" type="button" disabled>广告 ROI 与 ACoS 归因优化</button>
    <button class="chat-sug-btn" type="button" disabled>大促备货与安全库存预测</button>
    <button class="chat-sug-btn" type="button" disabled>供应链断货与前置期风险</button>
    <button class="chat-sug-btn" type="button" disabled>TikTok 与 KOL 投放效果归因</button>
    <button class="chat-sug-btn" type="button" disabled>账号健康与合规预警排查</button>
    <button class="chat-sug-btn" type="button" disabled>ASIN 流量下滑根因诊断</button>
    <button class="chat-sug-btn" type="button" disabled>竞品评论 VOC 痛点挖掘</button>
  </div>

  <p id="chat-result-status" class="chat-result-status" role="status" aria-live="polite">正在加载图谱…</p>
  <p id="chat-snapshot-receipt" class="chat-snapshot-receipt"></p>
  <button id="chat-retry" class="chat-sug-btn" type="button" hidden>重新加载图谱</button>
  <div class="chat-messages" id="chat-messages" role="region" aria-label="方法检索结果"></div>
  <noscript>检索需要 JavaScript。请使用侧边栏的方法列表浏览 Skill。</noscript>
</div>
<script src="{nav}assets/chat-page.js?v={script_version}"></script>
"""
    return html_page("知识库检索与问题路由", body, nav=nav, active_nav="chat")


@lru_cache(maxsize=1)
def build_chat_page_js() -> str:
    # Pin case folding and normalization boundaries to the generator's Unicode table.
    casefold: dict[str, str] = {}
    unassigned: list[str] = []
    start: int | None = None
    for codepoint in range(sys.maxunicode + 2):
        char = chr(codepoint) if codepoint <= sys.maxunicode else ""
        if char and char.casefold() != char:
            casefold[char] = char.casefold()
        if char and unicodedata.category(char) == "Cn":
            if start is None:
                start = codepoint
        elif start is not None:
            unassigned.append(r"\u{%x}-\u{%x}" % (start, codepoint - 1))
            start = None
    return r"""
(function () {
  'use strict';
  const SCHEMA = 'paper2skills.skill-graph-runtime.v1';
  const CASE_FOLD = __CASE_FOLD__;
  const UNASSIGNED = /([__UNASSIGNED__]+)/gu;
  const NODE_FIELDS = __NODE_FIELDS__;
  const EDGE_FIELDS = __EDGE_FIELDS__;
  const FIELD_WEIGHTS = {title: 30, skill_id: 20, algorithm_summary: 10, inputs: 5, outputs: 5};
  const RELATIONS = ['prerequisite', 'extension', 'combinable'];
  const compare = (a, b) => {
    const left = Array.from(a), right = Array.from(b);
    for (let i = 0; i < Math.min(left.length, right.length); i++) {
      const difference = left[i].codePointAt(0) - right[i].codePointAt(0);
      if (difference) return difference;
    }
    return left.length - right.length;
  };
  const normalize = value => Array.from(String(value || '').split(UNASSIGNED)
    .map((part, i) => i % 2 ? part : part.normalize('NFKC')).join(''),
    char => CASE_FOLD[char] || char).join('')
    .replace(/[\p{White_Space}\u001c-\u001f]+/gu, ' ').replace(/^ +| +$/g, '');

  function terms(value) {
    const result = new Set();
    for (const match of normalize(value).matchAll(/[a-z0-9]+(?:\s*[&/+_.-]\s*[a-z0-9]+)*/g)) {
      const parts = match[0].match(/[a-z0-9]+/g);
      parts.filter(part => part.length >= 2 && /[a-z]/.test(part)).forEach(part => result.add(part));
      if (parts.length > 1 && /[a-z]/.test(parts.join(''))) result.add(parts.join(''));
      if (parts.length > 1 && match[0].includes('&') && parts.every(part => part.length === 1)) {
        result.add(parts.join('n'));
      }
    }
    for (const [run] of normalize(value).matchAll(/[㐀-䶿一-鿿]+/g)) {
      for (let i = 0; i < run.length - 1; i++) result.add(run.slice(i, i + 2));
    }
    return result;
  }

  function canonical(value) {
    if (Array.isArray(value)) return '[' + value.map(canonical).join(',') + ']';
    if (value !== null && typeof value === 'object') {
      return '{' + Object.keys(value).sort(compare).map(key => JSON.stringify(key) + ':' + canonical(value[key])).join(',') + '}';
    }
    return JSON.stringify(value);
  }

  async function verifySnapshot(snapshot, expectedBuild) {
    if (!snapshot || typeof snapshot !== 'object' || Array.isArray(snapshot)) throw new Error('图谱格式无效');
    if (!/^p2s-sg-[0-9a-f]{16}$/.test(expectedBuild) || snapshot.graph_build_id !== expectedBuild ||
        !/^[0-9a-f]{64}$/.test(snapshot.content_sha256)) throw new Error('图谱版本与页面不一致');
    if (!globalThis.crypto?.subtle) throw new Error('图谱校验需要 HTTPS 或 localhost');
    const payload = Object.fromEntries(Object.entries(snapshot).filter(([key]) => !['content_sha256', 'graph_build_id'].includes(key)));
    const digest = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(canonical(payload)));
    const hash = Array.from(new Uint8Array(digest), byte => byte.toString(16).padStart(2, '0')).join('');
    if (hash !== snapshot.content_sha256 || expectedBuild !== 'p2s-sg-' + hash.slice(0, 16)) {
      throw new Error('图谱内容校验失败');
    }
  }

  function createIndex(snapshot) {
    if (snapshot.schema_version !== SCHEMA || !Array.isArray(snapshot.nodes) || !Array.isArray(snapshot.edges)) {
      throw new Error('不支持的图谱格式');
    }
    const nodes = new Map(), neighbors = new Map(), incident = new Map(), pairs = new Map();
    const hasFields = (value, fields) => value && typeof value === 'object' && !Array.isArray(value) &&
      Object.keys(value).length === fields.length && fields.every(field => Object.hasOwn(value, field));
    for (const node of snapshot.nodes) {
      if (!hasFields(node, NODE_FIELDS)) throw new Error('图谱节点字段不匹配');
      if (!node.skill_id || nodes.has(node.skill_id) || typeof node.title !== 'string' ||
          !Array.isArray(node.inputs) || !Array.isArray(node.outputs)) throw new Error('图谱节点无效');
      nodes.set(node.skill_id, node);
      neighbors.set(node.skill_id, new Set());
      incident.set(node.skill_id, []);
    }
    for (const edge of snapshot.edges) {
      if (!hasFields(edge, EDGE_FIELDS)) throw new Error('图谱关系字段不匹配');
      if (!nodes.has(edge.source) || !nodes.has(edge.target) || edge.source === edge.target ||
          !RELATIONS.includes(edge.relation_type) || edge.directed !== (edge.relation_type !== 'combinable') ||
          edge.semantics !== 'advisory' || !Array.isArray(edge.declared_by)) throw new Error('图谱关系无效');
      neighbors.get(edge.source).add(edge.target);
      neighbors.get(edge.target).add(edge.source);
      incident.get(edge.source).push(edge);
      incident.get(edge.target).push(edge);
      const key = JSON.stringify([edge.source, edge.target].sort(compare));
      if (!pairs.has(key)) pairs.set(key, []);
      pairs.get(key).push(edge);
    }
    const documents = new Map(), frequencies = new Map();
    for (const node of nodes.values()) {
      const fields = {}, unique = new Set();
      for (const field of Object.keys(FIELD_WEIGHTS)) {
        const text = normalize(Array.isArray(node[field]) ? node[field].join(' ') : node[field]);
        fields[field] = {text, terms: terms(text)};
        fields[field].terms.forEach(term => unique.add(term));
      }
      documents.set(node.skill_id, fields);
      unique.forEach(term => frequencies.set(term, (frequencies.get(term) || 0) + 1));
    }

    function searchSkills(query, {domains = [], limit = 20} = {}) {
      const q = normalize(query);
      if (!q || Array.from(q).length > 512 || !Number.isInteger(limit) || limit < 1 || limit > 50) {
        throw new Error('请输入 1–512 个字符的检索词');
      }
      const queryTerms = terms(q), ranked = [], scores = new Map();
      const domainFilter = domains.map(domain => String(domain).trim()).filter(Boolean);
      const singleHan = /^[㐀-䶿一-鿿]$/.test(q);
      for (const node of nodes.values()) {
        if (domainFilter.length && !domainFilter.includes(node.domain_key) && !domainFilter.includes(node.domain_dir)) continue;
        let score = 0;
        const matched = [];
        for (const [field, weight] of Object.entries(FIELD_WEIGHTS)) {
          const doc = documents.get(node.skill_id)[field];
          const hits = [...queryTerms].filter(term => doc.terms.has(term));
          const phrase = (queryTerms.size > 0 || singleHan) && doc.text.includes(q);
          if (!hits.length && !phrase) continue;
          matched.push(field);
          for (const term of hits) {
            const df = frequencies.get(term) || 0;
            const specificity = /^[㐀-䶿一-鿿]+$/.test(term) ? 1 + (term.length - 2) * 0.5 : 1 + Math.min(term.length, 12) / 12;
            score += weight * Math.log(1 + (nodes.size - df + 0.5) / (df + 0.5)) * specificity;
          }
          if (phrase) score += weight * 2;
        }
        if (score) {
          scores.set(node.skill_id, score);
          ranked.push({skill: node, score, matched_fields: matched.sort(compare)});
        }
      }
      // Match Python's lexical-first reranking; an association never creates a hit.
      for (const row of ranked) {
        let association = 0;
        for (const id of neighbors.get(row.skill.skill_id)) {
          association += (scores.get(id) || 0) / Math.max(1, neighbors.get(id).size);
        }
        row.score = Math.round((0.55 * row.score + 0.45 * association) * 1e6) / 1e6;
      }
      ranked.sort((a, b) => b.score - a.score || compare(a.skill.skill_id, b.skill.skill_id));
      return {schema_version: SCHEMA, graph_build_id: snapshot.graph_build_id,
        results: ranked.slice(0, limit), truncated: ranked.length > limit, external_side_effects: false};
    }

    function getNeighbors(skillId, limit = 3) {
      if (!nodes.has(skillId) || !Number.isInteger(limit) || limit < 1 || limit > 50) throw new Error('无效的关联查询');
      const edges = incident.get(skillId).map(edge => ({edge, id: edge.source === skillId ? edge.target : edge.source}));
      edges.sort((a, b) => compare(a.id, b.id) || compare(a.edge.relation_type, b.edge.relation_type) ||
        compare(a.edge.source, b.edge.source) || compare(a.edge.target, b.edge.target));
      const seen = new Set(), results = [];
      for (const {edge, id} of edges) {
        if (seen.has(id)) continue;
        seen.add(id);
        const claims = [...pairs.get(JSON.stringify([skillId, id].sort(compare)))].sort((a, b) =>
          compare(a.source, b.source) || compare(a.target, b.target) || compare(a.relation_type, b.relation_type));
        const logical = new Set(claims.map(claim => JSON.stringify(claim.relation_type === 'prerequisite' ?
          [claim.target, claim.source, 'ordered_dependency'] : claim.relation_type === 'extension' ?
          [claim.source, claim.target, 'ordered_dependency'] : [...[claim.source, claim.target].sort(compare), 'combinable'])));
        const ambiguity = logical.size <= 1 ? {present: false, status: 'none'} : {
          present: true, status: 'pending_owner_review',
          candidate_relation_types: [...new Set(claims.map(claim => claim.relation_type))].sort(compare),
          candidate_edges: claims, selected_relation_authoritative: false,
        };
        results.push({skill: nodes.get(id), depth: 1, via_edge: edge, ambiguity});
        if (results.length > limit) break;
      }
      return {schema_version: SCHEMA, graph_build_id: snapshot.graph_build_id, seed_skill_id: skillId,
        results: results.slice(0, limit), truncated: results.length > limit,
        knowledge_association_only: true, external_side_effects: false};
    }
    return {searchSkills, getNeighbors};
  }

  async function openIndex(snapshot, expectedBuild) {
    await verifySnapshot(snapshot, expectedBuild);
    return createIndex(snapshot);
  }
  window.P2SSkillGraph = {openIndex};
  const root = document.getElementById('chat-router');
  if (!root) return;
  const input = document.getElementById('chat-input'), send = document.getElementById('chat-send');
  const messages = document.getElementById('chat-messages'), resultStatus = document.getElementById('chat-result-status');
  const receipt = document.getElementById('chat-snapshot-receipt'), retry = document.getElementById('chat-retry');
  const suggestions = [...root.querySelectorAll('.chat-suggestions .chat-sug-btn')];
  const fieldLabels = {title: '标题', skill_id: 'Skill ID', algorithm_summary: '算法摘要', inputs: '输入数据', outputs: '输出结果'};
  const relationLabels = {prerequisite: '前置知识', extension: '延伸方法', combinable: '可组合方法'};
  let index = null;
  let reloadRequired = false;
  const element = (tag, text, className) => {
    const node = document.createElement(tag);
    if (text !== undefined) node.textContent = text;
    if (className) node.className = className;
    return node;
  };
  const skillLink = (skillId, title, fragment = '') => {
    const link = element('a', title);
    link.href = root.dataset.nav + 'skills/' + encodeURIComponent(skillId) + '.html' + fragment;
    return link;
  };
  function detailRow(list, label, value) {
    list.appendChild(element('dt', label));
    const description = element('dd');
    if (typeof value === 'string') description.textContent = value;
    else description.appendChild(value);
    list.appendChild(description);
  }
  function renderResult(row) {
    const skill = row.skill, article = element('article', undefined, 'chat-result');
    article.dataset.skillId = skill.skill_id;
    article.dataset.evidenceContract = 'paper2skills.statement.v1';
    article.dataset.statementId = 'chat:' + skill.skill_id + ':preview';
    article.dataset.evidenceType = 'example';
    article.dataset.evidenceStatus = 'awaiting_enterprise_validation';
    article.dataset.evidenceSurface = 'chat-preview';
    const heading = element('h2');
    heading.appendChild(skillLink(skill.skill_id, skill.title));
    article.appendChild(heading);
    article.appendChild(element('p', skill.domain_dir, 'chat-result-domain'));
    article.appendChild(element('p', skill.algorithm_summary, 'chat-result-description'));
    article.appendChild(element('p', '原卡摘录 · 其中的目标或效果数字待核验，不是本次检索的验证结果。', 'chat-result-boundary'));
    const details = element('details', undefined, 'chat-result-explanation');
    const summary = element('summary', '为什么推荐');
    summary.setAttribute('aria-label', '为什么推荐：' + skill.title);
    details.appendChild(summary);
    const list = element('dl');
    detailRow(list, '实际命中', row.matched_fields.map(field => fieldLabels[field]).join('、'));
    detailRow(list, '排序方式', '词法匹配与知识关联重排；排序分数不是置信度，也不证明适用性。');
    for (const [field, label] of [['inputs', '输入数据'], ['outputs', '输出结果']]) {
      if (skill[field].length) {
        const items = element('ul');
        skill[field].forEach(value => items.appendChild(element('li', value)));
        const sourceItem = element('li');
        sourceItem.appendChild(skillLink(skill.skill_id, '查看方法卡中的提取内容', field === 'inputs' ? '#s-inputs' : '#s-outputs'));
        items.appendChild(sourceItem);
        detailRow(list, label + '（节选）', items);
      } else detailRow(list, label, '未提取到条目，不表示原卡没有要求；请核对原卡与代码。');
    }
    const source = element('div', skill.source_path, 'chat-source-path');
    source.appendChild(document.createTextNode(' '));
    source.appendChild(skillLink(skill.skill_id, '查看方法卡'));
    detailRow(list, '原卡来源', source);
    const evidence = element('div');
    const counts = skill.commercial_claim_count || 0, verified = skill.verified_commercial_claim_count || 0;
    evidence.appendChild(element('p', counts ? '量化商业声明：' + counts + ' 项；有核验元数据：' + verified + ' 项。' : '未登记量化商业声明。'));
    evidence.appendChild(element('p', '商业证据状态：' + skill.commercial_claim_status + ' · ' + skill.commercial_evidence_grade));
    evidence.appendChild(element('p', '保留待验证不等于已验证。当前检索不执行分析，也不核验商业效果。'));
    detailRow(list, '商业证据边界', evidence);
    const neighborhood = index.getNeighbors(skill.skill_id, 3);
    const links = element('div');
    links.appendChild(element('p', '以下为一跳知识关联片段，不是执行步骤；未展示的关系不在此处判断。'));
    for (const neighbor of neighborhood.results) {
      const item = element('div', undefined, 'chat-relation');
      item.appendChild(skillLink(neighbor.skill.skill_id, neighbor.skill.title, '#s-relations'));
      const claims = neighbor.ambiguity.present ? neighbor.ambiguity.candidate_edges : [neighbor.via_edge];
      for (const edge of claims) {
        item.appendChild(element('p', edge.source + (edge.directed ? ' → ' : ' ↔ ') + edge.target + ' · ' + relationLabels[edge.relation_type]));
        const declarations = element('p', '声明来源：');
        edge.declared_by.forEach((id, position) => {
          if (position) declarations.appendChild(document.createTextNode('、'));
          declarations.appendChild(skillLink(id, id, '#s-relations'));
        });
        declarations.appendChild(document.createTextNode(' · ' + edge.source_locator));
        item.appendChild(declarations);
      }
      item.appendChild(element('p', neighbor.ambiguity.present ?
        '同一对方法存在多种关系声明，待复核；未选择权威关系。' : '当前关联未检测到多种逻辑声明；不等于适用性已验证。', 'chat-relation-status'));
      links.appendChild(item);
    }
    if (!neighborhood.results.length) links.appendChild(element('p', '当前快照未列出一跳关联。'));
    if (neighborhood.truncated) links.appendChild(element('p', '仅展示 3 项关联，其他关联未展开。'));
    detailRow(list, '关系与歧义', links);
    details.appendChild(list);
    article.appendChild(details);
    return article;
  }
  function routeQuery() {
    if (!index) return;
    messages.replaceChildren();
    try {
      const result = index.searchSkills(input.value, {limit: 6});
      resultStatus.textContent = result.results.length ? '匹配到 ' + result.results.length + ' 项方法' +
        (result.truncated ? '，仅展示前 6 项。' : '。') : '未找到匹配方法。尝试缩短关键词，或更换业务术语。';
      result.results.forEach(row => messages.appendChild(renderResult(row)));
    } catch (error) {
      messages.replaceChildren();
      resultStatus.textContent = error.message;
    }
  }
  async function loadGraph() {
    index = null;
    reloadRequired = false;
    retry.textContent = '重新加载图谱';
    [input, send, ...suggestions].forEach(control => { control.disabled = true; });
    messages.replaceChildren();
    receipt.textContent = '';
    retry.hidden = true;
    retry.disabled = true;
    resultStatus.textContent = '正在加载并校验图谱快照…';
    root.setAttribute('aria-busy', 'true');
    try {
      const response = await fetch(root.dataset.graphUrl, {cache: 'no-cache', signal: AbortSignal.timeout(15000)});
      if (!response.ok) {
        reloadRequired = response.status === 404;
        throw new Error('图谱加载失败（HTTP ' + response.status + '）');
      }
      const snapshot = await response.json();
      try { index = await openIndex(snapshot, root.dataset.graphBuildId); }
      catch (error) { reloadRequired = true; throw error; }
      receipt.textContent = '快照 ' + snapshot.graph_build_id + ' · 构建时间 ' + snapshot.generated_at + ' · 内容 SHA-256 ' + snapshot.content_sha256;
      [input, send, ...suggestions].forEach(control => { control.disabled = false; });
      if (!input.value.trim()) input.value = suggestions[0].textContent;
      routeQuery();
    } catch (error) {
      retry.textContent = reloadRequired ? '刷新页面' : '重新加载图谱';
      resultStatus.textContent = error.message + '。未使用旧索引，请' + retry.textContent + '。';
      retry.hidden = false;
      retry.disabled = false;
    } finally {
      root.setAttribute('aria-busy', 'false');
    }
  }
  send.addEventListener('click', routeQuery);
  input.addEventListener('keydown', event => {
    if (event.key === 'Enter' && !event.shiftKey && !event.isComposing && event.keyCode !== 229) {
      event.preventDefault();
      routeQuery();
    }
  });
  suggestions.forEach(button => button.addEventListener('click', () => { input.value = button.textContent; routeQuery(); }));
  retry.addEventListener('click', () => reloadRequired ? window.location.reload() : loadGraph());
  loadGraph();
})();
""".replace("__CASE_FOLD__", json.dumps(casefold, ensure_ascii=True, separators=(",", ":"))).replace(
        "__UNASSIGNED__", "".join(unassigned)
    ).replace("__NODE_FIELDS__", json.dumps(sorted(AGENT_NODE_FIELDS))).replace(
        "__EDGE_FIELDS__", json.dumps(sorted(RUNTIME_EDGE_FIELDS))
    )


def build_search_js() -> str:
    return r"""
(function(){
  const input = document.getElementById('global-search');
  const box   = document.getElementById('search-results');
  if (!input || !box || !window.PLAYBOOK_DATA) return;
  const skills = window.PLAYBOOK_DATA.skills || [];

  function applyFilters(list) {
    const diff  = (document.getElementById('filter-diff')  || {}).value || '';
    const roi   = (document.getElementById('filter-roi')   || {}).value || '';
    const dom   = (document.getElementById('filter-domain') || {}).value || '';
    return list.filter(s => {
      if (dom  && s.domain_dir !== dom) return false;
      if (diff && s.difficulty !== diff) return false;
      if (roi) {
        const lv = parseInt((s.difficulty || '').replace(/\D+/g, ''), 10) || 3;
        if (roi === 'easy'   && lv > 2) return false;
        if (roi === 'medium' && lv !== 3) return false;
        if (roi === 'hard'   && lv < 4) return false;
      }
      return true;
    });
  }

  function doSearch() {
    const q = input.value.trim().toLowerCase();
    if (q.length < 2) { box.classList.add('hidden'); box.innerHTML = ''; return; }
    let hits = skills.filter(s =>
      [s.skill_id, s.title, s.domain_dir,
       (s.tags||[]).join(' '), (s.topics||[]).join(' '),
       s.algorithm_summary, s.problem_solved, s.roi_figure
      ].join(' ').toLowerCase().includes(q)
    );
    hits = applyFilters(hits).slice(0, 24);
    const nodes = window.PLAYBOOK_DATA.biz_nodes || [];
    const nodeHits = nodes.filter(n =>
      [n.id, n.name, n.domain_name, n.question, n.deliver, n.owner].join(' ').toLowerCase().includes(q)
    ).slice(0, 6);
    const nodeBoundary = '业务节点预览只列标注计数，不证明该节点的覆盖率、成熟度或商业效果。';
    const nodeHtml = nodeHits.length
      ? '<p class="search-group-label">业务节点</p>' + nodeHits.map(n =>
          `<a class="result" href="${rootPrefix()}business/${esc(n.id)}.html" ` +
          `data-evidence-contract="paper2skills.statement.v1" ` +
          `data-statement-id="search:node:${esc(n.id)}:preview" ` +
          `data-evidence-type="fact" ` +
          `data-evidence-status="verified" ` +
          `data-evidence-surface="search-preview" ` +
          `title="来源：config/skill_biz_map.yaml｜适用边界：${esc(nodeBoundary)}">` +
          `<strong>${esc(n.id)} ${esc(n.name)}</strong>` +
          `<br><span>${esc(n.domain_name || '')} · 主归属 ${n.primary_count} · 辅 ${n.secondary_count}</span>` +
          `<small class="search-evidence-status">标注计数 · 非效果证明</small></a>`).join('')
      : '';
    box.innerHTML = nodeHtml + hits.map(s => {
      const source = `${s.path || ('skills/' + s.skill_id + '.md')}#business-value`;
      const boundary = '搜索预览只复述待验证的 Skill 业务映射，不证明根因、ROI 或客户结果。';
      return `<a class="result" href="${rootPrefix()}skills/${esc(s.skill_id)}.html" ` +
        `data-evidence-contract="paper2skills.statement.v1" ` +
        `data-statement-id="search:${esc(s.skill_id)}:preview" ` +
        `data-evidence-type="example" ` +
        `data-evidence-status="awaiting_enterprise_validation" ` +
        `data-evidence-surface="search-preview" ` +
        `title="来源：${esc(source)}｜适用边界：${esc(boundary)}">` +
        `<strong>${esc(s.title)}</strong>` +
        `<br><span>${esc(s.domain_dir)}` +
        `${s.roi_figure ? ' · ' + esc(s.roi_figure) : ''}` +
        `${s.difficulty ? ' · ' + esc(s.difficulty) : ''}</span>` +
        `<small class="search-evidence-status">示例 · 待企业数据验证</small></a>`;
    }).join('') || '<p class="muted" style="padding:12px">无结果</p>';
    box.classList.remove('hidden');
  }

  input.addEventListener('input', doSearch);
  ['filter-diff','filter-roi','filter-domain'].forEach(id => {
    const el = document.getElementById(id);
    if (el) el.addEventListener('change', doSearch);
  });
  document.addEventListener('click', e => {
    if (e.target !== input && !box.contains(e.target)) box.classList.add('hidden');
  });
  function rootPrefix() {
    // 从页面自己的样式表 href 反推根前缀：每页都是 `{nav}assets/style.css`，
    // 所以这个前缀就是该页到站点根的相对深度。
    // 旧实现写死目录清单（skills/domains/topics/…），新增 /business/ 等一级目录后
    // 清单不会自动更新——从那些页面点搜索结果会指到 business/business/XX.html。
    const l = document.querySelector('link[rel="stylesheet"]');
    const h = l ? (l.getAttribute('href') || '') : '';
    const i = h.indexOf('assets/style.css');
    if (i >= 0) return h.slice(0, i);
    const p = location.pathname;
    return (p.includes('/skills/') || p.includes('/domains/') || p.includes('/topics/') ||
            p.includes('/workflows/') || p.includes('/playbooks/') || p.includes('/graph/') ||
            p.includes('/business/') || p.includes('/roles/') || p.includes('/value-stream/')) ? '../' : '';
  }
  function esc(s) {
    return String(s||'').replace(/[&<>"']/g, c =>
      ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  }
})();
""".strip()


# ---------------------------------------------------------------------------
# render_pages orchestrator
# ---------------------------------------------------------------------------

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
