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

import subprocess
from paper2skills_common.assets import detect_code_path, iter_skill_files
from paper2skills_common.domains import load_domain_registry
from config.playbooks_data import TOB_PLAYBOOKS
from config.agents_data import AGENT_CATALOG
from builders.solutions_data import SOLUTIONS_CATALOG
from stockout_l4_evidence import (
    PASS_EVIDENCE as STOCKOUT_L4_PASS_RESULT,
    TARGET_CLAIM_ID as STOCKOUT_L4_CLAIM_ID,
    validate_stockout_evidence_file,
)

# ③ 代码区显示上限。历史上是 60 行：徽章把「显示行数」当「代码总行数」写，
# 复制出去是片段却标称可运行。2026-10-02 用户裁定改为**无上限**（0 = 不截断），
# 徽章只写真实总行数，不再出现「已截断」与「复制不等于完整代码」。
CODE_PREVIEW_MAX_LINES = 0
# 站点域名与站点 URL 的单一来源。设 P2S_SITE_DOMAIN / P2S_SITE_URL 即一次替换
# 全站入口，默认指向生产工作台域名 skill.sagegogo.com。
SITE_DOMAIN = os.environ.get("P2S_SITE_DOMAIN", "") or "skill.sagegogo.com"
SITE_URL = (os.environ.get("P2S_SITE_URL", "") or f"https://{SITE_DOMAIN}").rstrip("/")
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

# ── 分类色板（DESIGN.md §1.7）─────────────────────────────────────────
# 12 色等明度等彩度（oklch 53.5% / 0.085），这三张表是 --domain-1..12 的**唯一出处**：
# css_builder 的浅色块与暗色块都由它们生成，不再有手抄副本（见 ADR-2026-12-13 §2.1）。
# 相邻槽位色相差 ≥30°，所以按渲染顺序取模即可保证同屏相邻分类不撞色——勿按色相重排这三张表。
CATEGORY_RAMP = [
    "#586B9F", "#8C6530", "#357598", "#965D41", "#187C81", "#995857",
    "#2D7D67", "#925874", "#697437", "#845C8B", "#4B7A4F", "#736298",
]
CATEGORY_TINTS = [
    "#E5F0FF", "#FFEDD5", "#D9F5FF", "#FFE9DB", "#D3F9FA", "#FFE7E5",
    "#D7F9ED", "#FFE6F4", "#EDF4D8", "#FDE8FF", "#E1F8E1", "#F3EBFF",
]
# 暗色模式下的同槽位提亮版（L 抬高以保住 #151D32 恒暗面板上的 3:1 描底线）。
CATEGORY_RAMP_DARK = [
    "#8BA0D7", "#C39965", "#6BAAD0", "#CE9174", "#59B2B6", "#D28C89",
    "#66B39B", "#CB8CA9", "#9CA96B", "#BB90C1", "#7FB082", "#A896D0",
]
CATEGORY_DEFAULT = CATEGORY_RAMP[0]
CATEGORY_N = len(CATEGORY_RAMP)
_RAMP_SLOT = {hexes: i + 1 for i, hexes in enumerate(CATEGORY_RAMP)}


def ramp_var(literal: str) -> str:
    """把色板字面量换成同页可解析的 token；不在色板内就原样返回。

    字面量只该出现在 data-URI SVG 这类独立文档里。宿主页自己的 inline style
    用 token，暗色主题的 --domain-N 覆盖才会生效。
    """
    slot = _RAMP_SLOT.get(str(literal).upper())
    return f"var(--domain-{slot})" if slot else literal


def _apply_category_ramp(cfg: dict, order_key: str | None = None) -> None:
    """按渲染顺序把一份分类卡片配置的 color/bg 换成 §1.7 色板（in-place）。

    color 必须是字面量而不是 var(--…)：它会进 make_pattern_svg → data-URI SVG，
    那是独立文档，解析不到宿主页的自定义属性。
    """
    keys = sorted(cfg, key=lambda k: str(cfg[k].get(order_key, ""))) if order_key else list(cfg)
    for i, key in enumerate(keys):
        cfg[key]["color"] = CATEGORY_RAMP[i % CATEGORY_N]
        if "bg" in cfg[key]:
            cfg[key]["bg"] = CATEGORY_TINTS[i % CATEGORY_N]


_apply_category_ramp(PB_CARD_CONFIG, "num")
_apply_category_ramp(WF_CARD_CONFIG)
_apply_category_ramp(DOMAIN_CARD_CONFIG, "num")
_apply_category_ramp(TOPIC_CARD_COLORS)
_WF_DEFAULT_COLORS = list(CATEGORY_RAMP)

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

    _config_dir = SCRIPTS_DIR / "config"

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

