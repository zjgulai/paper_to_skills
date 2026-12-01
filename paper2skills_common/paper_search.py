"""Paper search helpers for auditable incremental candidate selection."""

from __future__ import annotations

import copy
import json
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from paper2skills_common.candidates import DEFAULT_QUEUE_PATH
from paper2skills_common.domains import project_root_from


DEFAULT_SEARCH_RUN_DIR = Path("paper2skills-vault/00-项目管理/paper_search_runs")
ARXIV_API_URL = "https://export.arxiv.org/api/query"
ATOM_NS = {
    "atom": "http://www.w3.org/2005/Atom",
    "arxiv": "http://arxiv.org/schemas/atom",
}

STOPWORDS = {
    "and",
    "cross",
    "domain",
    "e",
    "with",
    "for",
    "the",
}
GENERIC_QUERY_TOKENS = {"commerce", "ecommerce", "marketplace", "retail"}
TOKEN_ALIASES = {
    "risk_fraud": ("risk", "fraud"),
    "data_agent_llm": ("data", "agent", "llm"),
    "visual_content": ("visual", "content", "image"),
    "mas": ("multi", "agent"),
}
DOMAIN_BRIDGE_ALIASES = {
    "advertising": ("advertising", "ads", "ctr", "campaign"),
    "compliance": ("compliance", "guardrail", "policy", "risk"),
    "data_agent_llm": ("data", "agent", "llm", "analytics"),
    "logistics": ("logistics", "delivery", "fulfillment", "routing"),
    "marketing": ("marketing", "promotion", "campaign", "customer"),
    "mas": ("multi-agent", "multi", "agent", "orchestration"),
    "pricing": ("pricing", "price", "dynamic"),
    "recommendation": ("recommendation", "recommender", "ranking", "retrieval"),
    "risk_fraud": ("risk", "fraud", "anomaly"),
    "visual_content": ("visual", "image", "video", "content"),
}
EXPERIMENT_SIGNALS = ("experiment", "benchmark", "ablation", "evaluation", "dataset", "real-world")
IMPLEMENTATION_SIGNALS = ("implementation", "code", "open-source", "github", "framework", "system")
BUSINESS_SIGNALS = ("e-commerce", "ecommerce", "retail", "marketplace", "advertising", "recommendation")
LOW_VALUE_SIGNALS = ("survey", "review", "position paper", "tutorial", "purely theoretical")

# 人工抽查 10 条只有 1 条相关（artifacts/p4-round-3/manual-review-10.json）之后加进来的。
# 8 条误选全部是**词义歧义**：wholesale=电力批发市场、marketplace=证券市场、
# resource allocation=无线频谱、audit=代码审计、control=控制系统。
# 所以这些词单独出现不算业务契合，必须与锚点词共现才算。
AMBIGUOUS_FIT_TERMS = frozenset({
    "wholesale", "marketplace", "resource allocation", "control", "auditing", "audit",
    "credit", "planning", "portfolio", "capacity", "demand", "dispatch", "settlement",
    "accounting", "invoice", "procurement", "purchase", "pricing", "strategy", "objective",
})
# 锚点覆盖两类语境：零售/电商侧与企业财务侧（TP 系列节点的正确证据不是 ecommerce）。
BUSINESS_ANCHORS = (
    "e-commerce", "ecommerce", "retail", "shopper", "consumer", "amazon", "storefront",
    "online shopping", "advertising", "campaign", "merchandising", "assortment",
    "invoice", "accounting", "general ledger", "financial statement", "erp", "tax",
    "payment", "receivable", "payables", "chargeback", "refund",
    "supplier", "purchase order", "b2b", "distributor", "churn", "subscription",
)


def _normalize_text(value: str) -> str:
    return re.sub(r"\s+", " ", value.replace("\n", " ")).strip()


def _candidate_tokens(candidate: dict[str, Any]) -> list[str]:
    raw_parts = [
        str(candidate.get("domain") or ""),
        str(candidate.get("keywords") or ""),
    ]
    tokens: list[str] = []
    for part in raw_parts:
        for alias, replacements in TOKEN_ALIASES.items():
            part = part.replace(alias, " ".join(replacements))
        for token in re.split(r"[^A-Za-z0-9]+", part.lower()):
            if len(token) < 3 or token in STOPWORDS:
                continue
            tokens.append(token)

    deduped: list[str] = []
    seen: set[str] = set()
    for token in tokens:
        if token in seen:
            continue
        deduped.append(token)
        seen.add(token)
    return sorted(deduped, key=lambda token: (token in GENERIC_QUERY_TOKENS, deduped.index(token)))


def build_arxiv_query(candidate: dict[str, Any], *, max_terms: int = 4) -> str:
    tokens = _candidate_tokens(candidate)[:max_terms]
    if not tokens:
        raise ValueError(f"Cannot build arXiv query for candidate {candidate.get('topic_id')}: no searchable tokens")
    query = " AND ".join(f"all:{token}" for token in tokens)
    # 业务上下文 OR 组（来自关键词包的「上下文」行）：没有它，
    # "portfolio trade-off optimization" 这类词会把金融组合/无线通信的论文端进来。
    context = str(candidate.get("query_context") or "").strip()
    if context:
        query = f"{query} AND {context}"
    # 学科过滤：arXiv 主体是电信/能源/软工论文，光靠词会把 Massive MIMO 端进「年度季度战略」。
    cats = [str(c).strip() for c in (candidate.get("query_categories") or []) if str(c).strip()]
    if cats:
        query = f"{query} AND (" + " OR ".join(f"cat:{c}" for c in cats) + ")"
    return query


def _entry_text(entry: ET.Element, path: str) -> str:
    found = entry.find(path, ATOM_NS)
    return _normalize_text(found.text or "") if found is not None else ""


def _entry_links(entry: ET.Element) -> tuple[str | None, str | None]:
    abs_url: str | None = None
    pdf_url: str | None = None
    for link in entry.findall("atom:link", ATOM_NS):
        href = link.attrib.get("href")
        if not href:
            continue
        if link.attrib.get("title") == "pdf" or link.attrib.get("type") == "application/pdf":
            pdf_url = href
        elif link.attrib.get("rel") == "alternate":
            abs_url = href
    return abs_url, pdf_url


def parse_arxiv_feed(payload: bytes) -> list[dict[str, Any]]:
    root = ET.fromstring(payload)
    papers: list[dict[str, Any]] = []
    for entry in root.findall("atom:entry", ATOM_NS):
        entry_id = _entry_text(entry, "atom:id")
        arxiv_id = entry_id.rstrip("/").rsplit("/", 1)[-1] if entry_id else ""
        arxiv_id = re.sub(r"v\d+$", "", arxiv_id)
        url, pdf_url = _entry_links(entry)
        categories = [category.attrib.get("term", "") for category in entry.findall("atom:category", ATOM_NS)]
        authors = [_entry_text(author, "atom:name") for author in entry.findall("atom:author", ATOM_NS)]
        papers.append(
            {
                "arxiv_id": arxiv_id,
                "title": _entry_text(entry, "atom:title"),
                "abstract": _entry_text(entry, "atom:summary"),
                "authors": [author for author in authors if author],
                "published": _entry_text(entry, "atom:published"),
                "updated": _entry_text(entry, "atom:updated"),
                "categories": [category for category in categories if category],
                "url": url or entry_id,
                "pdf_url": pdf_url,
            }
        )
    return papers


def fetch_arxiv_results(query: str, *, max_results: int = 5, timeout: int = 30,
                        sort_by: str = "submittedDate") -> list[dict[str, Any]]:
    """`sort_by` 可选 `submittedDate`（默认，保持既有行为）或 `relevance`。

    原先 `sortBy` 写死 submittedDate：缺口检索要的是"最相关"，不是"最新"，
    写死新近度会让 recency_bonus 与查询排序同向放大，把 2026 年的偏题论文顶到前面。
    """
    params = urllib.parse.urlencode(
        {
            "search_query": query,
            "start": 0,
            "max_results": max_results,
            "sortBy": sort_by,
            "sortOrder": "descending",
        }
    )
    request = urllib.request.Request(
        f"{ARXIV_API_URL}?{params}",
        headers={"User-Agent": "paper2skills/0.1 (https://github.com/paper2skills)"},
    )
    last_error: Exception | None = None
    for attempt in range(2):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return parse_arxiv_feed(response.read())
        except Exception as exc:  # pragma: no cover - network boundary
            last_error = exc
            if attempt == 0:
                time.sleep(3)
    raise last_error if last_error is not None else RuntimeError("arXiv request failed")


def _published_year(paper: dict[str, Any]) -> int | None:
    published = str(paper.get("published") or paper.get("updated") or "")
    match = re.match(r"(\d{4})", published)
    return int(match.group(1)) if match else None


def _bridge_endpoint_hits(candidate: dict[str, Any], text: str) -> list[tuple[str, bool]]:
    if candidate.get("gap_type") != "missing_bridge":
        return []
    gap_ref = candidate.get("gap_ref") if isinstance(candidate.get("gap_ref"), dict) else {}
    domains = [gap_ref.get("domain_a"), gap_ref.get("domain_b")]
    hits: list[tuple[str, bool]] = []
    for domain in domains:
        if not domain:
            continue
        aliases = DOMAIN_BRIDGE_ALIASES.get(str(domain), (str(domain),))
        hits.append((str(domain), any(alias in text for alias in aliases)))
    return hits


CONTEXT_TERM_RE = re.compile(r'all:\s*"?([A-Za-z0-9][A-Za-z0-9 .\-]{1,40}?)"?(?=\s*(?:OR|AND|\)|$))')


def _context_terms(candidate: dict[str, Any]) -> list[str]:
    """从候选的「上下文」OR 组里取业务信号词。

    下限必须**节点感知**：TP-01/TP-07 这类财务·审计节点的正确信号是
    accounting / auditing / ERP，用统一的电商词表当门会把正确论文一起杀掉。
    没有上下文组时退回通用 BUSINESS_SIGNALS。
    """
    raw = str(candidate.get("query_context") or "")
    terms = [t.strip().lower() for t in CONTEXT_TERM_RE.findall(raw) if len(t.strip()) > 2]
    seen: set[str] = set()
    out = []
    for t in terms:
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out


def score_paper_for_candidate(candidate: dict[str, Any], paper: dict[str, Any]) -> dict[str, Any]:
    tokens = _candidate_tokens(candidate)
    title = str(paper.get("title") or "").lower()
    abstract = str(paper.get("abstract") or "").lower()
    text = f"{title} {abstract}"

    token_hits = [token for token in tokens if token in text]
    title_hits = [token for token in tokens if token in title]
    score = 20 + len(token_hits) * 8 + len(title_hits) * 4
    reasons = [f"keyword_hits={len(token_hits)}", f"title_hits={len(title_hits)}"]

    year = _published_year(paper)
    current_year = datetime.now(timezone.utc).year
    if year is not None:
        age = max(0, current_year - year)
        recency_bonus = 15 if age <= 1 else 10 if age <= 2 else 5 if age <= 4 else 0
        score += recency_bonus
        reasons.append(f"recency_bonus={recency_bonus}")

    experiment_hits = [signal for signal in EXPERIMENT_SIGNALS if signal in text]
    implementation_hits = [signal for signal in IMPLEMENTATION_SIGNALS if signal in text]
    business_hits = [signal for signal in BUSINESS_SIGNALS if signal in text]
    score += min(12, len(experiment_hits) * 4)
    score += min(10, len(implementation_hits) * 5)
    score += min(8, len(business_hits) * 2)
    reasons.append(f"experiment_hits={len(experiment_hits)}")
    reasons.append(f"implementation_hits={len(implementation_hits)}")
    reasons.append(f"business_hits={len(business_hits)}")

    fit_terms = _context_terms(candidate) or list(BUSINESS_SIGNALS)
    anchor_present = any(a in text for a in BUSINESS_ANCHORS)
    fit_hits = []
    ambiguous_only = 0
    for t in fit_terms:
        if t not in text:
            continue
        # 歧义词单独出现不计入契合（wholesale 命中电力批发市场就是这种情况）
        if t in AMBIGUOUS_FIT_TERMS and not anchor_present:
            ambiguous_only += 1
            continue
        fit_hits.append(t)
    anchor_hits = [a for a in BUSINESS_ANCHORS if a in text]
    # 第二条通过路径：上下文词没出现、但领域锚点 ≥2。第四轮实测：真正对口的平台定价论文
    # 用的是 marketplace/retailer，而上下文组写的是 wholesale/B2B/distributor。
    strong_anchor = len(anchor_hits) >= 2
    reasons.append(f"business_fit_hits={len(fit_hits)}")
    reasons.append(f"anchor_hits={len(anchor_hits)}")
    if ambiguous_only:
        reasons.append(f"ambiguous_without_anchor={ambiguous_only}")
    if not anchor_present:
        reasons.append("no_business_anchor")

    low_value_hits = [signal for signal in LOW_VALUE_SIGNALS if signal in text]
    if low_value_hits:
        score -= min(20, len(low_value_hits) * 10)
        reasons.append(f"low_value_penalty={len(low_value_hits)}")

    bridge_hits = _bridge_endpoint_hits(candidate, text)
    missing_bridge_endpoints = [domain for domain, hit in bridge_hits if not hit]
    if missing_bridge_endpoints:
        score -= min(45, len(missing_bridge_endpoints) * 25)
        reasons.append(f"missing_bridge_endpoints={','.join(missing_bridge_endpoints)}")

    score = max(0, min(100, score))
    if score >= 60:
        recommendation = "candidate"
    elif score >= 40:
        recommendation = "watchlist"
    else:
        recommendation = "skip"

    # 商业下限（第 3 项，2026-10-01 批准）：**分数只用于排序，能不能当候选由下限决定**。
    # 原先 business 信号最多 +8、为 0 也不扣分，于是 2026 年的无线通信论文
    # 靠 recency+关键词命中就能在「年度季度战略」节点拿 93 分判 candidate。
    fit_floor_applied = False
    if recommendation == "candidate" and not (fit_hits or strong_anchor):
        recommendation = "watchlist"
        fit_floor_applied = True
        reasons.append("no_business_fit")

    return {
        "search_score": score,
        "recommendation": recommendation,
        "business_fit_hits": len(fit_hits),
        "fit_passed": bool(fit_hits or strong_anchor),
        "fit_floor_applied": fit_floor_applied,
        "score_reasons": reasons,
    }


def _normalize_arxiv_id(value: str) -> str:
    return re.sub(r"v\d+$", "", str(value or "").strip().rstrip("/").rsplit("/", 1)[-1])


ARXIV_ID_IN_TEXT = re.compile(r"(?:arXiv:|arxiv\.org/abs/)\s*(\d{4}\.\d{4,5})", re.IGNORECASE)
ARCHIVE_ID_LIKE = re.compile(r"[0-9]{4}\.[0-9]{4,5}|[a-z\-]+\d{7}")


def _id_from_metadata(dir_path: Path) -> str | None:
    """slug 命名的存档（如 `synthetic_control_2025/`）从正文里取 arXiv id。

    优先 extract.md / verification_report.md，再退到该目录下任意 .md。
    取不到 id 的目录**由调用方收集并计数上报**，不静默跳过——
    静默跳过会让守卫看起来在工作、实际漏挡（实测 33 个目录是非 arXiv 命名）。
    """
    preferred = [dir_path / "extract.md", dir_path / "verification_report.md"]
    others = sorted(dir_path.glob("*.md"))
    for md in preferred + [x for x in others if x not in preferred]:
        try:
            text = md.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        hit = ARXIV_ID_IN_TEXT.search(text)
        if hit:
            return hit.group(1)
    return None


def archived_arxiv_ids(project_root: Path, *, unresolved: list[str] | None = None) -> dict[str, str]:
    """已存档论文的 arxiv_id → 存档目录（相对 root）。

    布局是**两级**：`paper2skills-vault/papers/<vault域>/<arxiv_id>/`
    （`extraction.py` 的 `vault_dir_for(domain)` 决定中间层），所以不能只扫一层。
    目录名有两种：arXiv id 本身，或 `<slug>_<年份>`（非 arXiv 来源），后者从元数据取 id。
    没有这个守卫时，一轮检索会把已经萃取过的论文再端回来重复做——
    实测 `papers/` 下有 745 个存档目录，而 `paper_search.py` 原先零判定。

    `unresolved` 传入列表时会收集"取不到 id 的目录"，供调用方写进审计产物。
    """
    papers_root = Path(project_root) / "paper2skills-vault" / "papers"
    found: dict[str, str] = {}
    if not papers_root.is_dir():
        return found
    for top in sorted(papers_root.iterdir()):
        if not top.is_dir():
            continue
        if ARCHIVE_ID_LIKE.fullmatch(top.name):  # 少数一级就是 id 的情形
            key = _normalize_arxiv_id(top.name)
            found.setdefault(key, str(top.relative_to(project_root)))
            continue
        for sub in sorted(top.iterdir()):
            if not sub.is_dir():
                continue
            key = (_normalize_arxiv_id(sub.name) if ARCHIVE_ID_LIKE.fullmatch(sub.name)
                   else _id_from_metadata(sub))
            rel = str(sub.relative_to(project_root))
            if not key:
                if unresolved is not None:
                    unresolved.append(rel)   # 显式登记，不猜标题
                continue
            found.setdefault(key, rel)
    return found


def rank_papers_for_candidate(
    candidate: dict[str, Any],
    papers: list[dict[str, Any]],
    *,
    archived: dict[str, str] | None = None,
    broadened: bool = False,
) -> list[dict[str, Any]]:
    """`broadened=True` 表示这批结果来自"原查询 0 命中 → 退到更宽查询"的兜底路径。

    兜底命中的东西**不得直接判 candidate**（最多 watchlist）：
    上一轮实测 91 条候选里 36% 来自这条路径，且其中只有 24% 带商业信号——
    也就是"查不到"被静默转换成了"查到了高分"。
    """
    ranked: list[dict[str, Any]] = []
    for paper in papers:
        scored = copy.deepcopy(paper)
        scored.update(score_paper_for_candidate(candidate, paper))
        scored["broadened_query"] = bool(broadened)
        hit = (archived or {}).get(_normalize_arxiv_id(str(paper.get("arxiv_id") or "")))
        scored["already_archived"] = bool(hit)
        if hit:
            scored["archived_in"] = hit
            # 不静默丢弃：改成独立取值，让审计能看到"为什么这条没进候选"
            scored["recommendation"] = "already_archived"
            scored["score_reasons"] = list(scored.get("score_reasons") or []) + ["already_archived"]
        elif broadened and scored.get("recommendation") == "candidate" and not scored.get("fit_passed", True):
            # 放宽本身不再是降级理由：加了「上下文 AND 分类」后原查询更容易 0 命中，
            # 无条件降级会把真正对口的论文踢出候选（第四轮实测就是这么丢的）。
            # 去留由质量门（商业下限 + 锚点）决定，放宽只留痕供审计。
            scored["recommendation"] = "watchlist"
            scored["downgraded_from"] = "candidate"
            scored["score_reasons"] = list(scored.get("score_reasons") or []) + ["broadened_and_failed_fit"]
        ranked.append(scored)
    ranked.sort(
        key=lambda item: (0 if item.get("already_archived") else 1,
                          int(item["search_score"]),
                          str(item.get("published") or "")),
        reverse=True,
    )
    return ranked


def _by_node(results: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for item in results:
        nid = item.get("biz_node")
        if nid:
            groups.setdefault(str(nid), []).append(item)
    return groups


def build_search_run(
    queue: dict[str, Any],
    *,
    fetcher: Callable[[str, int], list[dict[str, Any]]] | None = None,
    limit: int | None = None,
    max_results_per_candidate: int = 5,
    sleep_seconds: float = 3.0,
    project_root: Path | None = None,
    archived: dict[str, str] | None = None,
    sort_by: str = "submittedDate",
) -> dict[str, Any]:
    """`archived=None` 时按 `project_root`（缺省按调用栈推断）扫一次 `papers/` 做已存档去重。

    显式传 `archived={}` 表示"不做去重"，用于测试或跨库比对场景。
    """
    archived_unresolved: list[str] = []
    if archived is None:
        root = Path(project_root) if project_root else project_root_from(Path(__file__))
        archived = archived_arxiv_ids(root, unresolved=archived_unresolved)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    pending = [item for item in queue.get("candidates", []) if item.get("decision") == "pending"]
    if limit is not None:
        pending = pending[:limit]
    fetch = fetcher or (lambda query, max_results: fetch_arxiv_results(
        query, max_results=max_results, sort_by=sort_by))

    results: list[dict[str, Any]] = []
    for index, candidate in enumerate(pending):
        query = build_arxiv_query(candidate)
        attempted_queries = [query]
        broadened = False
        primary_hits: int | None = None
        try:
            papers = fetch(query, max_results_per_candidate)
            primary_hits = len(papers)
            if not papers:
                broad_query = build_arxiv_query(candidate, max_terms=2)
                if broad_query != query:
                    if sleep_seconds > 0:
                        time.sleep(sleep_seconds)
                    attempted_queries.append(broad_query)
                    papers = fetch(broad_query, max_results_per_candidate)
                    broadened = True
            ranked = rank_papers_for_candidate(candidate, papers, archived=archived, broadened=broadened)
            error = None
        except Exception as exc:  # pragma: no cover - network boundary
            ranked = []
            primary_hits = None
            error = f"{type(exc).__name__}: {exc}"
        results.append(
            {
                "topic_id": candidate["topic_id"],
                "domain": candidate.get("domain"),
                "gap_type": candidate.get("gap_type"),
                "keywords": candidate.get("keywords"),
                "search_query": query,
                "attempted_queries": attempted_queries,
                "primary_query_hits": primary_hits,
                "broadened_query": broadened,
                "biz_node": candidate.get("biz_node"),
                "query_context": candidate.get("query_context") or None,
                "error": error,
                "papers": ranked,
            }
        )
        if sleep_seconds > 0 and index < len(pending) - 1:
            time.sleep(sleep_seconds)

    return {
        "run_id": run_id,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "generator": "paper2skills_common.paper_search",
        "source": "arxiv",
        "summary": {
            "searched_candidates": len(results),
            "papers_found": sum(len(item["papers"]) for item in results),
            "candidate_papers": sum(
                1 for item in results for paper in item["papers"] if paper["recommendation"] == "candidate"
            ),
            "already_archived_papers": sum(
                1 for item in results for paper in item["papers"] if paper.get("already_archived")
            ),
            "archived_index_size": len(archived),
            "archived_unresolved_dirs": len(archived_unresolved),
            "broadened_queries": sum(1 for item in results if item["broadened_query"]),
            "downgraded_by_broadening": sum(
                1 for item in results for paper in item["papers"] if paper.get("downgraded_from")
            ),
            "fit_floor_capped": sum(
                1 for item in results for paper in item["papers"] if paper.get("fit_floor_applied")
            ),
            # 薄 = 该节点的**全部**查询原样都 0 命中。
            # 之前写成"任一条 0 命中就算薄"，于是产出了候选的节点也被标成没文献——
            # 一个会误导决策的信号（实测 5 个节点被误标，它们其实都有候选）。
            "thin_biz_nodes": sorted(nid for nid, items in _by_node(results).items()
                                     if items and all(not (i.get("primary_query_hits")) for i in items)),
            "nodes_with_zero_primary_query_partial": sorted(
                {nid for nid, items in _by_node(results).items()
                 if any(not i.get("primary_query_hits") for i in items)}
                - {nid for nid, items in _by_node(results).items()
                   if items and all(not i.get("primary_query_hits") for i in items)}),
            "archived_unresolved_list": sorted(archived_unresolved),
            "errors": sum(1 for item in results if item["error"]),
        },
        "results": results,
    }


def enrich_queue_with_search(queue: dict[str, Any], run: dict[str, Any]) -> dict[str, Any]:
    enriched = copy.deepcopy(queue)
    by_topic = {item["topic_id"]: item for item in run.get("results", [])}
    for candidate in enriched.get("candidates", []):
        result = by_topic.get(candidate.get("topic_id"))
        if result is None:
            continue
        existing_search = candidate.get("paper_search") if isinstance(candidate.get("paper_search"), dict) else None
        if result.get("error") and not result.get("papers") and existing_search and existing_search.get("top_papers"):
            preserved = copy.deepcopy(existing_search)
            preserved["last_successful_run_id"] = preserved.get("last_successful_run_id") or preserved.get("last_run_id")
            preserved["last_error_run_id"] = run["run_id"]
            preserved["last_error"] = result.get("error")
            preserved["last_error_attempted_queries"] = result.get("attempted_queries")
            candidate["paper_search"] = preserved
            continue
        candidate["paper_search"] = {
            "last_run_id": run["run_id"],
            "source": run.get("source", "arxiv"),
            "search_query": result.get("search_query"),
            "attempted_queries": result.get("attempted_queries"),
            "error": result.get("error"),
            "top_papers": [
                {
                    "arxiv_id": paper.get("arxiv_id"),
                    "title": paper.get("title"),
                    "url": paper.get("url"),
                    "published": paper.get("published"),
                    "search_score": paper.get("search_score"),
                    "recommendation": paper.get("recommendation"),
                    "score_reasons": paper.get("score_reasons"),
                }
                for paper in result.get("papers", [])[:5]
            ],
        }
    return enriched


def load_candidate_queue(root: str | Path | None = None, queue_path: Path | None = None) -> dict[str, Any]:
    project_root = project_root_from(Path(root) if root is not None else None)
    path = queue_path or (project_root / DEFAULT_QUEUE_PATH)
    return json.loads(path.read_text(encoding="utf-8"))


def write_json_document(document: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, ensure_ascii=False, indent=2), encoding="utf-8")


def write_search_run(root: str | Path | None, run: dict[str, Any], output_dir: Path | None = None) -> Path:
    project_root = project_root_from(Path(root) if root is not None else None)
    directory = output_dir or (project_root / DEFAULT_SEARCH_RUN_DIR)
    output = directory / f"{run['run_id']}.json"
    write_json_document(run, output)
    return output
