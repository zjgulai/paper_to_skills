#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
arXiv 近三个月候选论文收割器（paper2skills 项目专用）

用法:
    python3 arxiv_harvest.py [--days 90] [--max-per-query 60] [--sleep 3.0]

输出:
    data/arxiv_candidates.json   全量候选（含摘要、分类、日期、链接）
    data/arxiv_candidates.csv    精简清单（便于人工/表格筛选）

设计要点:
- 按 paper2skills 的 16 个业务领域 × 关键词分组构造查询
- 用 arXiv 官方 API 的 submittedDate 区间过滤（而不是只取最新 N 条再本地过滤）
- 请求间强制 sleep，避免 429
- 结果按 arxiv id 去重，并记录命中的查询组
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
import urllib.parse
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests

API = "https://export.arxiv.org/api/query"
NS = {
    "atom": "http://www.w3.org/2005/Atom",
    "arxiv": "http://arxiv.org/schemas/atom",
}
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

# ⚠️ 域名的**唯一事实源**是 `domains.py`。本文件此前自写一套旧名
# （`07-VOC舆情` / `09-DataAgent` / `15-营销投放`），而 `candidate_filter.py` 只认新名
# ⇒ 标签对不上 ⇒ 那 104 篇被 `if not domains: keep` **整篇放行**、负向词一条都没生效。
# 现在**产出端直接产规范名**；`domains.ALIASES` 只留给盘上的历史产物当迁移垫片。
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
import domains as _domains  # noqa: E402

# 业务领域 -> 关键词组（每组一条查询，组内 AND，组间 OR 由 arXiv 语法决定）
QUERY_GROUPS: dict[str, list[str]] = {
    "01-因果推断": [
        'abs:"uplift modeling" OR abs:"heterogeneous treatment effect"',
        'abs:"causal inference" AND abs:"e-commerce"',
        'abs:"causal" AND abs:"marketing" AND abs:"incrementality"',
        'abs:"difference-in-differences"',
        'abs:"instrumental variables"',
        'abs:"synthetic control" OR abs:"mediation analysis"',
        'abs:"causal discovery"',
    ],
    "02-A_B实验": [
        'abs:"A/B testing" OR abs:"online controlled experiment"',
        'abs:"multi-armed bandit" AND abs:"recommendation"',
        'abs:"sequential testing" OR abs:"experiment assignment"',
        'abs:"variance reduction"',
        'abs:"experiment design" OR abs:"CUPED" OR abs:"switchback experiment"',
    ],
    "03-时间序列": [
        'abs:"demand forecasting" AND (cat:cs.LG OR cat:stat.ML)',
        'abs:"time series" AND abs:"foundation model"',
        'abs:"intermittent demand" OR abs:"hierarchical forecasting"',
    ],
    "04-供应链": [
        'abs:"inventory management" AND (abs:"reinforcement learning" OR abs:"deep learning")',
        'abs:"supply chain" AND abs:"large language model"',
        'abs:"replenishment" OR abs:"newsvendor"',
        'abs:"inventory optimization" OR abs:"order fulfillment"',
        'abs:"safety stock" OR abs:"last-mile delivery"',
        'abs:"warehouse allocation" OR abs:"supply chain resilience"',
    ],
    "05-推荐系统": [
        'abs:"recommender system" AND abs:"large language model"',
        'abs:"sequential recommendation" OR abs:"generative recommendation"',
        'abs:"cold-start" AND abs:"recommendation"',
        'abs:"session-based recommendation" OR abs:"catalog enrichment"',
    ],
    "06-增长模型": [
        'abs:"churn prediction" OR abs:"customer lifetime value"',
        'abs:"user growth" OR abs:"retention" AND abs:"uplift"',
        'abs:"conversion rate prediction" AND abs:"e-commerce"',
        'abs:"survival analysis" AND (abs:"customer" OR abs:"churn" OR abs:"retention" OR abs:"subscription")',
        'abs:"RFM" OR abs:"LTV"',
        'abs:"repurchase" OR abs:"user lifecycle" OR abs:"early warning system"',
    ],
    "07-NLP-VOC": [
        'abs:"aspect-based sentiment" OR abs:"opinion mining"',
        'abs:"customer review" AND (abs:"LLM" OR abs:"large language model")',
        'abs:"review summarization" OR abs:"user feedback" AND abs:"mining"',
        'abs:"intent classification" AND (abs:"customer" OR abs:"e-commerce" OR abs:"conversational" OR abs:"dialogue")',
        'abs:"aspect extraction" OR abs:"LLM-as-annotator"',
        'abs:"voice of customer"',
    ],
    "08-知识图谱": [
        'abs:"knowledge graph" AND abs:"retrieval augmented"',
        'abs:"graph neural network" AND abs:"e-commerce"',
        'abs:"entity alignment" OR abs:"knowledge graph completion"',
        'abs:"heterogeneous graph" AND (abs:"recommendation" OR abs:"e-commerce" OR abs:"user")',
        'abs:"hyperbolic embedding"',
        'abs:"entity linking"',
    ],
    "09-DataAgent-LLM": [
        'abs:"data analysis agent" OR abs:"text-to-SQL"',
        'abs:"autonomous data science" OR abs:"insight generation"',
        'abs:"table" AND abs:"agent" AND abs:"reasoning"',
        'abs:"dashboard generation"',
    ],
    "10-MAS": [
        'abs:"multi-agent" AND abs:"LLM" AND abs:"coordination"',
        'abs:"agent" AND abs:"simulation" AND abs:"consumer"',
        'abs:"multi-agent reinforcement learning" AND abs:"pricing"',
        'abs:"role assignment" OR abs:"agent handoff"',
    ],
    "11-AI人文": [
        'abs:"continual learning" AND abs:"LoRA"',
        'abs:"cross-modal" AND abs:"transfer" AND abs:"humanities"',
        'abs:"prompt tuning" OR abs:"knowledge editing"',
    ],
    "12-ML基础": [
        'abs:"feature engineering" AND abs:"tabular"',
        'abs:"tabular foundation model" OR abs:"tabular deep learning"',
    ],
    "13-广告分析": [
        'abs:"advertising" AND (abs:"auction" OR abs:"bidding")',
        'abs:"attribution" AND abs:"marketing"',
        'abs:"budget allocation" AND abs:"ROI"',
        'abs:"marketing mix model" OR abs:"geo experiment"',
    ],
    "14-用户分析": [
        'abs:"funnel" AND abs:"conversion"',
        'abs:"cohort" OR abs:"survival analysis" AND abs:"user"',
        'abs:"user segmentation" OR abs:"behavioral analytics" OR abs:"session analysis" OR abs:"path analysis"',
    ],
    "15-营销投放分析": [
        'abs:"marketing mix model" OR abs:"media mix"',
        'abs:"promotion" AND abs:"causal" AND abs:"retail"',
        'abs:"DML" OR abs:"double machine learning"',
        'abs:"causal machine learning" OR abs:"promotion effectiveness"',
    ],
    "16-智能体工程": [
        'abs:"agent skills" OR abs:"skill library" AND abs:"LLM"',
        'abs:"context engineering" OR abs:"context compression" AND abs:"agent"',
        'abs:"model context protocol" OR abs:"agent2agent" OR abs:"tool use" AND abs:"benchmark"',
        'abs:"agent memory" AND abs:"long-term"',
        'abs:"agent observability"',
        'abs:"agent safety"',
    ],
    # 跨域高价值：电商/跨境/母婴
    "00-电商Agent": [
        'abs:"e-commerce" AND abs:"agent"',
        'abs:"shopping" AND abs:"LLM" AND abs:"agent"',
        'abs:"cross-border" AND abs:"commerce"',
        'abs:"product selection" OR abs:"assortment optimization"',
        'abs:"agentic commerce"',
        'abs:"catalog enrichment" OR abs:"product information"',
    ],
}

# ---------------------------------------------------------------------------
# PHASE6 P4（2026-09-14）补的查询 —— **表头讲「为什么这样写」，不是「写了什么」**
# ---------------------------------------------------------------------------
# P3 报出「§2 的 180 个正向词只有 74 个进过收割查询」。P4 把那个数拆开，发现
# **74 本身两处都错**（推导见 `check_keyword_tables.py` 文件头）：
#   · 38 个只是「词包含了某个查询短语」—— 那不是为它写的查询；
#   · 106 个「未覆盖」里有 45 个的词**一直在进池子**（同域别的查询捎进来的）。
# 于是补查询的目标不是那 106 个，而是**盲词**：
#
#   盲词 ＝ 没为它写查询（`asked != strict`）**且**本域池子里零进池（`reached != yes`）
#
# 实测 61 条，其中裸问窗口内有产出的 47 条 ⇒ 本批为它们补 30 条查询。
# 另外 34 条裸问实测 **0 产出**（`abs:"<词>"` 在本窗口一篇都问不到）——
# 那不是「补一条查询」能解决的，逐条登记在 `check_keyword_tables.WORD_DISPOSITION`。
#
# 三条写查询的规矩（都是实测逼出来的，不是风格偏好）：
#
# ① **不把「常见词」与「罕见词」放进同一条 OR**。一条 OR 里常见 disjunct 会把
#    罕见 disjunct 吃干净，而**总数看不出来**：实测
#    `abs:"churn prediction" OR abs:"customer lifetime value"` 本窗口 total=**3**、
#    **无截断**，而 `customer lifetime value` 一篇都没进来。P3 把这条读成
#    「写了查询却零进池」；**真相是它被同组的 OR 吸收掉了**。
#    ⇒ 同组词的裸问产出要**同量级**（取数见 `--probe-yield` 的 `words` 段）。
#
# ② **单查询上限 60 条，且按 `submittedDate` 倒序**。total > 60 的查询被截掉的
#    正是**尾部**（`--probe-yield` 会记成 `truncated`），而罕见短语恰恰住在尾部。
#    宽词宁可拆成两条，也不要一条打满 —— 打满之后「这个词到底进没进来」就再也读不出来。
#
# ③ **裸问 0 产出的词一律不写进查询**。写进去只会让「覆盖率」好看：它在查询串里，
#    却永远捞不到东西 —— 那正是本仓库反复记过的**「写了等于没写」**
#    （`10-MAS` 的约束表就是这一态）。实测 34 条。
#
# ⚠️ 每条查询都必须有**产出证据**（`check_keyword_tables.py --probe-yield`）。
# 加了查询却不重跑 ⇒ 门禁 **exit 2**，不是静默通过：这一条守的正是
# 「查询写了但从没发出去」那类故障（台账 #113：门禁从没跑过它守的脚本）。

# ---------------------------------------------------------------------------
# 产出端守卫：**本文件产出的每一个域标签都必须是规范名**（fail loud）
# ---------------------------------------------------------------------------
# 这条守卫是这次修复的**根因防线**。旧版的失效链是：
#   本文件写旧名 → 过滤器的域名表认不出 → `if not domains: keep` → 静默放行。
# 三环里任何一环单独存在都不致命；致命的是**没有任何一环报错**。
# 守卫放在**产出端**而不是消费端：让错在**写下它的那一刻**就炸，
# 而不是等到过滤阶段变成一个「看起来很正常的账」。
# ⚠️ 加别名「兼容」是**故意不做**的 —— 那等于把漂移合法化，
# 而这条守卫要的正是「不许漂」。
_BAD_LABELS = sorted(d for d in QUERY_GROUPS if d not in set(_domains.CANONICAL))
if _BAD_LABELS:
    raise SystemExit(
        "🔴 arxiv_harvest.QUERY_GROUPS 里出现非规范域名："
        f"{_BAD_LABELS}\n"
        f"   规范名以 `domains.py` 的 CANONICAL 为准（{len(_domains.CANONICAL)} 个）。\n"
        "   改成规范名，或先在 domains.py 里显式登记这个新域 ——\n"
        "   **不许在这里写一个过滤器认不出的名字**：那会让该域的论文被整篇放行。")
_MISSING = sorted(set(_domains.CANONICAL) - set(QUERY_GROUPS))
if _MISSING:
    # 只是提示、不判死：某些域（如 11-AI人文）确实可能没有 arXiv 查询组。
    print(f"⚠️ 以下规范域在 QUERY_GROUPS 里没有查询组：{_MISSING}"
          f"（不判死 —— 但该域的候选只能靠别的域捞回来）", file=sys.stderr)

CATEGORY_FILTER = (
    "cat:cs.LG OR cat:cs.AI OR cat:cs.CL OR cat:cs.IR OR cat:cs.DB OR "
    "cat:cs.MA OR cat:cs.SI OR cat:stat.ML OR cat:stat.AP OR cat:stat.ME OR "
    "cat:math.OC OR cat:econ.EM OR cat:q-fin.GN OR cat:cs.CY"
)


def build_query(group: str, start: str, end: str) -> str:
    return f'({group}) AND ({CATEGORY_FILTER}) AND submittedDate:[{start} TO {end}]'


def fetch(query: str, max_results: int, retries: int = 3) -> str | None:
    params = {
        "search_query": query,
        "start": 0,
        "max_results": max_results,
        "sortBy": "submittedDate",
        "sortOrder": "descending",
    }
    url = f"{API}?{urllib.parse.urlencode(params)}"
    for attempt in range(retries):
        try:
            r = requests.get(url, timeout=60, headers={"User-Agent": "paper2skills-research/1.0"})
            if r.status_code == 200:
                return r.text
            print(f"    HTTP {r.status_code}, retry {attempt + 1}", file=sys.stderr)
        except Exception as exc:  # noqa: BLE001
            print(f"    ERR {exc}, retry {attempt + 1}", file=sys.stderr)
        time.sleep(5 * (attempt + 1))
    return None


def parse(xml: str, group: str) -> list[dict]:
    out: list[dict] = []
    root = ET.fromstring(xml)
    for e in root.findall("atom:entry", NS):
        raw_id = e.findtext("atom:id", default="", namespaces=NS)
        m = re.search(r"abs/([0-9]{4}\.[0-9]{4,5})", raw_id or "")
        if not m:
            continue
        aid = m.group(1)
        title = " ".join((e.findtext("atom:title", default="", namespaces=NS) or "").split())
        summary = " ".join((e.findtext("atom:summary", default="", namespaces=NS) or "").split())
        published = e.findtext("atom:published", default="", namespaces=NS) or ""
        updated = e.findtext("atom:updated", default="", namespaces=NS) or ""
        authors = [
            a.findtext("atom:name", default="", namespaces=NS)
            for a in e.findall("atom:author", NS)
        ]
        cats = [c.attrib.get("term", "") for c in e.findall("atom:category", NS)]
        primary = e.find("arxiv:primary_category", NS)
        comment = e.findtext("arxiv:comment", default="", namespaces=NS) or ""
        jref = e.findtext("arxiv:journal_ref", default="", namespaces=NS) or ""
        out.append(
            {
                "arxiv_id": aid,
                "title": title,
                "abstract": summary,
                "published": published,
                "updated": updated,
                "authors": authors[:6],
                "n_authors": len(authors),
                "categories": cats,
                "primary_category": primary.attrib.get("term", "") if primary is not None else "",
                "comment": " ".join(comment.split()),
                "journal_ref": " ".join(jref.split()),
                "url": f"https://arxiv.org/abs/{aid}",
                "pdf": f"https://arxiv.org/pdf/{aid}",
                "query_groups": [group],
            }
        )
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=90)
    ap.add_argument("--max-per-query", type=int, default=60)
    ap.add_argument("--sleep", type=float, default=3.0)
    ap.add_argument("--out", default="arxiv_candidates")
    args = ap.parse_args()

    now = datetime.now(timezone.utc)
    start_dt = now - timedelta(days=args.days)
    start = start_dt.strftime("%Y%m%d%H%M")
    end = now.strftime("%Y%m%d%H%M")
    print(f"窗口: {start} -> {end}  (近 {args.days} 天)")

    store: dict[str, dict] = {}
    total_queries = sum(len(v) for v in QUERY_GROUPS.values())
    n = 0
    for domain, groups in QUERY_GROUPS.items():
        for g in groups:
            n += 1
            q = build_query(g, start, end)
            print(f"[{n}/{total_queries}] {domain}: {g[:70]}")
            xml = fetch(q, args.max_per_query)
            if not xml:
                print("    -> 失败", file=sys.stderr)
                continue
            items = parse(xml, domain)
            new = 0
            for it in items:
                aid = it["arxiv_id"]
                if aid in store:
                    if domain not in store[aid]["query_groups"]:
                        store[aid]["query_groups"].append(domain)
                else:
                    store[aid] = it
                    new += 1
            print(f"    -> {len(items)} 条，新增 {new}，累计 {len(store)}")
            time.sleep(args.sleep)

    items = sorted(store.values(), key=lambda x: x["published"], reverse=True)
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / f"{args.out}.json").write_text(
        json.dumps(
            {
                "generated_at": now.isoformat(),
                "window": {"start": start_dt.date().isoformat(), "end": now.date().isoformat()},
                "count": len(items),
                "items": items,
            },
            ensure_ascii=False,
            indent=1,
        ),
        encoding="utf-8",
    )
    with (DATA / f"{args.out}.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["arxiv_id", "published", "primary_category", "domains", "title", "journal_ref", "url"])
        for it in items:
            w.writerow(
                [
                    it["arxiv_id"],
                    it["published"][:10],
                    it["primary_category"],
                    "|".join(it["query_groups"]),
                    it["title"],
                    it["journal_ref"],
                    it["url"],
                ]
            )
    print(f"\n完成: {len(items)} 篇候选 -> data/{args.out}.json / .csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
