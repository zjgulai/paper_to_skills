#!/usr/bin/env python3
"""把 P4 配额表转成一轮可执行的候选队列（`build_search_run` 可直接吃）。

    python3 paper2skills-skills/paper-选题/scripts/build_quota_queue.py \
      --quota artifacts/p4-quota-2026-10-01.json \
      --nodes CO-01,CO-08,CO-10,SP-02,SP-03,TP-07 \
      --out artifacts/p4-round-1/candidate-queue.json

为什么需要它：配额表说"哪个节点缺几篇"，`paper_search` 说"给一个候选跑一条查询"，
中间没有转换器就会退回手工挑词（§6.2 那张手工表就是这么来的，也已证明会算错）。

两个刻意的口径：
1. **检索词只从 `关键词库.md` 的节点包读**，不在这里另存一份词表——否则会有第二个真值源。
2. `domain` 留空、方法域放 `target_domain`。`_candidate_tokens()` 把 `domain` 的分词排在
   `keywords` **前面**，填了就会让 "supply chain" 这类域词挤掉真正的检索词，查询就跑偏了。
   落盘用的方法域在萃取阶段再由 `infer_candidate_domain()` 决定。

退出码：0 正常；1 配额表含 HR-5 范围外节点；2 输入缺失。
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

BASE_DIR = Path(os.environ.get("PAPER2SKILLS_ROOT") or Path(__file__).resolve().parents[3])
sys.path.insert(0, str(BASE_DIR))

KEYWORD_FILE = BASE_DIR / "paper2skills-vault" / "07-资源库" / "关键词库.md"
OUT_OF_SCOPE = "retrieval_out_of_scope"


def parse_gap_packs(path: Path) -> dict[str, dict[str, Any]]:
    """读 `### 缺口 XX-NN …` 块：检索词 + 可选的「上下文」业务域 OR 组。

    块从 `### 缺口 XX-NN` 起，到下一个任意级别的 `#` 标题止。
    「节点交付/配额」两行是元数据，不进检索词。
    """
    text = path.read_text(encoding="utf-8")
    packs: dict[str, dict[str, Any]] = {}
    current: str | None = None
    for line in text.splitlines():
        if line.startswith("#"):
            m = re.match(r"^### 缺口 ([A-Z]{2}-\d{2})\b", line)
            current = m.group(1) if m else None
            if current:
                packs.setdefault(current, {"terms": [], "context": None, "cats": [], "source": None})
            continue
        if not current:
            continue
        body = line[2:].strip() if line.startswith("- ") else ""
        if not body:
            continue
        if body.startswith("节点交付") or body.startswith("配额"):
            continue
        if body.startswith("上下文"):
            packs[current]["context"] = body.split("：", 1)[1].strip() if "：" in body else None
            continue
        if body.startswith("分类"):
            raw = body.split("：", 1)[1] if "：" in body else ""
            packs[current]["cats"] = [x.strip() for x in re.split(r"[,，]", raw) if x.strip()]
            continue
        if body.startswith("信息源"):
            packs[current]["source"] = body.split("：", 1)[1].strip() if "：" in body else None
            continue
        packs[current]["terms"].append(body)
    return {k: v for k, v in packs.items() if v["terms"]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quota", type=Path, default=None, help="缺省取 artifacts/p4-quota-*.json 最新一份")
    ap.add_argument("--nodes", default="", help="逗号分隔的节点白名单；缺省=全部 P0 硬缺口")
    ap.add_argument("--tiers", default="P0 硬缺口", help="缺省只取 P0；可写 'P0 硬缺口,P1 薄'")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-per-node", type=int, default=0, help=">0 时覆盖配额表建议篇数（调试用）")
    args = ap.parse_args()

    quota_path = args.quota
    if quota_path is None:
        cands = sorted((BASE_DIR / "artifacts").glob("p4-quota-*.json"))
        if not cands:
            print("  ✗ 找不到 artifacts/p4-quota-*.json，先跑 p4_quota.py", file=sys.stderr)
            return 2
        quota_path = cands[-1]
    if not KEYWORD_FILE.exists():
        print(f"  ✗ 找不到关键词库 {KEYWORD_FILE}", file=sys.stderr)
        return 2

    quota = json.loads(quota_path.read_text(encoding="utf-8"))
    packs = parse_gap_packs(KEYWORD_FILE)
    want_nodes = {x.strip() for x in args.nodes.split(",") if x.strip()}
    tiers = {x.strip() for x in args.tiers.split(",") if x.strip()}
    excluded = set(quota.get("excluded_out_of_scope") or [])

    plan = [p for p in quota.get("quota_plan") or []
            if (want_nodes and p["node"] in want_nodes) or (not want_nodes and p.get("tier") in tiers)]
    if not plan:
        print("  ✗ 配额表里没有匹配的节点（检查 --nodes/--tiers）", file=sys.stderr)
        return 2

    leak = sorted({p["node"] for p in plan} & excluded)
    if leak:
        print(f"  ✗ HR-5 违规：范围外节点出现在检索队列 {leak}", file=sys.stderr)
        return 1

    candidates, missing_pack, routed = [], [], []
    for p in plan:
        nid = p["node"]
        pack = packs.get(nid) or {}
        terms = pack.get("terms") or []
        if not terms:
            missing_pack.append(nid)
            continue
        src = str(pack.get("source") or "")
        if src.startswith("非 arXiv"):
            # 第三方向：arXiv 上没有对口文献的节点**不再消耗 arXiv 配额**，
            # 路由到别的信息源（人工抽查 10 条里这两个节点 0 条相关）。
            routed.append({"node": nid, "source": src, "papers": p["proposed_papers"]})
            continue
        n = args.max_per_node or int(p["proposed_papers"])
        for i, term in enumerate(terms[:n], 1):
            candidates.append({
                "topic_id": f"P4-{nid}-{i:02d}",
                "source": "p4_quota",
                "quota_ref": str(quota_path.relative_to(BASE_DIR)),
                "biz_node": nid,
                "biz_node_name": p["name"],
                "node_deliver": p["deliver"],
                "tier": p["tier"],
                "consolidate_first": bool(p.get("consolidate_first")),
                "domain": "",            # 见模块 docstring 第 2 条
                "target_domain": None,   # 萃取阶段由 infer_candidate_domain() 决定
                "gap_type": "missing_node",
                "gap_ref": {"node": nid, "name": p["name"], "effective_primary": p["effective_primary"],
                            "secondary": p.get("secondary"), "proposed_papers": p["proposed_papers"]},
                "topic": f"{nid} {p['name']} — {term}",
                "keywords": term,
                "query_context": pack.get("context"),
                "query_categories": pack.get("cats") or [],
                "decision": "pending",
                "reason": f"配额表 {nid} 建议 {p['proposed_papers']} 篇（档位 {p['tier']}，"
                          f"现有有效主归属 {p['effective_primary']} 条）",
            })

    doc = {
        "_README": ("P4 配额驱动的一轮候选队列。由 build_quota_queue.py 从 "
                    f"{quota_path.name} + 关键词库.md 生成；decision=pending 的条目会被 "
                    "search_pending_candidates.py 送去 arXiv。"),
        "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "summary": {
            "nodes": sorted({c["biz_node"] for c in candidates}),
            "candidates": len(candidates),
            "quota_total": sum(int(p["proposed_papers"]) for p in plan),
            "nodes_without_keyword_pack": missing_pack,
            "routed_off_arxiv": routed,
            "hr5_excluded": sorted(excluded),
        },
        "candidates": candidates,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"  ✓ {args.out}")
    print(f"    节点 {len(doc['summary']['nodes'])} 个 / 候选 {len(candidates)} 条 "
          f"（配额合计 {doc['summary']['quota_total']}）")
    print(f"    节点范围：{'、'.join(doc['summary']['nodes'])}")
    if missing_pack:
        print(f"    ⚠ 这些节点在配额表里但关键词库没有包，本轮跳过：{'、'.join(missing_pack)}")
    for r in routed:
        print(f"    ↪ {r['node']} 已按关键词库的路由离开 arXiv（{r['papers']} 篇 → {r['source']}）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
