#!/usr/bin/env python3
"""P2 阶段 2 一致性审查（只读）：同一方法族的卡片，主节点分布是否只由「交付物」决定。

    python3 paper2skills-skills/playbook-generator/scripts/audit_family_consistency.py

用途：金标准每个方法域只有 1 条，抓不到「同族不同判」。本脚本按方法族关键词聚合，
把少数派列出来供人工复核——**不自动改判**，因为少数派往往正是交付物不同的那一张
（例如 attribution 族里服务供应链成本归因的应归 TP-06，而不是跟着多数派挂 AD-07）。
"""
import collections
import os
import re
import sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
CFG = os.path.join(HERE, "config")

FAMILIES = {
    "MMM": r"MMM|Mix-Modeling",
    "归因 attribution": r"Attribution|MTA",
    "uplift/增量": r"Uplift|CATE|Increments?ality|Incremental",
    "LTV": r"LTV",
    "流失/留存": r"Churn|Retention|Survival",
    "RFM/persona/受众": r"RFM|Persona|Lookalike|Audience|Segmentation",
    "不确定性/置信度": r"Conformal|Uncertainty|Calibrat|Confidence",
    "出价/预算": r"Bidding|Bid-|Budget",
    "促销/清货": r"Promotion|Markdown|Clearance|Discount",
    "本体/主数据": r"Ontology|Schema|Master-Data|Golden-Record|Entity-Resolution|Reconciliation",
    "检索/RAG": r"RAG|Retrieval|Embedding|Chunking",
    "安全/权限": r"Guardrail|Privilege|Poison|Injection|Sandbox|RBAC|Red-Team|Defense|Audit-Trail",
    "记忆/上下文": r"Memory|Context|Token-|KV-Cache",
    "库存/补货": r"Inventory|Replenish|Safety-Stock|Lot-Sizing",
    "合规/准入": r"Compliance|Regulatory|EPR|Tariff|Customs|Readiness|HTS",
}
MIN_N = 4


def main():
    d = yaml.safe_load(open(os.path.join(CFG, "skill_biz_map.yaml"), encoding="utf-8"))["skills"]
    print(f"已裁决 {len(d)} 条 · 方法族主节点分布（少数派需人工复核，不自动改判）\n")
    print(f"{'方法族':<18}{'n':>4}  分布")
    flagged = 0
    for fam, pat in FAMILIES.items():
        rx = re.compile(pat, re.I)
        ids = [k for k in d if rx.search(k)]
        if len(ids) < MIN_N:
            continue
        c = collections.Counter(d[k].get("biz_primary") or d[k]["lane"] for k in ids)
        top, topn = c.most_common(1)[0]
        share = topn / len(ids)
        print(f"{fam:<18}{len(ids):>4}  " + " ".join(f"{k}:{v}" for k, v in c.most_common(5)))
        if share < 0.5:
            minor = [(k, v) for k, v in c.most_common() if k != top]
            print(f"{'':<18}{'':>4}  ⚠ 无主导节点（top 仅 {share:.0%}）：{minor}")
            flagged += 1
    print(f"\n无主导节点的方法族：{flagged} 个（逐族确认「交付物不同」还是「判错」）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
