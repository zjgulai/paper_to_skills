#!/usr/bin/env python3
"""P2 阶段 1：59 业务节点的规则高召回预筛 + 金标准回归门。

定位：这是 **预筛**，不是裁定。它只负责把 1374 张卡片缩小到"每条 ≤5 个候选节点"，
      供后续 LLM 逐条裁决（阶段 2）与人工抽检（阶段 3）。预筛本身不产生最终标签。

    python3 paper2skills-skills/playbook-generator/scripts/prefilter_biz_nodes.py
    python3 ... --min-recall5 0.75        # 收紧金标准门槛
    python3 ... --out-dir artifacts/p2-prefilter-2026-10-01

退出码
    0 = 金标准 recall@5 达标
    1 = 未达标（预筛器不可用于阶段 2）
    2 = 输入资产缺失或解析失败
"""
import argparse
import json
import math
import os
import re
import sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
CFG = os.path.join(HERE, "config")
VAULT = os.path.join(ROOT, "paper2skills-vault")
DATE = "2026-10-01"

sys.path.insert(0, HERE)
import card_integrity

sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
import card_integrity


def load_yaml(name):
    path = os.path.join(CFG, name)
    if not os.path.exists(path):
        print(f"  ✗ 缺少输入资产：{path}", file=sys.stderr)
        sys.exit(2)
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def read_ps_override():
    path = os.path.join(CFG, "skill_ps_override.yaml")
    out = {}
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            m = re.match(r"^(Skill-[^:]+):\s*(.+)$", line.strip())
            if m:
                out[m.group(1)] = m.group(2)
    return out


def section(text, head):
    m = re.search(r"^##\s*" + head + r"[\s\S]*?(?=\n##\s|\Z)", text, re.M)
    return m.group(0) if m else ""


def card_text(sid, path, ps):
    """卡片可匹配文本：文件名 + ps_override 业务句；缺 ps 时回落 ① 首行与 ② 片段。"""
    parts = [sid.replace("Skill-", "").replace("-", " ")]
    if sid in ps:
        parts.append(ps[sid])
    else:
        try:
            raw = open(path, encoding="utf-8", errors="replace").read()
        except OSError:
            raw = ""
        m = re.search(r"^##\s*①[\s\S]*?(?=\n##\s|\Z)", raw, re.M)
        head_lines = [l.strip() for l in (m.group(0).splitlines() if m else []) if l.strip()]
        parts.append(" ".join(head_lines[:6]))
        s2 = section(raw, "②")
        parts.append(re.sub(r"[#*`>-]", " ", s2[:700]))
    return " ".join(parts)


def tokens(text):
    """中英混合切词：中文取 2-4 字 n-gram，ASCII 取 ≥3 字母词。"""
    low = text.lower()
    out = set()
    for w in re.findall(r"[a-z][a-z0-9\-]{2,}", low):
        out.add(w)
    zh = re.findall(r"[一-鿿]+", low)
    for run in zh:
        for n in (2, 3, 4):
            for i in range(len(run) - n + 1):
                out.add(run[i:i + n])
    return out


def build_lex_terms(lex):
    """节点 → 词项集合。中文词按子串命中，英文词按词边界命中，避免 'ab test' 命中 'lab test'。"""
    zh, en = {}, {}
    for node, terms in lex.items():
        z, e = [], []
        for t in terms:
            if re.search(r"[一-鿿]", t):
                z.append(t)
            else:
                e.append(t.lower())
        zh[node], en[node] = sorted(set(z)), sorted(set(e))
    return zh, en


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "artifacts", f"p2-prefilter-{DATE}"))
    ap.add_argument("--min-recall1", type=float, default=0.50)
    ap.add_argument("--min-recall5", type=float, default=0.70)
    ap.add_argument("--top-k", type=int, default=5)
    args = ap.parse_args()

    catalog = load_yaml("biz_nodes_catalog.yaml")["nodes"]
    lex_doc = load_yaml("biz_node_lexicon.yaml")["lexicon"]
    gold = load_yaml("taxonomy_gold_labels.yaml")
    ps = read_ps_override()

    nodes = sorted(catalog, key=lambda x: x["id"])
    node_ids = [n["id"] for n in nodes]
    name_of = {n["id"]: n["name"] for n in nodes}
    if set(lex_doc) != set(node_ids):
        print(f"  ✗ 词表与节点目录不一致：{set(lex_doc) ^ set(node_ids)}", file=sys.stderr)
        sys.exit(2)

    zh, en = build_lex_terms(lex_doc)

    # idf：一个词项在越少个节点出现，区分度越高
    df = {}
    for nid in node_ids:
        for t in set(zh[nid]) | set(en[nid]):
            df[t] = df.get(t, 0) + 1
    N = len(node_ids)
    def w(t):
        return math.log(N / df.get(t, 1)) if df.get(t, 1) else 0.0

    node_tot = {nid: (sum(w(t) for t in zh[nid]) + sum(w(t) for t in en[nid])) or 1.0 for nid in node_ids}

    # 卡片清单用构建器同一入口，保证与非递归扫描口径一致
    from paper2skills_common.assets import iter_skill_files
    files = sorted(str(p) for p in iter_skill_files(ROOT))
    cards = [(os.path.basename(p)[:-3], p) for p in files]

    results = {}
    stat_assigned = stat_none = 0
    for sid, path in cards:
        text = card_text(sid, path, ps)
        low = text.lower()
        tset = tokens(text)
        scored = []
        for nid in node_ids:
            hit = 0.0
            matched = []
            for t in zh[nid]:
                if t in low:
                    hit += w(t)
                    matched.append(t)
            for t in en[nid]:
                if re.search(r"(?<![0-9a-z])" + re.escape(t) + r"(?![0-9a-z])", low):
                    hit += w(t)
                    matched.append(t)
            if hit > 0:
                scored.append((hit, hit / node_tot[nid], sorted(set(matched)), nid))
        scored.sort(key=lambda x: (-x[0], -x[1], x[3]))
        top = scored[:args.top_k]
        if not top or top[0][0] < 1.0:
            stat_none += 1
            results[sid] = {"candidates": [], "none": True}
        else:
            stat_assigned += 1
            results[sid] = {"none": False, "candidates": [
                {"node": nid, "score": round(h, 3), "coverage": round(c, 3), "terms": matched[:8]}
                for h, c, matched, nid in top]}

    # ---- 金标准回归 ----
    def rank_of(sid):
        return [c["node"] for c in results.get(sid, {}).get("candidates", [])]

    tot_l, hit1, hit5, miss = 0, 0, 0, []
    for sid, rec in sorted((gold.get("labels") or {}).items()):
        want = rec.get("expected_biz_primary")
        if want is None:
            continue  # cvs / cross_cutting 车道本来就不该有业务主节点
        tot_l += 1
        r = rank_of(sid)
        if r and r[0] == want:
            hit1 += 1
        if want in r[:5]:
            hit5 += 1
        else:
            miss.append((sid, want, r[:3]))

    c_tot = c_ok = 0
    for sid, rec in sorted((gold.get("contested") or {}).items()):
        want = rec.get("expected_biz_primary")
        c_tot += 1
        if want in rank_of(sid)[:5]:
            c_ok += 1
        else:
            miss.append((sid, want, rank_of(sid)[:3]))

    r1 = hit1 / tot_l if tot_l else 0.0
    r5 = hit5 / tot_l if tot_l else 0.0
    out = {
        "artifact": "p2-prefilter", "date": DATE,
        "method": "59 节点中英词表 × (文件名 + ps_override 业务句；缺 ps 时回落 ① 首行 + ② 片段)，"
                  "词项按 idf 加权，同分按覆盖度再按节点 id 稳定排序（跨进程可复现）",
        "inputs": {"catalog": "config/biz_nodes_catalog.yaml", "lexicon": "config/biz_node_lexicon.yaml",
                   "gold": "config/taxonomy_gold_labels.yaml", "ps_override": "config/skill_ps_override.yaml"},
        "cards": len(cards), "ps_override_hits": len(ps),
        "assigned": stat_assigned, "none": stat_none,
        "none_rate": round(stat_none / len(cards), 3) if cards else 0,
        "gold": {"labeled_business_cases": tot_l, "recall@1": round(r1, 3), "recall@5": round(r5, 3),
                 "contested_in_top5": f"{c_ok}/{c_tot}",
                 "misses": [{"skill": s, "expected": e, "top3": t} for s, e, t in miss]},
        "per_card": results,
    }
    os.makedirs(args.out_dir, exist_ok=True)
    p = os.path.join(args.out_dir, "prefilter.json")
    with open(p, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1, sort_keys=True)

    integ = card_integrity.summary(card_integrity.scan(VAULT))
    out["integrity"] = integ
    print(f"  完整性: 有效 {integ['cards_effective']} / 空壳 {integ['stub_prod_sync']}；"
          f"NONE 占比同时给两个分母")
    print(f"  卡片 {len(cards)} 张 | 有候选 {stat_assigned} | 判 NONE {stat_none} ({stat_none/len(cards):.1%})"
          f"（ps 句覆盖 {len(ps)} 张）")
    print(f"  金标准业务用例 {tot_l} 条：recall@1 = {r1:.1%} | recall@5 = {r5:.1%} | 歧义样本 top-5 命中 {c_ok}/{c_tot}")
    for m in out["gold"]["misses"]:
        print(f"    ✗ {m['skill'][:42]:44s} 期望 {m['expected']}  实得 top3={m['top3']}")
    print(f"  wrote {os.path.relpath(p, ROOT)}")

    if r5 < args.min_recall5:
        print(f"\n  ✗ recall@5 {r5:.1%} < 门槛 {args.min_recall5:.0%} → 预筛器不可用于阶段 2")
        return 1
    if r1 < args.min_recall1:
        print(f"\n  ✗ recall@1 {r1:.1%} < 门槛 {args.min_recall1:.0%}（top-1 仅供排序参考，仍需 LLM 裁决）")
        return 1
    print("\n  ✓ 预筛器达标，可进入阶段 2（LLM 逐条裁决）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
