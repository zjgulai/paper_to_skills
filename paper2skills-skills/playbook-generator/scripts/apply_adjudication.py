#!/usr/bin/env python3
"""P2 阶段 2：把一批人工/会话内裁决落进 config/skill_biz_map.yaml，并当场校验。

    python3 .../apply_adjudication.py --decisions batch_25.json

裁决文件格式（JSON）：
    {"batch": "25-搜索流量工程",
     "decisions": [{"skill": "Skill-X", "primary": "CO-03", "secondary": ["AD-07"],
                    "lane": "bvs", "vs": [], "gate": null,
                    "evidence": "ps_override 或卡片正文里的原文片段", "confidence": 0.9}]}

脚本负责生成确定性字段，**不接受裁决者手填**：role_node / role_basis / role_fallback_agt /
deliverable 全部由 biz_nodes_catalog.yaml 派生。校验不过就一个字节都不写。
退出码：0 写入成功；1 校验失败（未写盘）；2 输入错误。
"""
import argparse
import json
import os
import re
import sys
from datetime import date

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
CFG = os.path.join(HERE, "config")
MAP = os.path.join(CFG, "skill_biz_map.yaml")
VAULT_DIR = os.path.join(ROOT, "paper2skills-vault")
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
import card_integrity

LANES = {"bvs", "cvs", "cross_cutting"}


def load_yaml(name):
    with open(os.path.join(CFG, name), encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def collect_paths():
    """卡片路径只扫一次：既当存在性集合，也供 evidence / 完整性 / 方法域 复用。

    同名卡片（顶层 + 归档镜像各一份）取层级最浅的那份，
    避免同一 ID 的判定随遍历顺序翻转。
    """
    from paper2skills_common.assets import iter_skill_files
    paths = {}
    for p in sorted(str(x) for x in iter_skill_files(ROOT)):
        sid = os.path.basename(p)[:-3]
        if sid not in paths or p.count(os.sep) < paths[sid].count(os.sep):
            paths[sid] = p
    return paths


def load_map():
    if os.path.exists(MAP):
        return (yaml.safe_load(open(MAP, encoding="utf-8")) or {}).get("skills") or {}
    return {}


def serialize(merged):
    n_bvs = sum(1 for v in merged.values() if v.get("lane") == "bvs")
    n_cvs = sum(1 for v in merged.values() if v.get("lane") != "bvs")
    # schema 版本单一真源：从 skill_biz_map.schema.yaml 读，别在注释和字段里各写一份
    # （实测原状态是三处不一致：注释 p2…v1、字段 p2s…v1、schema 文件 p2…v2）
    sv = str(load_yaml('skill_biz_map.schema.yaml').get('schema_version', '?'))
    out = ["# ============================================================================",
           "# paper2skills 业务分类轴 · 存量卡片 → 59 业务节点 的唯一真值源",
           f"# schema: config/skill_biz_map.schema.yaml ({sv})",
           "# 生成方式：apply_adjudication.py 分批写入（预筛 prefilter_biz_nodes.py → 会话内裁决）",
           "# 规则：biz_primary 唯一；role_node 一律由 biz_nodes_catalog.yaml 派生，不得手填；",
           "#       lane=cvs|cross_cutting 时 biz_primary 为 null 且必须给 value_stream。",
           "# ============================================================================",
           f"schema_version: {sv}",
           "taxonomy_version: " + json.dumps(str(load_yaml('biz_nodes_catalog.yaml').get('taxonomy_version', 'v1-draft')), ensure_ascii=False),
           f"adjudicated_total: {len(merged)}",
           f"lane_bvs: {n_bvs}", f"lane_capability: {n_cvs}", "", "skills:"]
    for sid in sorted(merged):
        out.append(f"  {sid}:")
        for k in ("method_domain", "lane", "biz_domain", "biz_primary", "biz_secondary",
                  "role_node", "role_basis", "role_fallback_agt", "value_stream", "chain_gate",
                  "deliverable", "card_integrity", "label_source", "confidence", "evidence_refs",
                  "adjudicated_by", "adjudicated_at"):
            v = merged[sid].get(k)
            if v in (None, [], "",):
                continue
            if isinstance(v, list):
                out.append(f"    {k}: [{', '.join(json.dumps(str(x), ensure_ascii=False) for x in v)}]")
            elif isinstance(v, (int, float)):
                out.append(f"    {k}: {v}")
            else:
                # JSON 双引号标量同时是合法 YAML 标量，且保证单行
                # （yaml.safe_dump(str) 会额外吐一个 '...' 文档结束符，会写坏文件）
                out.append(f"    {k}: {json.dumps(str(v), ensure_ascii=False)}")
    return "\n".join(out) + "\n", n_bvs, n_cvs


def commit(body, merged, summary):
    tmp = MAP + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(body)
    back = yaml.safe_load(open(tmp, encoding="utf-8"))
    if len(back.get("skills", {})) != len(merged):
        print("  ✗ 回读条数不符，放弃替换", file=sys.stderr)
        os.remove(tmp)
        return 1
    os.replace(tmp, MAP)
    print(summary)
    print(f"    回读校验：YAML 可解析，skills 条目 {len(back['skills'])}")
    return 0


def rescan_integrity():
    """只刷新 card_integrity 一个字段。

    这个字段是从卡片正文**算**出来的（`card_integrity.classify`），内容一改就会漂移；
    门禁 [MAP-INTEG] 因此会红。没有这条刷新路径的话，改内容的人只能重跑整批裁决，
    而重跑裁决需要 evidence 仍然逐字命中——改一个字就会把它打掉。
    """
    merged = load_map()
    if not merged:
        print("  ✗ 真值表为空，无需刷新", file=sys.stderr)
        return 2
    paths = collect_paths()
    changes, ghosts = [], []
    for sid, rec in merged.items():
        p = paths.get(sid)
        if not p:
            ghosts.append(sid)
            continue
        text = open(p, encoding="utf-8", errors="replace").read()
        now = card_integrity.classify(text)[0]
        if rec.get("card_integrity") != now:
            changes.append((sid, rec.get("card_integrity"), now))
            rec["card_integrity"] = now
    if ghosts:
        print(f"  ! {len(ghosts)} 条记录在 vault 里找不到卡片（本函数不动它们）："
              f"{ghosts[:5]}{' …' if len(ghosts) > 5 else ''}", file=sys.stderr)
    if not changes:
        print("  ✓ card_integrity 与全库实测一致，无需改写")
        return 0
    body, n_bvs, n_cvs = serialize(merged)
    return commit(body, merged,
                  f"  ✓ 刷新 card_integrity {len(changes)} 条（lane 计数 bvs={n_bvs} 能力道={n_cvs}）")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--decisions")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--rescan-integrity", action="store_true",
                    help="只按当前卡片正文重算 card_integrity 字段（内容改动后消除 [MAP-INTEG] 漂移）")
    args = ap.parse_args()

    if args.rescan_integrity:
        return rescan_integrity()
    if not args.decisions:
        print("  ✗ 需要 --decisions <file> 或 --rescan-integrity", file=sys.stderr)
        return 2

    cat = {n["id"]: n for n in load_yaml("biz_nodes_catalog.yaml")["nodes"]}
    schema = load_yaml("skill_biz_map.schema.yaml")
    roles = schema["role_nodes_confirmed"]
    vs_enum = set(schema["value_streams"])
    ps = {}
    for line in open(os.path.join(CFG, "skill_ps_override.yaml"), encoding="utf-8"):
        m = re.match(r"^(Skill-[^:]+):\s*(.+)$", line.strip())
        if m:
            ps[m.group(1)] = m.group(2)

    try:
        batch = json.load(open(args.decisions, encoding="utf-8"))
    except (OSError, ValueError) as exc:
        print(f"  ✗ 裁决文件读不到：{exc}", file=sys.stderr)
        return 2

    paths = collect_paths()
    cards = set(paths)

    errs, rows = [], []
    for d in batch["decisions"]:
        sid = d["skill"]
        if sid not in cards:
            errs.append(f"{sid}: vault 中无此卡片")
            continue
        lane = d.get("lane", "bvs")
        if lane not in LANES:
            errs.append(f"{sid}: lane 非法 {lane}")
            continue
        pri = d.get("primary")
        sec = [x for x in d.get("secondary", []) if x]
        if lane == "bvs":
            if not pri:
                errs.append(f"{sid}: lane=bvs 但无 primary（HR-2）")
                continue
        else:
            if pri:
                errs.append(f"{sid}: lane={lane} 不应有 primary（HR-2）")
                continue
            if not d.get("vs"):
                errs.append(f"{sid}: lane={lane} 必须给 value_stream（HR-2）")
        for x in ([pri] if pri else []) + sec:
            if x not in cat:
                errs.append(f"{sid}: 非法节点 {x}")
        if len(sec) > 3:
            errs.append(f"{sid}: 辅标签 >3")
        if pri and len(set([pri] + sec)) != 1 + len(sec):
            errs.append(f"{sid}: 主辅标签重复")
        for v in d.get("vs", []):
            if v not in vs_enum:
                errs.append(f"{sid}: value_stream 非法 {v}")
        node = cat.get(pri) if pri else None
        if node:
            rn = node["role_node"]
            basis = node["role_basis"]
            fb = None if rn != "UNMAPPED" else node["lead_agt"]
            deliv = roles[rn]["deliver"] if rn in roles else node["deliver"]
        else:
            # 能力道：无业务节点，责任节点与回落岗位必须由裁决显式给出（否则无从追责到岗位）
            rn = d.get("role") or "UNMAPPED"
            basis = "declared" if rn != "UNMAPPED" else "none"
            fb = d.get("fallback")
            deliv = roles[rn]["deliver"] if rn in roles else "该方法的参数口径、适用条件与失效边界说明（能力供给件，供业务节点与手册复用）"
            if rn == "UNMAPPED" and not fb:
                errs.append(f"{sid}: lane={lane} 且 role=UNMAPPED 时必须给 fallback 岗位")
            elif fb and not re.match(r"^AGT-0\d\d$", fb):
                errs.append(f"{sid}: fallback 岗位格式非法 {fb}")
            if rn != "UNMAPPED" and rn not in roles:
                errs.append(f"{sid}: 能力道 role {rn} 不在 20 节点内（HR-3）")
        if rn != "UNMAPPED" and rn not in roles:
            errs.append(f"{sid}: 目录里的 role_node {rn} 不在 20 节点内（HR-3）")
        gate = d.get("gate")
        if gate and not re.match(r"^J-\d\d(/G[1-5])?$", gate):
            errs.append(f"{sid}: chain_gate 格式非法 {gate}")
        ev = (d.get("evidence") or "").strip()
        src = ps.get(sid, "")
        card_text = open(paths[sid], encoding="utf-8", errors="replace").read()
        if not ev:
            errs.append(f"{sid}: 无 evidence 原文（HR-4）")
        elif ev not in src and ev not in card_text:
            errs.append(f"{sid}: evidence 既不在 ps_override 也不在卡片正文（HR-4 判为猜测）")
        conf = float(d.get("confidence", 0))
        if not 0 <= conf <= 1:
            errs.append(f"{sid}: confidence 越界 {conf}")
        rows.append({
            "id": sid, "lane": lane,
            "biz_primary": pri, "biz_secondary": sorted(sec),
            "biz_domain": cat[pri]["domain"] if pri else None,
            "role_node": rn, "role_basis": basis,
            "role_fallback_agt": fb,
            "deliverable": deliv,
            "value_stream": sorted(set(d.get("vs", []))), "chain_gate": gate,
            "card_integrity": card_integrity.classify(card_text)[0],
            "label_source": "llm", "confidence": round(conf, 2),
            "evidence_refs": [ev], "adjudicated_by": batch.get("adjudicated_by", "会话内裁决"),
            "adjudicated_at": batch.get("adjudicated_at", date.today().isoformat()),
            "method_domain": os.path.basename(os.path.dirname(paths[sid])),
        })

    if errs:
        print(f"  ✗ 本批 {len(errs)} 项校验失败，未写任何字节：", file=sys.stderr)
        for e in errs[:20]:
            print("    -", e, file=sys.stderr)
        return 1

    existing = load_map()
    merged = dict(existing)
    replaced = [r["id"] for r in rows if r["id"] in existing]
    for r in rows:
        rec = {k: v for k, v in r.items() if k != "id" and v not in (None, [], "")}
        merged[r["id"]] = rec

    body, n_bvs, n_cvs = serialize(merged)
    if args.dry_run:
        print(f"  dry-run：{len(rows)} 条裁决校验通过；合并后将覆盖 {len(merged)} 条")
        return 0
    return commit(body, merged,
                  f"  ✓ 写入 {len(rows)} 条（覆盖 {len(replaced)} 条），累计 {len(merged)} 条"
                  f" → config/skill_biz_map.yaml；lane 计数 bvs={n_bvs} 能力道={n_cvs}")


if __name__ == "__main__":
    sys.exit(main())
