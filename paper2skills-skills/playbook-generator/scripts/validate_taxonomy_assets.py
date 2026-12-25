#!/usr/bin/env python3
"""P1 资产门：校验业务分类轴的目录、词表、契约与金标准是否自洽。

用法
    python3 paper2skills-skills/playbook-generator/scripts/validate_taxonomy_assets.py
    python3 ... --self-test        # 逐类注入违规，确认门禁真的会红（类数动态，末行打印 N/N）

退出码 0 = 全部通过；1 = 存在违规。构建期（build_playbook.py）与 CI 均可调用。
实测耗时（2026-10-01）：主检查 ~2 s，`--self-test` ~30 s。
门禁一旦慢到没人愿意每批都跑，它就等于不存在——改动若让它回到分钟级，先 profile 再合。
"""
import argparse
import collections
import glob
import json
import os
import re
import sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
CFG = os.path.join(HERE, "config")
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
VAULT = os.path.join(ROOT, "paper2skills-vault")

sys.path.insert(0, HERE)
import card_integrity

SCHEMA_F = os.path.join(CFG, "skill_biz_map.schema.yaml")
NODES_F = os.path.join(CFG, "biz_nodes_catalog.yaml")
LEX_F = os.path.join(CFG, "biz_node_lexicon.yaml")
GOLD_F = os.path.join(CFG, "taxonomy_gold_labels.yaml")
MAP_F = os.path.join(CFG, "skill_biz_map.yaml")
REPORT_F = os.path.join(ROOT, "playbook", "build-report.json")
PS_F = os.path.join(CFG, "skill_ps_override.yaml")
EVID_BASE_F = os.path.join(CFG, "evidence-anchor-baseline.json")
# 证据句子的「自足」判据：机械可判，不依赖人怎么看。
# 存进真值表的引用一旦被窗口截断（断在括号/虚词后、带悬空指代），门禁的「逐字命中」
# 照样通过，但这句话已经撑不住任何归属——#42 的 200 条复核里 44% 的对照残句都是这类。
EVID_BAD_END = '，,、:：（(；;·'
EVID_ANAPHORA = re.compile(r'上述|这两条|这 ?2 ?条|该两条|前述')

AGT_RE = re.compile(r"^AGT-(0(?:0[1-9]|[1-4][0-9]|50))$")


def load(path):
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def load_ps_map():
    """ps_override 必须按 YAML 解析读，与站点构建 / apply_adjudication 同一口径。

    原先这里用「逐行正则」，于是带引号或需要转义的值在两边不相等：同一条
    evidence_refs 可以「门禁认为在 ps 里、YAML 读者认为不在」。实测 89 条 ps
    值两种读法不一致，并掩盖了 25 条把 YAML 引号当内容存进去的引用串。
    口径不一致时如实报数，不静默取其一。
    """
    raw = open(PS_F, encoding="utf-8").read() if os.path.exists(PS_F) else ""
    try:
        yaml_map = yaml.safe_load(raw) or {}
    except Exception:
        yaml_map = {}
    line_map = {}
    for line in raw.splitlines():
        mm = re.match(r"^(Skill-[^:]+):\s*(.+)$", line.strip())
        if mm:
            value = mm.group(2)
            # 单/双引号包裹的标量：YAML 解析会剥掉外层引号，逐行对照也必须剥，
            # 否则这 12 条只是「写法带引号」被误报成两种口径分叉。剥完仍不一致
            # 的才是真分叉（转义、折叠等），保留 WARN。
            if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
                value = value[1:-1]
            line_map[mm.group(1)] = value
    keys = set(yaml_map) | set(line_map)
    diverge = [k for k in sorted(keys) if str(yaml_map.get(k)) != str(line_map.get(k))]
    return yaml_map, diverge


def zh_tokens(terms):
    return [t for t in terms if re.search(r"[一-鿿]", t)]


def en_tokens(terms):
    return [t for t in terms if re.match(r"^[A-Za-z0-9][A-Za-z0-9 \-]*$", t)]


def has_term(needle, haystack_terms):
    """跨节点抢占检查。中文：整个词条或其空格分词恰好等于该中文词才算命中
    （'A/B 实验' 命中 '实验'，但 '实验室检测' 是另一个词，不命中）；
    英文：再额外允许独立短语边界（'ab test' 不算命中 'lab test'）。"""
    low = [t.lower() for t in haystack_terms]
    tokens = {tok for t in low for tok in t.split()}
    n = needle.lower().strip()
    if re.search(r"[一-鿿]", needle):
        return n in low or n in tokens
    return n in low or n in tokens or any(has_phrase(needle, t) for t in low)


def has_phrase(needle, text):
    return re.search(r"(?<![0-9a-z])" + re.escape(needle.lower().strip()) + r"(?![0-9a-z])",
                     text) is not None



def skill_exists(sid):
    return bool(glob_skill(sid))


def glob_skill(sid):
    hits = []
    for dom in sorted(os.listdir(VAULT)):
        p = os.path.join(VAULT, dom, sid + ".md")
        if os.path.isfile(p):
            hits.append((dom, p))
    return hits


def validate(schema, nodes_doc, lex_doc, gold):
    errs = []
    warn = []
    stats_extra = {}
    cards_for_map = {os.path.basename(f)[:-3]
                     for f in glob.glob(os.path.join(VAULT, "*", "Skill-*.md"))}

    nodes = nodes_doc["nodes"]
    node_ids = [n["id"] for n in nodes]
    node_by_id = {n["id"]: n for n in nodes}
    role_enum = set(schema["role_nodes_confirmed"])
    vs_enum = set(schema["value_streams"])
    chain_enum = set(schema["chains"])
    lex = lex_doc["lexicon"]
    lanes = {"bvs", "cvs", "cross_cutting"}

    # --- 目录基数与唯一性 ---
    if len(nodes) != 59:
        errs.append(f"[HR-CARD] 节点数应为 59，实际 {len(nodes)}")
    if len(set(node_ids)) != len(nodes):
        dupes = [i for i in node_ids if node_ids.count(i) > 1]
        errs.append(f"[HR-DUP] 节点 ID 重复：{sorted(set(dupes))}")
    dom_cnt = {}
    for n in nodes:
        dom_cnt[n["domain"]] = dom_cnt.get(n["domain"], 0) + 1
    declared = {d["id"]: d["node_count"] for d in nodes_doc["domains"]}
    for d, c in declared.items():
        if dom_cnt.get(d) != c:
            errs.append(f"[HR-DOMAIN] 域 {d} 声明 {c} 个节点，实际 {dom_cnt.get(d)}")
    if len(declared) != 7:
        errs.append(f"[HR-DOMAIN] 业务域应为 7，实际 {len(declared)}")

    # --- 节点字段完备性 ---
    req = ["id", "name", "domain", "owner", "deliver", "question", "scope",
           "lead_agt", "role_node", "role_basis", "scope_status", "gap",
           "mapping_evidence"]
    for n in nodes:
        miss = [k for k in req if not n.get(k)]
        if miss:
            errs.append(f"[HR-NODEFIELD] {n.get('id')} 缺字段：{miss}")
        if n.get("role_node") not in role_enum | {"UNMAPPED"}:
            errs.append(f"[HR-ROLE] {n['id']} role_node 非法：{n.get('role_node')}")
        if n.get("scope_status") not in {"in_scope", "retrieval_out_of_scope"}:
            errs.append(f"[HR-SCOPE] {n['id']} scope_status 非法：{n.get('scope_status')}")
        if not AGT_RE.match(str(n.get("lead_agt", ""))):
            errs.append(f"[HR-AGT] {n['id']} lead_agt 非法：{n.get('lead_agt')}")
        if n.get("role_node") == "UNMAPPED" and not n.get("lead_agt"):
            errs.append(f"[HR-FALLBACK] {n['id']} UNMAPPED 但未登记来源侧岗位")

    # --- 未映射清单与节点目录一致 ---
    declared_un = set(schema["role_gaps"]["unmapped_nodes"])
    actual_un = {n["id"] for n in nodes if n["role_node"] == "UNMAPPED"}
    if declared_un != actual_un:
        errs.append("[HR-ROLEGAP] role_gaps.unmapped_nodes 与目录派生结果不一致："
                    f"仅声明有={sorted(declared_un-actual_un)} 仅目录有={sorted(actual_un-declared_un)}")
    clustered = {x for c in schema["role_gaps"]["clusters"] for x in c["nodes"]}
    if clustered != actual_un:
        errs.append(f"[HR-ROLEGAP] clusters 覆盖 {len(clustered)} 个节点，应覆盖全部 {len(actual_un)} 个 UNMAPPED；"
                    f"差集={sorted(actual_un ^ clustered)}")

    # --- 检索范围外（HR-5）---
    oos = {n["id"] for n in nodes if n["scope_status"] == "retrieval_out_of_scope"}
    if oos != {"IO-04", "IO-05", "OL-07"}:
        errs.append(f"[HR-5] retrieval_out_of_scope 应为 IO-04/IO-05/OL-07，实际 {sorted(oos)}")

    # --- 词表与目录同集合，且中英各≥3（HR-6 依赖此做预筛）---
    if set(lex) != set(node_ids):
        errs.append(f"[HR-LEX] 词表键与节点目录不一致：仅词表={sorted(set(lex)-set(node_ids))} "
                    f"仅目录={sorted(set(node_ids)-set(lex))}")
    for k, terms in lex.items():
        if len(zh_tokens(terms)) < 3:
            errs.append(f"[HR-LEX] {k} 中文词 <3：{zh_tokens(terms)}")
        if len(en_tokens(terms)) < 3:
            errs.append(f"[HR-LEX] {k} 英文词 <3：{en_tokens(terms)}")
        if len(set(terms)) != len(terms):
            dup = sorted({t for t in terms if terms.count(t) > 1})
            warn.append(f"[LEX-DUP] {k} 词重复：{dup}")

    # 交叉污染防线：IO-05 不得含实验/A B 词（归 AD-07），CO-03 不得含广告词（归 AD-05）
    for k, banned in [("IO-05", ["实验", "A/B", "ab test", "试验"]),
                      ("CO-03", ["广告", "投放", "bidding"]),
                      ("AD-07", ["退货", "refund"]),
                      ("SA-01", ["定价", "pricing"])]:
        bad = [b for b in banned if has_term(b, lex.get(k, []))]
        if bad:
            errs.append(f"[HR-LEXTRAP] {k} 含越界关键词 {bad}（会抢占其他节点的召回）")

    # 词表落地下限：召回词允许是节点原文的同义词，但若一个中文词都未在节点原文出现，
    # 说明该组词是外部臆造，需要复核 —— 记为 WARN，不阻断门禁。
    for k, terms in lex.items():
        zt = zh_tokens(terms)
        if not zt or k not in node_by_id:
            continue
        blob = node_by_id[k]["name"] + node_by_id[k]["deliver"] + node_by_id[k]["scope"]
        if not any(t in blob for t in zt):
            warn.append(f"[LEX-GROUND] {k} 中文词均未见于节点原文，P2 前需复核：{zt[:6]}")

    # --- 价值流与链枚举 ---
    if len(role_enum) != 20:
        errs.append(f"[HR-ROLEENUM] 已确认专业责任节点应为 20，实际 {len(role_enum)}")
    if len(vs_enum) != 12:
        errs.append(f"[HR-VSENUM] 价值流应为 12（8 BVS + 4 CVS），实际 {len(vs_enum)}")
    if len(chain_enum) != 21:
        errs.append(f"[HR-CHAIN] 经营链应为 21，实际 {len(chain_enum)}")
    if any(not v for v in schema["chains"].values()):
        errs.append("[HR-CHAIN] 存在空链名")

    # --- 金标准 ---
    n_label = 0
    covered_domains = set()
    for section in ("labels", "contested"):
        for sid, rec in (gold.get(section) or {}).items():
            n_label += 1
            hits = glob_skill(sid)
            if not hits:
                errs.append(f"[GOLD-NOSUCHSKILL] {sid} 在 vault 中不存在")
                continue
            dom = hits[0][0]
            if rec.get("method_domain") != dom:
                errs.append(f"[GOLD-DOMAIN] {sid} 声明 {rec.get('method_domain')}，实际 {dom}")
            covered_domains.add(dom)
            lane = rec.get("expected_lane")
            if lane not in lanes:
                errs.append(f"[GOLD-LANE] {sid} lane 非法：{lane}")
            bp = rec.get("expected_biz_primary")
            if bp is None:
                if lane == "bvs":
                    errs.append(f"[GOLD-BVS] {sid} biz_primary 为空但 lane=bvs（HR-2）")
                if lane in {"cvs", "cross_cutting"} and not rec.get("expected_value_stream"):
                    errs.append(f"[GOLD-VS] {sid} lane={lane} 但未给 value_stream（HR-2）")
            else:
                if bp not in node_by_id:
                    errs.append(f"[GOLD-NODE] {sid} biz_primary 非法节点：{bp}")
                else:
                    der = node_by_id[bp]["role_node"]
                    rn = rec.get("expected_role_node")
                    if rn is None:
                        errs.append(f"[GOLD-ROLE] {sid} 缺 expected_role_node")
                    elif rn != der:
                        errs.append(f"[GOLD-ROLE] {sid} 手填 role_node={rn} 与目录派生={der} 不一致；"
                                    "偏离须写在 note 里（schema role_node.rule）")
                    if bp in oos:
                        errs.append(f"[HR-5] {sid} 主节点 {bp} 属检索范围外，不得作为期望标签驱动配额")
            for s in rec.get("expected_biz_secondary", []):
                if s not in node_by_id:
                    errs.append(f"[GOLD-SEC] {sid} 辅标签非法节点：{s}")
            rn = rec.get("expected_role_node")
            if rn is not None and rn != "UNMAPPED" and rn not in role_enum:
                errs.append(f"[GOLD-ROLEENUM] {sid} role_node 非 20 节点之一：{rn}（HR-3 禁止新增专业身份）")
            if rn == "UNMAPPED" and not rec.get("expected_role_fallback_agt"):
                errs.append(f"[GOLD-FALLBACK] {sid} UNMAPPED 但无 role_fallback_agt")
            cg = rec.get("expected_chain_gate")
            if cg:
                cid = cg.split("/")[0]
                if cid not in chain_enum:
                    errs.append(f"[GOLD-CHAIN] {sid} chain_gate 非法：{cg}")
            for vs in rec.get("expected_value_stream", []):
                if vs not in vs_enum:
                    errs.append(f"[GOLD-VS] {sid} value_stream 非法：{vs}")
            if not rec.get("rationale"):
                errs.append(f"[GOLD-RATIONALE] {sid} 缺裁定理由")

    if len(covered_domains) != 25:
        errs.append(f"[GOLD-COVERAGE] 金标准覆盖 {len(covered_domains)} 个方法域，应为 25")

    # --- 已裁决落盘的 skill_biz_map.yaml（阶段 2 产物）---
    ps_map, ps_diverge = load_ps_map()
    if ps_diverge:
        warn.append(f"[PS-LOADER] ps_override 有 {len(ps_diverge)} 条在「YAML 解析」与"
                    f"「逐行正则」两种读法下取值不同，本门禁用 YAML 口径（与站点一致）："
                    f"{ps_diverge[:3]}")
    m_err, m_warn, m_stats = validate_biz_map(node_by_id, role_enum, vs_enum,
                                              set(cards_for_map), ps_map, gold,
                                              chain_enum=chain_enum, nodes=nodes)
    errs.extend(m_err)
    warn.extend(m_warn)
    stats_extra.update(m_stats)

    # 存量事实核对：与已冻结基线快照对照，而不是写死常量
    skill_files = [f for _, _, fs in os.walk(VAULT) for f in fs
                   if f.startswith("Skill-") and f.endswith(".md")]
    total, uniq = len(skill_files), len(set(skill_files))
    if total != uniq:
        warn.append(f"[BASELINE] 同 ID 版本分叉：文件 {total} / 去重 {uniq}"
                    f"（{total - uniq} 张待逐张裁定；裁定前不得当作重复直接归档）")
    art = os.path.join(ROOT, "artifacts")
    snaps = sorted(glob.glob(os.path.join(art, "taxonomy-baseline-*.json"))) if os.path.isdir(art) else []
    if snaps:
        try:
            with open(snaps[-1], encoding="utf-8") as fh:
                base = json.load(fh).get("vault", {})
            expect = int(base.get("skill_files_top_level", 0)) + int(base.get("skill_files_legacy_nested", 0))
            if total != expect:
                warn.append(f"[BASELINE] 卡片文件数 {total} 与基线快照 {os.path.basename(snaps[-1])}"
                            f"记录的 {expect} 不一致 → 重跑 build_taxonomy_baseline.py 更新基线")
        except (ValueError, KeyError, OSError) as exc:
            warn.append(f"[BASELINE] 无法比对基线快照：{exc}")

    stats = {"nodes": len(nodes), "domains": len(declared), "lexicon": len(lex),
             "gold": n_label, "gold_domains": len(covered_domains),
             "unmapped_roles": len(actual_un), "out_of_scope": sorted(oos),
             "skill_files": uniq}
    stats.update(stats_extra)
    return errs, warn, stats


def validate_biz_map(node_by_id, role_enum, vs_enum, cards, ps, gold, chain_enum=(), nodes=()):
    """校验已裁决落盘的 config/skill_biz_map.yaml（存在才校验；不存在记 WARN 说明进度）。"""
    merr, minfo = [], {}
    if not os.path.exists(MAP_F):
        return [], [], {"biz_map": "未生成（P2 阶段 2 未开始）"}
    with open(MAP_F, encoding="utf-8") as fh:
        doc = yaml.safe_load(fh) or {}
    skills = doc.get("skills") or {}
    warns = []
    if not skills:
        return [], ["[MAP-EMPTY] skill_biz_map.yaml 存在但 skills 为空"], {}

    # 头部三个自述键必须由 skills 实算复核。合并批按行替换 YAML，绕过了 apply_adjudication.serialize()，
    # 于是头部停在旧值、且此前没有任何门禁读它——这份文件在对自己撒谎而无人报警。
    # 判 FAIL 而非棘轮 WARN：与自身数据不符的自述不存在「存量合法」可言。
    n_bvs = sum(1 for v in skills.values() if v.get("lane") == "bvs")
    hdr_bad = [(k, doc.get(k), want) for k, want in
               (("adjudicated_total", len(skills)),
                ("lane_bvs", n_bvs),
                ("lane_capability", len(skills) - n_bvs))
               if doc.get(k) != want]
    if hdr_bad:
        merr.append("[MAP-HEADER] 头部自述与 skills 实算不符："
                    + "; ".join(f"{k} 头部 {got!r} vs 实算 {want}" for k, got, want in hdr_bad)
                    + "（按行改地图须同步这三个键，或走 apply_adjudication.serialize() 整篇写入）")

    card_domains = {}
    for dom in sorted(os.listdir(VAULT)):
        dpath = os.path.join(VAULT, dom)
        if os.path.isdir(dpath):
            for f in os.listdir(dpath):
                if f.startswith("Skill-") and f.endswith(".md"):
                    card_domains[f[:-3]] = dom

    evid_ps_only = []      # 全部证据只锚 ps_override（派生索引给自己当原文）
    for sid in sorted(skills):
        rec = skills[sid]
        if sid not in card_domains:
            merr.append(f"[MAP-NOSKILL] {sid} 不在 vault 顶层卡片中")
            continue
        if rec.get("method_domain") and rec["method_domain"] != card_domains[sid]:
            merr.append(f"[MAP-DOMAIN] {sid} 记 {rec['method_domain']}，实际 {card_domains[sid]}")
        lane = rec.get("lane")
        if lane not in {"bvs", "cvs", "cross_cutting"}:
            merr.append(f"[MAP-LANE] {sid} lane 非法：{lane}")
        pri, sec = rec.get("biz_primary"), rec.get("biz_secondary") or []
        if lane == "bvs" and not pri:
            merr.append(f"[MAP-HR2] {sid} lane=bvs 却无 biz_primary")
        if lane != "bvs":
            if pri:
                merr.append(f"[MAP-HR2] {sid} lane={lane} 不应有 biz_primary")
            if not rec.get("value_stream"):
                merr.append(f"[MAP-HR2] {sid} lane={lane} 缺 value_stream")
        for x in [pri] + list(sec):
            if x and x not in node_by_id:
                merr.append(f"[MAP-NODE] {sid} 非法节点 {x}")
        if len(sec) > 3:
            merr.append(f"[MAP-SEC] {sid} 辅标签 {len(sec)} 个 >3")
        if pri and pri in sec:
            merr.append(f"[MAP-SEC] {sid} 主标签同时出现在辅标签")
        rn = rec.get("role_node")
        if pri and node_by_id.get(pri):
            derived = node_by_id[pri]["role_node"]
            if rn != derived:
                merr.append(f"[MAP-DERIVE] {sid} role_node={rn} 与目录派生={derived} 不一致（须派生不可手填）")
        if rn and rn != "UNMAPPED" and rn not in role_enum:
            merr.append(f"[MAP-HR3] {sid} role_node {rn} 不在 20 个已确认节点内")
        if rn == "UNMAPPED" and not rec.get("role_fallback_agt"):
            merr.append(f"[MAP-HR3] {sid} UNMAPPED 但未登记 role_fallback_agt")
        for v in rec.get("value_stream") or []:
            if v not in vs_enum:
                merr.append(f"[MAP-VS] {sid} value_stream 非法 {v}")
        if rec.get("chain_gate") and not re.match(r"^J-\d\d(/G[1-5])?$", str(rec["chain_gate"])):
            merr.append(f"[MAP-GATE] {sid} chain_gate 格式非法：{rec['chain_gate']}")
        src = rec.get("label_source")
        if src not in {"rule", "llm", "human", "contested"}:
            merr.append(f"[MAP-SRC] {sid} label_source 非法 {src}")
        refs = rec.get("evidence_refs") or []
        if src in {"llm", "rule"} and not refs:
            merr.append(f"[MAP-HR4] {sid} label_source={src} 但无 evidence_refs（视为猜测）")
        card_p = os.path.join(VAULT, card_domains[sid], sid + ".md") if sid in card_domains else ""
        card_txt = open(card_p, encoding="utf-8", errors="replace").read() if card_p and os.path.exists(card_p) else ""
        ps_txt = ps.get(sid, "") or ""
        anchored = 0
        for q in refs:
            if not q:
                continue
            # 证据串自身要干净：把 YAML 引号当内容存进来，说明落盘时走的是「拼字符串」
            # 而不是「按值写」，同一条 ref 在不同解析器下会不是同一条。
            if q != q.strip() or q[:1] in "\"'" or q[-1:] in "\"'":
                merr.append(f"[MAP-EVID-QUOTE] {sid} 证据串首尾带空白或裸引号：{q[:34]!r}")
            why = []
            if q.count('（') != q.count('）'):
                why.append('括号不配对')
            if q.count('「') != q.count('」'):
                why.append('引号不配对')
            if q[-1:] in EVID_BAD_END:
                why.append('断在悬空子句')
            if EVID_ANAPHORA.search(q):
                why.append('含悬空指代')
            if why:
                merr.append(f"[MAP-EVID-TRUNC] {sid} 证据句子不自足（{'/'.join(why)}）：{q[:34]!r}")
            if q in card_txt:
                anchored += 1
            if q not in card_txt and q not in ps_txt:
                merr.append(f"[MAP-HR4] {sid} 证据引用不在 ps_override 或卡片正文中：{q[:34]!r}")
        if refs and anchored == 0:
            # 全部证据只能锚回 ps_override —— 而存根期 ps 与空壳卡同源，等于派生索引给自己当原文。
            # 这是「循环证据」：棘轮登记存量，新增即 FAIL。
            evid_ps_only.append(sid)
        integ, _ = card_integrity.classify(card_txt)
        claimed = rec.get("card_integrity")
        if claimed != integ:
            merr.append(f"[MAP-INTEG] {sid} 记 card_integrity={claimed}，实测 {integ}（须自动判定不可手填）")
        if integ == "stub_prod_sync" and rec.get("label_source") == "human":
            merr.append(f"[MAP-HR8] {sid} 是 prod-sync 空壳却标 human 已审，会把空洞报成已覆盖")
        cf = rec.get("confidence")
        if cf is not None and not (0 <= float(cf) <= 1):
            merr.append(f"[MAP-CONF] {sid} confidence 越界 {cf}")

    # 循环证据棘轮：存量登记在 config/evidence-anchor-baseline.json，新增即 FAIL。
    # 装这道门的原因不是「ps 不能当证据」，而是**存根期 ps 与空壳卡同源**——
    # 一张 ①②③⑤ 全空的卡，它的 ps 句子是唯一文本，用它给归属当证据等于自己证明自己。
    baseline_evid = None
    if os.path.exists(EVID_BASE_F):
        with open(EVID_BASE_F, encoding="utf-8") as fh:
            baseline_evid = json.load(fh)
    if baseline_evid is None:
        merr.append(f"[MAP-EVID-PS-ONLY] 未登记基线（{os.path.basename(EVID_BASE_F)} 不存在），"
                    f"当前只锚 ps 的记录 {len(evid_ps_only)} 条 —— 先 --write-evidence-baseline 显式登记存量，"
                    f"不要在无基线状态下把它当 0")
    else:
        reg = set(baseline_evid.get("ps_only_ids") or [])
        new_ids = sorted(set(evid_ps_only) - reg)
        if new_ids:
            merr.append(f"[MAP-EVID-PS-ONLY] 新增「证据只锚 ps」{len(new_ids)} 条（棘轮只降不升）："
                        f"{new_ids[:6]}")
        fixed = sorted(reg - set(evid_ps_only))
        warns.append(f"[MAP-EVID-PS-ONLY] 存量 {len(evid_ps_only)} 条证据只锚 ps 不锚卡片正文"
                     f"（基线 {len(reg)}，已消解 {len(fixed)} 条；棘轮：新增直接 FAIL）")
    # 金标准一致性：已裁决的卡若与金标准主节点不符，必须显式记录（不得静默覆盖）
    gold_all = {}
    for sec_name in ("labels", "contested"):
        for k, v in (gold.get(sec_name) or {}).items():
            gold_all[k] = v
    disagree = []
    for sid, gv in sorted(gold_all.items()):
        want = gv.get("expected_biz_primary")
        got = (skills.get(sid) or {}).get("biz_primary")
        if sid in skills and want != got:
            disagree.append((sid, want, got))
    if disagree:
        merr.append("[MAP-GOLD] 与金标准冲突 " + str(len(disagree)) + " 条："
                    + "; ".join(f"{s}: 金标{w} vs 裁决{g}" for s, w, g in disagree[:6]))

    # n_bvs 复用函数开头为 [MAP-HEADER] 算的那一次，避免同一 lane 判据在函数里存两份
    # scan() 会读全库 1374 张卡，必须只扫一次。原来写在 `for k in skills if k in {…scan(VAULT)…}`
    # 里，右侧集合每条记录重新求值一次 → 1353 次全库扫描（实测 186 万次文件读、单次门禁 135 秒、
    # self-test 拖到 45 分钟），数字仍正确但慢到没人愿意每批都跑。
    scan_all = card_integrity.scan(VAULT)
    integ_sum = card_integrity.summary(scan_all)
    stub_ids = {i for i, v in scan_all.items() if v["integrity"] == "stub_prod_sync"}
    stub_in_map = sum(1 for k in skills if k in stub_ids)
    minfo = {"biz_map_adjudicated": len(skills),
             "biz_map_of_effective": f"{len(skills) - stub_in_map}/{integ_sum['cards_effective']}",
             "biz_map_stubs_included": stub_in_map,
             "integrity_effective": integ_sum["cards_effective"],
             "integrity_stubs": integ_sum["stub_prod_sync"],
             "biz_map_bvs": n_bvs,
             "biz_map_cvs": sum(1 for v in skills.values() if v.get("lane") == "cvs"),
             "biz_map_cross_cutting": sum(1 for v in skills.values() if v.get("lane") == "cross_cutting"),
             "biz_map_capability": len(skills) - n_bvs,
             "biz_map_low_conf_review": sum(1 for v in skills.values()
                                            if float(v.get("confidence", 0)) < 0.6),
             "biz_map_evid_ps_only": len(evid_ps_only),
             # 供 --write-evidence-baseline 复算同一集合，避免两处各写一份判据（口径分裂的成因）
             "biz_map_evid_ps_only_ids": sorted(evid_ps_only),
             "biz_map_chain_records": sum(1 for v in skills.values() if v.get("chain_gate")),
             "biz_map_stream_records": sum(len(v.get("value_stream") or []) for v in skills.values()),
             "biz_roles_total": len(role_enum),
             "biz_streams_total": len(vs_enum),
             "biz_chains_total": len(chain_enum),
             "biz_agts_referenced": len({a for n in nodes for a in
                                         ([n.get("lead_agt")] + list(n.get("contrib_agt") or [])) if a}),
             "biz_map_coverage": f"{len(skills)}/{len(cards)}"}
    warns.append(f"[MAP-PROGRESS] 已裁决 {len(skills)} / {len(cards)} 张；"
                 f"HR-7 差分校验已入门禁（缺陷级 diff 计入 FAIL），但 risk_events/agents/ps "
                 f"三套索引仍为手写；P3 业务轴第一刀（/business/）已在生成器里，roles 与 value-stream 未做")
    return merr, warns, minfo


def check_projection(stats: dict, nodes_total: int, report_path: str) -> tuple:
    """P3 站点投影 ↔ 真值表对账（`playbook/build-report.json` 的 `business_axis` 块）。

    比对的两边都由门禁自己刚算过的 `stats` 给出，不手抄任何常量。
    报告里没有该块 = 站点还是 P3 之前的构建 → 只出 WARN。
    **不做成永远红的门**：那样只会让人绕开它；重建一次后本项自动变成硬对账。
    """
    rel = os.path.relpath(report_path, ROOT)
    if not os.path.exists(report_path):
        return [], [f"[MAP-PROJECT] 找不到 {rel}，未做投影对账"]
    try:
        rep = json.loads(open(report_path, encoding="utf-8").read())
    except Exception as exc:
        return [f"[MAP-PROJECT] {rel} 读不住：{type(exc).__name__}: {exc}"], []
    ba = rep.get("business_axis")
    if not ba:
        return [], [f"[MAP-PROJECT] {rel} 无 business_axis 块（站点仍是 P3 之前的构建）；重建后本项自动生效"]
    if not isinstance(ba, dict) or ba.get("status") != "built":
        return [f"[MAP-PROJECT] business_axis.status={ba.get('status') if isinstance(ba, dict) else ba!r}"
                f"，报告说投影并没有建成"], []
    if not stats.get("biz_map_adjudicated"):
        return [], ["[MAP-PROJECT] 真值表为空，跳过投影对账"]
    adj = int(stats["biz_map_adjudicated"])
    stubs = int(stats["biz_map_stubs_included"])
    total_cards = int(str(stats.get("biz_map_coverage", "0/0")).split("/")[1] or 0)
    expect = {
        "adjudicated": adj,
        "cards_effective": adj - stubs,
        "stubs_in_map": stubs,
        "node_pages": nodes_total,
        "listed_primary_on_nodes": int(stats["biz_map_bvs"]),
        "unadjudicated_cards": total_cards - adj,
        "low_conf_review": int(stats["biz_map_low_conf_review"]),
        "roles_pages": int(stats["biz_roles_total"]),
        "stream_pages": int(stats["biz_streams_total"]),
        "chain_pages": int(stats["biz_chains_total"]),
        "chain_records_total": int(stats["biz_map_chain_records"]),
        "stream_records_total": int(stats["biz_map_stream_records"]),
        "agts_referenced": int(stats["biz_agts_referenced"]),
    }
    errs = [f"[MAP-PROJECT] {k}：站点投影 {ba.get(k)} ≠ 真值表 {v}（投影与真值分叉，须重建站点）"
            for k, v in sorted(expect.items()) if ba.get(k) != v]
    got_lane = ba.get("by_lane") or {}
    for lane, key in (("bvs", "biz_map_bvs"), ("cvs", "biz_map_cvs"), ("cross_cutting", "biz_map_cross_cutting")):
        if int(got_lane.get(lane, -1)) != int(stats[key]):
            errs.append(f"[MAP-PROJECT] lane {lane}：站点 {got_lane.get(lane)} ≠ 真值表 {stats[key]}")
    return errs, []


def main():
    global MAP_F
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true",
                    help="注入违规，断言门禁会变红")
    ap.add_argument("--write-evidence-baseline", action="store_true",
                    help="把当前「证据只锚 ps」的记录集合登记为棘轮基线（显式承认存量，不冒充 0）")
    args = ap.parse_args()

    schema, nodes_doc = load(SCHEMA_F), load(NODES_F)
    lex_doc, gold = load(LEX_F), load(GOLD_F)

    if args.write_evidence_baseline:
        errs, _w, stats = validate(schema, nodes_doc, lex_doc, gold)
        hard = [e for e in errs if "[MAP-EVID-QUOTE]" in e or "[MAP-HR4]" in e]
        if hard:
            # 有硬缺陷时不许登记基线：那等于把缺陷洗成「存量合法」，之后再也抓不到
            print(f"  ✗ 门禁仍有 {len(hard)} 条证据缺陷（脏引号 / 引用不存在），"
                  f"先修完再登记基线：")
            for h in hard[:8]:
                print("    -", h[:120])
            return 1
        ids = stats.get("biz_map_evid_ps_only_ids") or []
        with open(EVID_BASE_F, "w", encoding="utf-8") as fh:
            json.dump({"generated_at": __import__("datetime").date.today().isoformat(),
                       "note": "证据只锚 ps_override、锚不到卡片正文的记录集合（循环证据棘轮基线）",
                       "ps_only_total": len(ids), "ps_only_ids": ids},
                      fh, ensure_ascii=False, indent=1)
        print(f"  ✓ 已登记存量 {len(ids)} 条为基线 → {os.path.basename(EVID_BASE_F)}"
              f"（此后新增「只锚 ps」的记录直接 FAIL）")
        return 0

    if not args.self_test:
        errs, warn, stats = validate(schema, nodes_doc, lex_doc, gold)
        # HR-7：带外索引与业务轴真值表对账。缺陷计入 FAIL，画像分散只给 WARN（需人裁定）
        try:
            import derive_biz_fields as hr7
            h_errs, h_review, h_registered = hr7.summarize()
            errs += h_errs
            if h_registered:
                warn.append(f"[HR7-DECLARED] 已登记 playbook 待建 Skill 缺口 {h_registered} 条"
                            f"（棘轮：新增未登记的坏引用会直接 FAIL）")
            warn += [f"{x}（需裁定，非缺陷）" for x in h_review]
        except Exception as exc:  # 差分器本身跑不起来不是「通过」
            errs.append(f"[HR7-INPUT] 差分器执行失败：{type(exc).__name__}: {exc}")
        # 卡片结构：模块标题层级 / frontmatter 必填键 / 五模块齐全（棘轮）
        # 层级错误容忍度 0 —— 它等于"这一节在线上整块消失"，不是可登记的缺口
        try:
            import card_structure
            base_f = card_structure.BASELINE_F
            baseline = None
            if os.path.exists(base_f):
                with open(base_f, encoding="utf-8") as fh:
                    baseline = json.load(fh)
            cs_errs, cs_warns, cs_stats = card_structure.summarize(card_structure.scan(VAULT), baseline)
            errs += cs_errs
            warn += cs_warns
            for k, v in cs_stats.items():
                stats[f"card_{k}"] = v
        except Exception as exc:  # 检查器跑不起来不是「通过」
            errs.append(f"[CARD-STRUCTURE-INPUT] 结构检查执行失败：{type(exc).__name__}: {exc}")
        # P3 投影 ↔ 真值表对账：站点 business_axis 的数字必须能由本表复算出来（比对两边都取自 stats）
        p_errs, p_warns = check_projection(stats, int(stats.get("nodes") or 0), REPORT_F)
        errs += p_errs
        warn += p_warns
        for k, v in stats.items():
            print(f"  stat {k:16s} = {v}")
        for w in warn:
            print("  WARN", w)
        if errs:
            print(f"\n  ✗ FAIL {len(errs)} 项：")
            for e in errs:
                print("    -", e)
            return 1
        print(f"\n  ✓ PASS 业务分类轴资产自洽（{stats['nodes']} 节点 / "
              f"{stats['lexicon']} 词表 / {stats['gold']} 金标准）")
        return 0

    print("  self-test：逐类注入违规，断言门禁变红")
    mutations = [
        ("节点数", lambda s, n, l, g: n["nodes"].pop()),
        ("域计数", lambda s, n, l, g: n["domains"][0].__setitem__("node_count", 99)),
        ("节点必填字段", lambda s, n, l, g: n["nodes"][0].__setitem__("deliver", "")),
        ("role_node 枚举", lambda s, n, l, g: n["nodes"][0].__setitem__("role_node", "C-999")),
        ("lead_agt 越界", lambda s, n, l, g: n["nodes"][0].__setitem__("lead_agt", "AGT-051")),
        ("role_gaps 清单", lambda s, n, l, g: s["role_gaps"]["unmapped_nodes"].pop()),
        ("检索范围外", lambda s, n, l, g: n["nodes"][0].__setitem__("scope_status", "nope")),
        ("词表键集合", lambda s, n, l, g: l["lexicon"].pop("TP-08")),
        ("词表双语下限", lambda s, n, l, g: l["lexicon"].__setitem__("SP-05", ["复盘"])),
        ("词表交叉污染", lambda s, n, l, g: l["lexicon"]["IO-05"].append("A/B 实验")),
        ("价值流枚举", lambda s, n, l, g: s["value_streams"].pop("CVS-02")),
        ("金标准卡片存在", lambda s, n, l, g: g["labels"].__setitem__("Skill-Nope-XYZ", {
            "method_domain": "01-因果推断", "expected_lane": "bvs",
            "expected_biz_primary": "AD-07", "expected_role_node": "C-038",
            "rationale": "x"})),
        ("金标准 role 派生冲突", lambda s, n, l, g: g["labels"]["Skill-CUPED-Variance-Reduction"].__setitem__(
            "expected_role_node", "C-044")),
        ("金标准空主节点+ bvs", lambda s, n, l, g: g["labels"]["Skill-CUPED-Variance-Reduction"].__setitem__(
            "expected_biz_primary", None)),
        ("金标准方法域错标", lambda s, n, l, g: g["labels"]["Skill-CUPED-Variance-Reduction"].__setitem__(
            "method_domain", "13-广告分析")),
    ]
    import copy
    # 地图级变异：把 skill_biz_map.yaml 改坏后指到临时副本，验证 MAP-* 检查真的会红
    map_base = None
    if os.path.exists(MAP_F):
        with open(MAP_F, encoding="utf-8") as fh:
            map_base = yaml.safe_load(fh) or {}
    map_mut = []
    if map_base and map_base.get("skills"):
        # tag 无默认值：曾经默认 tag="*"，于是「任一检查变红」都算这一类抓到了，
        # 四条注入实际上一直红在邻居身上（NOPRIM 红在 HEADER、EVID 红在 QUOTE……）。
        def mk(label, key, fn, tag):
            d = copy.deepcopy(map_base)
            fn(d["skills"])
            # 变异夹具按进程隔离：两个 self-test 并发时共用 /tmp/map_mut_<key>.yaml
            # 会互相覆盖，读到的可能是对方的地图 → 结论不可信
            path = f"/tmp/map_mut_{os.getpid()}_{key}.yaml"
            with open(path, "w", encoding="utf-8") as fh:
                yaml.safe_dump(d, fh, allow_unicode=True, sort_keys=False)
            map_mut.append((label, path, tag))

        # 变异目标必须按「属性」挑，不能按字典顺序挑第 1 条：
        # 地图增长后第 1 条曾是 bvs、现在是 cvs，于是"bvs 缺主节点""role 手填偏离"两个变异
        # 变成合法值 → 门禁没反应，self-test 从 23/23 悄悄掉到 21/23。
        sk0 = map_base["skills"]
        def pick(pred, why):
            hit = next((k for k in sorted(sk0) if pred(sk0[k])), None)
            if not hit:
                print(f"    ! 跳过变异「{why}」：地图里没有满足属性的条目，无法注入（这不是通过）")
            return hit

        bvs_id = pick(lambda v: v.get("lane") == "bvs", "bvs 记录")
        llm_id = pick(lambda v: v.get("label_source") == "llm", "llm 标注记录")
        tgt = bvs_id or next(iter(sorted(sk0)))
        ev_tgt = llm_id or tgt
        # tag 必须钉 [MAP-NOSKILL]：这条变异新增了一条记录，头部自述随即不符，
        # 若沿用 mk() 的默认 tag="*"，本类会红在 [MAP-HEADER] 上而 NOSKILL 是否有效无人知晓。
        mk("地图·幽灵卡片", "ghost",
           lambda sk: sk.__setitem__("Skill-Does-Not-Exist", {"lane": "bvs", "biz_primary": "CO-03"}),
           "[MAP-NOSKILL]")
        if bvs_id:
            # 钉 [MAP-HR2] 而非按名字猜：lane=bvs 缺 biz_primary 由 HR2 判，标签名与检查名不同
            mk("地图·bvs缺主节点", "noprim",
               lambda sk, i=bvs_id: sk[i].__setitem__("biz_primary", None), "[MAP-HR2]")
            mk("地图·role_node 手填偏离", "derive",
               lambda sk, i=bvs_id: sk[i].__setitem__("role_node", "C-018"), "[MAP-DERIVE]")
        mk("地图·证据引用造假", "evid",
           lambda sk, i=ev_tgt: sk[i].__setitem__("evidence_refs", ["这句原文根本不存在于任何文件"]),
           "[MAP-HR4]")

        # 证据锚定两类：目标必须按「当前能锚回卡片正文」这个属性挑，否则注入的是合法值、
        # 门禁不反应，self-test 会像历史上那样从 N/N 悄悄掉到 N-2/N。
        ps_yaml, _diverge = load_ps_map()

        def _card_txt(sid):
            d = (map_base["skills"].get(sid) or {}).get("method_domain")
            p = os.path.join(VAULT, d, sid + ".md") if d else ""
            return open(p, encoding="utf-8", errors="replace").read() if d and os.path.exists(p) else ""

        anch_id = next((k for k in sorted(sk0)
                        if (sk0[k].get("evidence_refs") or [])
                        and ps_yaml.get(k)
                        and all(q in _card_txt(k) for q in sk0[k]["evidence_refs"])), None)
        if anch_id:
            def _make_ps_only(sk, i=anch_id):
                sk[i]["evidence_refs"] = [str(ps_yaml.get(i))[:80]]
            mk("地图·证据只锚 ps（新增循环）", "psonly", _make_ps_only, "[MAP-EVID-PS-ONLY]")

            def _add_stray_quote(sk, i=anch_id):
                q = sk[i]["evidence_refs"][0]
                sk[i]["evidence_refs"] = ['"' + q + '"']
            mk("地图·证据串带裸引号", "quote", _add_stray_quote, "[MAP-EVID-QUOTE]")

            # 截到第一个逗号：句子仍是卡片原文的子串（HR-4 不会响），只破坏「自足」这一条，
            # 从而证明 TRUNC 判据本身有效，而不是搭了 HR-4 的便车。
            trunc_tgt = next((k for k in sorted(sk0)
                              if (sk0[k].get("evidence_refs") or [])
                              and '，' in sk0[k]["evidence_refs"][0]
                              and sk0[k]["evidence_refs"][0] in _card_txt(k)), None)
            if trunc_tgt:
                def _truncate(sk, i=trunc_tgt):
                    q = sk[i]["evidence_refs"][0]
                    sk[i]["evidence_refs"] = [q[:q.index('，') + 1]]
                mk("地图·证据句子被截成悬空子句", "trunc", _truncate, "[MAP-EVID-TRUNC]")
            else:
                print("    ! 跳过变异「证据句子截断」：找不到含逗号且可锚卡片的记录（这不是通过）")
        else:
            print("    ! 跳过变异「证据只锚 ps」与「裸引号」：找不到可锚卡片的记录（这不是通过）")
        mk("地图·辅标签越界", "sec",
           lambda sk, i=tgt: sk[i].__setitem__("biz_secondary", ["IO-01", "IO-02", "IO-03", "IO-06"]),
           "[MAP-SEC]")
        integ_tgt = tgt
        mk("地图·integrity 手填造假", "integ", lambda sk, i=integ_tgt: sk[i].__setitem__("card_integrity", "thin"),
            "[MAP-INTEG]")
        stub_scan = card_integrity.scan(VAULT)
        stub_id = next((k for k, v in stub_scan.items()
                        if v["integrity"] == "stub_prod_sync"), None)
        if stub_id:
            sd = stub_scan[stub_id]["method_domain"]
            mk("地图·空壳冒充 human 已审", "stub", lambda sk, i=stub_id, d=sd: sk.__setitem__(i, {
                "method_domain": d, "lane": "bvs", "biz_domain": d.split("-")[0],
                "biz_primary": "CO-03", "role_node": "UNMAPPED", "role_basis": "none",
                "role_fallback_agt": "AGT-022", "label_source": "human", "confidence": 1.0,
                "card_integrity": "stub_prod_sync", "evidence_refs": ["见生产站点"]}), "[MAP-HR8]")
        gold_sid = "Skill-A9-Algorithm-Sales-Velocity-Optimization"
        mk("地图·与金标准冲突", "gold", lambda sk, g=gold_sid: sk[g].update(
            {"biz_primary": "IO-01", "role_node": "UNMAPPED", "role_basis": "none",
             "role_fallback_agt": "AGT-007"}), "[MAP-GOLD]")

        # 头部变异必须走整篇级夹具：mk() 只改 d["skills"]，够不到 adjudicated_total 这类顶层键，
        # 复用它来注入的话，[MAP-HEADER] 的「变红」其实是别的变异顺带造成的巧合。
        def mkh(label, key, fn, tag):
            d = copy.deepcopy(map_base)
            fn(d)
            path = f"/tmp/map_mut_{os.getpid()}_{key}.yaml"
            with open(path, "w", encoding="utf-8") as fh:
                yaml.safe_dump(d, fh, allow_unicode=True, sort_keys=False)
            map_mut.append((label, path, tag))
        # 只让 adjudicated_total 落后 1 条，skills 与另两个 lane 计数保持自洽
        # → 变红只能来自头部比对本身，而不是搭 lane 不符的便车（同 trunc 那次的取证思路）。
        mkh("地图·头部自述陈旧", "hdr",
            lambda d: d.__setitem__("adjudicated_total", len(d.get("skills") or {}) - 1),
            "[MAP-HEADER]")
    red = 0
    for name, fn in mutations:
        s2, n2, l2, g2 = (copy.deepcopy(x) for x in (schema, nodes_doc, lex_doc, gold))
        try:
            fn(s2, n2, l2, g2)
        except Exception as exc:  # noqa
            print(f"    ! {name}: 变异本身失败 {exc}")
            continue
        errs, _, _ = validate(s2, n2, l2, g2)
        ok = bool(errs)
        red += ok
        print(f"    {'✓ 变红' if ok else '✗ 漏网'} {name}: {errs[0][:96] if errs else '门禁完全没反应'}")
    total_mut = len(mutations)
    for label, path, tag in map_mut:
        # 期望标记必须是具体检查名。允许 "*" 就等于允许「别的检查变红，算作这一类抓到了」。
        if not tag.startswith("[MAP-"):
            raise AssertionError(f"{label} 的期望标记不是具体检查名：{tag!r}")
        keep = MAP_F
        MAP_F = path
        try:
            e2, _, _ = validate(copy.deepcopy(schema), copy.deepcopy(nodes_doc),
                                copy.deepcopy(lex_doc), copy.deepcopy(gold))
        finally:
            MAP_F = keep
            try:
                os.remove(path)
            except OSError:
                pass
        hit = [x for x in e2 if tag in x]
        ok = bool(hit)
        red += ok
        total_mut += 1
        print(f"    {'✓ 变红' if ok else '✗ 未按预期变红（' + tag + ' 未出现）'} {label}: "
              f"{hit[0][:92] if hit else (e2[0][:92] if e2 else '门禁完全没反应')}")
    # HR-7 自测：注入一条「未登记的坏引用」到 playbook steps，断言差分器把它算成缺陷。
    # 不碰磁盘上的 playbooks_data.py——只在进程内换掉列表，跑完立即还原。
    try:
        import copy
        import derive_biz_fields as hr7
        import playbooks_data as PD
        before, _, _ = hr7.summarize()
        probe = copy.deepcopy(PD.TOB_PLAYBOOKS)
        probe[0]["steps"][0]["skills"].append({"id": "Skill-Selftest-Nonexistent-XYZ", "why": "自测注入"})
        keep = PD.TOB_PLAYBOOKS
        PD.TOB_PLAYBOOKS = probe
        try:
            after, _, _ = hr7.summarize()
        finally:
            PD.TOB_PLAYBOOKS = keep
        caught = [x for x in after if "Selftest-Nonexistent-XYZ" in x]
        total_mut += 1
        red += bool(caught)
        print(f"    {'✓ 变红' if caught else '✗ 漏网'} HR-7·未登记坏引用: "
              f"{caught[0][:92] if caught else f'差分器没反应（缺陷 {len(before)}→{len(after)}）'}")
        # 反向断言：还原后基线必须仍是 0 缺陷，否则上面的「变红」可能只是噪声
        print(f"    {'✓ 基线干净' if not before else '✗ 基线已有 ' + str(len(before)) + ' 条缺陷（自测结论不可信）'} "
              f"HR-7 基线缺陷数 = {len(before)}")
    except Exception as exc:  # 自测跑不起来 ≠ 通过
        total_mut += 1
        print(f"    ✗ HR-7 自测执行失败：{type(exc).__name__}: {exc}")

    # P3 投影自测：把 build-report 里的 business_axis 数字改坏，断言对账变红；
    # 并反向断言「当前站点 ↔ 真值表」本来就一致，否则上一条的变红可能只是噪声。
    try:
        import json as _json
        _, _, base_stats = validate(copy.deepcopy(schema), copy.deepcopy(nodes_doc),
                                    copy.deepcopy(lex_doc), copy.deepcopy(gold))
        b_errs, b_warns = check_projection(base_stats, int(base_stats.get("nodes") or 0), REPORT_F)
        rep = {}
        if os.path.exists(REPORT_F):
            rep = _json.loads(open(REPORT_F, encoding="utf-8").read())
        ba = rep.get("business_axis") if isinstance(rep, dict) else None
        total_mut += 1
        if not isinstance(ba, dict) or ba.get("status") != "built":
            print("    ! 跳过变异「P3·投影与真值表分叉」：当前 build-report 里没有已建成的 "
                  "business_axis，注入无意义（**这不是通过**）——用带 P3 的构建重建 playbook/ 后重跑")
        else:
            probe = copy.deepcopy(rep)
            # 一次注入三处分叉：地图总数、岗位页数、链标注数——三个都要被抓到才算这一类通过，
            # 否则可能只比对了第一个字段（字段级漏检正是本项目 self-test 反复踩过的坑）
            injected = {"adjudicated": int(ba.get("adjudicated") or 0) + 7,
                        "roles_pages": int(ba.get("roles_pages") or 0) - 3,
                        "chain_records_total": int(ba.get("chain_records_total") or 0) + 11}
            probe["business_axis"].update(injected)
            path = f"/tmp/proj_mut_{os.getpid()}.json"
            with open(path, "w", encoding="utf-8") as fh:
                _json.dump(probe, fh, ensure_ascii=False)
            m_errs, _ = check_projection(base_stats, int(base_stats.get("nodes") or 0), path)
            os.remove(path)
            caught = {k for k in injected if any(f"{k}：" in x for x in m_errs)}
            hit = sorted(caught)
            red += len(caught) == len(injected)
            print(f"    {'✓ 变红' if len(caught) == len(injected) else '✗ 漏检'} "
                  f"P3·投影与真值表分叉（注入 {len(injected)} 处）: "
                  + ("、".join(hit) if hit else "check_projection 对三处注入都没有反应"))
        print(f"    {'✓ 基线一致' if not b_errs else '✗ 基线已分叉 ' + str(len(b_errs)) + ' 条（自测结论不可信）'} "
              f"P3 站点({rep.get('generated_at', '无报告')}) ↔ 真值表")
        for w in b_warns:
            print("      （基线提示）", w)
    except Exception as exc:
        total_mut += 1
        print(f"    ✗ P3 投影自测执行失败：{type(exc).__name__}: {exc}")

    # 卡片结构自测：六类注入都要被抓到（层级 / 新增缺口 / 新增 frontmatter 缺键 /
    # ③ 里 hash() / ③ 标题未映射 / 缺 roadmap_phase），
    # 并反向断言当前基线本来就没有层级缺陷
    try:
        import card_structure
        with open(card_structure.BASELINE_F, encoding="utf-8") as fh:
            cs_base = _json.load(fh)
        scn = card_structure.scan(VAULT)
        c_errs, _, c_stats = card_structure.summarize(scn, cs_base)
        total_mut += 1
        # 按属性挑目标：必须挑"五模块齐全、层级正确、且 ③ 里本来就没有 hash() 调用"的卡，
        # 否则注入的是合法值，门禁不会红（这一课已经栽过一次：语料变长后"第 1 条"变成合法值）
        cand = [k for k, v in scn.items()
                if not v["missing_modules"] and not v["invisible_modules"]
                and not v["frontmatter_missing"] and not v.get("hash_call_lines")
                and not v.get("hash_undetermined") and not v.get("roadmap_absent")][:1]
        if not cand:
            print("    ! 跳过变异「卡片结构」：找不到干净候选卡（**这不是通过**）")
        else:
            sid = cand[0]
            import copy as _c
            inj = {
                "CARD-LEVEL": (lambda d: d[sid].__setitem__("invisible_modules", ["③"])),
                "CARD-GAP-NEW": (lambda d: d[sid].__setitem__("missing_modules", ["⑤"])),
                "CARD-FM-NEW": (lambda d: d[sid].__setitem__("frontmatter_missing", ["doc_type"])),
                "CARD-HASH-NEW": (lambda d: d[sid].__setitem__("hash_call_lines", [777])),
                "CARD-CODE3-UNMAPPED": (lambda d: d[sid].__setitem__("code3_unmapped", True)),
                "CARD-ROADMAP-NEW": (lambda d: d[sid].__setitem__("roadmap_absent", True)),
                "CARD-STUB-NEW": (lambda d: d[sid].update({"placeholder_refs": 2, "deprecated": False})),
            }
            hit = []
            for tag, fn in inj.items():
                probe = _c.deepcopy(scn)
                fn(probe)
                e, _, _ = card_structure.summarize(probe, cs_base)
                if any(x.startswith(f"[{tag}] {sid}") for x in e):
                    hit.append(tag)
            ok = len(hit) == len(inj)
            red += 1 if ok else 0
            print(f"    {'✓ 变红' if ok else '✗ 漏检'} 卡片结构（注入 {len(inj)} 类，抓到 {len(hit)}："
                  f"{'、'.join(sorted(set(inj) - set(hit))) or '无漏检'}）目标={sid}")
        lvl = [x for x in c_errs if x.startswith("[CARD-LEVEL]")]
        print(f"    {'✓ 基线无层级缺陷' if not lvl else f'✗ 基线已有 {len(lvl)} 张层级错误卡（自测结论不可信）'} "
              f"card_structure stats: invisible={c_stats['invisible_module_cards']} "
              f"gap_slots={c_stats['gap_slots']} fm_new={c_stats['frontmatter_new']} "
              f"hash_new={c_stats['hash_new']} 存量 hash 卡={c_stats['hash_cards']} "
              f"判不了={c_stats['hash_undetermined']}")
    except Exception as exc:
        total_mut += 1
        print(f"    ✗ 卡片结构自测执行失败：{type(exc).__name__}: {exc}")

    print(f"\n  self-test {red}/{total_mut} 类违规被捕获")
    if red < total_mut:
        print("  ✗ 门禁存在漏检路径，不可作为 CI 门")
        return 1
    print("  ✓ 门禁对全部注入违规变红")
    return 0


if __name__ == "__main__":
    sys.exit(main())
