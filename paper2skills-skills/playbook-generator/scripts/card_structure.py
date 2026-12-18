#!/usr/bin/env python3
"""卡片**结构**检查（与内容完整性分开）：模块标题层级、五模块齐全、frontmatter 必填键。

为什么单独一个模块：页面投影器**只认二级标题**。`#### ① 算法原理` 这种写法
在 vault 里内容是真的、搜索也搜得到，但线上那一节整块消失——
2026-10-02 实测 9 张卡因此隐身（`Skill-Navier-Stokes-Warehouse` 的「多孔介质」等）。
所以层级错误按缺陷计（容忍 0），而"缺某个模块"是内容缺口，
按棘轮处理：已登记的只出 WARN，**新增**的直接 FAIL。

用法：
    python3 card_structure.py                 # 打印现状
    python3 card_structure.py --write-baseline  # 把当前缺口固化为棘轮基线
"""
import argparse
import json
import os
import re
import sys

MODULES = "①②③④⑤"
MODULE_NAMES = {"①": "算法原理", "②": "母婴出海应用案例", "③": "代码模板",
                "④": "技能关联", "⑤": "商业价值评估"}
FRONTMATTER_REQUIRED = ("title", "doc_type", "module", "topic")
ROADMAP_KEY = "roadmap_phase"
HDR = re.compile(r"(?m)^(#{1,6})[ \t]*([①-⑤])[ \t]*(\S[^\n]*?)[ \t]*$")
BASELINE_F = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config",
                          "card_structure_baseline.json")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
VAULT = os.path.join(ROOT, "paper2skills-vault")


def _fm_text(text):
    """YAML frontmatter 正文（不含两条 `---`）；没有完整开闭栏则返回 None。

    与 `builders/page_shell.py:frontmatter_block` 同一口径——键的存在性必须按**整段**判，
    不能按 `content[:600]` 的字符窗口判（窗口把长 frontmatter 的键挤出窗外）。
    """
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return None
    end = next((i for i in range(1, len(lines)) if lines[i].strip() == "---"), None)
    return "\n".join(lines[1:end]) if end is not None else None


def _fm_keys(text):
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return None
    end = next((i for i in range(1, len(lines)) if lines[i].strip() == "---"), None)
    if end is None:
        return None
    keys = set()
    for l in lines[1:end]:
        m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\s*:", l)
        if m:
            keys.add(m.group(1))
    return keys


NUM = re.compile(r"\d+(?:[.,]\d+)?%?")
# prod-sync 占位语句：站点正文就是从这些卡投影的，占位即空壳，不构成第二数据源。
PLACEHOLDER = re.compile(r"见生产站点|已从生产站点同步")


def placeholder_refs(text):
    """正文里「见生产站点 / 已从生产站点同步」占位语句的处数（③ 里假 print 也算）。"""
    return len(PLACEHOLDER.findall(text))


def code3_block(text):
    """③ 里**站点真正会渲染成代码区的那一块**。

    刻意复用生成器自己的实现（`section_map` + 第一个围栏块 + 闭栏长度规则），
    不在这里再写一遍抽取逻辑——本仓库已经两次因为「我的口径 ≠ 页面抽的那一块」得出过假结论。
    取不到就抛错，绝不静默当成「没有缺陷」。
    """
    sys.path.insert(0, HERE)
    import build_playbook as BP

    body = BP.parse_frontmatter(text)[1]
    return BP.extract_first_code_block(BP.section_map(body).get("code", ""))


def hash_calls_in_code3(text):
    """③ 执行块里内建 `hash()` 的调用行号（AST 判定，注释与 docstring 里的字样不算）。

    为什么要管这个：CPython 对 str/bytes 的 `hash()` 按进程加盐（PYTHONHASHSEED），
    用它播种或分桶的卡片，**同一段代码在不同进程里给出不同结论**。
    实测对照：三个 PYTHONHASHSEED 各跑一遍比输出的 20 张不稳定卡，AST 全部命中（零漏判）；
    AST 另多报 7 张——那些是真的调用了 hash()、只是当前夹具下输出恰好没变，属于同类隐患。
    判据要的是「不漏」，所以取 AST 这一侧。
    """
    import ast

    block = code3_block(text)
    if not block.strip():
        return [], False
    try:
        tree = ast.parse(block)
    except SyntaxError:
        return [], True          # 解析不了＝判不了，单独出声，不算通过
    lines = [n.lineno for n in ast.walk(tree)
             if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "hash"]
    return sorted(set(lines)), False


def header_only_numbers(text):
    """首屏 blockquote 里出现、但 ①② 正文里一次都没有的数字。

    卡片首屏那段（反直觉来源 / 桥梁 / 依据）**不进页面投影**，③ 又只渲染前 60 行，
    所以"把实测锚点只写在首屏"等于该卡最关键的数字在线上看不见。这里只做提示，不判缺陷。
    """
    i1 = re.search(r"(?m)^## ①", text)
    if not i1:
        return []
    head, rest = text[:i1.start()], text[i1.start():]
    i4 = re.search(r"(?m)^## [④⑤]", rest)
    visible = rest[:(i4.start() if i4 else len(rest))]
    out = []
    # 文献标识符不是测量值，先抹掉再取 token：DOI 全形（10.1016/j.xxx、10.1145/3797121）
    # 与章节引用（§4.3）
    head_no_ref = re.sub(r"\d{1,2}\.\d{4,5}/\S*|§\s*\d+\.\d+", " ", head)
    for tok in sorted(set(NUM.findall(head_no_ref))):
        # 只认"像测量值"的记号（带小数点或百分号），日期/年份/页码这类不进这条账
        if not re.search(r"[.,]\d|%", tok) or re.fullmatch(r"\d{4}\.\d{4,5}", tok):
            continue   # 排除 arXiv 号，它不是测量值
        if tok not in visible:
            out.append(tok)
    return out


def code3_unmapped(text):
    """有 `## ③ …` 二级标题，但站点**不把它认作代码段** → 页面没有代码区。

    站点的段落归属靠 `SECTION_KEYS` 的标题词表（「代码模板」「完整可运行」），
    写成 `## ③ 代码实现` 这种同义说法，卡片在 vault 里代码是齐的、门禁也判五模块齐全，
    但线上整块代码不显示——属"内容在 vault 有、页面上没有"的第三成因（前两种是层级与截断）。
    """
    sys.path.insert(0, HERE)
    import build_playbook as BP

    has_h3 = any(n == "③" and len(h) == 2 for h, n, _lbl in HDR.findall(text))
    if not has_h3:
        return False
    body = BP.parse_frontmatter(text)[1]
    return "code" not in BP.section_map(body)


def scan_card(text):
    """单卡结构体检。返回 dict，全部可复现、不依赖 LLM。"""
    fm = _fm_keys(text)
    heads = [(len(h), n, lbl) for h, n, lbl in HDR.findall(text)]
    by = {}
    for lvl, n, lbl in heads:
        by.setdefault(n, []).append(lvl)
    # 二级标题存在即视为该模块可投影；只有低层级标题＝内容在页面上隐身
    invisible = sorted(n for n, lv in by.items() if not any(l == 2 for l in lv))
    missing = sorted(n for n in MODULES if n not in by)
    fm_missing = sorted(k for k in FRONTMATTER_REQUIRED if fm is None or k not in fm)
    rp_absent = bool(fm is not None) and ROADMAP_KEY not in fm
    # 缺字段的成因分两类，写进基线做凭据（实测 66 张 = 48 + 18，逐条来源见下）：
    # prod-sync 空壳没有内容可承接生命周期；其余是 2026-07/08/11 的老卡，没有同族先例。
    rp_reason = ""
    if rp_absent:
        fm_src = re.search(r"(?m)^source\s*:\s*(\S+)", _fm_text(text) or "")
        rp_reason = ("stub_prod_sync" if (fm_src and fm_src.group(1) == "prod-sync")
                     else "no_family_precedent")
    try:
        hash_lines, hash_unknown = hash_calls_in_code3(text)
        unmapped = code3_unmapped(text)
    except Exception as exc:  # noqa: BLE001  —— 判据自身坏了必须出声，不能伪装成"没有缺陷"
        hash_lines, hash_unknown = [], True
        unmapped = False
        print(f"  !! card_structure 取不到 ③ 代码块：{type(exc).__name__}: {exc}", file=sys.stderr)
    return {"invisible_modules": invisible, "missing_modules": missing,
            "frontmatter_missing": fm_missing,
            "frontmatter_absent": fm is None,
            "roadmap_absent": rp_absent,
            "roadmap_reason": rp_reason,
            "modules_found": sorted(by),
            "hash_call_lines": hash_lines,
            "hash_undetermined": hash_unknown,
            "code3_unmapped": unmapped,
            "header_only_numbers": header_only_numbers(text),
            "placeholder_refs": placeholder_refs(text),
            "deprecated": bool(re.search(r"(?m)^status\s*:\s*deprecated", _fm_text(text) or ""))}


def scan(vault_dir=VAULT):
    out = {}
    for dom in sorted(os.listdir(vault_dir)):
        dpath = os.path.join(vault_dir, dom)
        if not os.path.isdir(dpath):
            continue
        for f in sorted(os.listdir(dpath)):
            if not (f.startswith("Skill-") and f.endswith(".md")):
                continue
            try:
                text = open(os.path.join(dpath, f), encoding="utf-8", errors="replace").read()
            except OSError:
                continue
            r = scan_card(text)
            r["method_domain"] = dom
            out[f[:-3]] = r
    return out


def summarize(scn, baseline=None):
    """返回 (errs, warns, stats)。errs 非空即门禁变红。"""
    inv = {sid: r["invisible_modules"] for sid, r in scn.items() if r["invisible_modules"]}
    fm_bad = {sid: r["frontmatter_missing"] for sid, r in scn.items() if r["frontmatter_missing"]}
    gap = {sid: r["missing_modules"] for sid, r in scn.items() if r["missing_modules"]}
    hashed = {sid: r["hash_call_lines"] for sid, r in scn.items() if r.get("hash_call_lines")}
    unknown = sorted(sid for sid, r in scn.items() if r.get("hash_undetermined"))
    unmapped = sorted(sid for sid, r in scn.items() if r.get("code3_unmapped"))
    roadmap = sorted(sid for sid, r in scn.items() if r.get("roadmap_absent"))
    declared = set((baseline or {}).get("missing_cards", {}))
    new_gaps = {s: m for s, m in gap.items() if s not in declared}
    fm_declared = set((baseline or {}).get("frontmatter_cards", {}))
    fm_new = {s: v for s, v in fm_bad.items() if s not in fm_declared}
    hash_declared = set((baseline or {}).get("hash_cards", {}))
    hash_new = {s: v for s, v in hashed.items() if s not in hash_declared}
    # prod-sync 占位语句（「见生产站点」「已从生产站点同步」）：deprecated 卡留档豁免，
    # 其余按棘轮管——存量登记，新增直接 FAIL（站点即本库投影，占位没有第二数据源可兑）。
    stub = {sid: r.get("placeholder_refs", 0) for sid, r in scn.items()
            if r.get("placeholder_refs", 0) and not r.get("deprecated")}
    stub_declared = set((baseline or {}).get("stub_cards", {}))
    stub_new = sorted(set(stub) - stub_declared)
    rp_declared = set((baseline or {}).get("roadmap_cards", {}))
    rp_new = sorted(set(roadmap) - rp_declared)
    stats = {
        "cards_scanned": len(scn),
        "invisible_module_cards": len(inv),
        "frontmatter_bad_cards": len(fm_bad),
        "frontmatter_new": len(fm_new),
        "gap_cards": len(gap),
        "gap_slots": sum(len(v) for v in gap.values()),
        "new_gap_cards": len(new_gaps),
        "hash_cards": len(hashed),
        "hash_new": len(hash_new),
        "hash_undetermined": len(unknown),
        "code3_unmapped_cards": len(unmapped),
        "roadmap_absent_cards": len(roadmap),
        "roadmap_new": len(rp_new),
        "stub_cards": len(stub),
        "stub_new": len(stub_new),
    }
    errs = []
    # 层级错误容忍度恒为 0：它等于"内容在页面上整块消失"，不是可以登记的缺口
    for sid, mods in sorted(inv.items()):
        errs.append(f"[CARD-LEVEL] {sid} 的模块 {'/'.join(mods)} 没有二级标题 "
                    f"→ 该节在页面上不出现（投影器只认 `## ①`）")
    for sid, keys in sorted(fm_new.items()):
        errs.append(f"[CARD-FM-NEW] {sid} frontmatter 缺 {'/'.join(keys)}——未登记进基线，新增直接 FAIL")
    for sid, mods in sorted(new_gaps.items()):
        errs.append(f"[CARD-GAP-NEW] {sid} 缺模块 {['%s %s' % (m, MODULE_NAMES[m]) for m in mods]}"
                    f"——未登记进基线，新增内容缺口直接 FAIL")
    # 内建 hash() 在 ③ 里＝跨进程不可复现（str 的 hash 按 PYTHONHASHSEED 加盐）。
    # 容忍度恒为 0 才对，但存量 27 张不可能一次清完，所以先按棘轮管：新增直接 FAIL。
    for sid, lns in sorted(hash_new.items()):
        errs.append(f"[CARD-HASH-NEW] {sid} 的 ③ 代码块调用内建 hash()（行 {lns}）"
                    f"——str 的 hash 逐进程加盐，该卡结论不可跨进程复现；未登记进基线，新增直接 FAIL")
    # ③ 标题写法与站点词表不匹配＝代码在 vault 里、页面上整块没有，与"层级错误"同罪，容忍度 0
    for sid in unmapped:
        errs.append(f"[CARD-CODE3-UNMAPPED] {sid} 有 `## ③ …` 但站点词表不认作代码段"
                    f"→ 该卡页面没有代码区；请把标题写成「## ③ 代码模板」")
    # roadmap_phase 缺字段：站点雷达 D2 由 5 分降到 3 分（page_shell._compute_skill_radar）。
    # 存量按棘轮登记（空壳卡与无同族先例的老卡不补），新增即 FAIL。
    for sid in rp_new:
        errs.append(f"[CARD-ROADMAP-NEW] {sid} 的 frontmatter 缺 `{ROADMAP_KEY}`"
                    f"——未登记进基线，新增直接 FAIL（该字段影响站点雷达 D2：5 → 3）")
    # prod-sync 占位语句（「见生产站点」「已从生产站点同步」）：deprecated 卡留档豁免，
    # 其余按棘轮管——存量登记，新增直接 FAIL（站点即本库投影，占位没有第二数据源可兑）。
    for sid in stub_new:
        errs.append(f"[CARD-STUB-NEW] {sid} 正文仍有「见生产站点 / 已从生产站点同步」占位 {stub[sid]} 处"
                    f"——站点即本库投影，占位没有第二数据源可兑；未登记进基线，新增直接 FAIL")
    hidden = {sid: r["header_only_numbers"] for sid, r in scn.items() if len(r["header_only_numbers"]) >= 2}
    warns = [f"[CARD-ANCHORS] {len(hidden)} 张卡的实测数字只写在首屏 blockquote（页面不投影该段），"
             f"线上看不到该卡最关键的那句话；例：" + "、".join(sorted(hidden)[:3]) +
             f"（共 {sum(len(v) for v in hidden.values())} 个数字）"] if hidden else []
    if baseline:
        still_hash = sorted(hash_declared & set(hashed))
        if still_hash:
            warns.append(f"[CARD-HASH-DECLARED] 已登记 {len(still_hash)} 张卡的 ③ 调用内建 hash()"
                         f"（棘轮：只降不升；新增计入 FAIL；例：{'、'.join(still_hash[:3])}）")
        fixed_hash = sorted(hash_declared - set(hashed))
        if fixed_hash:
            warns.append(f"[CARD-HASH-CLOSED] 基线里 {len(fixed_hash)} 张已改掉 hash()，建议 "
                         f"`card_structure.py --write-baseline` 收紧棘轮")
        if unknown:
            warns.append(f"[CARD-HASH-UNKNOWN] {len(unknown)} 张卡的 ③ 抽到的块不是合法 Python"
                         f"（基本都是「第一个围栏是 bash」那几张，见 #26），hash() 判据对它们**无效**——"
                         f"这不是通过：{'、'.join(unknown[:5])}")
        still_fm = sorted(fm_declared & set(fm_bad))
        if fm_bad:
            warns.append(f"[CARD-FM-DECLARED] 已登记 frontmatter 缺键卡 {len(still_fm)} 张"
                         f"（棘轮：新增计入 FAIL）")
        still = sorted(declared & set(gap))
        if still:
            warns.append(f"[CARD-GAP-DECLARED] 已登记缺模块卡 {len(still)} 张 / "
                         f"{sum(len(gap[s]) for s in still)} 处（棘轮：只降不升；新增计入 FAIL）")
        fixed = sorted(declared - set(gap))
        if fixed:
            warns.append(f"[CARD-GAP-CLOSED] 基线里 {len(fixed)} 张已补齐，建议 "
                         f"`card_structure.py --write-baseline` 收紧棘轮")
        still_rp = sorted(rp_declared & set(roadmap))
        if still_rp:
            warns.append(f"[CARD-ROADMAP-DECLARED] 已登记缺 `{ROADMAP_KEY}` 的卡 {len(still_rp)} 张"
                         f"（棘轮：只降不升；新增计入 FAIL；例：{'、'.join(still_rp[:3])}）")
        fixed_rp = sorted(rp_declared - set(roadmap))
        if fixed_rp:
            warns.append(f"[CARD-ROADMAP-CLOSED] 基线里 {len(fixed_rp)} 张已补上 `{ROADMAP_KEY}`，建议 "
                         f"`card_structure.py --write-baseline` 收紧棘轮")
        still_stub = sorted(stub_declared & set(stub))
        if still_stub:
            warns.append(f"[CARD-STUB-DECLARED] 已登记 prod-sync 占位卡 {len(still_stub)} 张"
                         f"（棘轮：只降不升；新增计入 FAIL；例：{'、'.join(still_stub[:3])}）")
        fixed_stub = sorted(stub_declared - set(stub))
        if fixed_stub:
            warns.append(f"[CARD-STUB-CLOSED] 基线里 {len(fixed_stub)} 张已补实体，建议 "
                         f"`card_structure.py --write-baseline` 收紧棘轮")
    else:
        warns.append("[CARD-GAP] 无棘轮基线：跑 `card_structure.py --write-baseline` 固化当前缺口")
    return errs, warns, stats


def write_baseline(vault_dir=VAULT, path=BASELINE_F):
    scn = scan(vault_dir)
    gap = {sid: r["missing_modules"] for sid, r in scn.items() if r["missing_modules"]}
    fmb = {sid: r["frontmatter_missing"] for sid, r in scn.items() if r["frontmatter_missing"]}
    hashed = {sid: r["hash_call_lines"] for sid, r in scn.items() if r.get("hash_call_lines")}
    roadmap = {sid: r["roadmap_reason"] for sid, r in scn.items() if r.get("roadmap_absent")}
    stub = {sid: r.get("placeholder_refs", 0) for sid, r in scn.items()
            if r.get("placeholder_refs", 0) and not r.get("deprecated")}
    doc = {"generated_from": "card_structure.py",
           "frontmatter_cards": {k: fmb[k] for k in sorted(fmb)},
           "rule": "缺模块是内容缺口，按棘轮管：登记过的出 WARN，新增的直接 FAIL；"
                   "标题层级/frontmatter 缺陷容忍度恒为 0，不入基线。"
                   "③ 里调用内建 hash() 的卡同样按棘轮管（存量登记，新增 FAIL）——"
                   "str 的 hash 逐进程加盐，这类卡的结论不可跨进程复现",
           "roadmap_cards": {k: roadmap[k] for k in sorted(roadmap)},
           "roadmap_rule": "frontmatter 缺 roadmap_phase 的存量登记（值为成因）。"
                           "补进去的值不是自定义标签：同一批卡（带 expert_seats、created 2026-12）"
                           "带该字段的 210/210 全是 phase4，零方差，所以补字段只是补齐族内既有约定。"
                           "不补的两类：stub_prod_sync＝空壳卡没有内容可承接生命周期声明；"
                           "no_family_precedent＝2026-07/08/11 的老卡，无 expert_seats 同族可比。"
                           "缺该字段会让站点雷达 D2 从 5 降到 3（page_shell._compute_skill_radar），"
                           "新卡继续漏则直接 FAIL",
           "gap_slots": sum(len(v) for v in gap.values()),
           "hash_cards": {k: hashed[k] for k in sorted(hashed)},
           "stub_cards": {k: stub[k] for k in sorted(stub)},
           "stub_rule": "正文含「见生产站点 / 已从生产站点同步」的 stable 卡（deprecated 留档豁免）。"
                        "站点正文就是由本库投影的，这类语句没有第二数据源可兑，是空壳标记。"
                        "存量登记，新增直接 FAIL；补完实体后 --write-baseline 收紧",
           "missing_cards": {k: gap[k] for k in sorted(gap)}}
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, ensure_ascii=False, indent=1)
    with open(tmp, encoding="utf-8") as fh:
        json.load(fh)
    os.replace(tmp, path)
    return doc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write-baseline", action="store_true")
    ap.add_argument("--vault", default=VAULT)
    args = ap.parse_args()
    if args.write_baseline:
        doc = write_baseline(args.vault)
        rp = doc.get("roadmap_cards", {})
        print(f"  ✓ 基线已写入：缺模块 {len(doc['missing_cards'])} 张 / {doc['gap_slots']} 处")
        print(f"  ✓ roadmap_phase 存量登记 {len(rp)} 张"
              f"（空壳 {sum(1 for v in rp.values() if v == 'stub_prod_sync')} / "
              f"无同族先例 {sum(1 for v in rp.values() if v == 'no_family_precedent')}）")
        return 0
    scn = scan(args.vault)
    baseline = None
    if os.path.exists(BASELINE_F):
        with open(BASELINE_F, encoding="utf-8") as fh:
            baseline = json.load(fh)
    errs, warns, stats = summarize(scn, baseline)
    for k, v in stats.items():
        print(f"  stat {k:22s} = {v}")
    for w in warns:
        print("  WARN", w)
    if errs:
        print(f"\n  ✗ 结构缺陷 {len(errs)} 项：")
        for e in errs[:20]:
            print("    -", e)
        return 1
    print("\n  ✓ PASS 卡片结构（标题层级 / frontmatter / 缺口棘轮）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
