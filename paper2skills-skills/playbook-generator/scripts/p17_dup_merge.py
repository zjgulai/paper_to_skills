#!/usr/bin/env python3
"""改名重复卡的合并执行器（默认 dry-run）。

流程（每对）：
1. 算退役卡的**独有增量**：③ 函数名、正文状态码、① 小节标题、论文号、④ 链接——
   这些直接删就会丢，必须先并进保留卡（P0 归档分叉卡时"3 张先摘回实质增量"是同一条教训）。
2. 备份两张卡 + 五份配置，记录退役卡 ④ 出边（断言 4）。
3. 保留卡 ① 追加「合并说明」小节 + ④ 并入缺失链接（去重、跳过指向退役卡自己）。
4. 退役卡移到 archive，vault 删除；全库 [[链接]] 重指向保留卡（带自引用守卫）。
5. 真值表 / ps_override / handbook_map / risk_events / agents_data 同步。

`--apply` 才写盘。写完请重跑：门禁 → 自测 → check_internal_links → build → 基线。
"""
import json
import os
import re
import shutil
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
SCRIPTS = os.path.join(ROOT, "paper2skills-skills/playbook-generator/scripts")
CONFIG = os.path.join(SCRIPTS, "config")
VAULT = os.path.join(ROOT, "paper2skills-vault")
ARCHIVE = os.path.join(ROOT, "archive", "p17-dup-merge-2026-10-02")


def card_path(sid, allow_missing=False):
    hits = [os.path.join(dp, fn) for dp, _d, fs in os.walk(VAULT)
            if os.sep + "papers" not in dp for fn in fs if fn == sid + ".md"]
    if len(hits) != 1 and not allow_missing:
        raise SystemExit("✗ %s 命中 %d 份，先停下" % (sid, len(hits)))
    return hits[0] if hits else None


def prose(text):
    return re.sub(r"```.*?```", "", text, flags=re.S)


def funcs(text):
    return set(re.findall(r"^\s*def\s+([A-Za-z_]\w*)", text, re.M))


def codes(text):
    """判定码只认**代码块里**出现的大写常量。
    早先这里扫正文，于是把系统名（ATLAS）、会议名（EMNLP）、单位（FLOPS）、
    甚至十六进制色值（FF6B35）当成"原卡定义的判定码"写进保留卡——
    那是在宣称一个验证不了的交付物。"""
    code_only = "\n".join(re.findall(r"```python\n(.*?)\n```", text, re.S))
    return set(re.findall(r"\b[A-Z][A-Z0-9_]{4,}\b", code_only))


def headings(text):
    sec = text.split("## ①", 1)[1].split("## ②", 1)[0] if "## ①" in text else ""
    return [h.strip() for h in re.findall(r"^###\s+(.+)$", sec, re.M)]


def links_in(text):
    return [l.strip() for l in re.findall(r"\[\[([^\]|#]+)", prose(text))]


def arxiv(text):
    return set(re.findall(r"\b\d{4}\.\d{4,5}\b", text))


def out_edges(sid):
    g = json.load(open(os.path.join(ROOT, "playbook", "assets", "graph-data.json"), encoding="utf-8"))
    return [(e["type"], e["target"]) for e in g.get("links", []) if e["source"] == sid]


def delta(retire_txt, keep_txt):
    return {
        "funcs": sorted(funcs(retire_txt) - funcs(keep_txt)),
        "codes": sorted(codes(retire_txt) - codes(keep_txt) - codes(" ".join(headings(retire_txt)))),
        "headings": [h for h in headings(retire_txt) if not any(h in k for k in headings(keep_txt))],
        "arxiv": sorted(arxiv(retire_txt) - arxiv(keep_txt)),
        "links": [l for l in links_in(retire_txt) if l not in links_in(keep_txt)][:12],
    }


def merge_block(sid, keep_sid, d, lines):
    bullets = []
    if d["headings"]:
        bullets.append("- 原卡展开的角度：" + "、".join("`%s`" % h for h in d["headings"][:6]))
    if d["funcs"]:
        bullets.append("- 原卡的实现入口：" + "、".join("`%s()`" % f for f in d["funcs"][:8]))
    if d["codes"]:
        bullets.append("- 原卡定义的判定码：" + "、".join("`%s`" % c for c in d["codes"][:8]))
    if d["arxiv"]:
        bullets.append("- 原卡引用而本卡未记的论文号：" + "、".join(d["arxiv"]))
    if not bullets:
        bullets.append("- 原卡没有本卡未覆盖的结构性内容（小节、函数、判定码、论文号均已在），"
                       "差异只是行文与措辞")
    return ("\n\n### 与 `%s` 合并（2026-10-02）\n\n"
            "原 `%s`（%d 行）与本卡交付同一件东西，已并入本卡后退役，关系与引用一并转到这里。"
            "并进来时逐项核对过的独有内容：\n%s\n"
            % (sid.replace("Skill-", ""), sid.replace("Skill-", ""), lines, "\n".join(bullets)))


def add_links(text, new_links, retire_sid):
    if "## ④" not in text or not new_links:
        return text, 0
    head, tail = text.split("## ④", 1)
    sec = "## ④" + tail
    nxt = re.split(r"\n##\s*[⑤]", sec)[0]
    existing = set(links_in(sec))
    add = ["- **延伸**：[[%s]]（由 `%s` 合并转入）" % (l, retire_sid.replace("Skill-", ""))
           for l in new_links if l not in existing and not l.startswith(retire_sid)]
    if not add:
        return text, 0
    sec = sec.rstrip("\n") + "\n" + "\n".join(add) + "\n"
    return head + sec, len(add)


def retarget_links(retire_sid, keep_sid):
    n = 0
    for dp, _d, fs in os.walk(VAULT):
        if os.sep + "papers" in dp:
            continue
        for fn in fs:
            if not fn.endswith(".md"):
                continue
            p = os.path.join(dp, fn)
            t = open(p, encoding="utf-8").read()
            if "[[" + retire_sid not in t:
                continue
            if fn[:-3] == retire_sid:
                continue
            new = t.replace("[[" + retire_sid, "[[" + keep_sid)
            new = re.sub(r"\[\[%s\]\]" % keep_sid, lambda m: m.group(0), new)
            open(p, "w", encoding="utf-8").write(new)
            n += len(re.findall(r"\[\[" + re.escape(retire_sid), t))
    return n


def run_code3(path):
    """保留卡被改过 ①/④，必须确认 ③ 仍能跑（断言 3：跑的就是页面上那份）。"""
    import subprocess
    import tempfile
    text = open(path, encoding="utf-8").read()
    m = re.search(r"```python\n(.*?)\n```", text, re.S)
    if not m:
        return False, "无 ③ 代码块"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f:
        f.write(m.group(1) + "\n")
        tmp = f.name
    r = subprocess.run([sys.executable, tmp], capture_output=True, text=True)
    # 只断言"跑得通"；[✓] 是否在**第一个**块里另算（全库 61 张卡的标记落在后续块里，属既有缺陷，不该挡合并）
    os.unlink(tmp)
    last = ((r.stdout + r.stderr).strip().splitlines() or [""])[-1]
    return r.returncode == 0, ("[✓] 在第一个块" if "[✓]" in (m.group(1)) else "标记在别的块（既有 61 张同类）") + " | " + last[:60]


def _block_bounds(lines, key, indent):
    """返回缩进 indent 下 key: 这个条目占的行区间 [i, j)。"""
    pat = re.compile(r"^ {%d}%s\s*:" % (indent, re.escape(key)))
    for i, ln in enumerate(lines):
        if pat.match(ln):
            j = i + 1
            nxt = re.compile(r"^ {0,%d}\S" % indent)
            while j < len(lines) and not nxt.match(lines[j]):
                j += 1
            return i, j
    return None


def sync_configs(pairs):
    """pairs = [(retire_id, keep_id)]。逐文件删条目 / 改指向，全部按行操作，不整篇 re-dump。"""
    log = []
    # 1) 真值表 + handbook map：整块删除
    for fn in ("skill_biz_map.yaml", "skill_handbook_map.yaml"):
        p = os.path.join(CONFIG, fn)
        raw = open(p, encoding="utf-8").read()
        lines = raw.splitlines(keepends=True)
        removed = 0
        for r, _k in pairs:
            for ind in (2, 0):
                b = _block_bounds(lines, r, ind)
                if b:
                    removed += len(lines[b[0]:b[1]])
                    del lines[b[0]:b[1]]
                    break
        open(p, "w", encoding="utf-8").write("".join(lines))
        log.append("%s 删除 %d 行" % (fn, removed))
    # 2) ps_override：单行删除
    p = os.path.join(CONFIG, "skill_ps_override.yaml")
    lines = open(p, encoding="utf-8").read().splitlines(keepends=True)
    keep_ids = {r for r, _k in pairs}
    out = [ln for ln in lines if ln.split(":", 1)[0].strip() not in keep_ids]
    open(p, "w", encoding="utf-8").write("".join(out))
    log.append("skill_ps_override.yaml 删除 %d 行" % (len(lines) - len(out)))
    # 3) 风险事件：改指向保留卡，同块内重复条目去掉
    p = os.path.join(CONFIG, "risk_events_ontology.yaml")
    raw = open(p, encoding="utf-8").read()
    n_rep = 0
    for r, k in pairs:
        n_rep += raw.count(r)
        raw = raw.replace(r, k)
    lines = raw.splitlines(keepends=True)
    out, seen_block, removed = [], set(), 0
    for ln in lines:
        m = re.match(r"^(\s*)-\s*([\"']?)(Skill-[^\s\"']+)\2\s*$", ln)
        if m and (ln.strip() in seen_block):
            removed += 1
            continue
        if m:
            seen_block = set()
            seen_block.add(ln.strip())
        elif re.match(r"^\s*\S", ln) and ":" in ln and not m:
            seen_block = set()
        out.append(ln)
    open(p, "w", encoding="utf-8").write("".join(out))
    log.append("risk_events_ontology.yaml 改指向 %d 处 / 去重删 %d 行" % (n_rep, removed))
    # 4) agents_data.py：改指向 + linked_skills 列表内去重
    p = os.path.join(CONFIG, "agents_data.py")
    raw = open(p, encoding="utf-8").read()
    n_rep = 0
    for r, k in pairs:
        n_rep += raw.count(r)
        raw = raw.replace(r, k)

    def dedupe(m):
        items = re.findall(r'"([^"]+)"', m.group(1))
        kept = list(dict.fromkeys(items))
        return "linked_skills=[" + ", ".join('"%s"' % x for x in kept) + "]"

    raw, n_list = re.subn(r"linked_skills=\[(.*?)\]", dedupe, raw, flags=re.S)
    open(p, "w", encoding="utf-8").write(raw)
    log.append("agents_data.py 改指向 %d 处 / linked_skills 去重处理 %d 个列表" % (n_rep, n_list))
    return log


def main():
    apply_ = "--apply" in sys.argv
    limit = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else 0
    draft = json.load(open(os.path.join(ROOT, "artifacts", "p17-dup-adjudication-draft.json"),
                           encoding="utf-8"))
    decs = [d for d in draft["decisions"] if d["confidence"].startswith("高")]
    if limit:
        decs = decs[:limit]
    print("高置信 %d 组（本轮 %d 组）%s" % (
        len([d for d in draft["decisions"] if d["confidence"].startswith("高")]), len(decs),
        "" if apply_ else "（dry-run，不写盘）"))
    ws = []
    if apply_:
        for sub in ("backup/retired", "backup/keep", "config"):
            os.makedirs(os.path.join(ARCHIVE, sub), exist_ok=True)
        for fn in ("skill_biz_map.yaml", "skill_ps_override.yaml", "skill_handbook_map.yaml",
                   "risk_events_ontology.yaml", "agents_data.py"):
            shutil.copy2(os.path.join(CONFIG, fn), os.path.join(ARCHIVE, "config", fn + ".pre-b17"))
    for d in decs:
        r, k = d["retire"], d["keep"]
        rp = card_path(r, allow_missing=True)
        kp = card_path(k)
        if rp is None:
            print("\n%s 已退役（幂等跳过），只补配置同步" % r.replace("Skill-", ""))
            continue
        rt, kt = open(rp, encoding="utf-8").read(), open(kp, encoding="utf-8").read()
        dl = delta(rt, kt)
        rec = {"retire": r, "keep": k, "retire_lines": len(rt.splitlines()),
               "keep_lines_before": len(kt.splitlines()), "delta": dl,
               "retire_out_edges": out_edges(r)}
        ws.append(rec)
        print("\n%s (%d行) → %s (%d行)" % (r.replace("Skill-", ""), rec["retire_lines"],
                                          k.replace("Skill-", ""), rec["keep_lines_before"]))
        print("   增量: 小节 %d / 函数 %d / 判定码 %d / 论文号 %d / ④ 链接 %d / ④ 出边 %d"
              % (len(dl["headings"]), len(dl["funcs"]), len(dl["codes"]), len(dl["arxiv"]),
                 len(dl["links"]), len(rec["retire_out_edges"])))
        if dl["arxiv"] and any(x.endswith("12345") for x in dl["arxiv"]):
            print("   ⚠ 退役卡带占位假号：%s —— 不并入" % [x for x in dl["arxiv"] if x.endswith("12345")])
        if not apply_:
            continue
        shutil.copy2(rp, os.path.join(ARCHIVE, "backup/retired", r + ".md"))
        shutil.copy2(kp, os.path.join(ARCHIVE, "backup/keep", k + ".md"))
        dl["arxiv"] = [a for a in dl["arxiv"] if not a.endswith("12345")]
        block = merge_block(r, k, dl, rec["retire_lines"])
        # 合并说明必须落在 ① 段内：页面只按模块抽字段，⑤ 之后追加的内容不会被投影
        if "## ②" in kt:
            head, tail = kt.rstrip("\n").split("## ②", 1)
            keep = head.rstrip("\n") + block + "\n---\n\n## ②" + tail
        else:
            keep = kt.rstrip("\n") + block + "\n"
        keep, added = add_links(keep, dl["links"], r)
        open(kp, "w", encoding="utf-8").write(keep + "\n")
        os.remove(rp)
        n = retarget_links(r, k)
        rec["keep_lines_after"] = len(keep.splitlines())
        rec["links_retargeted"] = n
        rec["④_added"] = added
        print("   ✓ 保留卡 %d→%d 行 / 入链重指向 %d 处 / ④ 并回 %d 条"
              % (rec["keep_lines_before"], rec["keep_lines_after"], n, added))
    stamp = __import__("datetime").datetime.now().strftime("%H%M%S")
    name = "p17-dup-merge-%s-%s-2026-10-02.json" % ("applied" if apply_ else "dryrun", stamp)
    outp = os.path.join(ROOT, "artifacts", name)
    json.dump({"high_confidence_pairs": len(decs), "apply": apply_, "limit": limit,
               "written_at": stamp, "rows": ws},
              open(outp, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("\n→ artifacts/%s" % name)
    if not apply_:
        return 0
    print("\n【保留卡 ③ 实跑——只拦回归，不拦既有缺陷】")
    reg, pre = [], []
    for d in decs:
        k = d["keep"]
        bpath = os.path.join(ARCHIVE, "backup/keep", k + ".md")
        ok_now, msg_now = run_code3(card_path(k))
        ok_before = run_code3(bpath)[0] if os.path.exists(bpath) else True
        if not ok_now and ok_before:
            reg.append((k, msg_now))
        elif not ok_now:
            pre.append((k, msg_now))
    print("  21 张里 ③ 跑通 %d / 合并前就坏 %d / 合并后才坏（回归）%d"
          % (len(decs) - len(reg) - len(pre), len(pre), len(reg)))
    for k, m in pre:
        print("  ⚠ 既有缺陷（本次不修，登记）：%s → %s" % (k.replace("Skill-", ""), m[:90]))
    if reg:
        for k, m in reg:
            print("  ✗ 回归 %s → %s" % (k, m))
        raise SystemExit("✗ 合并造成 ③ 回归，配置同步暂停；用 archive/p17-dup-merge-2026-10-02 回退")
    print("\n【配置同步】")
    for line in sync_configs([(d["retire"], d["keep"]) for d in decs]):
        print("  " + line)
    print("\n下一步：门禁 → 自测 → check_internal_links → 重建 → 基线 → AGENTS.md 数字实测回写")
    return 0


if __name__ == "__main__":
    sys.exit(main())
