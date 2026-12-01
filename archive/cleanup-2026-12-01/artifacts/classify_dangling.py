"""悬挂 wikilink 分类：① 假阳性（契约式提及，如 [[双括号链接]]）② 可自动重指向的别名 ③ 真缺（需建卡/登记缺口）。"""
import json
import pathlib
import re
import unicodedata
from collections import Counter

ROOT = pathlib.Path("/Users/pray/project/paper_to_skills")
V = ROOT / "paper2skills-vault"
FENCE = re.compile(r"^(`{3,})(.*)$")
WIKI = re.compile(r"\[\[([^\]\|#]+)")

CONTRACT_WORDS = {"双括号链接", "双括号", "链接", "wikilink", "wiki 链接", "…", "..."}


def norm(s):
    s = unicodedata.normalize("NFKC", s).strip()
    s = re.sub(r"^Skill-", "", s)
    return re.sub(r"[\s\-_（）()【】\[\]]+", "", s).lower()


stems, files = set(), {}
for q in V.rglob("Skill-*.md"):
    if "papers" in str(q) or "00-知识库" in str(q):
        continue
    stems.add(q.stem)
    files.setdefault(q.stem, q)
norm_map = {}
for s in stems:
    norm_map.setdefault(norm(s), []).append(s)

raw = Counter()
where = {}
for stem, p in files.items():
    text = p.read_text(encoding="utf-8", errors="replace")
    stack = None
    for ln in text.splitlines():
        m = FENCE.match(ln)
        if m:
            run, info = len(m.group(1)), m.group(2).strip()
            if stack is None:
                stack = run
            elif info == "" and run >= stack:
                stack = None
            continue
        if stack is not None:
            continue
        for tgt in WIKI.findall(ln):
            t = tgt.strip()
            if t in stems or norm(t) in norm_map:
                continue
            raw[t] += 1
            where.setdefault(t, []).append(stem)

fp = {t: c for t, c in raw.items() if norm(t) in {norm(w) for w in CONTRACT_WORDS} or len(norm(t)) < 3}
alias, real = {}, {}
for t, c in raw.items():
    if t in fp:
        continue
    # 别名判据：去掉 Skill-/-/空格后互为前缀的现有卡（保守：只认"仅差后缀/前缀词"的）
    cands = [s for s in stems if norm(t) and (norm(s).startswith(norm(t)) or norm(t).startswith(norm(s)))
             and abs(len(norm(s)) - len(norm(t))) <= 6]
    (alias if cands else real)[t] = {"refs": c, "cited_by": where[t][:6], "candidates": cands[:4]}

out = ROOT / "artifacts/p5-dangling-links-classified-2026-10-03.json"
out.write_text(json.dumps({
    "before": {"kinds": len(raw), "refs": sum(raw.values())},
    "false_positive_contract_mentions": {"kinds": len(fp), "refs": sum(fp.values()), "detail": fp},
    "alias_retargetable": {"kinds": len(alias), "refs": sum(v["refs"] for v in alias.values()), "detail": alias},
    "genuinely_missing": {"kinds": len(real), "refs": sum(v["refs"] for v in real.values()), "detail": real},
}, ensure_ascii=False, indent=1), encoding="utf-8")
print("原始 %d 种/%d 处 → 假阳性 %d/%d ｜ 可别名重指向 %d/%d ｜ 真缺 %d/%d"
      % (len(raw), sum(raw.values()), len(fp), sum(fp.values()),
         len(alias), sum(v["refs"] for v in alias.values()),
         len(real), sum(v["refs"] for v in real.values())))
print("\n假阳性：", list(fp)[:8])
print("\n可别名重指向（前 12）：")
for t, v in list(alias.items())[:12]:
    print("   %-46s → %s" % (t.replace("Skill-", ""), [c.replace("Skill-", "") for c in v["candidates"]]))
