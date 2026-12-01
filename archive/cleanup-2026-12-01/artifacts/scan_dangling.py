"""重测悬挂 wikilink：`[[Skill-X]]` 指向库里不存在的卡。

口径（与批 22 一致）：只看**代码块之外**的 `[[...]]`（代码里的 [[ ]] 是噪声）；目标按去 `Skill-` 前缀、
去 `|` 显示名、去 `#` 锚点后的名字比对；同名只要库里存在即算已解析。
"""
import json
import pathlib
import re
from collections import Counter

ROOT = pathlib.Path("/Users/pray/project/paper_to_skills")
V = ROOT / "paper2skills-vault"
FENCE = re.compile(r"^(`{3,})(.*)$")
WIKI = re.compile(r"\[\[([^\]\|#]+)")

stems = set()
files = {}
for q in V.rglob("Skill-*.md"):
    if "papers" in str(q):
        continue
    stems.add(q.stem)
    files.setdefault(q.stem, []).append(q)
stems_norm = {s.replace("Skill-", "").lower() for s in stems}

dangling = Counter()
where = {}
for stem, paths in files.items():
    for p in paths:
        if "00-知识库" in str(p):        # 嵌套版本分叉副本不参与线上构建口径
            continue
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
                if t in stems or t.replace("Skill-", "").lower() in stems_norm:
                    continue
                dangling[t] += 1
                where.setdefault(t, []).append(stem)

out = ROOT / "artifacts/p5-dangling-links-2026-10-03.json"
out.write_text(json.dumps({
    "rule": "代码块外的 [[目标]]，库里没有同名卡（去 Skill- 前缀/大小写归一）即算悬挂；只统计站点构建会扫的卡",
    "kinds_dangling": len(dangling),
    "refs_total": sum(dangling.values()),
    "top": [{"target": t, "refs": c, "cited_by": where[t][:6]} for t, c in dangling.most_common(40)],
    "all": {t: {"refs": c, "cited_by": where[t]} for t, c in sorted(dangling.items())},
}, ensure_ascii=False, indent=1), encoding="utf-8")
print("悬挂 %d 种 / %d 处 → %s" % (len(dangling), sum(dangling.values()), out))
for t, c in dangling.most_common(15):
    print("   %-52s %d 处  被 %s" % (t[:50], c, ", ".join(s.replace("Skill-", "") for s in where[t][:3])))
