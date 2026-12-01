"""复验补写的 ②（容错版）：只允许改 ②；② 的数字必须能在 ③ 代码/实跑输出里找到。

容错要点（都是本轮踩过的坑）：逗号/下划线千分位、百分比与小数互写（91.2% ↔ 0.912）、年份不算数值。
"""
import os
import pathlib
import re
import subprocess
import sys
import tempfile

ROOT = pathlib.Path("/Users/pray/project/paper_to_skills")
sys.path.insert(0, str(ROOT / "paper2skills-skills" / "playbook-generator" / "scripts"))
import build_playbook as BP  # noqa: E402
import card_structure as CS  # noqa: E402

V = ROOT / "paper2skills-vault"
NUM = re.compile(r"\d+(?:[.,]\d+)?")


def hay_of(p):
    code = CS.code3_block(p.read_text(encoding="utf-8"))
    fd, t = tempfile.mkstemp(suffix=".py", dir=str(ROOT))
    os.close(fd)
    pathlib.Path(t).write_text(code + "\n", encoding="utf-8")
    try:
        r = subprocess.run([sys.executable, t], capture_output=True, text=True, timeout=200,
                           cwd=str(ROOT), env={**os.environ, "PYTHONPATH": str(ROOT)})
        out = r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        out = ""
    finally:
        os.unlink(t)
    return re.sub(r"[,\s_]", "", code + "\n" + out)


def variants(tok):
    x = tok.replace(",", "")
    try:
        v = float(x)
    except ValueError:
        return [x]
    return [x, ("%g" % (v / 100)), ("%g" % (v * 100)), ("%.0f" % v)]


def sections(text):
    body = BP.parse_frontmatter(text)[1]
    ms = list(re.finditer(r"(?m)^##\s+([①②③④⑤])[^\n]*$", body))
    out = {}
    for i, m in enumerate(ms):
        end = ms[i + 1].start() if i + 1 < len(ms) else len(body)
        out[m.group(1)] = body[m.start():end]
    return out


def check(stem, backup_dir):
    p = [q for q in V.rglob(stem + ".md") if "00-知识库" not in str(q)][0]
    cur = p.read_text(encoding="utf-8")
    bak = pathlib.Path(backup_dir) / p.name
    problems = []
    if bak.exists():
        so, sc = sections(bak.read_text(encoding="utf-8")), sections(cur)
        for k in "①③④⑤":
            if so.get(k, "") != sc.get(k, ""):
                problems.append("%s 节被改动" % k)
        if sc.get("②", "") == so.get("②", ""):
            problems.append("② 没变化")
        sec2 = sc.get("②", "")
    else:
        problems.append("无备份可对比")
        sec2 = sections(cur).get("②", "")
    hay = hay_of(p)
    bad = []
    for tok in sorted(set(NUM.findall(sec2))):
        s = tok.replace(",", "")
        if len(s.replace(".", "")) < 2:
            continue
        if re.fullmatch(r"(19|20)\d{2}", s):
            continue
        if any(v in hay for v in variants(tok)):
            continue
        bad.append(tok)
    if bad:
        problems.append("数字在 ③/输出里找不到：%s" % bad[:8])
    return "OK" if not problems else "；".join(problems)


if __name__ == "__main__":
    backup_dir, stems = sys.argv[1], sys.argv[2].split(",")
    bad = 0
    for s in stems:
        st = check(s.strip(), backup_dir)
        print("%-52s %s" % (s.strip().replace("Skill-", ""), st))
        bad += 0 if st == "OK" else 1
    print("\n有问题 %d / %d" % (bad, len(stems)))
