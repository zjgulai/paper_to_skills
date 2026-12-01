"""跨进程可复现验收：同一份 ③ 抽取代码在多个 PYTHONHASHSEED 下必须逐字节同输出。

这是本批（hash 播种卡 + 契约不达标卡）的判收口径；单看 rc 不够——
本轮就撞过「rc 恒为 0 但 p 值随进程漂」和「三种子下 rc=1/0/1」两种情形。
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

SEEDS = ["1", "7", "42"]
V = ROOT / "paper2skills-vault"


def one(stem):
    q = next(V.rglob(stem + ".md"), None)
    if q is None:
        return stem, "卡片文件缺失", ""
    text = q.read_text(encoding="utf-8", errors="replace")
    try:
        code = CS.code3_block(text)
    except Exception as exc:  # noqa: BLE001
        return stem, "抽取失败 %s" % type(exc).__name__, ""
    if not code.strip():
        return stem, "站点抽不到代码块", ""
    lines, unknown = CS.hash_calls_in_code3(text)
    if unknown:
        return stem, "③ 首块不是合法 Python（bash？），先改语言再谈复现", ""
    if lines:
        return stem, "仍有内建 hash() 调用，行 %s" % lines, ""
    fd, tmp = tempfile.mkstemp(suffix=".py", dir=str(ROOT))
    os.close(fd)
    pathlib.Path(tmp).write_text(code + "\n", encoding="utf-8")
    sigs = []
    try:
        for s in SEEDS:
            try:
                r = subprocess.run([sys.executable, str(pathlib.Path(tmp).resolve())],
                                   capture_output=True, text=True, timeout=150, cwd=str(ROOT),
                                   env={**os.environ, "PYTHONPATH": str(ROOT), "PYTHONHASHSEED": s})
                last = ((r.stdout + r.stderr).strip().splitlines() or [""])[-1]
                sigs.append((r.returncode, r.stdout, last[:70]))
            except subprocess.TimeoutExpired:
                sigs.append((124, "", "timeout>150s"))
    finally:
        os.unlink(tmp)
    # 计时读数例外：有些卡把墙钟耗时打进输出（如 `→ ALLOW（0.180 ms）`）。那是环境读数、不是逻辑不确定。
    # ⚠ 注意是**归一化时长子串**而不是整行丢弃——那一行常常同时带着判定结论（ALLOW/BLOCK），
    #   整行删掉会把"结论有没有变"一起丢掉，尺子就白量了。
    TIMING_SUB = re.compile(r"\d+(?:\.\d+)?\s*ms|latency_ms\s*=\s*\d+(?:\.\d+)?|耗时[:：]?\s*\d+(?:\.\d+)?")
    stripped = []
    for rc_, out_, last_ in sigs:
        stripped.append((rc_, TIMING_SUB.sub("<time>", out_)))
    if len({(x[0], x[1]) for x in stripped}) != 1:
        return stem, "跨进程不可复现 rc=%s" % [x[0] for x in sigs], sigs[0][2]
    rc, out, last = sigs[0]
    if rc != 0:
        return stem, "运行失败", last
    if "[✓]" not in out:
        return stem, "跑通但那段不打印 [✓]", last
    return stem, "通过", last


if __name__ == "__main__":
    stems = [s.strip().replace("Skill-", "Skill-") for s in ",".join(sys.argv[1:]).split(",") if s.strip()]
    ok = 0
    rows = []
    for st in stems:
        stem, status, last = one(st)
        rows.append((stem, status, last))
        print("%-52s %-38s %s" % (stem.replace("Skill-", ""), status, last[:60]), flush=True)
        ok += 1 if status == "通过" else 0
    print("\n通过 %d / 共 %d" % (ok, len(rows)))
    bad = [r[0] for r in rows if r[1] != "通过"]
    if bad:
        print("未通过：", ", ".join(x.replace("Skill-", "") for x in bad))
