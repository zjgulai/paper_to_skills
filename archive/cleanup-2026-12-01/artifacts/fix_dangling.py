"""#12 可执行部分：① 去掉契约式假链接 ② 7 个别名重指向（带自引用守卫 + 备份 + sha 回读）。
269 个真缺不动卡，另出 backlog 清单（按被引次数排序 = 需求强度）。
"""
import hashlib
import json
import pathlib
import re
import shutil

ROOT = pathlib.Path("/Users/pray/project/paper_to_skills")
V = ROOT / "paper2skills-vault"
BACKUP = ROOT / "archive/p12-alias-retarget-2026-10-03"
BACKUP.mkdir(parents=True, exist_ok=True)
cls = json.load(open(ROOT / "artifacts/p5-dangling-links-classified-2026-10-03.json"))

# ① 契约式提及已在另一步修掉（见 artifacts/p12-alias-retarget-applied 的 false_positive 段）
fp_targets = {}
changed, skipped = [], []


def edit_card(stem, fn):
    p = [q for q in V.rglob(stem + ".md") if "00-知识库" not in str(q)]
    if len(p) != 1:
        skipped.append((stem, "路径不唯一"))
        return None
    p = p[0]
    text = p.read_text(encoding="utf-8")
    new = fn(text, stem)
    if new is None or new == text:
        skipped.append((stem, "无可改内容"))
        return None
    shutil.copy2(p, BACKUP / p.name)
    before = hashlib.sha256(p.read_bytes()).hexdigest()
    p.write_text(new, encoding="utf-8")
    after = hashlib.sha256(p.read_bytes()).hexdigest()
    changed.append({"path": str(p.relative_to(ROOT)), "sha_before": before[:12], "sha_after": after[:12]})
    return p


# 契约式提及所在的卡：cited_by 里给的是卡名（已去 Skill- 前缀）
for tgt, rec in fp_targets.items():
    for owner in rec["cited_by"]:
        edit_card("Skill-" + owner if not owner.startswith("Skill-") else owner,
                  lambda text, stem, tgt=tgt: text.replace("[[%s]]" % tgt, "「%s」（本卡契约用语，非链接）" % tgt))

# ② 别名重指向
for tgt, rec in cls["alias_retargetable"]["detail"].items():
    cands = rec["candidates"]
    if len(cands) != 1:
        skipped.append((tgt, "候选不唯一：%s" % cands))
        continue
    keep = cands[0]
    for owner in set(rec["cited_by"]):
        # 自引用守卫：重指向后如果指向卡自己，跳过
        if keep == owner:
            skipped.append((tgt, "在 %s 内重指向会自指" % owner))
            continue
        edit_card(owner, lambda text, stem, tgt=tgt, keep=keep: text.replace("[[%s]]" % tgt, "[[%s]]" % keep))

# ③ 真缺 → backlog（按被引次数排序）
real = cls["genuinely_missing"]["detail"]
backlog = sorted(({"target": k, "refs": v["refs"], "cited_by": v["cited_by"]} for k, v in real.items()),
                 key=lambda x: (-x["refs"], x["target"]))
bl = ROOT / "artifacts/p12-missing-target-backlog-2026-10-03.json"
bl.write_text(json.dumps({
    "rule": "这些 [[目标]] 指向库里不存在的卡：不是坏链（渲染器不会报错），而是「已声明但未建」的候选 backlog。"
            "排序按被引次数＝需求强度；建卡与否是内容决定，未获批不动。",
    "kinds": len(backlog), "refs": sum(b["refs"] for b in backlog), "items": backlog,
}, ensure_ascii=False, indent=1), encoding="utf-8")

out = ROOT / "artifacts/p12-alias-retarget-applied-2026-10-03.json"
out.write_text(json.dumps({"changed_files": changed, "skipped": skipped,
                           "false_positive_targets": list(fp_targets),
                           "alias_targets": list(cls["alias_retargetable"]["detail"])},
                          ensure_ascii=False, indent=1), encoding="utf-8")
print("改文件 %d 个 / 跳过 %d 项" % (len(changed), len(skipped)))
for c in changed:
    print("   ", c["path"], c["sha_before"], "→", c["sha_after"])
for s in skipped:
    print("   ! 跳过", s)
print("backlog：%d 种 / %d 处 → %s" % (len(backlog), sum(b["refs"] for b in backlog), bl))
print("backlog top10：", [(b["target"].replace("Skill-", ""), b["refs"]) for b in backlog[:10]])
