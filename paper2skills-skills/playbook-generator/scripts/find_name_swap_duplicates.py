#!/usr/bin/env python3
"""找「换了名字的重复卡」：存根 vs 已建卡的名字/语义重叠，补 triage 漏报的一类。

triage 的 covered_by_real_card 只按当时口径打分，漏掉了纯粹的名字换位
（Counterfeit-Detection-Supply-Chain vs Supply-Chain-Counterfeit-Detection 这类）。
本脚本只做一件事：给每张三选存根找最像的实卡，输出可复核的证据（名字 token Jaccard
+ 标题/① 关键词重合），**不改任何卡**。
"""
import json
import os
import re
import sys
from itertools import combinations

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "paper2skills-skills/playbook-generator/scripts"))
import card_integrity as ci  # noqa: E402

STOP = {"skill", "auto", "ai", "llm", "v2", "v3", "pro", "engine", "system", "model",
        "framework", "tool", "new", "smart", "based", "using", "with", "for", "the"}
NAME_SIM_MIN = 0.6


def toks(sid):
    """名字分词 + 去复数：pipeline/pipelines 视为同一个词，否则换位重复会漏检。"""
    out = set()
    for t in re.split(r"[-_\s]+", sid.replace("Skill-", "").lower()):
        if not t or t in STOP or len(t) <= 2:
            continue
        out.add(t[:-1] if len(t) > 4 and t.endswith("s") and not t.endswith("ss") else t)
    return out


def jac(a, b):
    return round(len(a & b) / len(a | b), 3) if (a and b) else 0.0


def main():
    write = "--write" in sys.argv
    scan = ci.scan(os.path.join(ROOT, "paper2skills-vault"))
    terms = {k: toks(k) for k in scan}
    pairs = []
    for a, b in combinations(sorted(scan), 2):
        s = jac(terms[a], terms[b])
        if s >= NAME_SIM_MIN:
            pairs.append({"a": a, "b": b, "name_jaccard": s,
                          "a_integrity": scan[a]["integrity"],
                          "b_integrity": scan[b]["integrity"],
                          "a_domain": scan[a]["method_domain"],
                          "b_domain": scan[b]["method_domain"],
                          "shared_terms": sorted(terms[a] & terms[b])})
    pairs.sort(key=lambda x: (-x["name_jaccard"], x["a"], x["b"]))
    both_real = [p for p in pairs if "stub_prod_sync" not in (p["a_integrity"], p["b_integrity"])]
    mixed = [p for p in pairs if (p["a_integrity"] == "stub_prod_sync") !=
             (p["b_integrity"] == "stub_prod_sync")]
    twin = [p for p in pairs if p["a_integrity"] == p["b_integrity"] == "stub_prod_sync"]
    print("候选 %d 组：两张都已建 %d / 存根 vs 实卡 %d / 两张都是存根 %d"
          % (len(pairs), len(both_real), len(mixed), len(twin)))
    print("  ——— 都已建（内容分叉风险最高）———")
    for p in both_real[:10]:
        print("   %-44s ≡ %-44s %.2f" % (p["a"].replace("Skill-", ""),
              p["b"].replace("Skill-", ""), p["name_jaccard"]))
    print("  ——— 存根 vs 实卡（重建前必须先裁定）———")
    for p in mixed[:16]:
        stub, real = ((p["a"], p["b"]) if p["a_integrity"] == "stub_prod_sync"
                      else (p["b"], p["a"]))
        print("   %-44s ≡ %-44s %.2f 共有 %s" % (stub.replace("Skill-", ""),
              real.replace("Skill-", ""), p["name_jaccard"], ",".join(p["shared_terms"][:4])))
    print("  ——— 两张都是存根（同题双胞胎）———")
    for p in twin[:12]:
        print("   %-44s ≡ %-44s %.2f" % (p["a"].replace("Skill-", ""),
              p["b"].replace("Skill-", ""), p["name_jaccard"]))
    if write:
        if "--out" in sys.argv:
            path = sys.argv[sys.argv.index("--out") + 1]
            if not os.path.isabs(path):
                path = os.path.join(ROOT, path)
        else:
            path = os.path.join(ROOT, "artifacts", "p5-name-swap-duplicates-%s.json"
                                % __import__("datetime").date.today().isoformat())
        if os.path.exists(path) and "--force" not in sys.argv:
            print("✗ %s 已存在。这是某一时刻的快照，静默覆盖会让当时的结论失去依据。"
                  "要更新请换文件名，确实要改写加 --force" % os.path.relpath(path, ROOT))
            return 1
        json.dump({"rule": "只登记候选，不改卡；裁定前不得重建其中任何一张",
                   "name_jaccard_min": NAME_SIM_MIN, "pairs": pairs},
                  open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print("已写 %s" % os.path.relpath(path, ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
