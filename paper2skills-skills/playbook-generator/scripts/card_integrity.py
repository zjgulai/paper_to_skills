#!/usr/bin/env python3
"""卡片内容完整性判定（单一实现，供基线 / 门禁 / 裁决落盘三处共用）。

背景：2026-10-01 发现 165 张卡片是 `source: prod-sync` 空壳 —— ② 写"见生产站点"、
③ 只有假 `print("[✓] …已从生产站点同步")`、④ 为空、⑤ 写"见生产站点"。
站点本身由这些卡片构建，所以"去看生产站点"指向的是自己，内容在仓库里不存在。
这类卡片不得计入"已覆盖"，任何覆盖率分母必须改用有效卡片数。
"""
import os
import re

STUB_SIGNATURES = (
    "已从生产站点同步",
    "见生产站点",
    "详见 https://skills.lute-tlz-ddd",
)
# 薄卡片阈值：不是完整性缺陷，只是内容量档位（这些卡有真实标题/来源/代码，只是短）
THIN_CHARS = 2500


def body_of(text: str) -> str:
    """去掉 YAML frontmatter 后的正文。

    完整性阈值必须量正文，不能量整份文件：frontmatter 多写四行元数据
    （title/module/topic/doc_type）就能把一张薄卡抬过阈值，那是**元数据的长度**不是内容的长度。
    """
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return text
    for i in range(1, len(lines)):
        if lines[i].strip() == "---":
            return "\n".join(lines[i + 1:])
    return text


def classify(text: str):
    """返回 (integrity, reason)。

    integrity ∈ {ok, thin, stub_prod_sync}
    - stub_prod_sync 是完整性缺陷：正文被"见生产站点"替换，内容在仓库里不存在，不得计入已覆盖。
    - thin 只是内容量档位（有真实标题/来源/代码但篇幅短），**不算缺陷**，仅作审阅提示。
    """
    hits = [sig for sig in STUB_SIGNATURES if sig in text]
    if hits:
        return "stub_prod_sync", "含同步存根特征 " + "/".join(hits[:2])
    n = len(body_of(text))
    if n < THIN_CHARS:
        return "thin", f"正文 {n} 字符，低于审阅提示阈值 {THIN_CHARS}"
    return "ok", ""


def scan(vault_dir: str):
    """扫描 vault 顶层卡片（与构建器同一口径：非递归 Skill-*.md）。"""
    out = {}
    for dom in sorted(os.listdir(vault_dir)):
        dpath = os.path.join(vault_dir, dom)
        if not os.path.isdir(dpath):
            continue
        for f in sorted(os.listdir(dpath)):
            if not (f.startswith("Skill-") and f.endswith(".md")):
                continue
            sid = f[:-3]
            try:
                text = open(os.path.join(dpath, f), encoding="utf-8", errors="replace").read()
            except OSError:
                continue
            integ, reason = classify(text)
            out[sid] = {"integrity": integ, "reason": reason, "chars": len(text),
                        "method_domain": dom}
    return out


def summary(scan_result):
    from collections import Counter
    c = Counter(v["integrity"] for v in scan_result.values())
    stub_by_dom = Counter(v["method_domain"] for v in scan_result.values()
                          if v["integrity"] == "stub_prod_sync")
    total = len(scan_result)
    stub = c.get("stub_prod_sync", 0)
    return {
        "cards_total": total,
        "cards_effective": total - stub,          # 只扣空壳，不扣薄卡
        "stub_prod_sync": stub,
        "cards_thin": c.get("thin", 0),
        "stub_rate": round(stub / total, 4) if total else 0,
        "stub_by_method_domain": dict(stub_by_dom.most_common()),
        "rule": "覆盖率/已覆盖类指标的分母必须用 cards_effective，不得用 cards_total；"
                "cards_thin 只作审阅提示，不参与扣除",
    }


if __name__ == "__main__":
    import json
    import sys
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
    res = scan(os.path.join(root, "paper2skills-vault"))
    print(json.dumps(summary(res), ensure_ascii=False, indent=1))
    bad = sorted(k for k, v in res.items() if v["integrity"] != "ok")
    print(f"\n不完整卡片 {len(bad)} 张；样例:", bad[:5], file=sys.stderr)
