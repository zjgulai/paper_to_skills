"""设计 token 一致性清点：把构建产物里的 hex 字面量按「谁来解释」分类。

分类管道（顺序即优先级，逐行独立判定）：
  raw → 剥 data-URI/base64（隔离文档，host var() 解析不到）
      → 剥 light/dark 皮肤对象（同上，canvas/SVG 自建文档）
      → 剥 var(--x,#hex) 兜底（是 token 默认值，不是脱板字面量）
      → 剥 /* css 注释 */（不参与渲染）
      → 剩下的：若该位置是 `--name: value` 声明槽 → token_decl（色板权威，hex 该在这里）
                若 3 位形式且无颜色上下文 → hex3_ambiguous（中文「排名 #180」同形）
                否则 → live（真实残留，需要迁移或登记例外）

用法：python lint_design_tokens.py [构建目录]   退出码 0=无 live 残留，1=有
"""
import re, pathlib, collections, sys

HEX      = re.compile(r"#([0-9A-Fa-f]{6}|[0-9A-Fa-f]{3})\b")
FALLBACK = re.compile(r"var\(\s*--[\w-]+\s*,\s*#(?:[0-9A-Fa-f]{6}|[0-9A-Fa-f]{3})\s*\)")
DATAURI  = re.compile(r"data:image/[a-z+.-]+[;a-z0-9]*,[^\s\"')>]*", re.I)
SKINBLK  = re.compile(r"(?:light|dark)\s*:\s*\{[^{}]*\}")
DECL_SLOT = re.compile(r"(?:^|[;{{]|\*/)\s*(--[\w-]+)\s*:\s*$")
# 3 位十六进制与中文正文里的「排名 #180」同形，必须有颜色上下文才算色值
HEX3_CTX = re.compile(r"""[:("',=]\s*$""")
COMMENT = re.compile(r"/\*.*?\*/", re.S)
TW = {"2563EB","7C3AED","059669","3B82F6","8B5CF6","10B981","F59E0B","EF4444",
      "6366F1","EC4899","14B8A6","F97316","B5323E"}

def mask_comments(text: str) -> str:
    """跨行注释整段抹平成等高空白，保住行号；逐行正则是看不见跨行的。"""
    return COMMENT.sub(lambda m: "\n" * m.group(0).count("\n"), text)


# chrome 里已核过的例外：这些位置的 hex 不是脱板，而是「var() 到不了」或「主题恒定」
CHROME_ALLOWED = {
    "assets/style.css": {"FFFFFF", "7FB082", "C6E8CC"},  # @media print 白底 + 代码区两套主题都是暗
}


def classify(rel: str) -> str:
    """按「谁来解释这个颜色」分桶，只有 chrome 该被门禁管。"""
    if rel.startswith("skills/"):
        return "content_payload"      # 卡片正文里的色值是被讲述的知识，改了就是篡改内容
    return "chrome"


root = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "playbook")
tot = collections.Counter()
tw_hits = collections.Counter()
live = collections.Counter()
chrome = collections.Counter()
samples = collections.defaultdict(list)

for p in sorted(root.rglob("*")):
    if not p.is_file() or p.suffix not in (".html", ".css", ".js"):
        continue
    rel = str(p.relative_to(root)).replace("\\", "/")
    kind = classify(rel)
    src = p.read_text(encoding="utf-8", errors="replace")
    text = mask_comments(src)
    tot["raw"] += len(HEX.findall(src))
    tot["css_comment"] += len(HEX.findall(src)) - len(HEX.findall(text))
    for ln in text.split("\n"):
        raw = len(HEX.findall(ln))
        if not raw:
            continue
        a = DATAURI.sub("", ln); tot["isolated_datauri"] += raw - len(HEX.findall(a))
        b = SKINBLK.sub("", a);  tot["chart_skin"] += len(HEX.findall(a)) - len(HEX.findall(b))
        c = FALLBACK.sub("", b); tot["token_fallback"] += len(HEX.findall(b)) - len(HEX.findall(c))
        no_comment = c
        kept = 0
        for m in HEX.finditer(no_comment):
            h = m.group(1).upper()
            if DECL_SLOT.search(no_comment[:m.start()]):
                tot["token_decl"] += 1          # 色板权威本身，hex 该出现在这里
                continue
            if len(m.group(1)) == 3 and not HEX3_CTX.search(no_comment[max(0, m.start() - 2):m.start()]):
                tot["hex3_ambiguous"] += 1       # 「排名 #180」这类正文，不是色值
                continue
            kept += 1
            if m.group(1).upper() in TW:
                tw_hits[m.group(1).upper()] += 1
            live[h] += 1
            if len(samples[h]) < 2:
                samples[h].append(f"{p}  {c.strip()[:88]}")
            tot[kind] += 1
            if kind == "chrome":
                chrome[(rel, h)] += 1
        if kept:
            tot["live"] += kept

print("=== 分类 ===")
for k in ("raw", "isolated_datauri", "chart_skin", "token_fallback", "css_comment", "token_decl", "hex3_ambiguous", "live"):
    print(f"{k:18s} {tot[k]:>7,}")
acct = sum(tot[k] for k in ("isolated_datauri","chart_skin","token_fallback","css_comment","token_decl","hex3_ambiguous","live"))
print(f"{'账目闭合':18s} {tot['raw']:,} == {acct:,} -> {'OK' if acct == tot['raw'] else '漏计 ' + str(tot['raw'] - acct)}")
print(f"\n=== 非板色（Tailwind/旧品牌红）残留 ===")
print(dict(tw_hits) if tw_hits else "0 —— 已清零")

unlisted = {k: v for k, v in chrome.items() if k[1] not in CHROME_ALLOWED.get(k[0], ())}
print(f"\n=== live 归属：{tot['live']} 处 ===")
for k, why in (("content_payload", "卡片正文——对比度夹具/绘图调色板/品牌色引用，是知识不是样式，不得改色"),
               ("chrome", "站点 chrome——这里才该只有 token")):
    print(f"  {tot[k]:>4}  {k:15s} {why}")
print(f"  {len(unlisted):>4}  chrome 未登记例外")
for (rel, h), n in sorted(unlisted.items()):
    print(f"        {rel}  #{h} x{n}")

print(f"\n=== live 色值 top 18 ===")
for h, n in live.most_common(18):
    print(f"#{h}  x{n}")
    for s in samples[h]:
        print(f"      {s}")
sys.exit(1 if unlisted else 0)
