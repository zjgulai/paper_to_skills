#!/usr/bin/env python3
"""给 `paper2skills-vault/papers/**/paper.pdf` 建标题索引（只读 PDF，产出一个 JSON）。

    python3 paper2skills-skills/playbook-generator/scripts/build_paper_title_index.py \
      --json-out artifacts/local-paper-titles.json

为什么需要：库里有 712 份已下载 PDF，但**没有任何地方能回答"某篇论文在不在库里"**——
`extract.md` 只有 37 份，目录名只有 arXiv id。结果是"补一张卡"要先猜要不要重新检索。
有了标题索引，两件事变成可查的：
1. 需求（悬空 `[[链接]]`、手册点名缺口）能不能**用本地已有 PDF 直接补卡**，不必再上 arXiv；
2. 已存档去重可以按标题匹配（此前 `archived_arxiv_ids()` 有 17 个 slug 目录取不到 id，就是靠这个补）。

标题取法：`pdftotext -f 1 -l 1` 第一页前若干行里挑最长的非作者行——**这是启发式**，
所以每条都带 `title_confidence`，低置信的用途仅限"人工确认"，不许直接当去重依据。
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import subprocess
import time
import sys
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = Path(os.environ.get("PAPER2SKILLS_ROOT") or HERE).resolve().parents[2]
PAPERS = ROOT / "paper2skills-vault" / "papers"
sys.path.insert(0, str(ROOT))

NOISE = re.compile(r"(arxiv:?\s*\d{4}\.\d{4,5}|^\s*\d+\s*$|abstract|copyright|conference|"
                   r"preprint|under review|submitted to|^\s*[0-9]+\s*[A-Z][a-z]+\.?,)", re.I)


def first_page_text(pdf: Path, timeout: int = 20) -> str:
    try:
        out = subprocess.run(["pdftotext", "-f", "1", "-l", "1", str(pdf), "-"],
                             capture_output=True, text=True, timeout=timeout)
        return out.stdout or ""
    except (subprocess.TimeoutExpired, OSError) as exc:
        print(f"  ! pdftotext 失败 {pdf}: {type(exc).__name__}", file=sys.stderr)
        return ""


def guess_title(page: str) -> tuple[str, str]:
    lines = [re.sub(r"\s+", " ", x).strip() for x in page.splitlines()]
    lines = [x for x in lines if x and not NOISE.search(x)]
    best, score = "", "low"
    for x in lines[:14]:
        # 真标题通常是前几行里最长、含字母、不像作者名单（无连续「姓名, 姓名」逗号模式）的那条
        if len(x) < 16 or sum(c.isalpha() for c in x) < len(x) * 0.4:
            continue
        if re.search(r",\s*[A-Z][a-z]+,\s*[A-Z]", x):
            continue
        if len(x) > len(best):
            best = x
    if best:
        score = "medium" if len(best) >= 24 else "low"
        if len(best) >= 40 and best.endswith((".", ":")) is False:
            score = "high"
    return best, score


ARXIV_API = "https://export.arxiv.org/api/query"


def fetch_meta_by_ids(ids: list[str], timeout: int = 40, sleep_seconds: float = 3.0,
                     retries: int = 2) -> dict[str, dict]:
    """按 arXiv id 批量取权威元数据（标题/摘要/发表日期）。

    不用 PDF 抽标题：arXiv 版式里标题下紧跟作者与摘要，
    "取最长行"这类启发式抓到的是摘要片段（实测 12 份全错）。
    """
    from urllib.parse import urlencode
    from urllib.request import Request, urlopen
    from paper2skills_common.paper_search import parse_arxiv_feed

    out: dict[str, dict] = {}
    # arXiv 官方要求请求间隔 ≥3 s；实测连发会 429（首轮 18 个批次里 7 个失败）。
    for i in range(0, len(ids), 40):
        chunk = ids[i:i + 40]
        url = f"{ARXIV_API}?{urlencode({'id_list': ','.join(chunk), 'max_results': len(chunk)})}"
        for attempt in range(retries + 1):
            if attempt:
                time.sleep(sleep_seconds * 4 * attempt)   # 被限流后指数退避
            try:
                with urlopen(Request(url, headers={"User-Agent": "paper2skills/0.1 (title index)"}),
                             timeout=timeout) as r:
                    papers = parse_arxiv_feed(r.read())
                for p in papers:
                    if p.get("arxiv_id"):
                        out[p["arxiv_id"]] = p
                break
            except Exception as exc:
                print(f"  ! 批次 {i // 40 + 1} 第 {attempt + 1} 次失败：{type(exc).__name__}", file=sys.stderr)
        if sleep_seconds and i + 40 < len(ids):
            time.sleep(sleep_seconds)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json-out", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--offline", action="store_true", help="不调 arXiv API，只用 PDF 第一页兜底")
    ap.add_argument("--retry-missing", action="store_true",
                    help="读 --json-out 已有结果，只重取其中无标题的条目并合并")
    ap.add_argument("--sleep-seconds", type=float, default=3.0)
    args = ap.parse_args()

    pdfs = sorted(PAPERS.glob("*/*/paper.pdf"))
    if not pdfs:
        print("  ✗ 没找到 papers/*/*/paper.pdf（布局应为 <域>/<arxiv_id>/paper.pdf）", file=sys.stderr)
        return 2
    if args.limit:
        pdfs = pdfs[:args.limit]

    arxiv_dirs = [d for d in pdfs if re.fullmatch(r"[0-9]{4}\.\d{4,5}", d.parent.name)]
    other_dirs = [d for d in pdfs if d not in arxiv_dirs]
    have = {}
    if args.retry_missing and args.json_out and Path(args.json_out).exists():
        prev = json.loads(Path(args.json_out).read_text(encoding="utf-8"))
        have = {p["arxiv_id"]: p for p in prev.get("papers") or [] if p.get("title")}
        print(f"  增量模式：已有标题 {len(have)} 条，本次只取 "
              f"{sum(1 for d in arxiv_dirs if d.parent.name not in have)} 条")
    to_fetch = [d.parent.name for d in arxiv_dirs if d.parent.name not in have]
    meta = {} if args.offline else fetch_meta_by_ids(to_fetch, sleep_seconds=args.sleep_seconds)
    for aid, row in have.items():
        meta.setdefault(aid, {"title": row["title"], "published": row.get("published", "")})

    entries, no_title = [], []
    for pdf in arxiv_dirs + other_dirs:
        rel = str(pdf.parent.relative_to(ROOT))
        aid = pdf.parent.name
        m = meta.get(aid) or {}
        title = str(m.get("title") or "").strip()
        conf = "arxiv_api" if title else "none"
        if not title:
            no_title.append(rel)
        entries.append({"arxiv_id": aid, "path": rel, "title": title,
                        "title_source": conf,
                        "published": str(m.get("published") or "")[:10]})

    doc = {
        "artifact": "paper2skills.local-paper-titles",
        "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "method": ("arXiv API id_list 批量取权威标题；"
                   "非 arXiv 命名的存档（slug_年份）无 id 可查，列进 no_title 交人工"),
        "pdf_count": len(pdfs),
        "with_title": sum(1 for e in entries if e["title"]),
        "no_title": no_title,
        "papers": entries,
    }
    text = json.dumps(doc, ensure_ascii=False, indent=1)
    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(text + "\n", encoding="utf-8")
        print(f"  ✓ {args.json_out}")
    print(f"  PDF {doc['pdf_count']} 份，取到权威标题 {doc['with_title']} 份，"
          f"无标题/非 arXiv {len(no_title)} 份")
    return 0


if __name__ == "__main__":
    sys.exit(main())
