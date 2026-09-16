#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""check_keyword_tables.py — **词表三向对账**（PHASE6 P3）

## 为什么需要这个文件

三段式检索词住在**三个互不相识的地方**，而没有任何门禁比对过它们：

| 向 | 落点 | 谁在读它 |
|---|---|---|
| **散文** | `关键词库-v2.md` §2（人写的正向 / 约束 / 负向词） | 人 |
| **收割查询** | `arxiv_harvest.py` 的 `QUERY_GROUPS`（arXiv 查询串） | 收割脚本 |
| **代码表** | `candidate_filter.py` 的 `DOMAIN_CONSTRAINT` / `DOMAIN_NEGATIVE` | 过滤器 |

上一批（P2c）把 274 条被丢弃的论文登记为「**待裁决**」，并写下裁决的前置条件：

> 要判错杀得问「它是否也该被那个域的收割查询捞到」，**那要正向词表**。

本批先去找那张表，结论是**它早就存在，只是没人把它和另外两向接起来**：
正向词在散文里是一份、在 `QUERY_GROUPS` 里是另一份，**两份的词不一样**。
本文件把三向接成可对账的形式，并把差集**变成读数**。

## 五条判据（每条都有能打红的自检）

- **J1 双向完备**：§2 的域集合与 `domains.CANONICAL` 必须**双向**相等。
  缺一段 ⇒ 红（该域的词表只活在代码里，人看不见）；多一段 ⇒ 也红（散文写了
  一个不是规范域的段 —— `domains.py` 的教训是**别名表会把漂移静默折掉**）。
- **J2 覆盖率锁**：散文正向词里「有收割查询覆盖」的比例，与 `BASELINE` 逐项相等。
  ⚠️ 这不是「覆盖率越高越好」——它是**冻结的读数**，改了词表就必须在 diff 里
  显式改基线，而不是让数字悄悄漂。
- **J3 无表域登记**：§2 写了约束词、而代码里**没有约束表**的域，必须在
  `DECLARED_TABLE_GAPS` 里登记（带理由与到期条件）。登记项**不再成立** ⇒ 判红
  （台账 #84：过期豁免不许是绿的）。**没有表 ≠ 这个域干净** —— 这正是 P1 的形态
  在下一层的复现：`if not domains: keep` 是「域认不出来」，这里是「域认出来了、
  但它的表是空的」，两者在读数上长得一模一样。
- **J4 后果一等读数**：无表域的**实测后果**由脚本现算（不写死），
  并与登记里的数比对 —— 「21/21 篇会按散文表被丢」这句话必须能被打红。
- **J5 未归属词不静默**：§2 里带反引号但没落进任何字段的词，必须报出来。
  「没解析到」与「没有这个词」是两件事（危险性排序 **3 > 2 > 1 > 0**）。

## 本批自己撞出来的仪器缺陷

- **#118（续行）**：首版解析器只取标签**所在那一行**的反引号词，于是
  `01-因果推断` 的 11 个正向词只看见 **3** 个 —— 而 §2 的每条词表都跨 2–4 行。
  唯一的发现方式是拿它去跑真文档并**对着人眼数**。已锁进 selftest。
- **#119（同行换栏）**：`07-NLP-VOC` 的 `2. \`opinion mining\` + 约束 \`product\` / \`review\``
  把两个**约束**词算成了正向词 ⇒ 不处理的话「散文正向词」这个分母本身就是脏的。
- **#120（AST 只认一种写法）**：取 `QUERY_GROUPS` 的首版只认 `ast.Assign`，
  而真文件写的是**带注解**的 `QUERY_GROUPS: dict[str, list[str]] = {…}`（`ast.AnnAssign`）
  ⇒ 一个字面量都取不到。**与台账 #110 同型第三次**；这次没造成假绿，只因判据把
  「取不到」写成了 `SystemExit` 而不是给默认值（**这正是它当初写对的地方**）。
- **#123（缩进引用块）**：续行判据是「以空白开头」，于是 §2 里缩进两格的
  `  > ⚠️ 订正：…` 被并进当前栏 —— 本批自己加的订正引用块把 `constraint_total`
  从 **111** 抬到 **121**，**由 J2 覆盖率锁当场判红**。
  ⚠️ 方向与 #118 **相反**：那个让分母变小（差集整片消失），这个让分母**变大**
  （散文混进词表）—— 而后者自洽得多，**只打印计数是看不出来的**。

用法：
    python3 check_keyword_tables.py --check      # 五条判据（验收面 L20a）
    python3 check_keyword_tables.py --selftest   # 证明每条判据都会失败（L20b）
    python3 check_keyword_tables.py --adjudicate # 274 条被丢弃论文的四态裁决（L20c）
    python3 check_keyword_tables.py --mutate     # 篡改副本端到端（L20d）
    python3 check_keyword_tables.py --report     # 只出读数，不判定
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(os.environ.get("P2S_REPO") or Path(__file__).resolve().parents[2]).resolve()
SCRIPTS = REPO / "paper2skills-research" / "scripts"
DOC = REPO / "paper2skills-vault" / "07-资源库" / "关键词库-v2.md"
HARVEST = SCRIPTS / "arxiv_harvest.py"

if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

EXIT_OK, EXIT_RED, EXIT_NO_INPUT, EXIT_INTERNAL = 0, 1, 2, 3

#: §2 的四个字段标签（顺序即解析优先级；`补充正向` 并入 `positive`）
LABELS: list[tuple[str, str]] = [
    ("补充正向", "positive"),
    ("正向", "positive"),
    ("约束词", "constraint"),
    ("本域负向", "negative"),
]
FIELDS = ("positive", "constraint", "negative")

#: ⚠️ **冻结读数**，不是目标。覆盖率变了就必须在这里显式改一笔（diff 可见），
#: 而不是让它悄悄漂。取数见 `--report`。
#: P4（2026-09-14）把 `positive_covered` **拆成 strict/loose 两个数分开锁**：
#: 那一个数同时被两个方向污染 —— 虚高（38 个只是「词包含查询短语」）且虚低
#: （45 个没写进查询的词，其文献其实一直在进池）。两个数各自可解释，锁才有意义。
BASELINE = {
    "positive_total": 180,
    #: P4 补了 30 条查询（49→79）后：strict **36→86**、loose **38→27**。
    #: loose 掉下来是对的 —— 11 个「只是子串」的词现在**真的**被查询点名了。
    "positive_asked_strict": 86,
    "positive_asked_loose": 27,
    "constraint_total": 111,
    "negative_total": 76,
    "queries_total": 79,
    #: 盲词 = 没为它写查询 **且** 本域池内零进池（`ambiguous` 按保守方向算盲）。
    #: P3 的「106 个未覆盖」拆开：45 个的词**一直在进池**；61 个是真盲词，
    #: 其中 47 个裸问有产出 ⇒ 补查询 ⇒ **盲词 61 → 20**（其余 20 个裸问实测 0 产出）。
    "blind_words": 20,
    #: 零产出查询：问了，本窗口没人答。**三条全是 P4 之前就有的**（新补的 30 条全部
    #: 有产出）—— 新仪器第一天就抓出三条「写了等于没写」的查询（见 DECLARED_DEAD_QUERIES）。
    "queries_dead": 3,
}

#: §2 写了约束词、而 `candidate_filter.DOMAIN_CONSTRAINT` 里**没有这个域**的登记。
#: 每一条都必须带理由与**到期条件**；条件一旦不成立，本文件判红（#84）。
DECLARED_TABLE_GAPS: dict[str, dict] = {
    "10-MAS": {
        "field": "constraint",
        "why": "§2 写 `llm`/`agent`/`task`/`tool`，代码无表。实测这四个词在本域池子里"
               "**全是泛词** —— 按散文表实现会再丢 0 篇（见 J4 现算），"
               "即「写了等于没写」。处置是**登记为无效表**，不是补一张看起来有的表。",
        "expires_when": "candidate_filter.DOMAIN_CONSTRAINT 出现 '10-MAS' 键",
    },
    "11-AI人文": {
        "field": "constraint",
        "why": "§2 写 `metaphor`/`analogy`/`humanities`/`philosophy`/`well-being`，"
               "且**明写**不共现就会「退化成通用 ML 基础论文」。代码无表 ⇒ 实测该失败模式"
               "**已经 100% 发生**（J4 现算：21/21 篇按散文表都该丢），"
               "而没有任何门禁看得见 —— 这是散文预言了一个后果、代码没有拦截它。",
        "expires_when": "candidate_filter.DOMAIN_CONSTRAINT 出现 '11-AI人文' 键",
    },
}

# ---------------------------------------------------------------------------
# P4：把「词写进查询串」与「这个词的文献真的进来过」分开
# ---------------------------------------------------------------------------
# P3 用双向子串包含判「散文正向词有没有收割查询覆盖」，报出 **74/180**。
# P4 把那个数拆开，它在**两个方向上同时失真**：
#
#   · **虚高**：74 里 **38** 个只是「查询短语是这个词的子串」
#     （`recommendation system` ⊃ `recommendation`）。那不是为它写的查询，是
#     `_covered()` 为了容忍 `recommender/recommendation` 留的宽容方向 ——
#     也正是 `--mutate` M2 那条「**变异没施上力**」的同一个机制（#121）。
#   · **虚低**：「没写进查询串」≠「文献没进来」。106 个未覆盖的词里，
#     **45** 个的本域论文**就在池子里**（靠同域别的查询捎进来的）。
#
# ⇒「覆盖率」一个数拆成**两个正交读数**：
#
#   `asked`   ∈ `strict`（词整段出现在某条查询里）/ `loose`（只是子串）/ `none`
#   `reached` ∈ 本域池子里有没有带这个词的论文（双口径，见 `_boundary_re`）
#
# ⚠️ `reached` 用**本域标签**而不是「池子里有没有」：一篇论文带哪个域标签，
# 决定它**被哪张域表判**。`heterogeneous graph` 在池子里有 6 篇，但全带别的
# 域标签 ⇒ 对 `08-知识图谱` 来说这个词**没到过**。
#
# ⚠️ 而「词自己有产出」只能用**它自己那条查询**量：一条 OR 里常见 disjunct
# 会把罕见 disjunct 的份额吃干净，**总数看不出来**。实测（冻结窗口）：
# `abs:"churn prediction" OR abs:"customer lifetime value"` total=**3**、
# **无截断**，而 `customer lifetime value` 一篇都没进来 —— P3 把它记成
# 「写了查询却零进池」，真相是**它在那条 OR 里被吃掉了**。
POOL = REPO / "paper2skills-research" / "data" / "arxiv_candidates.json"
YIELD = REPO / "paper2skills-research" / "data" / "harvest-query-yield.json"
#: 逐词处置住在**数据文件**里而不是本文件里：实测 84 条，写成本文件的字面量要 340 行，
#: 而它的性质与 `data/*-baseline.json` 那些**一样** —— 是一张要被 diff 看见的冻结台账，
#: 不是逻辑。缺文件 ⇒ `exit 2`（**没测到 ≠ 通过**），不给默认空表：
#: 默认空表会让「所有盲词都没登记」这件事看起来像「**没有盲词**」。
DISPOSITION = REPO / "paper2skills-research" / "data" / "word-disposition.json"

#: 逐词处置：**盲词**（没为它写查询 **且** 本域池内零进池）必须在这里登记。
#: 键是 `"<域>::<词>"`（同一个词可以同时是两域的正向词，如 `catalog enrichment`）。
#: 四种处置各有**双向**断言（J6）——登记与事实任一方向不符都判红：
#:   `QUERY`           补了一条查询。断言：该词事后**必须** `asked == strict`，
#:                     且 `query` 真的在 `QUERY_GROUPS[domain]` 里
#:                     （**登记了却没落地 = 空承诺**）
#:   `REWORD`          词可收割，但**不能裸着问**（裸词 total 远超单查询上限，
#:                     会把整片无关文献倒进池子），由域内其他查询引入。
#:                     断言：`query` 必须在表里；该词仍 `asked != strict`
#:   `ALIAS`           是某个**已经问过的**短语的缩写/另一种写法。断言：`of` 指向的
#:                     那个词必须 `asked == strict`（**别名指向一个没人问的词 = 别名也不成立**）
#:   `NOT_HARVESTABLE` 窗口内实测**裸词 0 产出**、且它**没被写进任何查询**。
#:                     断言：`asked != strict`；证据必须显示 `bare_total == 0`
#:                     （#84：登记的理由不成立时，登记不许是绿的）
#:   `ABSORBED`        **写在查询串里了，但单独问它 0 产出** —— 它是搭同组别的短语的车。
#:                     断言：`asked == strict` **且** 证据 `bare_total == 0`（两头都要对）。
#:                     ⭐ 这个态是 P4 自己撞出来的：`e-commerce agent` 裸问 total=0，
#:                     而它所在的那条 OR 查询 total=6 —— 6 篇全是 `agentic commerce`
#:                     带来的。**「词在查询串里」与「这个词在干活」是两件事**，
#:                     而 P3 的 `customer lifetime value` 正是这么被读错的。
#: 实际内容在 `data/word-disposition.json`（见 `DISPOSITION` 常量处的说明）。

#: 零产出查询的登记。**0 产出 ≠ 不用管**：它意味着「问了，本窗口没人答」——
#: 要么把查询改准，要么承认这个词在本窗口没有产出。两条路都要求**写下来**。
#: `expires_when` 一旦不成立（该查询有产出了）⇒ J7 判红，提示删掉登记。
#: ⚠️ P4 第一次跑产出证据就抓出**三条**（全是 P4 之前就写在那里的）：
#: 它们每跑一次收割就占一次 API 调用、返回 0 篇，而**在此之前没有任何读数**。
#: 处置是**登记 + 写下到期条件**，不是在这一次窗口的实测上把它们改写成别的查询 ——
#: 「本窗口没有」不等于「以后也没有」，照一次测量改写＝过拟合一份 92 天的快照。
DECLARED_DEAD_QUERIES: dict[str, dict] = {
    "00-电商Agent\x00abs:\"cross-border\" AND abs:\"commerce\"": {
        "why": "本窗口 0 产出：arXiv 摘要里这两个词**没有共现**过。真正的写法是短语"
               "`cross-border e-commerce`（已由同域别的查询覆盖该类论文）",
        "expires_when": "该查询在 --probe-yield 的 queries 段里 total > 0",
    },
    "06-增长模型\x00abs:\"conversion rate prediction\" AND abs:\"e-commerce\"": {
        "why": "本窗口 0 产出：两个短语同篇共现为 0。该域的 `churn prediction` 等查询"
               "仍然在干活，所以这条是**冗余而非缺口**",
        "expires_when": "该查询在 --probe-yield 的 queries 段里 total > 0",
    },
    "07-NLP-VOC\x00abs:\"customer review\" AND (abs:\"LLM\" OR abs:\"large language model\")": {
        "why": "本窗口 0 产出：该域**唯一**一条带 LLM 的查询，即这个域在窗口内"
               "**完全没有 LLM 方向的产出**（不是查询写坏了，是文献还没有）",
        "expires_when": "该查询在 --probe-yield 的 queries 段里 total > 0",
    },
}

# ---------------------------------------------------------------------------
# 解析：§2 散文 → 机读表
# ---------------------------------------------------------------------------
_TICK = re.compile(r"`([^`]+)`")
_HEAD = re.compile(r"^### (\S+?)(?:\s|$)")


def parse_section2(text: str) -> tuple[dict, dict]:
    """把 §2 解析成 `{domain: {positive/constraint/negative: [词]}}` + 未归属读数。

    ⚠️ 本函数的两个坑都已实测撞过，见模块 docstring 的 #118 / #119：
      · **续行**：词表跨 2–4 行，只读标签行会漏掉 60% 以上的词；
      · **同行换栏**：`+ 约束 \\`product\\`` 之后的反引号词属于约束栏，不属于本行标签栏。
    """
    lines = text.split("\n")
    try:
        start = next(i for i, l in enumerate(lines) if l.startswith("## 2."))
        end = next(i for i, l in enumerate(lines) if l.startswith("## 3."))
    except StopIteration:
        return {}, {"fatal": "§2 段落找不到"}
    out: dict[str, dict] = {}
    unattributed: list[str] = []
    cur: str | None = None
    key: str | None = None
    for raw in lines[start:end]:
        m = _HEAD.match(raw)
        if m:
            cur = m.group(1)
            out[cur] = {f: [] for f in FIELDS}
            key = None
            continue
        if cur is None:
            continue
        if not raw.strip():
            key = None
            continue
        label = next((k for lab, k in LABELS if f"**{lab}" in raw), None)
        if label:
            key = label
            for w in _TICK.findall(raw):
                out[cur][key].append(w.strip().lower())
            continue
        if re.match(r"^\s*[-*]\s", raw):      # 别的 bullet（注意 / AI 方法 / ⚠️ …）
            key = None
            unattributed += [w for w in _TICK.findall(raw)]
            continue
        if re.match(r"^\s*>", raw):
            # ⚠️ **缩进引用块（`>`）是散文，不是词表**（#123）。
            # 首版把「以空白开头」一律当续行，于是 §2 里缩进两格的 `> ⚠️ …`
            # 被并进当前栏 —— 本批自己给 `10-MAS` / `11-AI人文` 加的**订正引用块**
            # 让 `constraint_total` 从 111 涨到 121，**由 J2 覆盖率锁当场判红**。
            # 这正是覆盖率锁存在的理由：解析面多吞了 10 个词，如果只报「解析到 121 个词」
            # 是看不出问题的（分母自己变大，读数永远自洽）。
            key = None
            continue
        if re.match(r"^\s+\S", raw):          # 续行（含 07 的编号列表）
            if key is None:
                unattributed += [w for w in _TICK.findall(raw)]
                continue
            # 同行换栏：`约束` 之后的词归约束栏（#119）
            head, sep, tail = raw.partition("约束")
            for w in _TICK.findall(head):
                out[cur][key].append(w.strip().lower())
            tgt = "constraint" if sep else key
            for w in _TICK.findall(tail if sep else ""):
                out[cur][tgt].append(w.strip().lower())
            continue
        key = None
        unattributed += [w for w in _TICK.findall(raw)]
    for d in out:
        for f in FIELDS:
            seen, uniq = set(), []
            for w in out[d][f]:
                if w and w not in seen:
                    seen.add(w)
                    uniq.append(w)
            out[d][f] = uniq
    return out, {"unattributed": sorted(set(unattributed))}


# ---------------------------------------------------------------------------
# 收割查询：AST 取 `QUERY_GROUPS`（**不 import** —— 那个模块会拉起 requests，
# 门禁不该因为一个无关的第三方库而在新克隆里变成 exit 3）
# ---------------------------------------------------------------------------
_Q_ABS = re.compile(r'abs:"([^"]+)"')


def _find_dict_literal(tree: ast.AST, name: str):
    """找 `name = {...}` **与** `name: T = {...}` 两种写法。

    ⚠️ 首版只认 `ast.Assign`，而真文件写的是 `QUERY_GROUPS: dict[str, list[str]] = {…}`
    （**带注解 ⇒ 是 `ast.AnnAssign`**）⇒ 一个字面量都找不到。
    这是台账 #110「AST 只认一种写法」的**又一次同型**，只是这次判据**把「取不到」
    写成了 SystemExit**，所以它当场炸而不是静默取空 —— 这正是 fail-loud 的兑现。
    """
    for stmt in getattr(tree, "body", []):
        if isinstance(stmt, ast.Assign):
            if any(isinstance(t, ast.Name) and t.id == name for t in stmt.targets):
                return stmt.value
        elif isinstance(stmt, ast.AnnAssign):
            if isinstance(stmt.target, ast.Name) and stmt.target.id == name:
                return stmt.value
    return None


def _query_groups_ast(harvest_path: Path = HARVEST) -> dict[str, list[str]]:
    tree = ast.parse(harvest_path.read_text(encoding="utf-8"))
    node = _find_dict_literal(tree, "QUERY_GROUPS")
    if node is None:
        raise SystemExit("🔴 arxiv_harvest.py 里找不到 `QUERY_GROUPS = {...}` 字面量 —— "
                         "**没测到 ≠ 通过**（本文件不会猜它的新写法）")
    try:
        groups = ast.literal_eval(node)
    except ValueError:
        raise SystemExit("🔴 `QUERY_GROUPS` 不是纯字面量（引用了别的表达式）⇒ 取不到，"
                         "拒绝给默认值（#110 同族：AST 只认一种写法时会静默取空）")
    return groups


def query_phrases(harvest_path: Path = HARVEST) -> dict[str, list[str]]:
    """`{域: [abs: 短语…]}` —— 回答「**这个词有没有被点名**」。"""
    return {d: [p.strip().lower() for q in qs for p in _Q_ABS.findall(q) if p.strip()]
            for d, qs in _query_groups_ast(harvest_path).items()}


def query_groups_raw(harvest_path: Path = HARVEST) -> dict[str, list[str]]:
    """`{域: [查询串…]}` **原样** —— 那才是真正发给 arXiv 的东西。

    ⚠️ 与 `query_phrases()` 的分工必须钉死：**短语**答「词有没有被点名」，
    **原串**答「这条查询发出去过没有、有没有人答」。两者混用会让
    「覆盖率」与「产出证据」两组读数**对不上号**，而且对不上号时不报错 ——
    本文件第一版就是这么错的（J7 拿短语去要证据，四条全报「没产出证据」）。
    """
    return _query_groups_ast(harvest_path)


def code_tables():
    import candidate_filter as cf
    import domains as dm
    return cf.DOMAIN_CONSTRAINT, cf.DOMAIN_NEGATIVE, list(dm.CANONICAL)


# ---------------------------------------------------------------------------
# 判据
# ---------------------------------------------------------------------------
def _covered(word: str, phrases: list[str]) -> bool:
    """散文正向词是否被该域的收割查询覆盖（双向包含，容忍 `recommender/​recommendation`）。

    ⚠️ **P4 起这个函数只用于兼容读数**：它把「词是查询短语的子串」也算成覆盖，
    而那一半在 P4 里被单列成 `loose`（实测 74 里占 38）。判据用的是 `_asked()`。
    """
    return any(word in p or p in word for p in phrases)


def _asked(word: str, phrases: list[str]) -> str:
    """`strict` / `loose` / `none` —— **梯级**，三者互斥（`strict + loose == _covered`）。

    `strict` 才是「为它写了查询」的字面证据：词整段出现在某条查询短语里。
    """
    w = word.lower()
    if any(w in p.lower() for p in phrases):
        return "strict"
    if any(p.lower() in w for p in phrases):
        return "loose"
    return "none"


def _boundary_re(word: str) -> re.Pattern:
    """边界口径：词前后必须是词边界，**且容忍复数 s**。

    ⚠️ 两个口径都要留着，因为**两个都会错，且错的方向不同**：子串口径会把 `dml`
    匹配进别的词；边界口径会漏掉复数 —— 实测 `data analysis agent` 在池子里
    子串 3 篇 / 边界 0 篇，那 3 篇写的是 `agents`。**不一致就不猜**（记 `ambiguous`），
    并按**保守方向**处置（算盲词、要登记）。
    """
    return re.compile(r"\b" + re.escape(word.lower()) + r"s?\b")


def load_pool(pool_path: Path = POOL) -> dict:
    """读池子。**读不到 ⇒ exit 2** —— `reached` 这个读数没有池子就产不出来。"""
    if not pool_path.exists():
        raise SystemExit(f"🔴 读不到 {pool_path.name} —— **没测到 ≠ 通过**（exit 2）。"
                         f"`reached` 这个读数没有池子就产不出来。")
    return json.loads(pool_path.read_text(encoding="utf-8"))


def pool_fingerprint(pool: dict) -> str:
    """池子指纹 = 全部 `arxiv_id` 排序后哈希。用于断言产出证据量的是**同一个池子**。"""
    h = hashlib.sha256()
    for i in sorted(str(x.get("arxiv_id", "")) for x in pool.get("items", [])):
        h.update((i + "\n").encode())
    return h.hexdigest()[:16]


def queries_fingerprint(queries: dict) -> str:
    """查询表指纹（域 + 查询串，排序后哈希）。改了词表 ⇒ 产出证据立刻过期。"""
    h = hashlib.sha256()
    for d in sorted(queries):
        for q in queries[d]:
            h.update(f"{d}\x00{q}\n".encode())
    return h.hexdigest()[:16]


def reach_rows(prose: dict, queries: dict, pool: dict) -> dict:
    """每个 §2 正向词的 `asked` × `reached`。**只读，不改任何产物。**"""
    import candidate_filter as cf
    import domains as dm
    items = pool.get("items", [])
    docs: list[tuple[str, set]] = []
    for it in items:
        groups = dm.resolve_groups(it.get("query_groups") or [])["resolved"]
        docs.append((cf._blob(it)[1], set(groups)))

    rows: list[dict] = []
    for d in sorted(prose):
        ph = queries.get(d, [])
        for w in prose[d].get("positive", []):
            sub = sum(1 for t, g in docs if d in g and w.lower() in t)
            bnd = sum(1 for t, g in docs if d in g and _boundary_re(w).search(t))
            if sub > 0 and bnd > 0:
                reached = "yes"
            elif sub == 0 and bnd == 0:
                reached = "no"
            else:
                reached = "ambiguous"
            rows.append({"domain": d, "word": w, "asked": _asked(w, ph),
                         "reached": reached, "own_sub": sub, "own_boundary": bnd})

    cells: dict[str, int] = {}
    for r in rows:
        k = f"{r['asked']}_{r['reached']}"
        cells[k] = cells.get(k, 0) + 1
    blind = [r for r in rows if r["asked"] == "none" and r["reached"] != "yes"]
    return {
        "rows": rows,
        "cells": cells,
        "blind": blind,
        "ambiguous": [r for r in rows if r["reached"] == "ambiguous"],
        "pool_window": pool.get("window", {}),
        "pool_fingerprint": pool_fingerprint(pool),
        "pool_items": len(items),
    }


def load_disposition(path: Path = DISPOSITION) -> dict:
    """读逐词处置台账。**读不到 ⇒ exit 2** —— 默认空表会把「一条都没登记」
    伪装成「没有词需要登记」，而那正是 J6 要抓的东西。"""
    if not path.exists():
        raise SystemExit(
            f"🔴 读不到逐词处置台账 {path.name} —— **没测到 ≠ 通过**（exit 2）。\n"
            f"   它回答的是「没为它写查询、或者裸问 0 产出的词，各自怎么处置」。\n"
            f"   台账由 `--probe-yield` 的读数生成，不是手编的。")
    return json.loads(path.read_text(encoding="utf-8"))["entries"]


def load_evidence(yield_path: Path = YIELD) -> dict:
    """读产出证据。**读不到 ⇒ exit 2** —— 这一条专治 #113 那一类：
    *门禁从没跑过它守的东西*。改了 `QUERY_GROUPS` 就必须重跑 `--probe-yield`。"""
    if not yield_path.exists():
        raise SystemExit(
            f"🔴 读不到产出证据 {yield_path.name} —— **没测到 ≠ 通过**（exit 2）。\n"
            f"   它回答的是「这些查询**发出去过没有、有没有人答**」。\n"
            f"   ⚠️ 改了 `QUERY_GROUPS` 之后**必须重跑**（这是有意的耦合）：\n"
            f"   python3 check_keyword_tables.py --probe-yield --since <START> --until <END>")
    ev = json.loads(yield_path.read_text(encoding="utf-8"))
    if not (ev.get("queries") or []):
        raise SystemExit(f"🔴 {yield_path.name} 里一条查询证据都没有 —— **没测到 ≠ 通过**（exit 2）")
    return ev


def judge_disposition(prose: dict, queries: dict, raws: dict, reach: dict,
                      declared: dict, word_ev: dict) -> tuple[dict, list[str]]:
    """**J6 盲词处置**：登记与事实**双向**对齐。

    单方向（「盲词都要有登记」）会漏掉更危险的一半：**登记还在、条件已经不成立**
    —— 那正是台账 #84 的永久豁免。所以每种处置都带**正反两句话**。

    ⚠️ `queries` 是**短语**、`raws` 是**原串**、`word_ev` 是**词级产出证据**：
    三把尺各管各的。断定「登记的那条查询有没有落地」必须查**原串**（登记里写的
    就是一条查询串）。首版只传了短语，于是夹具里 `abs:"alpha" OR abs:"beta"`
    被判「没落地」—— **登记表与查询表用了两把尺**，而它并不报错，
    只是把每条登记都判成空承诺。
    """
    issues: list[str] = []
    by_key = {f"{r['domain']}::{r['word']}": r for r in reach["rows"]}
    asked_of = {}
    for d in sorted(prose):
        ph = queries.get(d, [])
        for w in prose[d].get("positive", []):
            asked_of[f"{d}::{w}"] = _asked(w, ph)
    in_table = {f"{d}\x00{q}" for d in raws for q in raws[d]}

    unregistered = sorted(f"{r['domain']}::{r['word']}" for r in reach["blind"]
                          if f"{r['domain']}::{r['word']}" not in declared)
    if unregistered:
        issues.append(
            f"J6 这些词**没为它写查询、本域池子里也一篇没进**，却没有任何处置登记："
            f"{unregistered} —— 「没人问它」与「问不到」在读数上长得一模一样，"
            f"这正是 P1 的 `if not domains: keep` 在**词级**的复现")

    # 词级证据说「裸问 0 产出」的词，无论它有没有被写进查询串，都必须有处置：
    # 写在查询串里而自己问不到，正是 `ABSORBED`（搭车）那一态。
    zero_unreg = sorted(k for k, r in word_ev.items()
                        if r.get("bare_total") == 0 and k not in declared)
    if zero_unreg:
        issues.append(
            f"J6 这些词**裸问实测 0 产出**，却没有处置登记：{zero_unreg} —— "
            f"证据已经摆在这里了，登记不用猜")

    readings: dict[str, dict] = {}
    for key, reg in declared.items():
        kind = reg.get("kind", "?")
        d, _, w = key.partition("::")
        r = by_key.get(key)
        if r is None:
            issues.append(f"J6 登记 `{key}` 不在 §2 的该域正向词里 —— 登记一个不存在的词"
                          f"是最难发现的一类腐烂（它永远不会过期，因为它没有对应物）")
            continue
        reading = {"kind": kind, "asked": r["asked"], "reached": r["reached"],
                   "bare_total": (word_ev.get(key) or {}).get("bare_total")}
        readings[key] = reading
        bare = reading["bare_total"]
        q = reg.get("query")
        if q is not None and f"{d}\x00{q}" not in in_table:
            issues.append(f"J6 `{key}` 登记了一条查询却**没落地**：`{q[:60]}` "
                          f"不在 `QUERY_GROUPS['{d}']` 里 —— **登记了没做 = 空承诺**")
        if kind == "QUERY" and r["asked"] != "strict":
            issues.append(f"J6 `{key}` 处置写 `QUERY`，但该词**仍不是 strict**"
                          f"（asked={r['asked']}）—— 查询没真正点名这个词")
        if kind == "REWORD" and r["asked"] == "strict":
            issues.append(f"J6 `{key}` 处置写 `REWORD`（词本身不进查询），却已经是 strict "
                          f"—— 登记与事实不符，请改成 `QUERY`")
        if kind == "ALIAS":
            tgt = f"{d}::{reg.get('of', '')}"
            if asked_of.get(tgt) != "strict":
                issues.append(f"J6 `{key}` 登记为 `{reg.get('of')}` 的别名，但那个词自己"
                              f"**没人问**（asked={asked_of.get(tgt)}）—— 别名指向没人问的词 = 别名也不成立")
        if kind == "NOT_HARVESTABLE":
            if r["asked"] == "strict":
                issues.append(f"J6 `{key}` 登记为「不可收割」，但它**已经被问到了**"
                              f"（asked=strict）⇒ 登记过期，请删掉或改成 `QUERY`（台账 #84）")
            if bare is None:
                issues.append(f"J6 `{key}` 登记为「不可收割」，但**没有词级产出证据** "
                              f"—— 这条登记的理由是实测的，不能只靠断言")
            elif bare != 0:
                issues.append(f"J6 过期登记：`{key}` 登记为「不可收割」，但实测裸词 "
                              f"total={bare} ⇒ 理由已不成立（#84）")
        if kind == "ABSORBED":
            if r["asked"] != "strict":
                issues.append(f"J6 `{key}` 登记为 `ABSORBED`（搭同组别的车），但它"
                              f"**根本没被写进查询**（asked={r['asked']}）—— 那就不是搭车，"
                              f"是没问，应改成 `NOT_HARVESTABLE` 或 `REWORD`")
            if bare is None or bare != 0:
                issues.append(f"J6 `{key}` 登记为 `ABSORBED`，但字面量证据说它自己的产出 "
                              f"bare_total={bare} ⇒ 它在干活，不是搭车")
        readings[key]["issues"] = [i for i in issues if f"`{key}`" in i or f"`{key}::" in i]
    return readings, issues


def judge_yield(queries: dict, pool: dict, declared_dead: dict, ev: dict,
                yield_path: Path = YIELD) -> tuple[dict, list[str]]:
    """**J7 收割查询产出证据**：`asked` 只说明「问了」，不说明「有人答」。

    ⚠️ 这一条的**全部意义**是把 #113 那一类挡在门外：*门禁从没跑过它守的脚本*、
    *查询写了但从没发出去*。所以**证据缺失 = exit 2**（没测到 ≠ 通过），
    而**证据过期 = 判红**（改了表还用旧证据，读数自述与实际不符）。

    ⚠️ 证据**从参数进来**，本函数不自己读文件，也不读任何全局表。
    首版它既读文件、又直接读模块级 `WORD_DISPOSITION`，于是夹具传进来的处置表
    **判据根本看不见** ——「`NOT_HARVESTABLE` 的理由与证据不符」那条用例当场判不出红。
    **一半走参数、一半读全局**，在这种写法里就是静默失明。
    词级判定已全部归到 J6（那边拿得到 `asked`/`reached`/`bare_total` 三样）。
    """
    issues: list[str] = []
    want_fp = queries_fingerprint(queries)
    want_pool = pool_fingerprint(pool)
    win = pool.get("window", {})
    rows = ev.get("queries") or []

    have = {(r["domain"], r["query"]) for r in rows}
    want = {(d, q) for d in queries for q in queries[d]}
    missing = sorted(want - have)
    if missing:
        raise SystemExit(
            f"🔴 这些查询**没有产出证据**（改了表没重跑 --probe-yield）："
            f"{[f'{d}: {q[:44]}' for d, q in missing][:6]}"
            f"{' …共 %d 条' % len(missing) if len(missing) > 6 else ''} —— exit 2")
    extra = sorted(have - want)
    if extra:
        issues.append(f"J7 证据里有 `QUERY_GROUPS` 里**已经没有的**查询："
                      f"{[f'{d}: {q[:40]}' for d, q in extra][:4]} —— 表被改过，证据必须重跑")

    if ev.get("queries_fingerprint") != want_fp:
        issues.append(f"J7 产出证据的**查询指纹过期**（证据 {ev.get('queries_fingerprint')} "
                      f"≠ 现表 {want_fp}）—— 改了词表就必须重跑 `--probe-yield`")
    if ev.get("pool_fingerprint") != want_pool:
        issues.append(f"J7 产出证据量的**不是这个池子**（证据 {ev.get('pool_fingerprint')} "
                      f"≠ 现池 {want_pool}）")
    ew = ev.get("window") or {}
    if (ew.get("pool_start"), ew.get("pool_end")) != (win.get("start"), win.get("end")):
        issues.append(f"J7 产出证据与池子**不同尺**：证据记的池窗口 "
                      f"{ew.get('pool_start')}→{ew.get('pool_end')} ≠ 池子 "
                      f"{win.get('start')}→{win.get('end')} —— 两个读数不可比")

    dead = [f"{r['domain']}\x00{r['query']}" for r in rows if r.get("total") == 0]
    truncated = [r for r in rows if r.get("truncated")]
    for key in dead:
        reg = declared_dead.get(key)
        if reg is None:
            d, _, q = key.partition("\x00")
            issues.append(f"J7 这条查询**本窗口 0 产出**却没登记：`{d}` / `{q[:60]}` —— "
                          f"「问了没人答」要么改准查询、要么写下来，不许静默")
        elif not (reg.get("why") and reg.get("expires_when")):
            issues.append(f"J7 零产出查询 `{key.partition(chr(0))[2][:50]}` 的登记缺 `why`/`expires_when`")
    for key, reg in declared_dead.items():
        if key not in dead:
            issues.append(f"J7 过期登记：`{key.partition(chr(0))[2][:50]}` "
                          f"**已经有产出了** ⇒ 请删掉登记（台账 #84）")

    # --- 词级证据在这里只进读数；对它的**判定**在 J6（处置那一侧）---
    word_rows = {f"{r['domain']}::{r['word']}": r for r in (ev.get("words") or [])}

    reading = {
        "evidence": ev.get("_path", YIELD.name),
        "generated_at": ev.get("generated_at"),
        "window": ew,
        "queries": len(rows),
        "queries_dead": len(dead),
        "queries_truncated": len(truncated),
        "dead_list": [f"{r['domain']}: {r['query']}" for r in rows if r.get("total") == 0],
        "truncated_list": [f"{r['domain']}: {r['query'][:56]} (total={r.get('total')})"
                           for r in truncated],
        "words": len(word_rows),
        "words_dead": sum(1 for r in word_rows.values() if r.get("bare_total") == 0),
        "queries_fingerprint": want_fp,
        "pool_fingerprint": want_pool,
    }



    # --- 证据/台账**必须入库**：别让「新克隆必然 exit 2」悄悄发生 ---
    # ⚠️ `.gitignore:93` 是 `paper2skills-research/data/**/*.json` —— 它把 data/ 下
    # **所有** json 都挡在门外，而本函数的输入正住在那里。本批就踩了：三个证据文件
    # 生成好了、门禁也全绿，但它们**从没进过仓库** ⇒ 换一台机器就是 exit 2。
    # 这与台账 **#12**（`k1_l5.json` 被同一条 .gitignore 忽略 ⇒ 新克隆必然没有它）**同源同形**，
    # 那条已经写在 CLAUDE.md 里，仍然以新文件重新发生 ⇒ 判据必须自己盯着，
    # 而不是靠人记得「这个要 -f」。
    # ⚠️ 必须带 `--no-index`：`git check-ignore` **默认跳过已跟踪文件**，
    # 于是这份判据在「文件已入库」之后会因为**被修好了**而恒绿 ——
    # 它会永远不再测试任何东西，而读数看起来一切正常。
    # 实测撞法：拿一个**已跟踪**的 data/*.json 当探针做反向控制，它报「不被忽略」。
    # 带 `--no-index` 才是问**规则**：「这个路径，按 .gitignore 该不该被挡？」
    for label, pth in (("产出证据", yield_path), ("逐词处置台账", DISPOSITION)):
        try:
            r = subprocess.run(["git", "check-ignore", "--no-index", "-q", str(pth)],
                               cwd=REPO, capture_output=True)
        except (OSError, ValueError):
            reading.setdefault("not_in_git", []).append(f"{label}（git 取不到，未判）")
            continue
        if r.returncode == 0:
            issues.append(
                f"J7 {label} `{pth.name}` **被 .gitignore 忽略** ⇒ 它永远不会进仓库，"
                f"而门禁读不到它就 exit 2 ⇒ **新克隆的仓库必然红**。"
                f"修法：在 .gitignore 里显式写 `!{pth.relative_to(REPO)}`（台账 #12 同形）")
        elif r.returncode not in (0, 1):
            reading.setdefault("not_in_git", []).append(f"{label}（git 报 {r.returncode}，未判）")
    if "not_in_git" not in reading:
        reading["not_in_git"] = []

    return reading, issues


def audit(doc_path: Path = DOC, harvest_path: Path = HARVEST,
          declared: dict | None = None, baseline: dict | None = None,
          pool_path: Path | None = None, yield_path: Path | None = None,
          disposition: dict | None = None, dead_queries: dict | None = None) -> dict:
    declared = DECLARED_TABLE_GAPS if declared is None else declared
    baseline = BASELINE if baseline is None else baseline
    disposition = load_disposition() if disposition is None else disposition
    dead_queries = DECLARED_DEAD_QUERIES if dead_queries is None else dead_queries
    if not doc_path.exists():
        raise SystemExit(f"🔴 读不到 {doc_path} —— **没测到 ≠ 通过**")
    prose, notes = parse_section2(doc_path.read_text(encoding="utf-8"))
    if notes.get("fatal"):
        raise SystemExit(f"🔴 {notes['fatal']} —— exit 2（没测到 ≠ 通过）")
    queries = query_phrases(harvest_path)
    raws = query_groups_raw(harvest_path)
    constraint, negative, canonical = code_tables()

    res: dict = {"prose_domains": sorted(prose), "canonical": canonical,
                 "unattributed": notes["unattributed"], "issues": []}

    # --- J1 双向完备 -------------------------------------------------------
    missing_in_doc = [d for d in canonical if d not in prose]
    extra_in_doc = [d for d in prose if d not in canonical]
    odd_domains = [d for d in queries if d not in canonical]
    res["j1"] = {"missing_in_doc": missing_in_doc, "extra_in_doc": extra_in_doc,
                 "query_domains_not_canonical": odd_domains}
    if missing_in_doc:
        res["issues"].append(f"J1 §2 缺这些规范域的段落：{missing_in_doc}")
    if extra_in_doc:
        res["issues"].append(f"J1 §2 有这些非规范域段落：{extra_in_doc}")
    if odd_domains:
        res["issues"].append(f"J1 收割查询里有非规范域：{odd_domains}")

    # --- J2 覆盖率锁 -------------------------------------------------------
    # ⚠️ P4 起把「覆盖」拆成 strict / loose 两个数**分开锁**：一个数同时被两个
    # 方向污染时，锁住它等于锁住了一个谁也解释不清的量（见文件头 P4 那段）。
    tot = cov = strict = loose = 0
    per_domain: dict[str, dict] = {}
    for d in canonical:
        pos = prose.get(d, {}).get("positive", [])
        qs = queries.get(d, [])
        hit = [w for w in pos if _covered(w, qs)]
        asks = {w: _asked(w, qs) for w in pos}
        tot += len(pos)
        cov += len(hit)
        strict += sum(1 for a in asks.values() if a == "strict")
        loose += sum(1 for a in asks.values() if a == "loose")
        per_domain[d] = {"positive": len(pos), "covered": len(hit),
                         "strict": sum(1 for a in asks.values() if a == "strict"),
                         "loose": sum(1 for a in asks.values() if a == "loose"),
                         "queries": len(qs), "missing": [w for w in pos if w not in hit]}
    c_tot = sum(len(prose.get(d, {}).get("constraint", [])) for d in canonical)
    n_tot = sum(len(prose.get(d, {}).get("negative", [])) for d in canonical)
    got = {"positive_total": tot, "positive_asked_strict": strict,
           "positive_asked_loose": loose, "constraint_total": c_tot,
           "negative_total": n_tot, "queries_total": sum(len(v) for v in raws.values())}
    res["j2"] = {"computed": got, "covered": cov, "baseline": baseline,
                 "per_domain": per_domain}
    for k, v in got.items():
        if baseline.get(k) != v:
            res["issues"].append(
                f"J2 覆盖率读数 `{k}` 实测 {v} ≠ 基线 {baseline.get(k)} —— "
                f"改了词表就必须显式改基线（让漂移在 diff 里可见），不许让它悄悄漂")

    # --- J3 无表域登记 / 过期登记 -----------------------------------------
    gaps, stale = {}, []
    for d in canonical:
        wants = bool(prose.get(d, {}).get("constraint", []))
        has = d in constraint
        if wants and not has:
            gaps[d] = True
        if d in declared:
            # 登记的语义是「**这里有一个缺口**」。它仍然成立 ⟺ 表**仍然不存在**。
            # ⚠️ 首版把这里写反了（写成 `has`），症状是**真仓库里两个登记域当场被判过期** ——
            # 反过来也一样致命：写反之后「表补上了而登记还在」会变成绿的，
            # 那正好是 #84 要防的永久豁免。selftest ⑤ 的第三个用例就是冲它来的。
            still_gap = declared[d].get("field") == "constraint" and not has
            if not still_gap:
                stale.append(d)
    res["j3"] = {"gaps": sorted(gaps), "declared": sorted(declared), "stale": stale}
    unregistered = sorted(set(gaps) - set(declared))
    if unregistered:
        res["issues"].append(
            f"J3 这些域 §2 写了约束词、代码里**没有约束表**，且未登记：{unregistered} —— "
            f"「没有表」与「这个域很干净」在读数上长得一模一样（P1 的 `if not domains: keep` 同形态）")
    if stale:
        res["issues"].append(
            f"J3 过期登记：{stale} 的条件已不成立（表已存在）⇒ 请删掉登记"
            f"（台账 #84：永久豁免＝腐烂）")

    # --- J4 后果一等读数（现算，不写死）-----------------------------------
    # ⚠️ 这里的局部名是 `j4_pool` 而**不是** `pool_path`：P4 首版把它写成 `pool_path`，
    # 于是它把 `audit()` 的**参数**覆盖掉了 —— 夹具传进来的池子被静默换成本仓库的真池子
    # （1046 篇），J6 的 `reached` 全部按真池子算，而夹具还以为自己测的是构造样本。
    # 一族两命：**同一个名字有两种含义时，覆盖不报错**。
    # 这不是假想 —— 它是被 `_fixture()` 里那个「D1 的 gamma 应该 reached=yes」的
    # 断言当场抓住的（读数说 reached=no）。
    consequences = {}
    try:
        import candidate_filter as cf
        import domains as dm
        j4_pool = REPO / "paper2skills-research" / "data" / "arxiv_candidates.json"
        if j4_pool.exists():
            items = json.load(open(j4_pool, encoding="utf-8"))["items"]
            for d in sorted(gaps) + sorted(set(declared) - set(gaps)):
                words = [w.lower() for w in prose.get(d, {}).get("constraint", [])]
                labelled = [it for it in items
                            if d in dm.resolve_groups(it.get("query_groups") or [])["resolved"]]
                would_drop = [it for it in labelled
                              if words and not any(w in cf._blob(it)[1] for w in words)]
                consequences[d] = {"labelled": len(labelled),
                                   "would_drop_if_implemented": len(would_drop),
                                   "words": words}
    except Exception as exc:                      # noqa: BLE001
        consequences["<取不到>"] = f"{type(exc).__name__}: {exc}"
    res["j4"] = consequences

    # --- J5 未归属词不静默 -------------------------------------------------
    res["j5"] = {"unattributed": notes["unattributed"]}

    # --- J6 盲词处置（P4）--------------------------------------------------
    pool = load_pool(pool_path or POOL)
    ev = load_evidence(yield_path or YIELD)
    ev["_path"] = (yield_path or YIELD).name
    word_ev = {f"{r['domain']}::{r['word']}": r for r in (ev.get("words") or [])}
    reach = reach_rows(prose, queries, pool)
    res["reach"] = reach
    readings, j6 = judge_disposition(prose, queries, raws, reach, disposition, word_ev)
    res["j6"] = {"disposition": readings, "blind": [f"{r['domain']}::{r['word']}"
                                                     for r in reach["blind"]]}
    res["issues"].extend(j6)
    for k, v in (("blind_words", len(reach["blind"])),):
        if baseline.get(k) != v:
            res["issues"].append(
                f"J6 读数 `{k}` 实测 {v} ≠ 基线 {baseline.get(k)} —— "
                f"改了词表/处置就必须显式改基线（让漂移在 diff 里可见）")
    res["j2"]["computed"]["blind_words"] = len(reach["blind"])

    # --- J7 收割查询产出证据（P4）------------------------------------------
    reading7, j7 = judge_yield(raws, pool, dead_queries, ev, yield_path or YIELD)
    res["j7"] = reading7
    res["issues"].extend(j7)
    for k in ("queries_dead",):
        if baseline.get(k) != reading7[k]:
            res["issues"].append(
                f"J7 读数 `{k}` 实测 {reading7[k]} ≠ 基线 {baseline.get(k)} —— "
                f"改了词表就必须显式改基线")
    return res


# ---------------------------------------------------------------------------
# 274 条的裁决（P2c 登记的工单）
# ---------------------------------------------------------------------------
# P2c 把 274 条被丢弃的论文登记为「待裁决」，并写下前置条件：
#
#   > 要判错杀得问「它是否也该被那个域的收割查询捞到」，**那要正向词表**。
#
# 本批把正向词表接上了（`query_phrases()`），于是可以问这句话了。但**问法必须两段**：
# 只看「换一张域表能不能过」是**不够的** —— 约束表按设计只是**上下文闸门**
# （`table` 出现在 267 篇里、域精度 0.195，任何一篇提到 Table 1 的论文都能过 09 的表），
# 所以「过表」这件事本身几乎不携带归属信息。**归属信息在正向词那一侧。**
#
# 四态（互斥，优先级从高到低；次序本身是判据，见 J7）：
#   · OWN_TOPICAL_DROPPED  命中**本域**主题短语，却仍被本域判丢 —— 仪器自相矛盾
#   · RESCUE_TOPICAL       命中**他域**主题短语 **且** 该域约束表通过 ⇒ 有归属证据
#   · CONTEXT_ONLY         过得了某他域的约束表，但**一个主题短语都不命中** ⇒
#                          **这不是错杀的证据**（换域就换了问题；过表近乎必然）
#   · NO_EVIDENCE          任何域的主题短语都不命中 ⇒ 收割面看不见它
#                          ⚠️「看不见」≠「没用」：我们的查询只有 2–15 条/域
#
# ⚠️ **仪器的性质必须与读数一起报**：主题短语来自各域自己的收割查询，
# 而**独占短语**（只出现在一个域查询里的词）的精度会被「按构造贴标签」抬高 ——
# 命中它并被收割到的论文，按构造就带该域标签。故每条救回都连同**短语精度**与
# **是否独占短语**一起落盘，读数里也给直方图。
FILTERED_POOL = "arxiv_candidates_filtered.json"

S_OWN = "OWN_TOPICAL_DROPPED"
S_RESCUE = "RESCUE_TOPICAL"
S_CONTEXT = "CONTEXT_ONLY"
S_NONE = "NO_EVIDENCE"
STATES = (S_OWN, S_RESCUE, S_CONTEXT, S_NONE)


def _exclusive_phrases() -> dict[str, int]:
    """`{短语: 出现在几个域的收割查询里}` —— 用于标注「独占短语」。"""
    from collections import Counter
    c: Counter = Counter()
    for _d, ps in query_phrases().items():
        for w in set(ps):
            c[w] += 1
    return dict(c)


def adjudicate(dropped_path: Path | None = None, pool_path: Path | None = None) -> dict:
    """把被丢弃的论文四分。**只读，不改任何产物，不改 `judge()`。**"""
    import candidate_filter as cf
    import domains as dm
    data = REPO / "paper2skills-research" / "data"
    dp = Path(dropped_path) if dropped_path else data / FILTERED_POOL
    pp = Path(pool_path) if pool_path else data / "arxiv_candidates.json"
    if not dp.exists() or not pp.exists():
        raise SystemExit(f"🔴 读不到 {dp.name} / {pp.name} —— **没测到 ≠ 通过**（exit 2）")
    art = json.load(open(dp, encoding="utf-8"))
    # ⚠️ 判据看**自述块**，不看文件名（第 2 环接线立的三条纪律之一，逐字沿用）：
    # 把未过滤池复制成这个文件名必须同样被拒。
    filt = art.get("filter")
    if not isinstance(filt, dict) or not isinstance(filt.get("dropped"), list):
        raise SystemExit(
            "🔴 输入里没有过滤器的自述块 `filter.dropped` ⇒ 拒绝判定（exit 2）。\n"
            "   判据看自述块而不是文件名：把未过滤池改名冒充同样会被拒 ——\n"
            "   否则「接线了」与「没接线」在产物上长得一模一样。")
    dropped = filt["dropped"]
    items = json.load(open(pp, encoding="utf-8"))["items"]
    by = {cf._item_id(i): i for i in items}

    qp = query_phrases()
    prec = cf.word_precision(items, qp)
    thr = cf.TOPIC_CLASS_MIN_PRECISION
    topical = {d: [w for w in qp.get(d, [])
                   if (prec[(d, w)]["precision"] or 0.0) > thr] for d in qp}
    has_table = {d: d in cf.DOMAIN_CONSTRAINT for d in qp}
    excl = _exclusive_phrases()

    rows, states = [], {k: 0 for k in STATES}
    any_other_table = 0
    for e in dropped:
        pid = e.get("arxiv_id")
        it = by.get(pid)
        if it is None:
            raise SystemExit(f"🔴 丢弃集里的 {pid} 不在池子里 ⇒ 两份产物不同源（exit 2）")
        title, blob = cf._blob(it)
        recorded = set(dm.resolve_groups(e.get("domains") or [])["resolved"])
        own_ev, rescue_ev, ctx_domains = [], [], []
        for d, ws in topical.items():
            hits = [(w, prec[(d, w)]["precision"], excl.get(w, 1) == 1)
                    for w in ws if w in title or w in blob]
            if not hits:
                continue
            ok, _r = cf.judge(it, d)
            if d in recorded and not ok:
                own_ev.append({"domain": d, "phrases": hits})
            if d not in recorded and ok and has_table[d]:
                rescue_ev.append({"domain": d, "phrases": hits})
        for d in qp:
            if d in recorded or not has_table[d]:
                continue
            if cf.judge(it, d)[0]:
                ctx_domains.append(d)
        if ctx_domains:
            any_other_table += 1
        if own_ev:
            st = S_OWN
        elif rescue_ev:
            st = S_RESCUE
        elif ctx_domains:
            st = S_CONTEXT
        else:
            st = S_NONE
        states[st] += 1
        rows.append({"arxiv_id": pid, "title": it.get("title"),
                     "dropped_under": e.get("domains"), "reason": e.get("reason"),
                     "state": st, "own_evidence": own_ev, "rescue_evidence": rescue_ev,
                     "context_only_domains": ctx_domains})

    # --- 判据 -------------------------------------------------------------
    issues: list[str] = []
    if sum(states.values()) != len(dropped):
        issues.append(f"J6 恒等式破：四态之和 {sum(states.values())} ≠ 丢弃数 {len(dropped)}"
                      f"（**不许静默丢条目**）")
    bad_ctx = [r["arxiv_id"] for r in rows if r["state"] == S_CONTEXT and r["rescue_evidence"]]
    if bad_ctx:
        issues.append(f"J7 `CONTEXT_ONLY` 不许携带归属证据：{bad_ctx[:5]}")
    bad_r = [(r["arxiv_id"], h["domain"]) for r in rows if r["state"] == S_RESCUE
             for h in r["rescue_evidence"] if not has_table[h["domain"]]]
    if bad_r:
        issues.append(f"J7 救回证据不许来自**没有约束表**的域（过表是空的）：{bad_r[:5]}")
    # ⚠️ P2c 那句「226 条换一张域表就能过」的**分解**——这是本批最要紧的一个读数：
    # 过表这件事几乎不携带归属信息，所以必须拆成「有主题证据」与「只有上下文」两半。
    other_pass = [r for r in rows if r["context_only_domains"]]
    other_topical = [r for r in other_pass if r["rescue_evidence"]]
    other_ctx_only = [r for r in other_pass if not r["rescue_evidence"]]
    if len(other_topical) + len(other_ctx_only) != any_other_table:
        issues.append(f"J8 分解恒等式破：{len(other_topical)}+{len(other_ctx_only)} "
                      f"≠ 过他域表总数 {any_other_table}")
    # OWN 那一态的证据短语直方图 —— 用来暴露**独占短语自证**这个仪器性质
    own_hist: Counter = Counter()
    for r in rows:
        if r["state"] != S_OWN:
            continue
        for h in r["own_evidence"]:
            for w, _p, e in h["phrases"]:
                own_hist[(h["domain"], w, e)] += 1
    no_table_rescued = [d for d in qp if not has_table[d]]
    return {"dropped": len(dropped), "states": states, "rows": rows, "issues": issues,
            "any_other_table": any_other_table,
            "other_pass_topical": len(other_topical),
            "other_pass_context_only": len(other_ctx_only),
            "own_evidence_hist": {f"{d}|{w}|{'独占' if e else '共享'}": n
                                  for (d, w, e), n in own_hist.most_common()},
            "topical_phrases": {d: topical[d] for d in topical},
            "no_table_domains": no_table_rescued,
            "precision": {f"{d}|{w}": prec[(d, w)] for d in topical for w in topical[d]},
            "exclusive": {d: [w for w in topical[d] if excl.get(w, 1) == 1] for d in topical}}


def report_adjudication(res: dict) -> None:
    print("274 条被丢弃论文的裁决（四态 + 两段证据）")
    print(f"  丢弃 {res['dropped']} 条 · 他域约束表可过 {res['any_other_table']} 条"
          f"（P2c 登记的口径：226 —— 逐条复算**核对到 {res['any_other_table']}/226**）")
    print(f"  ⭐ 那 226 条**分解**：有主题证据 **{res['other_pass_topical']}** 条 · "
          f"**只有上下文（过表近乎必然，不携带归属信息）{res['other_pass_context_only']} 条**")
    print(f"     （两个数问的不是同一件事：{res['other_pass_topical']} 是「过表**且**有主题证据」，"
          f"{res['states'][S_RESCUE]} 是「有主题证据、过表、**且自己不是因为本域主题矛盾才被丢**」）")
    print("  ── OWN_TOPICAL_DROPPED 的证据短语直方图（**独占短语的自证性质看得见这里**）──")
    for k, n in list(res["own_evidence_hist"].items())[:12]:
        print(f"     {n:3d}  {k}")
    for k in STATES:
        print(f"    {k:22s} {res['states'][k]:3d}")
    print(f"  恒等式：{sum(res['states'].values())} == {res['dropped']}")
    from collections import Counter
    oc = Counter((r["reason"],) for r in res["rows"] if r["state"] == S_OWN)
    if oc:
        print("  OWN_TOPICAL_DROPPED 的原因分布（**原因本身就在说话**："
              "否定词多是判对了，`未命中约束词` 才是自相矛盾）：")
        for (r,), n in oc.most_common(8):
            print(f"     {n:3d}  {r}")
    print("  ── RESCUE_TOPICAL 逐条（可救回，按短语精度降序）──")
    got = sorted((r for r in res["rows"] if r["state"] == S_RESCUE),
                 key=lambda r: -max(p for h in r["rescue_evidence"] for _w, p, _e in h["phrases"]))
    for r in got:
        best = sorted(((h["domain"], w, p, e) for h in r["rescue_evidence"]
                       for w, p, e in h["phrases"]), key=lambda x: -x[2])[:2]
        print(f"     {r['arxiv_id']} 丢于{r['dropped_under']}({r['reason']}) "
              f"救={[(d, w, round(p, 2), '独占' if e else '') for d, w, p, e in best]}")
        print(f"        {str(r['title'])[:78]}")
    print(f"  ⚠️ 没有约束表、**不许当救回证据**的域：{res['no_table_domains']}")
    if res["issues"]:
        print("\n🔴 判红：")
        for i in res["issues"]:
            print(f"  · {i}")
    else:
        print("\n✅ J6/J7 全过")


def report(res: dict) -> None:
    print("词表三向对账（散文 §2 ↔ 收割查询 ↔ 代码表）")
    print(f"  §2 段落 {len(res['prose_domains'])} 个 · 规范域 {len(res['canonical'])} 个")
    j2 = res["j2"]
    c = j2["computed"]
    print(f"  J2 正向词 {c['positive_total']} 个 · 旧口径覆盖 {j2['covered']}"
          f" = **strict {c['positive_asked_strict']}** + loose {c['positive_asked_loose']}"
          f"（strict 才是「为它写了查询」）")
    print(f"     约束词 {c['constraint_total']} 个 · 负向词 {c['negative_total']} 个"
          f" · 收割查询 {c['queries_total']} 条")
    print("  ── 逐域（散文正向 / strict / loose / 查询数）──")
    for d, v in j2["per_domain"].items():
        flag = "  ⚠️" if v["strict"] < v["positive"] else "    "
        print(f"  {flag} {d:18s} {v['positive']:2d} / {v['strict']:2d} / {v['loose']:2d}"
              f"  查询 {v['queries']:2d}   无自己的查询: {v['missing']}")
    print(f"  J3 无约束表的域 {res['j3']['gaps']}（已登记 {res['j3']['declared']}）")
    for d, v in res["j4"].items():
        if isinstance(v, dict):
            print(f"     {d:12s} 带此标签 {v['labelled']:3d} 篇 · "
                  f"按散文表实现**会再丢 {v['would_drop_if_implemented']} 篇** · 词={v['words']}")
        else:
            print(f"     {d} {v}")
    print(f"  J5 §2 里未归属的反引号词 {len(res['j5']['unattributed'])} 个"
          f"{res['j5']['unattributed'][:12]}")

    # --- J6：asked × reached 六格 ------------------------------------------
    rc = res["reach"]
    print(f"  J6 收割面六格（asked × reached，池子 {rc['pool_items']} 篇"
          f" {rc['pool_window'].get('start')}→{rc['pool_window'].get('end')}）")
    for a in ("strict", "loose", "none"):
        cells = {r: rc["cells"].get(f"{a}_{r}", 0) for r in ("yes", "no", "ambiguous")}
        note = {"strict": "为它写了查询", "loose": "只是子串（伪覆盖）", "none": "没为它写查询"}[a]
        print(f"     {a:7s} reached 有 {cells['yes']:3d} · 无 {cells['no']:3d}"
              f" · 存疑 {cells['ambiguous']:2d}   （{note}）")
    print(f"     ⭐ 盲词（没写查询 且 本域零进池，存疑按保守算）= **{c['blind_words']}**")
    print(f"     ⭐ 没写查询、但本域池子里**一直在进** = "
          f"{rc['cells'].get('none_yes', 0)}（补查询对它们没有增量）")
    print(f"     ⚠️ 两个口径不一致（子串/边界）{len(rc['ambiguous'])} 个："
          f"{[r['domain'] + '::' + r['word'] for r in rc['ambiguous']]}")
    kinds: Counter = Counter(v["kind"] for v in res["j6"]["disposition"].values())
    print(f"     处置登记 {len(res['j6']['disposition'])} 条 "
          f"{dict(kinds)}  ← 「问了」与「问得到」是两件事，逐词分开记账")
    for k, v in sorted(res["j6"]["disposition"].items()):
        print(f"       · {v['kind']:16s} {k:34s} bare={v['bare_total']} "
              f"{'✅' if not v['issues'] else '🔴'}")

    # --- J7：问了 vs 答了 ---------------------------------------------------
    j7 = res["j7"]
    print(f"  J7 产出证据 `{j7['evidence']}`（{j7['generated_at']}）")
    print(f"     查询 {j7['queries']} 条 · **零产出 {j7['queries_dead']}**"
          f" · 满上限截断 {j7['queries_truncated']}")
    for x in j7["dead_list"]:
        print(f"       ⚠️0产出 {x[:96]}")
    print(f"     词级证据 {j7['words']} 个 · 裸词 0 产出 {j7['words_dead']}")

    if res["issues"]:
        print("\n🔴 判红：")
        for i in res["issues"]:
            print(f"  · {i}")
    else:
        print("\n✅ 七条判据全过")


# ---------------------------------------------------------------------------
# selftest：每条判据各配一份**能打红的篡改样本**
# ---------------------------------------------------------------------------
def _fixture(domains=("D1", "D2")) -> tuple:
    """夹具：**六元组**（文档 / 查询表 / 约束表 / 负向表 / 池子 / 处置登记）。

    P4 起夹具必须自带**池子**与**产出证据**，因为 J6/J7 的读数来自它们 ——
    而真仓库的池子里没有 `D1`/`D2`，拿真池子跑夹具会让每个词都变成盲词、
    把「干净夹具必须过」这条反向控制弄坏。夹具池子刻意造出三态：

    · `alpha`/`beta` —— 有查询（strict）
    · `gamma`@D1     —— 没查询，但**池子里有**（reached ⇒ 不算盲词）
    · `delta` 全体、`gamma`@D2 —— 没查询也没进池（**盲词 ⇒ 必须登记**）
    """
    doc = ["## 2. 按领域", ""]
    for d in domains:
        doc += [f"### {d}", "",
                "- **正向**：`alpha`、`beta`、", "  `gamma`、`delta`", "",
                "- **约束词**：`ctxone`、`ctxtwo`", "",
                "- **本域负向**：`badone`", ""]
    doc += ["", "## 3. 实测污染数据", ""]
    q = {d: ['abs:"alpha" OR abs:"beta"'] for d in domains}
    con = {d: ["ctxone"] for d in domains}
    neg = {d: ["badone"] for d in domains}
    pool = {"window": {"start": "2026-01-01", "end": "2026-01-31"},
            "items": [{"arxiv_id": "1111.00001", "title": "gamma forecast",
                       "abstract": "a study of gamma", "query_groups": ["D1"]}]}
    disp = {f"{d}::delta": {"kind": "REWORD", "query": 'abs:"alpha" OR abs:"beta"',
                            "why": "夹具：词本身不进查询，由 alpha/beta 那条引入"}
            for d in domains}
    disp.update({f"{d}::gamma": {"kind": "REWORD", "query": 'abs:"alpha" OR abs:"beta"',
                                 "why": "夹具"} for d in domains if d != "D1"})
    return "\n".join(doc), q, con, neg, pool, disp


def _fixture_evidence(q: dict, pool: dict, dead: tuple = ()) -> dict:
    """夹具产出证据：每条查询给一条记录；词级证据只给「没有自己查询」的词。"""
    rows = [{"domain": d, "query": query,
             "total": 0 if query in dead else 3, "returned": 0 if query in dead else 2,
             "truncated": False}
            for d in sorted(q) for query in q[d]]
    words = [{"domain": d, "word": w, "bare_total": 7, "bare_returned": 3}
             for d in sorted(q) for w in ("gamma", "delta")]
    return {"generated_at": "2026-01-31T00:00:00+00:00",
            "window": {"start": "202601010000", "end": "202601310000",
                       "pool_start": pool["window"]["start"],
                       "pool_end": pool["window"]["end"]},
            "queries_fingerprint": queries_fingerprint(q),
            "pool_fingerprint": pool_fingerprint(pool),
            "max_per_query": 60, "queries": rows, "words": words}


def _run_fixture(fx, con=None, neg=None, declared=None, baseline=None, canonical=None,
                 disposition=None, dead=None, registered=None, evidence=None,
                 pool_path=None, yield_path=None, no_yield=False):
    """用夹具跑一遍 audit（不碰真仓库）。

    `fx` 是 `_fixture()` 的六元组；`con`/`neg` 传 None 表示沿用夹具自带的表，
    传 `{}` 表示**这个域根本没有表**（J3 要测的那一态）。

    ⚠️ `dead`（证据里 0 产出的查询）与 `registered`（登记为零产出的查询）
    **必须是两个参数**：把它们合成一个，就再也测不出「0 产出但没登记」这一态
    —— 而那正是判据要抓的东西。
    """
    import candidate_filter as cf
    import domains as dm
    text, q, fx_con, fx_neg, fx_pool, fx_disp = fx
    tmp = Path(tempfile.mkdtemp(prefix="p2s-kwt-"))
    doc = tmp / "doc.md"
    doc.write_text(text, encoding="utf-8")
    har = tmp / "h.py"
    har.write_text("QUERY_GROUPS = " + repr(q) + "\n", encoding="utf-8")
    pp = Path(pool_path) if pool_path else tmp / "pool.json"
    if pool_path is None:
        pp.write_text(json.dumps(fx_pool, ensure_ascii=False), encoding="utf-8")
    yp = Path(yield_path) if yield_path else tmp / "yield.json"
    if yield_path is None and not no_yield:
        ev = _fixture_evidence(q, fx_pool, dead or ())
        if evidence:
            ev.update(evidence)
        yp.write_text(json.dumps(ev, ensure_ascii=False), encoding="utf-8")
    old_c, old_n, old_can = cf.DOMAIN_CONSTRAINT, cf.DOMAIN_NEGATIVE, dm.CANONICAL
    reg = dead if registered is None else registered
    dead_reg = {} if reg is None else {
        f"{d}\x00{qq}": {"why": "夹具：本窗口 0 产出", "expires_when": "该查询有产出"}
        for d in q for qq in q[d] if qq in reg}
    try:
        cf.DOMAIN_CONSTRAINT = fx_con if con is None else con
        cf.DOMAIN_NEGATIVE = fx_neg if neg is None else neg
        dm.CANONICAL = list(canonical if canonical is not None else cf.DOMAIN_CONSTRAINT.keys())
        return audit(doc, har, declared if declared is not None else {},
                     baseline if baseline is not None else {},
                     pool_path=pp, yield_path=yp,
                     disposition=fx_disp if disposition is None else disposition,
                     dead_queries=dead_reg)
    finally:
        cf.DOMAIN_CONSTRAINT, cf.DOMAIN_NEGATIVE, dm.CANONICAL = old_c, old_n, old_can


def _mkfx(doc: str, q: dict, con: dict, neg: dict, pool: dict | None = None,
          disp: dict | None = None) -> tuple:
    """把「文档 + 三张表」补成六元组，池子与处置给**可推理的默认值**。

    · 池子默认是**空的** ⇒ 所有非 strict 词都 `reached=no`（盲词）
    · 处置默认**自动登记**每一个盲词为 `REWORD`（指向该域第一条查询）
      —— 于是这些夹具测的是「别的判据」，而不是被 J6 挡住。
      要测 J6 本身时，显式传 `disp`。
    """
    pool = pool or {"window": {"start": "2026-01-01", "end": "2026-01-31"}, "items": []}
    if disp is None:
        prose, _ = parse_section2(doc)
        disp = {}
        for d, tab in prose.items():
            ph = [p.strip().lower() for qq in q.get(d, []) for p in _Q_ABS.findall(qq)]
            first = (q.get(d) or [""])[0]
            for w in tab.get("positive", []):
                if _asked(w, ph) != "strict":
                    disp[f"{d}::{w}"] = {"kind": "REWORD", "query": first, "why": "夹具默认"}
    return doc, q, con, neg, pool, disp


def _base(pos, strict, con, neg, q, blind, loose=0, dead=0) -> dict:
    """夹具基线：**八个读数一个都不许少** —— 少一个就会以「基线 None ≠ 实测」判红。"""
    return {"positive_total": pos, "positive_asked_strict": strict,
            "positive_asked_loose": loose, "constraint_total": con,
            "negative_total": neg, "queries_total": q,
            "blind_words": blind, "queries_dead": dead}


def selftest() -> int:
    ok = True

    def chk(name, cond, extra=""):
        nonlocal ok
        print(f"  {'✅' if cond else '🔴'} {name}" + (f"  {extra}" if extra else ""))
        ok = ok and bool(cond)

    print("① 干净夹具：七条判据必须全过（**反向控制** —— 判据过严会被当坏工具绕过）")
    B1 = _base(4, 2, 2, 1, 1, 1)
    B2 = _base(8, 4, 4, 2, 2, 3)
    r = _run_fixture(_fixture(), baseline=B2)
    chk("干净夹具 0 issue", not r["issues"], str(r["issues"])[:160])
    chk("续行被解析到（每域 4 个正向词，不是 2 个）",
        r["j2"]["computed"]["positive_total"] == 8, str(r["j2"]["computed"]))
    chk("旧口径覆盖 = 4/8（每域 alpha/beta 命中，gamma/delta 未进查询）",
        r["j2"]["covered"] == 4)
    chk("**strict 与 loose 分开报**：这里 4/0（不是把子串也算成覆盖）",
        (r["j2"]["computed"]["positive_asked_strict"],
         r["j2"]["computed"]["positive_asked_loose"]) == (4, 0))
    chk("J6 三态分清：`gamma`@D1 池内有 ⇒ 不算盲词（盲词 3 不是 4）",
        r["j2"]["computed"]["blind_words"] == 3,
        str(r["reach"]["cells"]))

    print("② #118 续行缺陷回归：续行词必须被解析到，且**少算必须被抓**")
    r2 = _run_fixture(_fixture(domains=("D1",)), baseline=B1, canonical=["D1"])
    chk("4 个正向词全在（`gamma`/`delta` 在续行上）",
        r2["j2"]["per_domain"]["D1"]["positive"] == 4, str(r2["j2"]["per_domain"]["D1"]))
    r2b = _run_fixture(_fixture(domains=("D1",)),
                       baseline=_base(2, 1, 2, 1, 1, 1), canonical=["D1"])
    chk("把基线写成 2（模拟首版只看见标签行）⇒ J2 判红",
        any("positive_total" in i for i in r2b["issues"]), str(r2b["issues"])[:90])

    print("③ #119 同行换栏：`+ 约束 `x`` 之后的词必须归约束栏")
    t3 = ["## 2. 按领域", "", "### D1", "",
          "- **正向**：`alpha`", "  1. `beta` + 约束 `ctxone` / `ctxtwo`", "",
          "- **本域负向**：`bad`", "", "## 3. x", ""]
    fx3 = _mkfx("\n".join(t3), {"D1": ['abs:"alpha"']}, {"D1": ["ctxone"]}, {"D1": ["bad"]})
    r3 = _run_fixture(fx3, baseline=_base(2, 1, 2, 1, 1, 1), canonical=["D1"])
    chk("`ctxone`/`ctxtwo` 落进约束栏，不污染正向分母",
        r3["j2"]["per_domain"]["D1"]["positive"] == 2, str(r3["j2"]["per_domain"]["D1"]))
    chk("约束栏去重后 2 个", r3["j2"]["computed"]["constraint_total"] == 2,
        str(r3["j2"]["computed"]))

    print("④ J1 双向完备：缺一段 / 多一段都判红")
    r4 = _run_fixture(_fixture(), baseline=B2, canonical=["D1", "D2", "D3"])
    chk("§2 缺 D3 ⇒ 判红", any("J1" in i and "D3" in i for i in r4["issues"]),
        str(r4["issues"])[:90])
    t5 = _fixture()[0].replace("### D2", "### 99-不存在")
    fx5 = _mkfx(t5, {"D1": ['abs:"alpha"'], "99-不存在": ['abs:"alpha"']},
                {"D1": ["ctxone"], "99-不存在": ["ctxone"]},
                {"D1": ["badone"], "99-不存在": ["badone"]})
    r5 = _run_fixture(fx5, baseline=_base(4, 2, 4, 2, 4, 2), canonical=["D1", "D2"])
    chk("§2 多一段非规范域 ⇒ 判红（且双向都报出来）",
        any("J1" in i for i in r5["issues"]) and r5["j1"]["extra_in_doc"] == ["99-不存在"],
        str(r5["issues"])[:90])

    print("⑤ J3 无表域：未登记判红；登记后绿；条件不成立 ⇒ 过期判红")
    fx6 = _fixture(domains=("D1",))
    r6 = _run_fixture(fx6, con={}, baseline=B1, canonical=["D1"])
    chk("散文写了约束词而代码无表且未登记 ⇒ 判红",
        any("J3" in i and "未登记" in i for i in r6["issues"]), str(r6["issues"])[:90])
    decl = {"D1": {"field": "constraint", "why": "x", "expires_when": "y"}}
    r7 = _run_fixture(fx6, con={}, declared=decl, baseline=B1, canonical=["D1"])
    chk("登记后不再因未登记判红", not any("未登记" in i for i in r7["issues"]),
        str(r7["issues"])[:90])
    r8 = _run_fixture(fx6, declared=decl, baseline=B1, canonical=["D1"])
    chk("表已存在而登记还在 ⇒ **过期登记判红**（#84）",
        any("过期" in i for i in r8["issues"]), str(r8["issues"])[:90])

    print("⑤b #123 缩进引用块不得被当成续行（本批自己踩的：§2 里的订正引用块）")
    t5b = ["## 2. 按领域", "", "### D1", "",
           "- **约束词**：`ctxone`",
           "  > ⚠️ 订正：`should_not_be_a_field_word`", "",
           "- **本域负向**：`bad`", "", "## 3. x", ""]
    fx5b = _mkfx("\n".join(t5b), {"D1": ['abs:"alpha"']}, {"D1": ["ctxone"]}, {"D1": ["bad"]})
    r5b = _run_fixture(fx5b, baseline=_base(1, 0, 1, 1, 1, 1), canonical=["D1"])
    chk("引用块里的反引号词不进约束栏（分母不许自己变大）",
        r5b["j2"]["computed"]["constraint_total"] == 1, str(r5b["j2"]["computed"]))

    print("⑥ J5 未归属词不静默 + 取不到就 exit 2（不许猜写法）")
    t9 = _fixture()[0].replace("### D2", "### D2\n\n- **注意**：`unattributed_word`")
    fx9 = _mkfx(t9, {"D1": ['abs:"alpha"'], "D2": ['abs:"alpha"']},
                {"D1": ["ctxone"], "D2": ["ctxone"]},
                {"D1": ["badone"], "D2": ["badone"]})
    r9 = _run_fixture(fx9, baseline=_base(8, 2, 4, 2, 2, 6))
    chk("未归属词进了读数", "unattributed_word" in r9["j5"]["unattributed"], str(r9["j5"]))
    for src, why in (("QUERY_GROUPS = dict()\n", "不是纯字面量"),
                     ("OTHER = {}\n", "找不到")):
        bad = Path(tempfile.mkdtemp(prefix="p2s-kwt-bad-")) / "h.py"
        bad.write_text(src, encoding="utf-8")
        raised = False
        try:
            # ⚠️ 显式传 `disposition={}`：这条用例测的是**取 QUERY_GROUPS 的写法**，
            # 不该因为「逐词处置台账文件在不在」而变红 —— 那会让一个无关文件的
            # 有无，伪装成这条判据的通过或失败。
            audit(DOC, bad, {}, {}, disposition={})
        except SystemExit as e:
            raised = why in str(e)
        chk(f"`QUERY_GROUPS` 取不到（{why}）⇒ SystemExit，不是静默取空", raised)
    # 反向控制：#120 本体 —— **带注解的写法必须取得到**（首版只认 `ast.Assign`）
    good = Path(tempfile.mkdtemp(prefix="p2s-kwt-ok-")) / "h.py"
    good.write_text('QUERY_GROUPS: dict[str, list[str]] = {"D1": [\'abs:"alpha"\']}\n',
                    encoding="utf-8")
    chk("`QUERY_GROUPS: dict[...] = {...}`（AnnAssign）也取得到",
        query_phrases(good) == {"D1": ["alpha"]}, str(query_phrases(good)))

    # -----------------------------------------------------------------------
    # P4 新增两条
    # -----------------------------------------------------------------------
    print("⑦ J6 盲词处置：**四个态各自双向**（登记与事实任一方向不符都要被抓）")
    fx1 = _fixture(domains=("D1",))
    r10 = _run_fixture(fx1, baseline=B1, canonical=["D1"], disposition={})
    chk("盲词（`delta`）没登记 ⇒ 判红",
        any("J6" in i and "没有任何处置登记" in i for i in r10["issues"]),
        str(r10["issues"])[:110])

    D = 'abs:"alpha" OR abs:"beta"'
    def disp_of(kind, **kw):
        return {"D1::delta": dict({"kind": kind, "why": "x"}, **kw)}

    r11 = _run_fixture(fx1, baseline=B1, canonical=["D1"],
                       disposition=disp_of("QUERY", query=D))
    chk("`QUERY` 登记但该词**仍非 strict** ⇒ 判红（登记了没兑现）",
        any("查询没真正点名这个词" in i for i in r11["issues"]), str(r11["issues"])[:110])
    r12 = _run_fixture(fx1, baseline=B1, canonical=["D1"],
                       disposition=disp_of("QUERY", query='abs:"delta"'))
    chk("`QUERY` 登记 + 查询**没落地**表里 ⇒ 判红（空承诺）",
        any("没落地" in i for i in r12["issues"]), str(r12["issues"])[:110])
    r13 = _run_fixture(fx1, baseline=B1, canonical=["D1"],
                       disposition=disp_of("REWORD", query=D))
    chk("`REWORD` 且词仍非 strict + 查询在表里 ⇒ **绿**（反向控制）",
        not any("J6" in i for i in r13["issues"]), str(r13["issues"])[:110])
    r14 = _run_fixture((fx1[0], {"D1": [D, 'abs:"delta"']}, fx1[2], fx1[3], fx1[4],
                        {"D1::delta": {"kind": "REWORD", "query": D, "why": "x"}}),
                       baseline=_base(4, 3, 2, 1, 2, 0), canonical=["D1"])
    chk("`REWORD` 但查询把词点成了 strict ⇒ 判红（登记与事实不符）",
        any("登记与事实不符" in i for i in r14["issues"]) and len(r14["issues"]) == 1,
        str(r14["issues"])[:110])
    r15 = _run_fixture(fx1, baseline=B1, canonical=["D1"],
                       disposition=disp_of("ALIAS", of="nobody-asked-this"))
    chk("`ALIAS` 指向一个**没人问**的词 ⇒ 判红",
        any("别名也不成立" in i for i in r15["issues"]), str(r15["issues"])[:110])
    r16 = _run_fixture(fx1, baseline=B1, canonical=["D1"],
                       disposition=disp_of("ALIAS", of="alpha"))
    chk("`ALIAS` 指向 `alpha`（strict）⇒ 绿（反向控制）",
        not any("J6" in i for i in r16["issues"]), str(r16["issues"])[:110])
    r17 = _run_fixture(fx1, baseline=B1, canonical=["D1"],
                       disposition=disp_of("NOT_HARVESTABLE", query=D),
                       evidence={"words": [{"domain": "D1", "word": "delta",
                                            "bare_total": 0}]})
    chk("`NOT_HARVESTABLE` 且词仍非 strict + 证据也说裸词 0 产出 ⇒ 绿（反向控制）",
        not r17["issues"], str(r17["issues"])[:110])
    r18 = _run_fixture(fx1, baseline=B1, canonical=["D1"],
                       disposition={"D1::alpha": {"kind": "NOT_HARVESTABLE", "why": "x"},
                                    "D1::delta": {"kind": "REWORD", "query": D, "why": "x"}},
                       evidence={"words": [{"domain": "D1", "word": "alpha",
                                            "bare_total": 0}]})
    chk("`NOT_HARVESTABLE` 但那个词**已经被问到了** ⇒ 判红（#84 过期登记）",
        any("已经被问到了" in i for i in r18["issues"]) and len(r18["issues"]) == 1,
        str(r18["issues"])[:110])
    r19 = _run_fixture(fx1, baseline=B1, canonical=["D1"],
                       disposition=disp_of("REWORD", query=D)
                       | {"D1::ghost": {"kind": "REWORD", "query": D, "why": "x"}})
    chk("登记了一个**§2 里不存在的词** ⇒ 判红（它永远不会过期，因为没有对应物）",
        any("不在 §2" in i for i in r19["issues"]) and len(r19["issues"]) == 1,
        str(r19["issues"])[:110])

    print("⑧ J7 产出证据：**缺证据 exit 2**、过期判红、零产出必须登记")
    fx1q = fx1[1]
    ev = _fixture_evidence(fx1q, fx1[4])

    def raises2(**kw):
        try:
            _run_fixture(fx1, baseline=B1, canonical=["D1"], **kw)
        except SystemExit as e:
            return "产出证据" in str(e) or "一条查询证据" in str(e)
        return False

    chk("**证据文件不存在 ⇒ exit 2**（没测到 ≠ 通过）", raises2(no_yield=True),
        "audit 抛 SystemExit")
    chk("少一条查询的证据 ⇒ exit 2（改了表没重跑 --probe-yield）",
        raises2(evidence={"queries": ev["queries"][:-1]}))

    def red(**kw):
        return _run_fixture(fx1, baseline=B1, canonical=["D1"], **kw)["issues"]

    chk("查询指纹过期 ⇒ 判红", any("查询指纹过期" in i for i in red(
        evidence={"queries_fingerprint": "deadbeef"})))
    chk("池子指纹不符 ⇒ 判红", any("不是这个池子" in i for i in red(
        evidence={"pool_fingerprint": "deadbeef"})))
    chk("窗口与池子**不同尺** ⇒ 判红", any("不同尺" in i for i in red(
        evidence={"window": {"pool_start": "1999-01-01", "pool_end": "1999-01-02"}})))
    chk("证据里有表里没有的查询 ⇒ 判红", any("已经没有的" in i for i in red(
        evidence={"queries": ev["queries"] + [{"domain": "D1", "query": "abs:\"ghost\"",
                                               "total": 1, "returned": 1, "truncated": False}]})))
    d0 = _base(4, 2, 2, 1, 1, 1, dead=1)
    dead_ev = {"queries": [{**ev["queries"][0], "total": 0, "returned": 0}]}
    chk("0 产出查询**没登记** ⇒ 判红", any("没登记" in i for i in red(
        dead=(fx1q["D1"][0],), registered=(), evidence=dead_ev)))
    r20 = _run_fixture(fx1, baseline=d0, canonical=["D1"], dead=(fx1q["D1"][0],),
                       evidence=dead_ev)
    chk("0 产出查询 + 登记 ⇒ 绿（反向控制）", not any("J7" in i for i in r20["issues"]),
        str(r20["issues"])[:110])
    chk("有产出了、登记还在 ⇒ 判红（#84）",
        any("已经有产出了" in i for i in red(registered=(fx1q["D1"][0],))))
    chk("词级证据说裸问 0 产出、却没有处置 ⇒ 判红", any("裸问实测 0 产出" in i for i in red(
        disposition={}, evidence={"words": [{"domain": "D1", "word": "delta",
                                             "bare_total": 0}]})))
    chk("`ABSORBED` 却**根本没写进查询** ⇒ 判红（那不是搭车，是没问）",
        any("根本没被写进查询" in i for i in red(
            disposition={"D1::delta": {"kind": "ABSORBED", "why": "x"}},
            evidence={"words": [{"domain": "D1", "word": "delta", "bare_total": 0}]})))
    r21 = _run_fixture((fx1[0], {"D1": [D, 'abs:"delta"']}, fx1[2], fx1[3], fx1[4],
                        {"D1::delta": {"kind": "ABSORBED", "why": "x"},
                         "D1::gamma": {"kind": "REWORD", "query": D, "why": "x"}}),
                       baseline=_base(4, 3, 2, 1, 2, 0), canonical=["D1"],
                       evidence={"words": [{"domain": "D1", "word": "delta",
                                            "bare_total": 0}]})
    chk("`ABSORBED`：词在查询串里 **且** 裸问 0 产出 ⇒ 绿（反向控制，两头都对）",
        not r21["issues"], str(r21["issues"])[:130])
    chk("`NOT_HARVESTABLE` 登记的理由（问不到）与证据不符 ⇒ 判红",
        any("理由" in i for i in red(
            disposition={"D1::delta": {"kind": "NOT_HARVESTABLE", "why": "x"}},
            evidence={"words": [{"domain": "D1", "word": "delta", "bare_total": 9}]})))

    print("⑨ J7 反向控制：**被 .gitignore 忽略的台账**必须判红（台账 #12 同形）")
    # 直接调 `judge_yield`（不落盘）：这条判据的语义是「**读得到 ≠ 进得了仓库**」，
    # 它最阴的一态是**本机全绿、换台机器 exit 2**。探针用 `k1_l5.json` ——
    # 它正是台账 #12 记的那个**真的被规则挡住**的文件。
    # ⚠️ 探针**不能用已跟踪的** data/*.json：`git check-ignore` 默认跳过已跟踪文件，
    # 拿它们当探针会报「不被忽略」，用例就失去探针了（这正是它暴露 `--no-index` 缺失的方式）。
    ignored = REPO / "paper2skills-research" / "data" / "verification" / "k1_l5.json"
    fx_pool = {"window": {"start": "2026-01-01", "end": "2026-01-31"}, "items": []}
    q1 = {"D1": ['abs:"alpha"']}
    ev1 = _fixture_evidence(q1, fx_pool)
    try:
        probe = subprocess.run(["git", "check-ignore", "--no-index", "-q", str(ignored)],
                               cwd=REPO, capture_output=True)
        is_ignored = probe.returncode == 0
    except (OSError, ValueError):
        is_ignored = False
    if not is_ignored:
        print(f"  ⚠️ 探针 {ignored.name} 现在**不被规则挡住** ⇒ 该用例失去探针，作废")
        ok = False
    else:
        _, iss = judge_yield(q1, fx_pool, {}, ev1, ignored)
        chk("被忽略的台账 ⇒ J7 判红并给出 `!` 修法",
            any("被 .gitignore 忽略" in i and "!" in i for i in iss),
            str([i for i in iss if "gitignore" in i])[:130])
        _, iss2 = judge_yield(q1, fx_pool, {}, ev1, YIELD)
        chk("**未被忽略的**台账（真路径）⇒ 这条判据不误报（反向控制）",
            not any("被 .gitignore 忽略" in i for i in iss2), str(iss2)[:110])

    print("⑩ 真产物自证：本文件全程**未改动**任何真产物")
    for pth in (DOC, HARVEST):
        chk(f"{pth.name} 仍在", pth.exists())

    print(f"\nselftest {'全过' if ok else '有红'}")
    return EXIT_OK if ok else EXIT_RED


def mutate() -> int:
    ok = True
    real = audit(DOC, HARVEST)
    j2 = real["j2"]
    print(f"真仓库基线：issues={len(real['issues'])} "
          f"strict {j2['computed']['positive_asked_strict']}"
          f"/{j2['computed']['positive_total']} · 盲词 {j2['computed']['blind_words']}"
          f" · 零产出查询 {real['j7']['queries_dead']}")
    if real["issues"]:
        print("⚠️ 真仓库当前就判红，变异测试的前提不成立 ⇒ exit 3")
        return EXIT_INTERNAL

    tmp = Path(tempfile.mkdtemp(prefix="p2s-kwt-mut-"))
    text = DOC.read_text(encoding="utf-8")
    cases = []

    # M1：把一个域的段名改掉 ⇒ J1 双向都该报
    cases.append(("M1 改掉 §2 一个域段的名字",
                  "### 00-电商Agent　⚠️ **本节是 2026-09-14 补的，此前整节不存在**",
                  "### 00-电商AgentX"))
    # M2：把一个**已覆盖**的正向词换成不相干的词 ⇒ 覆盖数变 ⇒ J2 判红
    # ⚠️ 首版这里写的是 `uplift modeling` → `uplift modelingX`，**变异没施上力**：
    # `_covered()` 用的是双向子串包含（为了容忍 recommender/recommendation），
    # 于是 `uplift modeling` ⊂ `uplift modelingX` 照样算「已覆盖」。
    # ⇒ 变异体必须与所有查询短语**互不为子串**，否则测的是别的东西。
    # ⚠️ P4 起 `_covered` 只用于兼容读数，判据走 `_asked()` 的 strict 梯级 ——
    # 这条变异现在**同时**打 strict 与 loose 两个锁，仍然有劲（实测两处都报）。
    cases.append(("M2 把一个已覆盖的正向词换成不相干的词 ⇒ J2 判红",
                  "`uplift modeling`、`causal inference`",
                  "`zzz-not-covered-anywhere`、`causal inference`"))
    # M3：伪造一个新域段 ⇒ J1 多段
    cases.append(("M3 在 §2 插一个新域段 `### 99-不存在`",
                  "## 3. 实测污染数据", "### 99-不存在\n\n- **正向**：`zzz`\n\n## 3. 实测污染数据"))
    # M4：把 `10-MAS` 的约束词段删空 ⇒ 过期登记（表不存在了？不，是把散文需求删掉 ⇒ 登记变过期）
    cases.append(("M4 把 `10-MAS` 段的 `**约束词**` 标签改坏 ⇒ 登记变过期",
                  "- **约束词**：需与 `LLM` / `agent` / `task` / `tool` 共现",
                  "- **约束表**：需与 `LLM` / `agent` / `task` / `tool` 共现"))
    # M5（P4）：在 §2 里**新加一个没人为它写查询的词** ⇒ 它是一个未登记的盲词。
    # 这是词级 `if not domains: keep` ——「没人问它」与「问不到」长得一模一样。
    cases.append(("M5 在 §2 新加一个没人问过的正向词 ⇒ J6 未登记盲词判红",
                  "### 01-因果推断\n- **正向**：`uplift modeling`",
                  "### 01-因果推断\n- **正向**：`zzz-brand-new-blind-word`、`uplift modeling`"))

    for name, old, new in cases:
        if old not in text:
            print(f"  ⚠️ {name}：锚点不在文档里 ⇒ **变异没施上力**，该用例作废（不许算作已测）")
            ok = False
            continue
        mutated = text.replace(old, new, 1)
        if mutated == text:
            # ⚠️ 首版 M1 写成了 `old == new`（改一个字符都没动的「变异」）而照样打印
            # 「issues=0」—— 那读起来像「判据没劲」，实际是**变异根本没施上力**。
            # 与 `run_phase6_gates --mutate` 自己的历史缺陷同型：**先证明变异改变了真实取值，
            # 再谈判据有没有劲。**
            print(f"  ⚠️ {name}：替换前后**逐字节相同** ⇒ 变异没施上力，该用例作废")
            ok = False
            continue
        p = tmp / (re.sub(r"\W+", "_", name) + ".md")
        p.write_text(mutated, encoding="utf-8")
        try:
            r = audit(p, HARVEST)
        except SystemExit:
            print(f"  ✅ {name} ⇒ exit 2/3（取不到输入，也是失败关闭）")
            continue
        hit = bool(r["issues"])
        print(f"  {'✅' if hit else '🔴'} {name} ⇒ issues={len(r['issues'])}"
              + (f"  {r['issues'][0][:70]}" if hit else "  **变异没施上力**"))
        ok = ok and hit

    # M6（P4）：**给查询表加一条查询却不重跑产出证据** ⇒ 必须 exit 2。
    # 这条守的是 #113 那一类：*门禁从没跑过它守的东西*。若「加了条查询」能静默通过，
    # 那么「查询写了没发出去」就永远不会有人知道 —— 这正是本批要堵的口子。
    #
    # ⚠️ 首版这条**变异没施上力**，而它照样打印「该 exit 2 却没有」——
    # 读起来像「判据没劲」，实际是变异根本没生效：首版把新查询写成
    # **再插一个同名键** `"01-因果推断": [...]`，而 Python 里重复键**后者胜**，
    # 真表把注入的那份盖掉了，`QUERY_GROUPS` 逐字节没变。
    # ⇒ 两条修法一起上：① 改成**往一个已有域里追加**一条；
    #    ② 注入后**现场断言查询集合真的变了**，没变就判「变异没施上力」而不是判据没劲。
    htext = HARVEST.read_text(encoding="utf-8")
    anchor = '    "00-电商Agent": [\n'
    if anchor not in htext:
        print(f"  ⚠️ M6：锚点 `{anchor.strip()}` 不在 arxiv_harvest.py 里 ⇒ 变异没施上力")
        ok = False
    else:
        h2 = tmp / "harvest_mut.py"
        h2.write_text(htext.replace(
            anchor, anchor + '        \'abs:"zzz-brand-new-query"\',\n', 1), encoding="utf-8")
        try:
            before = {p for qs in query_groups_raw().values() for q in qs
                      for p in re.findall(r'abs:"([^"]+)"', q)}
            after = {p for qs in query_groups_raw(h2).values() for q in qs
                     for p in re.findall(r'abs:"([^"]+)"', q)}
            if after == before:
                print("  ⚠️ M6：注入后查询集合**逐项相等** ⇒ 变异没施上力，该用例作废")
                ok = False
            else:
                try:
                    r = audit(DOC, h2)
                    print(f"  🔴 M6 加一条查询却不重跑产出证据 ⇒ issues={len(r['issues'])}"
                          f"（**该 exit 2 却没有**）")
                    ok = False
                except SystemExit as e:
                    good = "产出证据" in str(e)
                    print(f"  {'✅' if good else '🔴'} M6 加一条查询却不重跑产出证据 ⇒ "
                          f"{'exit 2（没测到 ≠ 通过）' if good else str(e)[:80]}")
                    ok = ok and good
        except SystemExit as e:                     # 注入把表写坏了也算失败关闭
            print(f"  ✅ M6 注入后取表就炸 ⇒ exit 2/3（{str(e)[:60]}）")

    print(f"\nmutate {'全过' if ok else '有红'}")
    return EXIT_OK if ok else EXIT_RED


def probe_yield(start: str, end: str, out_path: Path = YIELD,
                sleep: float = 3.0, max_per_query: int = 60) -> int:
    """**本文件唯一会联网的入口**：把每条查询与每个待处置词真的发出去，把产出落盘。

    ⚠️ 为什么不直接用 `arxiv_harvest.main()`：那个入口的窗口是 `--days` 算出来的
    **滚动窗口**（今天往前推），而这里的证据必须与**冻结池子**同一窗口 ——
    两个不同尺的读数不可比，那正是 J7c 要判红的东西。故这里只借它的
    `build_query`（**本来就接受显式窗口**）/ `fetch` / `CATEGORY_FILTER`，
    不另写一份查询构造（判据只有一处实现）。

    ⚠️ 记的是 `opensearch:totalResults` 而**不是返回条数**：`max_per_query` 是 60，
    返回 60 而 total 更大时，被截掉的正是尾部（按 `submittedDate` 倒序），
    而罕见短语恰恰住在尾部 —— P3 那两条「写了查询却零进池」就是这么被看漏的。

    ⚠️ **逐步落盘 + 可续跑**。首版只在全部跑完时写一次文件，于是（实测）
    进程被中途信号打断一次 ⇒ **43/79 条查询的网络往返全部作废**，而这一趟要 15 分钟。
    一条跑 15 分钟的仪器不许是「打断了就从头再来」。
    续跑的**前提**是「尺没变」：查询指纹 / 池子指纹 / 窗口 / 上限**逐项相等**才复用，
    否则**从头重跑并说明原因** —— 一份混了两次测量的证据比没有证据更坏
    （它长得和完整证据一模一样）。
    """
    import arxiv_harvest as ah
    from xml.etree import ElementTree as ET

    ns = {"opensearch": "http://a9.com/-/spec/opensearch/1.1/"}
    pool = load_pool()
    win = pool.get("window", {})
    scale = {
        "window": {"start": start, "end": end,
                   "pool_start": win.get("start"), "pool_end": win.get("end")},
        "queries_fingerprint": queries_fingerprint(query_groups_raw()),
        "pool_fingerprint": pool_fingerprint(pool),
        "max_per_query": max_per_query,
    }

    def one(group: str) -> dict:
        xml = ah.fetch(ah.build_query(group, start, end), max_per_query)
        if not xml:
            return {"total": -1, "returned": -1, "truncated": False}
        try:
            root = ET.fromstring(xml)
        except ET.ParseError:
            return {"total": -1, "returned": -1, "truncated": False}
        tot = root.findtext("opensearch:totalResults", default="", namespaces=ns)
        n = int(tot) if str(tot).strip().isdigit() else -1
        ret = len(root.findall("atom:entry", ah.NS))
        return {"total": n, "returned": ret, "truncated": n > ret and ret > 0}

    # --- 续跑：只在**尺完全一致**时复用上一次的半成品 ---
    qrows: list[dict] = []
    wrows: list[dict] = []
    if out_path.exists():
        try:
            prev = json.loads(out_path.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            prev = {}
        if all(prev.get(k) == v for k, v in scale.items()):
            qrows, wrows = prev.get("queries") or [], prev.get("words") or []
            print(f"↻ 续跑：复用 {len(qrows)} 条查询 / {len(wrows)} 个词的既有证据"
                  f"（尺逐项相等）", flush=True)
        else:
            print("↻ 盘上的证据**尺不一致**（查询指纹/池子指纹/窗口/上限有变）⇒ "
                  "从头重跑，不复用", flush=True)

    def flush() -> None:
        out_path.write_text(json.dumps({
            "_what": "每条收割查询 / 每个待处置词在**池子同一窗口**下的实测产出（arXiv API）",
            "_generator": "check_keyword_tables.py --probe-yield",
            "_why": "「写进查询串」只说明问了，不说明有人答；一条 OR 里常见 disjunct 会把"
                    "罕见 disjunct 吃干净，而总数看不出来 —— 所以词必须**自己问一次**。",
            "_resumable": "本文件每测完一条就整份重写：被打断后重跑同一命令会**续跑**，"
                          "但尺（指纹/窗口/上限）变了就从头重跑。",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            **scale,
            "queries": qrows,
            "words": wrows,
            "totals": {"queries": len(qrows),
                       "dead": sum(1 for r in qrows if r["total"] == 0),
                       "truncated": sum(1 for r in qrows if r["truncated"]),
                       "words": len(wrows),
                       "words_dead": sum(1 for r in wrows if r["bare_total"] == 0)},
        }, ensure_ascii=False, indent=1), encoding="utf-8")

    queries = query_groups_raw()
    flat = [(d, q) for d in sorted(queries) for q in queries[d]]
    done_q = {(r["domain"], r["query"]) for r in qrows}
    for i, (d, q) in enumerate(flat, 1):
        if (d, q) in done_q:
            continue
        r = one(q)
        qrows.append({"domain": d, "query": q, **r})
        print(f"[Q {i}/{len(flat)}] total={r['total']:4d} "
              f"{'🔴截断' if r['truncated'] else ('⚠️0产出' if r['total'] == 0 else '✅   ')} "
              f"{d}: {q[:58]}", flush=True)
        flush()
        time.sleep(sleep)
    # 词级证据收**全部** §2 正向词，不是只收「没有自己查询」的那些。
    # ⚠️ 首版只收后者，于是「**写在查询串里、单独问却 0 产出**」这一态
    # （`ABSORBED`，实测 `e-commerce agent` 差一点就是它）在真仓库里**判不出来** ——
    # 它当时没暴露，只因为恰好没有哪个 strict 词的裸问是 0。
    # **靠巧合守住的洞不是守住的洞。**
    prose, _ = parse_section2(DOC.read_text(encoding="utf-8"))
    targets = [(d, w) for d in sorted(prose) for w in prose[d].get("positive", [])
               if d in queries]
    done_w = {(r["domain"], r["word"]) for r in wrows}
    for i, (d, w) in enumerate(targets, 1):
        if (d, w) in done_w:
            continue
        r = one(f'abs:"{w}"')
        wrows.append({"domain": d, "word": w, "bare_total": r["total"],
                      "bare_returned": r["returned"]})
        print(f"[W {i}/{len(targets)}] bare={r['total']:4d} "
              f"{'⚠️0' if r['total'] == 0 else '✅ '} {d}: {w}", flush=True)
        flush()
        time.sleep(sleep)

    out = {"totals": {"queries": len(qrows),
                      "dead": sum(1 for r in qrows if r["total"] == 0),
                      "truncated": sum(1 for r in qrows if r["truncated"]),
                      "words": len(wrows),
                      "words_dead": sum(1 for r in wrows if r["bare_total"] == 0)}}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    flush()
    t = out["totals"]
    print(f"\n→ {out_path}\n   查询 {t['queries']}（0 产出 {t['dead']} · 截断 {t['truncated']}）"
          f" · 词 {t['words']}（裸词 0 产出 {t['words_dead']}）")
    return EXIT_OK


def main() -> int:
    ap = argparse.ArgumentParser(description="词表三向对账（散文 §2 ↔ 收割查询 ↔ 代码表）")
    ap.add_argument("--check", action="store_true", help="跑七条判据（验收面 L20a）")
    ap.add_argument("--report", action="store_true", help="只出读数，不判定")
    ap.add_argument("--selftest", action="store_true", help="证明每条判据都会失败（L20b）")
    ap.add_argument("--probe-yield", action="store_true",
                    help="**联网**：把每条查询与每个待处置词发出去，落产出证据（J7 的输入）")
    ap.add_argument("--since", default=None, help="--probe-yield 的窗口起点 YYYYMMDD[HHMM]")
    ap.add_argument("--until", default=None, help="--probe-yield 的窗口终点 YYYYMMDD[HHMM]")
    ap.add_argument("--adjudicate", action="store_true",
                    help="274 条被丢弃论文的四态裁决（L20c）")
    ap.add_argument("--mutate", action="store_true", help="篡改副本端到端（L20c）")
    ap.add_argument("--json-out", default=None, help="把读数写到这个路径")
    a = ap.parse_args()

    if a.selftest:
        return selftest()
    if a.mutate:
        return mutate()
    if a.probe_yield:
        if not (a.since and a.until):
            # ⚠️ 不给默认值：静默用一个「今天往前推」的滚动窗口，产出的证据与冻结池子
            # **不同尺**，而 J7c 会把那份证据判红 —— 与其产出注定被判红的证据，不如在这里停。
            raise SystemExit("🔴 --probe-yield 必须显式给 --since 与 --until"
                             "（窗口不给默认值：默认窗口是滚动的，产出的证据与冻结池子不同尺）")
        return probe_yield(a.since, a.until)
    if a.adjudicate:
        res = adjudicate()
        report_adjudication(res)
        if a.json_out:
            out = Path(a.json_out)
            if not out.is_absolute():
                out = REPO / out
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"→ {out}")
        return EXIT_RED if res["issues"] else EXIT_OK

    res = audit()
    report(res)
    if a.json_out:
        out = Path(a.json_out)
        if not out.is_absolute():
            out = REPO / out
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"→ {out}")
    if a.report:
        return EXIT_OK
    return EXIT_RED if res["issues"] else EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
