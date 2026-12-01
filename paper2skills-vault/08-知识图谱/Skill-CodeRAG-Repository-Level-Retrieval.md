---
title: Skill-CodeRAG-Repository-Level-Retrieval
doc_type: knowledge
module: 08-知识图谱
topic: coderag-repository-level-retrieval
status: stable
created: 2026-07-17
updated: 2026-10-07
owner: self
source: human+ai
roadmap_phase: phase3
---

# Skill-CodeRAG-Repository-Level-Retrieval

> **依据**: 仓库级代码检索的通行做法（符号表 + 依赖一跳展开 + 上下文窗口预算）+ 本卡 ③ 在一个 5 文件合成仓库夹具上的确定性实测。**类型**: 业务规则型（非论文萃取），不引用具体文献号。
> **桥梁**: 08-知识图谱 ↔ CVS-02 知识与Skill供应（能力供给件，责任节点 C-051 经营知识整理与维护）
> **反直觉来源**：原口径把代码 RAG 说成「把被调函数的定义拉进窗口、块切得越大召回越高、依赖展开越深越准」。
> ③ 跑出来三件事都只成立一半：整文件为块在同一个 top-k=3 下命中 **4/4**、符号级只命中 **1/4**，
> 但覆盖同样 4 个依赖整文件要花 **267** 词而符号级只要 **168** 词，且整文件粒度排第一的块就是「正在编辑的文件本身」，贡献 **0** 个新依赖；
> 依赖一跳展开在 4 个槽位的窗口里**没有净收益**（不展开窗口里有 2 个正确符号，每锚点展开 1 个邻居后掉到 **0** 个），放宽到 8 槽才出现峰值 3、而 k≥3 又跌破基线；
> 符号匹配不做规范化时 **30** 条调用点里 **8** 条查不到、**4** 条绑到了同名但不同签名的符号——原因不是仓库缺代码，是 import 别名、`@staticmethod` 类限定调用、`self.foo` 与继承来的方法没解析。
> **③ 实测**: 同文件 ±8 行窗口 24 条取不到被调符号定义（跨文件 21）→ 调用图一跳展开 2 条；
> 朴素同名匹配 查不到 8 + 绑错 4 → 规范化后仍查不到 2 条；2 条真缺失依赖一律判 `MISSING_DEPENDENCY`（signature 恒为 None），而 `ANSWER_ANYWAY` 会硬编 2 个签名；
> 4 槽窗口命中 2 → 0（临界展开数 k=1）；8 槽窗口命中 2 → 3（k=1）→ 跌破基线（k=3）。

---

## ① 算法原理

代码RAG在软件仓库级别做检索增强代码补全，核心解决「跨文件上下文」问题——函数调用另一个文件的类方法时，LLM需要检索相关代码。

它的真正难点不是「搜不到相似文本」，而是**代码里的依赖关系不写在文本里**：`PriceEngine.quote(...)` 的签名在另一个文件、
`self.check(...)` 的定义在别的类、`np.arange(...)` 根本不属于这个仓库。所以仓库级检索的**切块粒度、窗口宽度、展开深度**
必须按符号图来设计，不能把自然语言 RAG 的「切块 + 排相似度」照搬。下面每一条都是 ③ 在同一个夹具上打印出来的读数。

### 三条反直觉事实（③ 逐条断言）

```
事实 1  邻近窗口在跨文件依赖上几乎是全瞎的，但残余那一小部分根本修不掉
        同文件 ±8 行窗口: 26 条仓库内调用有 24 条取不到被调符号定义（跨文件 21 / 同文件超窗口 3）
        调用图一跳展开: 降到 2 条，且这 2 条恰是仓库里真没有的依赖（1 条 import 指向不存在的模块，1 条全库无定义）

事实 2  「块越大越准」是把召回、词成本、槽位三笔账混成一笔
        同一 top-k=3: 整文件 命中 4/4 注入 267 词 | 整类 3/4 注入 160 词 | 符号级 1/4 注入 83 词
        覆盖同样 4 个直接依赖的累计词成本: 符号级 168 < 整类 215 < 整文件 267
        而整文件粒度排名第一的块是 reporting.py 本身（正在编辑的文件），贡献 0 个新依赖

事实 3  依赖展开的收益取决于窗口有多宽，窄窗口里它是净损失
        4 槽窗口: 不展开 2 个正确符号，每锚点展开 k=1 就掉到 0 个，全程没有超过基线
        8 槽窗口: k=1 升到 3 个（峰值），但 k=3 跌破基线、k≥4 归零
        结论: 展开深度不能单独调参，必须与窗口槽位一起报
```

### 实测细节

1. **窗口 vs 一跳展开**：夹具 5 个文件共 30 条调用点，26 条指向仓库内的定义。按「同文件 ±8 行」取上下文时
   **24 条看不到被调符号的定义行**（21 条定义在别的文件、3 条虽同文件但相隔超过 8 行），只有 2 条恰好在窗口内可见。
   改成调用图一跳展开后降到 **2 条**。关键不在于「降了多少」，而在于**残余的 2 条不是检索没做好**：
   一条是 `RiskGate.evaluate`（`from riskgate import RiskGate`，而 `riskgate` 这个文件不在仓库里），
   一条是 `audit_delta`（全库没有定义）。任何检索策略都取不到不存在的东西——这就是必须能拒判的原因。
2. **检索单位的三角换位**：同一 top-k=3 下，整文件块召回 4/4、符号级块 1/4，看上去「块越大越好」；
   但把「覆盖全部 4 个直接依赖所需的累计注入词」算出来，符号级 **168** < 整类 **215** < 整文件 **267**，排序完全反过来
   （代价是符号级要动到前 9 个块，整文件只要前 3 个）。更难看的是整文件粒度**排第一的块是当前文件本身**：
   词法最像、贡献 0 个新依赖，等于三个槽位里第一个白花。符号级粒度同样有这个问题（第一名是同一文件里的兄弟函数，
   也贡献 0 个）。**「块越大越准」只在召回这一个维度上成立。**
3. **展开深度 × 窗口槽位**：把词法排名前 4 的符号当锚点（待覆盖 5 个：4 个直接依赖 + 1 个与查询文本零重合的下一跳依赖
   `apply_discount`），每个锚点带出至多 k 个一跳邻居，合并后取前 N 个槽位：
   - **4 槽窗口**：k=0 时窗口里有 2 个正确符号（位次 3、4），**k=1 就掉到 0 个**——邻居把锚点挤出去了，
     而注入词反而从 92 降到 90，即「不是塞更多字才变坏，是槽位被占错」。临界展开数 **k=1**。
   - **8 槽窗口**：k=1 时升到 **3** 个（净收益 +1，注入 127 词），但 k=3 跌破基线只剩 1 个、k≥4 归零（注入 230~263 词）。
   所以「加了依赖图召回提升多少」这句话**不给窗口宽度就没有答案**；两条曲线 ③ 都打印了，不挑好看的那条。
4. **匹配漏检主要是符号解析问题，不是仓库覆盖问题**：朴素同名匹配（拿调用名的最后一段去一张扁平名字表里查，
   取第一个命中）在 30 条调用点里 **8 条查不到**（含 `import numpy as np` 之后的 `np.float64` / `np.arange`、
   以及构造调用的类名）、**4 条绑到错误的符号**。绑错比查不到更危险，因为它会给出**看起来能用但参数表不对**的依据：
   夹具里 `audit.py` 与 `pricing.py` 各有一个 `quote`，于是 4 条 `PriceEngine.quote` / `PE.quote` 都被绑到
   `audit:quote`（1 个参数），而真身是 2 个参数。加上「import 别名 / 装饰器类限定 / `self` 接收者 / 继承链 /
   局部变量类型推断」这五类规范化后，未命中只剩 **2 条**，且恰好就是真缺的那 2 条依赖。
   逐类命中计数（一条调用可同时属于多类，故只作分布不作加总）：装饰器类限定 9 条、`self` 接收者 5 条、
   构造调用 4 条、import 别名 2 条、跨文件继承链 2 条、局部变量接收者 2 条、三方库别名 2 条。
5. **查不到就必须拒判**：对上述 2 条，严格口径输出 `MISSING_DEPENDENCY`，`signature` **恒为 None**，
   并给出 `gaps`（仓库内无该符号定义 / import 指向的模块不在仓库 / 全库没有这个符号）与 `must_do`
   （向作者索取依赖来源或补上模块，不得凭调用点猜参数表）。反面教材 `ANSWER_ANYWAY` 会硬编 2 个签名——
   它抹掉的正是「这里缺东西」这条唯一的修复线索。

### 诚实边界（必须写清）

- **③ 度量的是检索与展开策略，不是 LLM 生成质量**。全程没有调用任何模型，因此本卡**不宣称、也无能力给出
  任何「生成正确率」**。「取不到被调符号定义」是按「定义行是否落在检索窗口内」定义的代理指标，
  它只说明依据没进上下文，不等于模型一定写错。
- **近似 token = 标识符与数字串的个数**（标点与空白不计，只用于同口径相对比较），不是任何模型的 tokenizer 读数。
- **窗口 ±8 行、top-k=3、锚点取前 4、槽位取 4 与 8、展开邻居按符号名排序截断，都是夹具设定值**，
  不是从真实 IDE 上下文长度或真实模型窗口推出来的；换设定会得到不同形状的曲线，所以 ③ 把两条都打印出来。
- 夹具是 **5 个文件 / 27 个符号 / 30 条调用点**（③ 打印）的**合成仓库**，**规模不足以支撑任何「率」类外推**；
  这里的数字是机制读数，不是生产指标。
- 检索用的是**确定性词法标识符重合**（没有向量嵌入），因此本卡不比较「词法检索 vs 语义检索谁更强」。
- 构造调用按「检索到类体即可」处理，**没有单独统计 `__init__` 的签名需求**；`Product` 这类未被调用的符号
  留在夹具里但不进入依赖集。

---

## ② 母婴出海应用案例

> 本卡是**工程能力件**（`lane=cvs`，价值流 CVS-02，责任节点 C-051 经营知识整理与维护）。
> 它的交付物不是某个业务动作的判断，而是「知识资产与代码资产的依赖能否被定位、被追溯地核查」，
> 因此不挂业务节点，也不冒充业务节点的产出。下面两个场景都写在这条供给道上。

### 场景 A：卡片库与代码模板仓库的跨目录引用维护

- **供给问题**：本库上千张 Skill 卡片的 ③ 会引用 `paper2skills-code/` 里另一个目录的公共实现
  （「上千张」是本库规模事实，不是 ③ 读数），其形态与代码仓库的跨文件调用完全同构。
  按「同目录邻近内容」取上下文时，会出现 ③ 实测的同一结果：
  **26 条仓库内调用里 24 条看不到被引条目的定义**（21 条在别的目录、3 条同目录但超出 8 行窗口）。
- **数据要求**：卡片与模板要有**符号级**（小节级）索引单位，不能只按整篇切块；引用关系要能一跳展开；
  引用指向不存在的目标时必须输出 `MISSING_DEPENDENCY` 并登记缺口，而不是让下游 Agent 凭印象补一句。
- **预期产出（量化，全部取自 ③ stdout）**：窗口口径 24 条不可核 → 依赖展开 **2** 条，残余 2 条转为显式缺口登记；
  朴素同名匹配 查不到 **8** 条 + 绑错 **4** 条 → 规范化后未命中 **2** 条；
  其中「绑错」的实例给出一处**参数表不一致**（真身 2 个参数、错绑到 1 个参数的同名符号）。
- **业务价值**：把「条目之间引用不上」从靠人眼发现，变成可计数、可派单的显式状态。
  本库历史上发生过「存根卡 ④ 的出边被整篇覆盖时丢掉」与「风险映射指向不存在的 Skill ID 而在诊断页静默失效」
  两类事故（条数登记在 AGENTS.md，属本库事实、不是 ③ 读数），它们与 ③ 测到的 `MISSING_DEPENDENCY`
  是同一类缺陷的前置信号——**依赖不可核就先于事故出现**。折算金额见 ⑤，本卡不在此处给钱。

### 场景 B：给知识供给件定「切块粒度 + 展开深度」的口径

- **供给问题**：CVS-02 的能力件同时服务诊断页、Agent 定义与场景手册。
  若按整篇文档作为一个检索单位，③ 的教训直接适用：**排第一的块就是读者正在看的那一篇**（贡献 0 个新内容），
  而窗口一窄，关联展开会把真正需要的条目挤出去（4 槽时从 2 个挤到 0 个）。
- **数据要求**：知识条目按小节切块；**展开深度必须与窗口槽位成对配置、成对报告**；
  每批重建要同时打印「覆盖率」与「注入词数」两笔账，只报其一即为误导。
- **预期产出（量化，全部取自 ③ stdout）**：覆盖同一批依赖的累计注入词——符号级 **168** < 整类 **215** < 整文件 **267**；
  同一 top-k=3 的命中——符号级 **1/4** < 整类 **3/4** < 整文件 **4/4**（两个方向必须同时给）；
  8 槽窗口下展开的峰值命中 **3**、跌破基线的临界展开数 **k=3**。
- **业务价值**：这是治理口径的产出而非收入项。它能被核查的形式是「检索一条知识平均要读多少字」，
  需要自有检索日志才能折算（见 ⑤ 未验证项），本卡不给未经测量的分钟数或金额。

---

## ③ 代码模板

```python
"""CodeRAG repository-level retrieval: deterministic measurement of retrieval unit,
context window and call-graph expansion, on a 5-file synthetic repository fixture.

Nothing here calls a language model. The measurements describe WHAT LANDS IN THE CONTEXT
WINDOW, so this card cannot and does not claim anything about generation accuracy.
"""

import ast
import os
import re
import shutil
import tempfile

# ---------------------------------------------------------------------------
# 1. fixture repository: 5 python files with import aliases, cross-file calls,
#    inheritance, decorators, and a same-name collision (audit.quote vs quote)
# ---------------------------------------------------------------------------
REPO_SOURCE = {}

REPO_SOURCE["audit.py"] = '''
class BaseAuditor:
    def guard(self, value):
        return bool(value)

    def log(self, msg):
        text = str(msg)
        return len(text) + len("audit trail marker padding") + len("more padding words")


def quote(value):
    return round(value, 2)


def quote(value):
    return round(value, 2)


def signed(value):
    return "POS" if value >= 0 else "NEG"
'''.lstrip()

REPO_SOURCE["pricing.py"] = '''
class PriceEngine:
    FLOOR = 0.05

    @classmethod
    def floor_ratio(cls):
        return cls.FLOOR

    @staticmethod
    def apply_discount(cost, ratio):
        return round(cost * (1.0 - ratio), 2)

    @staticmethod
    def quote(cost, qty):
        unit = PriceEngine.apply_discount(cost, 0.10)
        return round(unit * max(qty, 1), 2)


def compute_margin(price, cost):
    return round(price - cost, 2)
'''.lstrip()

REPO_SOURCE["catalog.py"] = '''
import numpy as np
from pricing import PriceEngine


class Product:
    def __init__(self, sku, title, cost):
        self.sku = sku
        self.title = title
        self.cost = cost


class CatalogService:
    @staticmethod
    def normalize_title(title):
        return " ".join(str(title).lower().split())

    def __init__(self, rows):
        self.rows = list(rows)

    def fetch_sku(self, sku):
        for row in self.rows:
            if row.sku == sku:
                return row
        return None

    def blank_lines_pad_a(self):
        return 1

    def blank_lines_pad_b(self):
        return 2

    def blank_lines_pad_c(self):
        return 3

    def total_weight(self, sku, qty):
        pad = self.blank_lines_pad_a()
        pad = self.blank_lines_pad_b()
        row = self.fetch_sku(sku)
        base = PriceEngine.quote(row.cost, qty)
        return float(np.float64(base + pad))
'''.lstrip()

REPO_SOURCE["inventory.py"] = '''
from audit import BaseAuditor, signed
from catalog import CatalogService
from pricing import PriceEngine as PE


class StockPolicy(BaseAuditor):
    def check(self, value):
        return self.guard(value)


class ReplenishmentPlan(StockPolicy):
    def __init__(self, svc, policy):
        self.svc = svc
        self.policy = policy

    def restock(self, sku, qty):
        pad = self.check(qty)
        pad = PE.floor_ratio()
        pad = CatalogService.normalize_title(sku)
        pad = BaseAuditor.log(self.policy, sku)
        pad = PE.quote(qty, qty)
        pad = signed(qty)
        return pad
'''.lstrip()

REPO_SOURCE["reporting.py"] = '''
import numpy as np
from audit import BaseAuditor, signed
from catalog import CatalogService
from inventory import ReplenishmentPlan, StockPolicy
from pricing import PriceEngine, compute_margin
from riskgate import RiskGate


def build_report(rows):
    svc = CatalogService(rows)
    row = svc.fetch_sku("SKU-1")
    price = PriceEngine.quote(row.cost, 2)
    title = CatalogService.normalize_title(row.title)
    margin = compute_margin(price, row.cost)
    gate = RiskGate.evaluate(price)
    spread = audit_delta(price, margin)
    arr = np.arange(len(rows))
    return margin, title, gate, spread, arr


def signed_report(price, margin):
    plan = ReplenishmentPlan(CatalogService([]), StockPolicy())
    pad = plan.restock("SKU-1", 2)
    pad = compute_margin(price, margin)
    pad = PriceEngine.quote(price, 2)
    pad = PriceEngine.apply_discount(price, 0.10)
    pad = BaseAuditor.log(None, "report")
    pad = signed(margin)
    return pad
'''.lstrip()

# ---------------------------------------------------------------------------
# 2. fixture parameters - each one is a stated口径, not a tuned threshold
# ---------------------------------------------------------------------------
WINDOW = 8                      # same-file neighbour window, +/- lines
TOP_K = 3                       # M2: fixed number of retrieved blocks
ANCHORS = 4                     # M3: lexically top-ranked symbols allowed to expand
SLOT_SWEEP = (4, 8)             # M3: context window measured in retrieved blocks
KE_SWEEP = (0, 1, 2, 3, 4, 6)   # M3: neighbours pulled per anchor
QUERY_FILE = "reporting"
QUERY_FUNC = "reporting:build_report"
KNOWN_EXTERNAL = ("numpy", "pandas")
BUILTINS = ("len", "str", "float", "int", "round", "max", "min", "bool", "list", "set",
            "dict", "tuple", "sorted", "abs", "sum", "range", "enumerate", "isinstance")
TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+")


def approx_tokens(text):
    """approx token count = number of identifier / number runs; punctuation ignored."""
    return len(TOKEN_RE.findall(text))


def tok_set(text):
    return set(TOKEN_RE.findall(text))


def sym_key(stem, cls, name):
    return "%s:%s.%s" % (stem, cls, name) if cls else "%s:%s" % (stem, name)


def decorators_of(node):
    out = []
    for d in node.decorator_list:
        if isinstance(d, ast.Name):
            out.append(d.id)
        elif isinstance(d, ast.Attribute):
            out.append(d.attr)
    return out


# ---------------------------------------------------------------------------
# 3. repository index: symbol table + import alias tables (stdlib ast only)
# ---------------------------------------------------------------------------
class Index(object):
    def __init__(self):
        self.syms = {}
        self.by_name = {}
        self.methods = {}
        self.bases = {}
        self.from_alias = {}
        self.mod_alias = {}
        self.lines = {}
        self.flat = {}
        self.modules = set()


def build_index(src_map):
    idx = Index()
    for fname in sorted(src_map):
        stem = fname[:-3]
        src = src_map[fname]
        idx.lines[stem] = src.splitlines()
        idx.by_name[stem] = {}
        idx.from_alias[stem] = {}
        idx.mod_alias[stem] = {}

        def add(key, cls, name, kind, node):
            body = idx.lines[stem][node.lineno - 1:node.end_lineno]
            args = [a.arg for a in node.args.args] if kind != "class" else []
            idx.syms[key] = {"key": key, "file": stem, "cls": cls, "name": name,
                             "kind": kind, "def_line": node.lineno,
                             "end_line": node.end_lineno,
                             "decorators": decorators_of(node),
                             "params": args,
                             "tokens": approx_tokens("\n".join(body))}

        for node in ast.parse(src).body:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                for a in node.names:
                    if isinstance(node, ast.ImportFrom):
                        idx.from_alias[stem][a.asname or a.name] = (node.module or "", a.name)
                    else:
                        idx.mod_alias[stem][a.asname or a.name.split(".")[0]] = a.name
            elif isinstance(node, ast.FunctionDef):
                key = sym_key(stem, None, node.name)
                add(key, None, node.name, "function", node)
                idx.by_name[stem][node.name] = key
                idx.flat.setdefault(node.name, []).append(key)
            elif isinstance(node, ast.ClassDef):
                ckey = sym_key(stem, None, node.name)
                add(ckey, node.name, node.name, "class", node)
                idx.by_name[stem][node.name] = ckey
                idx.bases[(stem, node.name)] = [b.id for b in node.bases
                                                if isinstance(b, ast.Name)]
                idx.methods[(stem, node.name)] = {}
                for m in node.body:
                    if isinstance(m, ast.FunctionDef):
                        mk = sym_key(stem, node.name, m.name)
                        add(mk, node.name, m.name, "method", m)
                        idx.methods[(stem, node.name)][m.name] = mk
                        idx.flat.setdefault(m.name, []).append(mk)
    idx.modules = set(idx.by_name)
    for name in sorted(idx.flat):
        idx.flat[name] = sorted(idx.flat[name])
    return idx


def import_target(idx, stem, local):
    """local name -> (kind, module, attribute, arrived_via_alias)."""
    fa = idx.from_alias[stem].get(local)
    if fa:
        mod, attr = fa
        if mod in idx.modules:
            return ("repo", mod, attr, local != attr)
        if mod in KNOWN_EXTERNAL:
            return ("ext", mod, attr, False)
        return ("missing_mod", mod, attr, False)
    if local in idx.mod_alias[stem]:
        mod = idx.mod_alias[stem][local]
        if mod in idx.modules:
            return ("repo", mod, None, False)
        if mod in KNOWN_EXTERNAL:
            return ("ext", mod, None, local != mod)
        return ("missing_mod", mod, None, False)
    if local in idx.by_name[stem]:
        return ("repo", stem, local, False)
    if local in idx.modules:
        return ("repo", local, None, False)
    return (None, None, None, False)


def find_method(idx, stem, cls, name):
    """walk the base list; returns (symbol key, class the definition sits on)."""
    seen = set()
    queue = [(stem, cls)]
    while queue:
        s, c = queue.pop(0)
        if (s, c) in seen:
            continue
        seen.add((s, c))
        key = idx.methods.get((s, c), {}).get(name)
        if key:
            return key, c
        for base in idx.bases.get((s, c), []):
            t = import_target(idx, s, base)
            if t[0] == "repo":
                nm = t[2] or base
                if nm in idx.by_name.get(t[1], {}):
                    queue.append((t[1], nm))
    return None, None


def decorated(idx, key):
    decs = idx.syms[key]["decorators"]
    return "staticmethod" in decs or "classmethod" in decs


def resolve_naive(idx, callee):
    """naive matcher: last segment looked up in a flat name table, first hit wins."""
    tail = callee.split(".")[-1]
    cands = idx.flat.get(tail)
    if not cands:
        return {"status": "NAIVE_MISS", "key": None}
    return {"status": "NAIVE_HIT", "key": cands[0]}


def resolve(idx, stem, cls, callee, local_types, normalize):
    parts = callee.split(".")
    head, tail = parts[0], parts[-1]
    if head in BUILTINS or tail in BUILTINS:
        return {"status": "BUILTIN_CALL", "key": None, "feats": set()}
    if not normalize:
        return resolve_naive(idx, callee)

    feats = set()
    if head == "self":
        if not cls:
            return {"status": "MISSING_DEPENDENCY", "key": None,
                    "why": "self_without_enclosing_class", "feats": feats}
        key, found = find_method(idx, stem, cls, tail)
        if key:
            feats.add("self_receiver")
            if found != cls:
                feats.add("inherited_base_method")
            if decorated(idx, key):
                feats.add("decorator_qualified_call")
            return {"status": "REPO_HIT", "key": key, "feats": feats}
        return {"status": "MISSING_DEPENDENCY", "key": None,
                "why": "method_absent_on_class_and_bases", "feats": feats}

    kind, mod, attr, via_alias = import_target(idx, stem, head)
    if kind == "missing_mod":
        return {"status": "MISSING_DEPENDENCY", "key": None,
                "why": "import_points_to_absent_module", "feats": feats}
    if kind == "ext":
        feats.add("third_party_alias")
        return {"status": "EXTERNAL_LIB", "key": None, "feats": feats}
    if kind == "repo":
        if via_alias:
            feats.add("import_alias")
        target = attr or tail
        full = "%s:%s" % (mod, target)
        if full in idx.syms and idx.syms[full]["kind"] == "function":
            return {"status": "REPO_HIT", "key": full, "feats": feats}
        if full in idx.syms and idx.syms[full]["kind"] == "class":
            if len(parts) == 1:
                feats.add("constructor_call")
                return {"status": "REPO_HIT", "key": full, "feats": feats}
            key, found = find_method(idx, mod, target, tail)
            if key:
                if decorated(idx, key):
                    feats.add("decorator_qualified_call")
                if found != target:
                    feats.add("inherited_base_method")
                return {"status": "REPO_HIT", "key": key, "feats": feats}
            return {"status": "MISSING_DEPENDENCY", "key": None,
                    "why": "method_absent_on_class_and_bases", "feats": feats}
        return {"status": "MISSING_DEPENDENCY", "key": None, "why": "attr_absent",
                "feats": feats}

    if head in local_types:
        lm, ln = local_types[head]
        if "%s:%s" % (lm, ln) in idx.syms:
            key, found = find_method(idx, lm, ln, tail)
            if key:
                feats.add("local_variable_receiver")
                if found != ln:
                    feats.add("inherited_base_method")
                return {"status": "REPO_HIT", "key": key, "feats": feats}
        return {"status": "MISSING_DEPENDENCY", "key": None,
                "why": "method_absent_on_inferred_type", "feats": feats}

    if head in idx.by_name[stem] and len(parts) > 1:
        key, found = find_method(idx, stem, head, tail)
        if key:
            if found != head:
                feats.add("inherited_base_method")
            return {"status": "REPO_HIT", "key": key, "feats": feats}
    if len(parts) == 1:
        key = idx.by_name[stem].get(tail)
        if key and idx.syms[key]["kind"] == "function":
            return {"status": "REPO_HIT", "key": key, "feats": feats}
        return {"status": "MISSING_DEPENDENCY", "key": None,
                "why": "no_definition_in_repo", "feats": feats}
    return {"status": "MISSING_DEPENDENCY", "key": None, "why": "dotted_unresolved",
            "feats": feats}


def callee_name(node):
    cur, parts = node.func, []
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
        return ".".join(reversed(parts))
    return None


def collect_calls(idx, stem, src):
    tree = ast.parse(src)
    sites = []

    def scan(fn_node, owner, cls):
        ltypes = {}
        for node in ast.walk(fn_node):
            if (isinstance(node, ast.Assign) and len(node.targets) == 1
                    and isinstance(node.targets[0], ast.Name)
                    and isinstance(node.value, ast.Call)
                    and isinstance(node.value.func, ast.Name)):
                t = import_target(idx, stem, node.value.func.id)
                if t[0] == "repo":
                    nm = t[2] or node.value.func.id
                    full = "%s:%s" % (t[1], nm)
                    if full in idx.syms and idx.syms[full]["kind"] == "class":
                        ltypes[node.targets[0].id] = (t[1], nm)
        for node in ast.walk(fn_node):
            if not isinstance(node, ast.Call):
                continue
            nm = callee_name(node)
            if nm is None or nm.split(".")[0] in BUILTINS:
                continue
            sites.append({"file": stem, "callee": nm, "lineno": node.lineno,
                          "nargs": len(node.args), "owner": owner, "cls": cls,
                          "local_types": ltypes})

    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            scan(node, sym_key(stem, None, node.name), None)
        elif isinstance(node, ast.ClassDef):
            for m in node.body:
                if isinstance(m, ast.FunctionDef):
                    scan(m, sym_key(stem, node.name, m.name), node.name)
    return sites


# ---------------------------------------------------------------------------
# M1 same-file window vs call-graph one hop
# ---------------------------------------------------------------------------
def measure_window_vs_graph(idx, sites):
    repo_calls = [s for s in sites if s["status"] == "REPO_HIT"]
    win_miss = cross = far = ctor = in_win = 0
    for s in repo_calls:
        sym = idx.syms[s["key"]]
        same_file = sym["file"] == s["file"]
        lo, hi = s["lineno"] - WINDOW, s["lineno"] + WINDOW
        if same_file and sym["def_line"] <= hi and sym["end_line"] >= lo:
            in_win += 1
            continue
        win_miss += 1
        if not same_file:
            cross += 1
        elif sym["kind"] == "class":
            ctor += 1
        else:
            far += 1
    missing = sorted(set(s["callee"] for s in sites if s["status"] == "MISSING_DEPENDENCY"))
    return {"total_sites": len(sites), "repo_calls": len(repo_calls), "win_miss": win_miss,
            "graph_miss": len(missing), "cross_file": cross, "far_in_file": far,
            "ctor_out_of_range": ctor, "in_window": in_win, "missing": missing,
            "external": len([s for s in sites if s["status"] == "EXTERNAL_LIB"])}


# ---------------------------------------------------------------------------
# M4 refusal when the dependency is genuinely absent
# ---------------------------------------------------------------------------
WHY_CN = {"import_points_to_absent_module": "import 指向的模块不在仓库",
          "no_definition_in_repo": "全库没有这个符号",
          "method_absent_on_class_and_bases": "类与它的基类里都没有该方法",
          "method_absent_on_inferred_type": "推断出的接收者类型上没有该方法",
          "self_without_enclosing_class": "self 出现在类外",
          "attr_absent": "模块里没有这个属性",
          "dotted_unresolved": "点号链无法解析"}


def refuse(site):
    """no definition -> refuse; the signature field stays None on purpose."""
    return {"verdict": "MISSING_DEPENDENCY", "callee": site["callee"], "signature": None,
            "nargs_seen": site["nargs"],
            "gaps": "仓库内无该符号定义 / " + WHY_CN.get(site.get("why", ""), "unknown"),
            "must_do": "向作者索取依赖来源或补上模块, 不得凭调用点猜参数表"}


def answer_anyway(site):
    """counter-example: invent a signature from the call site."""
    return {"verdict": "ANSWER_ANYWAY", "callee": site["callee"],
            "signature": "%s(x)" % site["callee"].split(".")[-1]}


# ---------------------------------------------------------------------------
# M5 alias / decorator / self / inheritance
# ---------------------------------------------------------------------------
def measure_matching(idx, naive, norm):
    truth = dict(((s["file"], s["lineno"], s["callee"]), s) for s in norm)
    assert len(truth) == len(norm), "调用点键不唯一, 对照表会静默合并"
    miss, bound_wrong, arity = [], [], []
    for s in naive:
        if s["status"] == "NAIVE_MISS":
            miss.append(s["callee"])
            continue
        t = truth[(s["file"], s["lineno"], s["callee"])]
        if t["status"] == "REPO_HIT" and s["key"] != t["key"]:
            bound_wrong.append(s["callee"])
            arity.append("%s 绑到 %s(%d 参) 真身是 %s(%d 参)"
                         % (s["callee"], s["key"], len(idx.syms[s["key"]]["params"]),
                            t["key"], len(idx.syms[t["key"]]["params"])))
    feat_count, examples = {}, {}
    for s in sorted(norm, key=lambda x: (x["file"], x["lineno"], x["callee"])):
        for f in sorted(s["feats"]):
            feat_count[f] = feat_count.get(f, 0) + 1
            examples.setdefault(f, s["callee"])
    real_miss = sorted(set(s["callee"] for s in norm if s["status"] == "MISSING_DEPENDENCY"))
    return {"sites": len(norm), "naive_miss": len(miss), "naive_wrong": len(bound_wrong),
            "arity_lines": sorted(set(arity)), "real_miss": len(real_miss),
            "miss_callees": real_miss, "naive_miss_callees": sorted(set(miss)),
            "wrong_callees": sorted(set(bound_wrong)),
            "feat_count": feat_count, "examples": examples}


# ---------------------------------------------------------------------------
# retrieval units at three granularities
# ---------------------------------------------------------------------------
def unit_body(idx, key):
    s = idx.syms[key]
    return "\n".join(idx.lines[s["file"]][s["def_line"] - 1:s["end_line"]])


def build_units(idx, src_map, granularity):
    out = []
    for key in sorted(idx.syms):
        s = idx.syms[key]
        if granularity == "file":
            continue
        if granularity == "class":
            if s["kind"] == "method":
                continue
            if s["kind"] == "class":
                body = unit_body(idx, key)
                mem = set(k for k in idx.syms
                          if idx.syms[k]["file"] == s["file"] and idx.syms[k]["cls"] == s["name"])
                mem.add(key)
            else:
                body = unit_body(idx, key)
                mem = {key}
        else:
            if s["kind"] == "class":
                continue
            body = unit_body(idx, key)
            mem = {key}
        out.append({"id": key, "tokens": approx_tokens(body), "toks": tok_set(body),
                    "members": mem})
    if granularity == "file":
        out = [{"id": stem, "tokens": approx_tokens(src_map[stem + ".py"]),
                "toks": tok_set(src_map[stem + ".py"]),
                "members": set(k for k in idx.syms if idx.syms[k]["file"] == stem)}
               for stem in sorted(idx.by_name)]
    return out


def rank_unit_ids(units, query_tokens, exclude):
    scored = [(u["id"], u["toks"], u["tokens"], u["members"],
               len(query_tokens & u["toks"]) / float(max(1, len(query_tokens))))
              for u in units if u["id"] not in exclude]
    scored.sort(key=lambda t: (-round(t[4], 6), t[0]))
    return scored


def measure_granularity(idx, src_map, need, query_tokens, exclude):
    rows = []
    for gran in ("file", "class", "symbol"):
        ranked = rank_unit_ids(build_units(idx, src_map, gran), query_tokens, exclude)
        hit, toks, cover_k, cover_tok, first_new = set(), 0, -1, -1, 0
        snap = {}
        for i, (uid, _tk, utok, mem, _sc) in enumerate(ranked, 1):
            got = mem & need
            hit |= got
            toks += utok
            if i == 1:
                first_new = len(got)
            if cover_k == -1 and len(hit) == len(need):
                cover_k, cover_tok = i, toks
            if i == TOP_K:
                snap = {"gran": gran, "hit": len(hit), "need": len(need), "tokens": toks,
                        "first_id": ranked[0][0], "first_new": first_new,
                        "picked": [u[0] for u in ranked[:TOP_K]]}
        snap["cover_k"], snap["cover_tokens"] = cover_k, cover_tok
        rows.append(snap)
    return rows


# ---------------------------------------------------------------------------
# M3 call-graph expansion vs window pollution
# ---------------------------------------------------------------------------
def symbol_graph(sites):
    g = {}
    for s in sites:
        if s["status"] == "REPO_HIT" and s["owner"]:
            g.setdefault(s["owner"], set()).add(s["key"])
    return dict((k, sorted(v)) for k, v in sorted(g.items()))


def merge_sequence(anchor_ids, graph, ke):
    seq, seen = [], set()
    for anchor in anchor_ids[:ANCHORS]:
        if anchor not in seen:
            seen.add(anchor)
            seq.append(anchor)
        for nb in graph.get(anchor, [])[:ke]:
            if nb not in seen:
                seen.add(nb)
                seq.append(nb)
    return seq


def measure_expansion(idx, need, anchor_ids, graph):
    rows = []
    for ke in KE_SWEEP:
        seq = merge_sequence(anchor_ids, graph, ke)
        row = {"ke": ke, "candidates": len(seq), "missed": sorted(need - set(seq)), "seq": seq}
        for slots in SLOT_SWEEP:
            window = seq[:slots]
            hits = [k for k in window if k in need]
            ranks = [i + 1 for i, k in enumerate(seq[:slots]) if k in need]
            row["s%d" % slots] = {"hit": len(hits), "noise": len(window) - len(hits),
                                  "prec": round(len(hits) / float(max(1, len(window))), 3),
                                  "tok": sum(idx.syms[k]["tokens"] for k in window),
                                  "ranks": ranks,
                                  "window": ["%s%s" % ("+" if k in need else "-",
                                                       k.split(":")[-1]) for k in window]}
        rows.append(row)
    return rows


def run_demo():
    root = tempfile.mkdtemp(prefix="coderag-fixture-")
    try:
        for name in sorted(REPO_SOURCE):
            with open(os.path.join(root, name), "w", encoding="utf-8") as fh:
                fh.write(REPO_SOURCE[name])
        on_disk = {}
        for name in sorted(os.listdir(root)):
            if name.endswith(".py"):
                with open(os.path.join(root, name), encoding="utf-8") as fh:
                    on_disk[name[:-3]] = fh.read()
        src_map = dict((k + ".py", v) for k, v in sorted(on_disk.items()))
        assert sorted(on_disk) == sorted(k[:-3] for k in REPO_SOURCE)

        idx = build_index(src_map)
        naive, norm = [], []
        for stem in sorted(on_disk):
            for s in collect_calls(idx, stem, on_disk[stem]):
                naive.append(dict(s, **resolve(idx, stem, s["cls"], s["callee"],
                                               s["local_types"], False)))
                norm.append(dict(s, **resolve(idx, stem, s["cls"], s["callee"],
                                              s["local_types"], True)))

        # ---------------- M5 symbol normalisation ----------------
        print("[信息] 夹具规模: %d 个文件 / %d 个符号 / %d 条调用点 / %d 条仓库内可解析调用"
              % (len(on_disk), len(idx.syms), len(norm),
                 len([s for s in norm if s["status"] == "REPO_HIT"])))
        m5 = measure_matching(idx, naive, norm)
        print("[M5] 调用点 %d 条; 朴素同名匹配 查不到 %d 条 + 绑错符号 %d 条; "
              "规范化后仍查不到 %d 条"
              % (m5["sites"], m5["naive_miss"], m5["naive_wrong"], m5["real_miss"]))
        for line in m5["arity_lines"]:
            print("[M5]   签名错位示例: %s" % line)
        print("[M5]   绑错的调用: %s" % (", ".join(m5["wrong_callees"]) or "无"))
        print("[M5]   朴素匹配查不到的调用: %s" % ", ".join(m5["naive_miss_callees"]))
        print("[M5]   规范化后仍查不到: %s" % " + ".join(m5["miss_callees"]))
        for f in sorted(m5["feat_count"]):
            print("[M5]   规范化途径 %-26s %2d 条  示例 %s"
                  % (f, m5["feat_count"][f], m5["examples"][f]))
        assert m5["naive_wrong"] >= 1, "没有绑错案例就不能说朴素匹配会绑错"
        assert m5["real_miss"] == 2, m5["miss_callees"]
        assert m5["naive_miss"] > m5["real_miss"], (m5["naive_miss"], m5["real_miss"])
        assert set(m5["miss_callees"]) <= set(m5["naive_miss_callees"]), "规范化不该掩盖真缺口"
        for need_feat in ("import_alias", "decorator_qualified_call", "self_receiver",
                          "inherited_base_method", "local_variable_receiver"):
            assert need_feat in m5["feat_count"], need_feat

        # ---------------- M4 refusal ----------------
        miss_sites = [s for s in norm if s["status"] == "MISSING_DEPENDENCY"]
        strict = sorted([refuse(s) for s in miss_sites], key=lambda x: x["callee"])
        loose = [answer_anyway(s) for s in miss_sites]
        assert all(r["verdict"] == "MISSING_DEPENDENCY" for r in strict)
        assert all(r["signature"] is None for r in strict)
        assert all(r["signature"] is not None for r in loose)
        print("[M4] 真缺失依赖 %d 条: 严格口径一律 MISSING_DEPENDENCY 且 signature=None; "
              "answer_anyway 会硬编 %d 个签名" % (len(strict), len(loose)))
        for r in strict:
            print("[M4]   %s -> %s  nargs_seen=%d  gaps=%s  must_do=%s"
                  % (r["callee"], r["verdict"], r["nargs_seen"], r["gaps"], r["must_do"]))

        # ---------------- M1 window vs one hop ----------------
        m1 = measure_window_vs_graph(idx, norm)
        assert m1["win_miss"] > m1["graph_miss"]
        assert m1["graph_miss"] == len(m1["missing"])
        print("[M1] 同文件 ±%d 行窗口: %d 条仓库内调用有 %d 条取不到被调符号定义 "
              "(跨文件 %d / 同文件超窗口 %d / 构造调用的类体在窗口外 %d / 窗口内可见 %d)"
              % (WINDOW, m1["repo_calls"], m1["win_miss"], m1["cross_file"], m1["far_in_file"],
                 m1["ctor_out_of_range"], m1["in_window"]))
        print("[M1] 调用图一跳展开: 取不到定义的降到 %d 条, 恰等于仓库真缺的依赖 %s; "
              "外部库调用 %d 条不计入" % (m1["graph_miss"], " + ".join(m1["missing"]),
                                          m1["external"]))

        # ---------------- the completion target ----------------
        qsym = idx.syms[QUERY_FUNC]
        qtokens = tok_set(unit_body(idx, QUERY_FUNC))
        funcs_only = set(k for k in idx.syms if idx.syms[k]["kind"] != "class")
        need_direct = sorted(set(s["key"] for s in norm if s["owner"] == qsym["key"]
                                 and s["status"] == "REPO_HIT") & funcs_only)
        graph = symbol_graph(norm)
        hidden = sorted(set(n for k in need_direct for n in graph.get(k, []))
                        - set(need_direct))
        print("[信息] 待补函数 %s (%d 词) 的直接依赖 %d 个: %s"
              % (QUERY_FUNC, qsym["tokens"], len(need_direct), ", ".join(need_direct)))
        print("[信息] 下一跳依赖 (与查询文本零重合, 只有展开才能得到): %s"
              % (", ".join(hidden) or "无"))
        assert len(need_direct) == 4, need_direct
        assert hidden == ["pricing:PriceEngine.apply_discount"], hidden

        # ---------------- M2 retrieval unit ----------------
        m2 = measure_granularity(idx, src_map, set(need_direct), qtokens, {qsym["key"]})
        for r in sorted(m2, key=lambda x: -x["tokens"]):
            print("[M2] k=%d 粒度=%-6s 命中 %d/%d 直接依赖, 注入 %d 词; 选中 %s; "
                  "首位块 %s 贡献新依赖 %d 个; 全覆盖需前 %d 块 / 累计 %d 词"
                  % (TOP_K, r["gran"], r["hit"], r["need"], r["tokens"],
                     ", ".join(r["picked"]), r["first_id"], r["first_new"],
                     r["cover_k"], r["cover_tokens"]))
        by_gran = dict((r["gran"], r) for r in m2)
        assert by_gran["file"]["hit"] > by_gran["symbol"]["hit"], m2
        assert by_gran["file"]["tokens"] > by_gran["symbol"]["tokens"], m2
        assert by_gran["symbol"]["cover_tokens"] < by_gran["file"]["cover_tokens"], m2
        assert by_gran["file"]["first_new"] == 0, m2
        assert all(r["cover_k"] > 0 for r in m2), m2

        # ---------------- M3 expansion vs pollution ----------------
        sym_ranked = rank_unit_ids(build_units(idx, src_map, "symbol"), qtokens, {qsym["key"]})
        anchor_ids = [u for u, _t, _k, _m, _s in sym_ranked]
        need_all = set(need_direct) | set(hidden)
        m3 = measure_expansion(idx, need_all, anchor_ids, graph)
        print("[M3] 锚点取词法前 %d 个: %s" % (ANCHORS, ", ".join(anchor_ids[:ANCHORS])))
        print("[M3] 待覆盖符号 %d 个 (4 个直接依赖 + 1 个下一跳): %s"
              % (len(need_all), ", ".join(sorted(need_all))))
        for r in m3:
            print("[M3] 每锚点展开 k=%d: 候选 %d 块 | 4 槽 命中 %d 噪声 %d 精确率 %.3f "
                  "注入 %d 词 正确符号位次 %s | 8 槽 命中 %d 噪声 %d 精确率 %.3f 注入 %d 词"
                  % (r["ke"], r["candidates"], r["s4"]["hit"], r["s4"]["noise"], r["s4"]["prec"],
                     r["s4"]["tok"], r["s4"]["ranks"], r["s8"]["hit"], r["s8"]["noise"],
                     r["s8"]["prec"], r["s8"]["tok"]))
        for slots in SLOT_SWEEP:
            key = "s%d" % slots
            base = m3[0][key]["hit"]
            peak = max(r[key]["hit"] for r in m3)
            peak_ke = min(r["ke"] for r in m3 if r[key]["hit"] == peak)
            below = [r["ke"] for r in m3 if r[key]["hit"] < base]
            print("[M3] %d 槽窗口: 不展开 %d 个 / 峰值 %d 个 (在 k=%d) / 首次跌破基线 k=%s"
                  % (slots, base, peak, peak_ke, below[0] if below else "从未"))
            for ke in sorted(set([0, peak_ke] + (below[:1] if below else []))):
                row = [r for r in m3 if r["ke"] == ke][0]
                print("[M3]   k=%d 窗口内容: %s" % (ke, " ".join(row[key]["window"])))
        print("[M3] 展开后仍取不到的正确符号: %s" % (", ".join(m3[-1]["missed"]) or "无"))
        row1 = [r for r in m3 if r["ke"] == 1][0]
        assert row1["s4"]["hit"] < m3[0]["s4"]["hit"], m3
        assert max(r["s8"]["hit"] for r in m3) > m3[0]["s8"]["hit"], m3
        assert min(r["s8"]["hit"] for r in m3) < m3[0]["s8"]["hit"], m3
        print("[M3] 读数: 展开带来的收益确实被上下文污染抵消 - 4 槽窗口下 k=1 就把正确符号从 %d 挤到 "
              "%d; 8 槽窗口下 k=%d 才拿到峰值 %d, 但 k>=%d 后同样跌破不展开的基线 %d"
              % (m3[0]["s4"]["hit"], row1["s4"]["hit"],
                 min(r["ke"] for r in m3 if r["s8"]["hit"] == max(x["s8"]["hit"] for x in m3)),
                 max(r["s8"]["hit"] for r in m3),
                 min(r["ke"] for r in m3 if r["s8"]["hit"] < m3[0]["s8"]["hit"]),
                 m3[0]["s8"]["hit"]))

        print("[口径] 近似 token = 标识符与数字串计数; 窗口 ±%d 行; top-k=%d; 锚点 %d 个; "
              "槽位 %s; 展开邻居按符号名排序截断; 全部为夹具设定值"
              % (WINDOW, TOP_K, ANCHORS, SLOT_SWEEP))
        print("[边界] 全程没有调用任何模型: 以上只度量检索与展开, 不含生成正确率")
        print("[✓] Skill-CodeRAG-Repository-Level-Retrieval 测试通过")
    finally:
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    run_demo()
```

**落地要点**（三条，与常见做法相反）：
1. **先做符号规范化，再谈检索**。30 条调用点里朴素匹配 8 条查不到、4 条绑错，
   规范化后只剩 2 条真缺。别名 / 装饰器 / `self` / 继承是**读侧**的活儿，成本低、收益比换嵌入模型直接。
2. **展开深度不能单独调参**。必须与窗口槽位成对报告：4 槽窗口里 `k=1` 就把正确符号从 2 挤到 0，
   8 槽窗口才出现 2 → 3 的净收益，而 `k>=3` 又跌破基线。只报「加依赖图后召回提升」而不报槽位，
   等于把污染藏进分母。
3. **拒判要返回缺口而不是返回猜测**。`MISSING_DEPENDENCY` 带 `gaps` 与 `must_do` 且 `signature` 为 None；
   `ANSWER_ANYWAY` 那一路会硬编出 2 个参数表都不对的签名——它抹掉的是唯一的修复线索。

---

## ④ 技能关联

- **前置**：[[Skill-Modular-RAG-Architecture]]——先有可拆分的检索控制器与路由，才谈得上按符号粒度切块；本卡给它补上「仓库内依赖」这一路的切块与窗口口径。
- **可组合**：[[Skill-Hybrid-Search-BM25-Vector]]——③ 用的是确定性词法重合；真实系统应把符号名交给稀疏通道、语义交给稠密通道。本卡测到的「词法最像的块往往是当前文件本身」正是混合检索要解决的问题。
- **可组合**：[[Skill-HNSW-ANN-Vector-Index-Engineering]]——改成符号级切块后候选量随方法数线性增长，近邻索引与过滤顺序决定能否在预算内取满 k。
- **延伸**：[[Skill-RAG-Production-Observability]]——「依赖不可核条数」「窗口内噪声块占比」「`MISSING_DEPENDENCY` 计数」都是可直接埋点的检索侧指标，比端到端准确率更早暴露问题。
- **可组合**：[[Skill-MinHash-LSH-Knowledge-Dedup]]——展开会把语义重复的块带进窗口；先去重再填窗口可缓解 ③ 实测的槽位挤占。
- **可组合**：[[Skill-KG-Incremental-Update]]——符号图本质是一张知识图谱：文件与索引变更时依赖边要增量维护，否则一跳展开拿到的是过期邻居。
- **前置**：[[Skill-LLM-Code-Generation-Data-Pipeline]]——生成侧数据管线决定仓库如何切块与建边，本卡是它的检索侧对照面。

---

## ⑤ 商业价值评估

- **它是什么**：能力供给件（`lane=cvs` / CVS-02 / C-051 经营知识整理与维护）。交付物是
  「知识与代码资产的依赖可核查口径」，不落到某个业务节点，因此**不折算业务收入**。
- **ROI 算式（系数全部标注，缺数据的一律留空）**：
  - **检索浪费（可测部分）**：覆盖同一批 4 个依赖，整文件块累计注入 267 词、符号级块 168 词，
    算式 `267 - 168 = 99 词 / 次`。要折成年化需 `99 词 × 年检索调用次数 × 词单价`，
    两个系数**本库没有实测数据**，因此此处**不给金额**。
  - **槽位污染**：4 槽窗口下每锚点展开 1 个邻居，窗口内正确符号从 2 掉到 0；
    收益算式 `省下的返工分钟 × 返工次数`，其中「人工梳理/返工时间」**必须用自有工单或检索日志实测**才能取数，
    本卡不假设任何分钟数。
  - **缺口暴露**：③ 实测 `MISSING_DEPENDENCY` 2 条。其价值是**避免静默错答**；
    损失项需要事故样本才能估，本卡不给数字。
- **口径说明**：以上三项只量「依赖能否被定位与核查」，不含品牌信任、不含下游业务收入；
  也不把「检索更省人工翻阅」算进来——那属检索效率收益，与依赖可核性是两件事，混算会虚高。
- **未验证项**：
  - 全部数字来自 5 文件 / 30 条调用点的**合成夹具**，规模不支持外推；真实仓库的跨文件比例、同名冲突率都要重测。
  - 窗口 ±8 行、top-k=3、锚点 4、槽位 4 与 8 是**设定值**，不是从真实模型上下文窗口推出来的；
    临界展开数会随槽位移动，本卡给的是两条曲线而不是一个万能阈值。
  - 近似 token 是**标识符计数**，与任何模型 tokenizer 不同口径；换算真实费用需要真实 tokenizer 读数。
  - 「签名不可核」是代理指标：**③ 没有度量任何生成结果**，因此不能据此宣称生成质量提升若干个百分点。
  - 词法重合排序是确定性实现，**未与向量检索对比**；本卡不主张「符号级切块一定优于整篇切块」之外的排序结论。
- **实施难度**：⭐⭐⭐☆☆（AST 索引、别名/装饰器/self/继承规范化、一跳展开与槽位统计在 ③ 里是纯 stdlib 实现；
  难的是**符号索引随仓库演进的维护**、以及**窗口槽位与展开深度由谁按用途定标**——治理问题，不是编码问题）
- **优先级**：⭐⭐⭐☆☆（本库卡片资产已上千张、卡间依赖以 Obsidian 双括号链接表达且存在悬空引用，
  规范化 + 拒判口径能立刻用在落盘前的检查上；但它是能力供给件、不直接产生收入，
  排在业务节点内容缺口之后）
- **评估依据**：③ 的确定性实测（窗口 24 条不可核 → 一跳展开 2 条；朴素匹配 查不到 8 + 绑错 4 → 规范化后 2；
  同 top-k=3 命中 4/4 vs 1/4 而全覆盖词成本 267 vs 168；4 槽窗口展开峰值 = 不展开的 2 且 k=1 跌破基线；
  8 槽窗口 2 → 3 后在 k=3 跌破基线）+ 仓库级代码检索的通行做法（符号图 / 依赖展开 / 上下文预算）。
  **类型：业务规则型（非论文萃取），不引用具体文献号**——原存根声称的来源未能核实，故不写 arXiv 号。
