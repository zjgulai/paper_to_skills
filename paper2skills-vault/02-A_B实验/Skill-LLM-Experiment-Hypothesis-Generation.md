---
title: LLM 辅助实验假设生成 — 可测性预筛、知识库查重与 EVSI 优先级
doc_type: knowledge
module: 02-A_B实验
topic: llm-experiment-hypothesis-generation
status: stable
created: 2026-07-17
updated: 2026-10-07
owner: self
source: human+ai
roadmap_phase: phase3
expert_seats:
  - AGT-035
expert_seats_source: "biz_map.role_fallback_agt（Round 39 派生：role_basis=confirmed 且 role_node 非 UNMAPPED；显式 expert_seats 优先，本批不覆盖）"
---

# Skill-LLM-Experiment-Hypothesis-Generation

> **依据**: 实验假设清单的**筛选、查重、优先级与覆盖盘点口径**（可测性四要素 / 字符 2gram 查重 / EVSI 近似排序 / 人群x漏斗覆盖矩阵）。这是业务规则，不是某篇论文的复现；③ 离线运行、不调任何 LLM API，因此**不引用具体文献号**。
> **桥梁**: 02-A_B实验 ↔ AD-07 增长实验与增量评估（主归属）↔ SP-04 经营复盘（辅）↔ C-038 经营实验与效果评估 | **类型**: 业务规则型（非论文萃取）
> **反直觉来源**: 大家都用 ICE（Impact × Confidence × Ease）排实验优先级，但 Ease 在这里是**乘数**——它的取值跨度压过了 Impact 的实际差异，于是「易做但不重要」被系统性推上去。③ 实测 ICE 前 5 与 EVSI 前 5 的重合度只有 **k = 1 / 5**；把 Ease 权重从 1 降到 0，top1 由 A-A3（Impact 3.4 / Ease 4.2）反转为 A-A5（Impact 3.8 / Ease 3.1），两条的 EVSI 差 **126487 元**。
> **③ 实测**: 40 条候选只有 **50.0%** 过得了可测性四要素筛；进入排序的短名单 32 条里有 **20** 条在自己写的期限内功效不足 20%（判 `UNDERPOWERED`）；单一线上来源只覆盖 **8 / 20** 个层、漏 12 层 → `COVERAGE_GAP`；交付清单前 3 的累计信息增益 **781824 元** vs 乱序均值 **270198 元**，但**同一批实验只换先后最多值 733 元**——排序值钱的地方在「选哪几条」，不在「谁先谁后」。

---

## ① 算法原理

传统实验假设生成依赖专家直觉，存在确认偏误（Confirmation Bias）和覆盖盲区。LLM 辅助实验假设生成 将大语言模型作为结构化创意引擎，系统性地生成、评分和排序实验候选假设，并结合 ICE 框架（Impact × Confidence × Ease）进行优先级决策。

本卡不接受这段话里最容易滑掉的一件事：**「生成了多少条」不是产出，「排好序、可测性已预筛的假设清单」才是产出**。所以 ① 把上面那句里的「评分和排序」当成**待检验对象**而不是既定方法——③ 实测的正是 ICE 这把尺子会系统性排错，并给出替代口径。

### 交付物与分工边界

- **本卡只管四件事**：候选假设的**可测性预筛**、**与知识库查重**、**优先级排序**、**覆盖盘点**。
- **不管**实验设计、分流、样本量执行与结果解读。那些是 [[Skill-Agentic-AB-Testing]] 的流水线阶段（它的 ① 把「假设生成」当作六个环节里的第一环）。两卡的切法：**那张卡管一条假设从想法到结论走完全程；这张卡管「一堆候选里，哪几条配进这一季的清单」**。同一个词出现在两处不是重复——它的 `HypothesisGenerator` 按历史效应量给单条假设打分，本卡给的是**多条候选之间的取舍与漏层**。
- 业务节点 **AD-07**（责任节点 C-038，链 J-05），辅 SP-04；交付物是清单，不是模型调用次数。

### ⚠ 诚实边界（先说清楚，再谈数字）

③ **不调任何 LLM API**（本仓库离线、无密钥）。候选的「生成」由**确定性模板**代替：杠杆 × 人群 × 表述变体的笛卡尔积，模式 A 与模式 B 各出 40 条（③ 打印）。因此——

> **③ 实测的是筛选与排序层，生成质量未被测量。** 「模型能不能想出好点子」不在本卡的证据范围内，任何把下面这些数字当作 LLM 创意能力的评价的用法，都是误读。

### 处理顺序（③ 就是这个顺序）

```
第 1 步 可测性四要素筛   明确指标 + 人群 + 方向 + 可判定期限, 缺一记一项 -> NOT_MEASURABLE
        指标必须在登记表里 (METRIC_SPEC); 「跳出率」「首响」这类没登记的写法只能算「想做个动作」
        期限超过 MAX_JUDGABLE_DAYS = 120 天 -> HORIZON_UNJUDGABLE（③ 用一条 365 天的假设把这个分支测到了）
第 2 步 知识库查重       规范化 + 字符 2gram 覆盖率 >= 0.50 -> DUPLICATE_HYPOTHESIS (不用内建 hash)
第 3 步 EVSI 近似排序     EVSI = stake x 判错暴露度 x 可实现功效 - 人日成本
        判错暴露度 = 1 - |2 x 置信 - 1|;  功效按「这条假设自己写的期限」算, 测不出来就归零
        功效 < 0.20 -> UNDERPOWERED (带标记进清单, 不静默剔除)
第 4 步 覆盖盘点         人群 5 档 x 漏斗 4 档 = 20 个层, 逐层盘点漏了几层 -> COVERAGE_GAP
第 5 步 排期             「做不做」看 EVSI 水平, 「先后」看 EVSI/人日 密度 —— 两个口径, 别混用
```

### 结论一：生成量 ≠ 可测量，而且缺口是可分类的

模式 A（把历史已验证成功的实验作为上下文喂给生成器）产出 **40** 条候选，③ 实测 **MEASURABLE 20 条 / NOT_MEASURABLE 20 条，通过率 50.0%**。打回的 20 条按缺项计数：**缺可判定期限 20 条次、缺明确指标 10 条次**（一条可同时缺两项）。筛选确实拒掉了口号式假设：`A-A1-slogan-0-6月`「0-6月 主图换成哺乳场景 整体表现 提升」有方向词却没有登记过的指标，判 `NOT_MEASURABLE`，缺 `['metric', 'horizon']`。另有一类更隐蔽：`B2` 详情页视频首帧、`B8` 客服机器人首响，表述四要素齐全但指标（详情页跳出率 / 客服首响）**不在登记表里**——这类不能算假设，只能算待登记的指标需求。

### 结论二：★ ICE 的 Ease 是乘数，会系统性把「易做但不重要」推上去

同一批候选，ICE（Impact × Confidence × Ease）前 5 名与 EVSI 近似前 5 名的重合度 **k = 1 / 5**——两把尺子给出的优先清单基本不是同一批。最直接的证据是**把 Ease 的权重从 1 降到 0（其余两项一字不改），top1 就反转**：从 `A-A3-full-0-6月`（Impact 3.4 / Ease 4.2）变成 `A-A5-full-0-6月`（Impact 3.8 / Ease 3.1），而这两条的 EVSI 分别是 85088 元与 211575 元，**差 126487 元**；原 top1 在 EVSI 口径下只排第 **14** 名。原因是 Ease 的取值跨度（1~5）大于 Impact 的实际跨度：ICE 前 5 名的 Ease 中位数 **3.6**（短名单整体 **3.0**），而 Impact 中位数 **3.4** 反而**低于**短名单的 **3.6**。所以 ③ 的交付口径把 Ease 从乘数改成**成本项与闸门**（人日进 EVSI 的减项、功效不足打 `UNDERPOWERED` 标记），而不是从清单里删掉 Ease——它照旧决定「这一季做不做得完」。

### 结论三：确认偏误的强度是可以量化的，而且它是一个取舍

把「历史已验证成功的实验」作为上下文喂给生成器：重复率 **8 / 40 = 20.0%**（新颖率 80.0%），但可测率 **50.0%**。不喂、改按漏斗 × 人群系统扫描：重复率 **0 / 40 = 0.0%**（新颖率 100.0%），可测率却降到 **40.0%**。**两个方向同时成立**：喂历史把表述质量和重复率一起抬上去，不喂则换来新想法但更多是空话。所以这不是「哪个更好」，是「这一季要哪一种风险」——③ 的做法是两路都生成、合并后再统一筛（短名单 32 条 = 模式 A 16 + 模式 B 16）。

### 结论四：不查重就会重跑已有结论

查重用「规范化 + 字符 2gram 覆盖率」，阈值 0.50，不依赖内建 `hash()`。③ 实测模式 A 可测的 20 条里命中 **4 条 `DUPLICATE_HYPOTHESIS`**（重合率 **0.571 ~ 0.739**），全部命中 `Skill-Agentic-AB-Testing` 已记录的两条结论（0-6月 主图换成哺乳场景 / 1-3岁 标题前置年龄段关键词）；模式 B 可测的 16 条命中 **0 条**。**尺子的边界也实测了**：把同一句话同义改写成「把 首屏 主图 换成 妈妈 哺乳 画面 验证 CTR 是否 提升」，覆盖率只有 **0.333** → 判 `NOVEL`，也就是**抓不住改写**。这不是补一个阈值能解决的：字面重合对同义表达天然盲，真实系统要么接一层语义相似度，要么把「已验证结论」按杠杆族（本卡的 `cluster`）而非句子登记。

### 结论五：覆盖盲区只能靠盘点显形，不能靠「生成得多」

目标空间取 人群 5 档 × 漏斗 4 档 = **20 个层**。③ 实测单一线上来源（模式 A）的 40 条候选只落在 **8 / 20** 层，漏 **12** 层 → `COVERAGE_GAP`（漏的是 孕期 / 7-12月 / 3岁以上 三整档人群，各 4 层）。加上系统扫描的第二来源，原始并集覆盖 **20 / 20** 层 → `GAP_CLOSED_BY_SECOND_SOURCE`。但**能跑的清单窄得多**：短名单 32 条覆盖 **14 / 20**（漏 6 层），交付前 8 条只覆盖 **7 / 20**（漏 13 层）→ 仍是 `COVERAGE_GAP`。**「什么都提到了」和「有假设可跑」是两件事**——没写人群的 4 条候选不落进任何一层，「无法定位到层」不等于「覆盖了所有层」。

### 结论六：优先级要能被证伪，而它的价值大部分来自「选哪几条」

顺序敏感的两个机制：同一答案晚上线按 **12%** 年化折现，同族（`cluster`）第二个实验的信息增益乘 `(1 - 0.55)`。③ 实测：按清单顺序做前 3 个实验，累计信息增益 **781824 元**；200 次随机顺序（同时随机决定做哪 3 条）均值 **270198 元**，差值 **+511627 元（+189.4%）** → 排序优于乱序**成立**。纯 ICE 顺序的前 3 只有 **347233 元**，比本清单少 **434592 元**（但仍比随机均值高 77035 元，如实记）。再把「选哪 3 条」固定住、只穷举这 3 条的 **6 种先后**：最好 782484 元、最差 781751 元，**极差只有 733 元**，而且本清单的 EVSI 降序在 6 种排列里排第 **5** 位、按 EVSI/人日 密度排才排第 **1** 位。结论要分开说：**排序的价值几乎全部来自选哪几条（差异 748264 元量级），名次先后本身不值钱（733 元量级）**；所以「做不做」用 EVSI 水平、「先后」用密度，是一个清单上的两个字段，不是把 EVSI 名次直接当排期。

### 关键假设与边界

- ③ 的一切分布、Impact/Confidence/Ease 打分、stake、unit_factor、折现 12%、REDUNDANCY 0.55、阈值 0.20 / 0.50 / 120 天**都是夹具与口径参数**，不是企业实测；换站点必须重测。
- EVSI 是**近似**：它用「判错暴露度 × 可实现功效 × 影响毛利 − 人日成本」替代严格的期望样本信息积分，没有纳入后续决策的联动，也不是贝叶斯先验更新的结果。它的用途是**在同一批候选之间排序**，不是给某一条假设算出真实价值。
- 功效按假设**自己写的期限**算，所以「表述可测」与「实际测得动」是两件事：③ 短名单 32 条里 **20** 条判 `UNDERPOWERED`，其中交付清单第 8 条 `A-A7-full-1-3岁`（订阅装自动补货，复购率，68 天）功效只有 **0.069**——它靠 2600000 元的 stake 与 0.96 的判错暴露度留在清单上。正确处理不是删掉它，而是**改口径**（延长窗口 / 放大 MDE / 合并人群）后再回来重排。
- 覆盖矩阵的两条轴（5 档人群 × 4 档漏斗）是**登记出来的目标空间**，不是真实市场结构；轴选错了，「漏 12 层」这句话就毫无意义。换业务口径要先改 `AUDIENCES` / `FUNNEL` 再谈盲区。

---

## ② 母婴出海应用案例

### 场景 A：季度实验清单从「40 条想法」收成「8 条能跑」

- **痛点**：增长运营每季从三个入口收想法——线上指标异常、复盘会、LLM 批量生成。收上来的一长串里，相当一部分不是「排不上」而是**根本没法判定**：像「优化详情页、提升品牌好感」这种没有登记指标、没有人群、没有期限的句子，实验平台连单都开不了。而产出一直被按「生成了多少条」汇报，把这件事盖住了。
- **数据要求**：指标登记表（基线值、相对 MDE、单位密度 `unit_factor`——每类指标「一次会话能折算成几个可比较单位」，复购率这类远比 CVR 稀疏）、人群分层与流量占比、每条候选的原始表述文本、以及一份**既有结论清单**（来自本库卡片，例如 `Skill-Agentic-AB-Testing` 已记录的两条结论）。
- **量化产出（全部是 ③ 真实打印的数字）**：
  - 模式 A 的 **40** 条候选过筛后剩 **20** 条 `MEASURABLE`（**50.0%**），打回项里**缺可判定期限 20 条次、缺明确指标 10 条次**；
  - 20 条可测候选里 **4 条** 判 `DUPLICATE_HYPOTHESIS`（重合率 **0.571 ~ 0.739**），剔掉后才进排序——这 4 条就是「重跑已有结论」的浪费；
  - 与系统扫描来源合并成短名单 **32** 条，其中 **20 条** 在自己写的期限内功效不足 20% → 打 `UNDERPOWERED`，需改口径而不是直接排进这一季；
  - 交付清单前 **8** 条只覆盖 **7 / 20** 个层，漏 **13** 层 → `COVERAGE_GAP`；短名单 **32** 条漏的 **6** 层全部落在 `曝光` 与 `加购` 两档（孕期 / 7-12月 / 3岁以上 三档人群一个入口都没有）。
- **业务价值**：产出口径从「生成了多少条」改成「**可跑清单几条 + 剔掉几条重复 + 漏了哪几层**」。清单本身成为 C-038 的交付物，漏层直接进入下一季的选题依据（与 SP-04 经营复盘对接）。

### 场景 B：用 ICE 排出来的季度 top5，四条按 EVSI 排不进前五

- **痛点**：上季用 ICE 给候选打分排序，理由是「Impact 大、置信高、又容易做」。复盘时才看清：ICE 第一名（详情页加同月龄买家晒图）在期望信息价值口径下只排第 **14**，而 EVSI 第一名「满 2 件减组合」（一年影响毛利 1450000 元）与清单第 8 条「订阅装自动补货」（2600000 元）在 ICE 口径下**都掉出了前五**——需要跨部门排期的最大额假设，一个季度没人接。
- **做法**（③ 实测，不改打分输入，只换尺子）：
  - ICE 前 5 与 EVSI 前 5 重合度 **k = 1 / 5**；ICE 第一名在 EVSI 口径下排第 **14**；
  - 只把 Ease 的权重从 **1 降到 0**，top1 立刻反转（`A-A3` → `A-A5`），两条 EVSI 差 **126487 元** —— 证明 Ease 作为乘数会自己造出一个第一名；
  - 交叉验证：ICE 前 5 的 Ease 中位数 **3.6** 高于短名单 **3.0**，但 Impact 中位数 **3.4** 反而低于短名单的 **3.6** —— 排序实际被 Ease 牵着走；
  - 排期另算：清单前 3 按顺序做累计信息增益 **781824 元**，随机顺序均值 **270198 元**（**+511627 元 / +189.4%**）；而把这 3 条固定只换先后，6 种排列的极差只有 **733 元**，EVSI 降序在其中排第 **5**，按 **EVSI/人日 密度** 排才第 **1**。
- **量化产出**：把「优先级」拆成两个字段——`值不值得做`（EVSI 水平，含 `UNDERPOWERED` 标记）与 `先后`（EVSI/人日 密度）。同族两条互换顺序的实测差值是 **37727 vs 42218 元**，说明排期真正吃紧的地方是**别把同族两条连着排**，而不是名次。
- **业务价值**：不再出现「最容易做的实验占了整季的排期、而最大额的假设一个季度没人碰」；`COVERAGE_GAP` 让漏掉的层变成下一季的选题配额依据，而不是留在会议的口头遗憾里。

⚠ 本卡不接管实验执行与分析（那是 [[Skill-Agentic-AB-Testing]]），也不测生成质量（③ 的候选来自确定性模板）。上面每个数字都是**筛选/排序层在这份夹具上的效应量**，换成真实站点要重跑。

---

## ③ 代码模板

```python
"""LLM 辅助实验假设生成 -- 可测性预筛 / 知识库查重 / EVSI 优先级(离线确定性版)

诚实边界(① 同步声明): 本仓库离线, 无模型密钥, ③ **不调任何 LLM API**. 
'生成'这一步由**确定性候选模板**(杠杆 x 人群 x 表述变体的笛卡尔积)代替, 
所以 ③ 实测的是生成之后的**可测性筛选层, 查重层, 优先级排序层, 覆盖盘点层**; 
生成质量(模型能不能想出好点子)没有被测量, 也不在本卡交付范围. 
"""

import math
import random
import re
import zlib
from dataclasses import dataclass
from statistics import NormalDist

ND = NormalDist()
ALPHA = 0.05
PLAN_SIZE = 8                       # 交付清单的规模: 一个季度做得完的实验数

# ── 登记口径: 可测性四要素与目标空间 ─────────────────────────────
AUDIENCES = ("孕期", "0-6月", "7-12月", "1-3岁", "3岁以上")     # 人群轴 5 档
FUNNEL = ("曝光", "详情", "加购", "复购")                          # 漏斗轴 4 档
LAYERS = [(a, f) for a in AUDIENCES for f in FUNNEL]              # 5 x 4 = 20 个层
AUDIENCE_SHARE = {"孕期": 0.06, "0-6月": 0.22, "7-12月": 0.19, "1-3岁": 0.31, "3岁以上": 0.22}
DAILY_SESSIONS = 42000                # 夹具: 站点日均会话数
COST_PER_LABOUR_DAY = 900.0           # 夹具: 一个实验人日的综合成本 元
MAX_JUDGABLE_DAYS = 120               # 比这更长就不是'这条假设的期限', 而是'一个季度的规划'
ELEMENTS = ("metric", "audience", "direction", "horizon")
ELEMENT_CN = {"metric": "明确指标", "audience": "人群", "direction": "方向", "horizon": "可判定期限"}
DIRECTION_TOKENS = {"提升": "up", "提高": "up", "增加": "up", "降低": "down", "减少": "down"}
WINDOW_RE = re.compile(r"(\d+)\s*天")

# 指标登记表: 只有登记过的指标才算'明确指标'; 未登记的写法一律判缺指标
METRIC_SPEC = {
    "CTR": {"kind": "rate", "base": 0.024, "mde_rel": 0.06, "unit_factor": 1.00},
    "CVR": {"kind": "rate", "base": 0.031, "mde_rel": 0.05, "unit_factor": 1.00},
    "加购率": {"kind": "rate", "base": 0.087, "mde_rel": 0.05, "unit_factor": 1.00},
    "复购率": {"kind": "rate", "base": 0.140, "mde_rel": 0.04, "unit_factor": 0.004},
    "退货率": {"kind": "rate", "base": 0.062, "mde_rel": 0.08, "unit_factor": 0.030},
    "客单价": {"kind": "mean", "base": 268.0, "mde_rel": 0.03, "unit_factor": 0.030, "cv": 1.20},
    "ROAS": {"kind": "mean", "base": 3.10, "mde_rel": 0.05, "unit_factor": 0.45, "cv": 0.90},
    "停留时长": {"kind": "mean", "base": 34.0, "mde_rel": 0.05, "unit_factor": 1.00, "cv": 1.00},
}

VARIANT_SPEC = {
    "full": {"audience": True, "metric": True, "direction": True, "window": True},
    "no_window": {"audience": True, "metric": True, "direction": True, "window": False},
    "no_audience": {"audience": False, "metric": True, "direction": True, "window": True},
    "slogan": {"audience": True, "metric": False, "direction": True, "window": False},
}


@dataclass(frozen=True)
class Lever:
    lid: str
    name: str
    metric: str            # 未在 METRIC_SPEC 登记 -> 该杠杆永远过不了可测性筛
    funnel: str
    impact: float          # ICE 三项 + 人日 + 影响面都是夹具给定的评审分, 不是实测
    confidence: float
    ease: float
    labour_days: float
    stake_cny: float       # 该假设若成立, 一年内影响的毛利额 元
    cluster: str           # 同一杠杆族: 上一次实验会顺带消解同族的一部分不确定性
    direction_word: str


HISTORY_LEVERS = (        # 模式 A: 把历史已验证成功的实验作为上下文喂给生成器
    Lever("A1", "主图换成哺乳场景", "CTR", "曝光", 2.6, 0.88, 4.8, 3.0, 180000.0, "image", "提升"),
    Lever("A2", "标题前置年龄段关键词", "CTR", "曝光", 2.2, 0.84, 4.9, 2.0, 150000.0, "title", "提升"),
    Lever("A3", "详情页加同月龄买家晒图", "CVR", "详情", 3.4, 0.76, 4.2, 6.0, 520000.0, "proof", "提升"),
    Lever("A4", "首屏加尺码身高对照表", "退货率", "复购", 3.0, 0.70, 3.6, 7.0, 610000.0, "info", "降低"),
    Lever("A5", "加购未付款当日提醒", "CVR", "加购", 3.8, 0.72, 3.1, 9.0, 880000.0, "recovery", "提升"),
    Lever("A6", "满 2 件减组合", "客单价", "详情", 4.1, 0.60, 2.4, 14.0, 1450000.0, "promo", "提升"),
    Lever("A7", "订阅装自动补货", "复购率", "复购", 4.8, 0.52, 1.3, 34.0, 2600000.0, "subscribe", "提升"),
    Lever("A8", "客服话术推荐搭配", "客单价", "加购", 2.0, 0.55, 4.4, 4.0, 120000.0, "cs", "提升"),
    Lever("A9", "搜索结果页角标", "CTR", "曝光", 1.7, 0.66, 4.7, 2.5, 96000.0, "badge", "提升"),
    Lever("A10", "包裹内同月龄试用装", "复购率", "复购", 3.2, 0.58, 2.9, 12.0, 700000.0, "sample", "提升"),
)

BLIND_LEVERS = (          # 模式 B: 不喂历史, 按漏斗 x 人群系统扫出来的模板
    Lever("B1", "冷启动新客首屏简化", "CVR", "详情", 3.6, 0.44, 3.2, 8.0, 640000.0, "ux", "提升"),
    Lever("B2", "详情页视频首帧前置", "详情页跳出率", "详情", 4.0, 0.50, 2.6, 11.0, 720000.0, "video", "降低"),
    Lever("B3", "尺码推荐问卷", "退货率", "详情", 3.3, 0.47, 3.0, 10.0, 430000.0, "fit", "降低"),
    Lever("B4", "孕期人群专用首页", "CTR", "曝光", 2.4, 0.40, 2.2, 16.0, 210000.0, "maternity", "提升"),
    Lever("B5", "复购周期到货前提醒", "复购率", "复购", 4.4, 0.49, 2.8, 12.0, 1180000.0, "subscribe", "提升"),
    Lever("B6", "沉睡客专属价", "CVR", "加购", 3.1, 0.42, 3.5, 7.0, 380000.0, "reactivate", "提升"),
    Lever("B7", "老客积分提前到期", "会员活跃率", "复购", 2.8, 0.38, 3.3, 9.0, 300000.0, "loyalty", "提升"),
    Lever("B8", "客服机器人首响提速", "客服首响", "加购", 2.2, 0.45, 3.8, 6.0, 170000.0, "cs", "降低"),
    Lever("B9", "冷链保温包升级", "破损率", "复购", 3.0, 0.41, 1.9, 20.0, 460000.0, "coldchain", "降低"),
    Lever("B10", "大童尺码段扩容", "客单价", "详情", 3.9, 0.36, 2.1, 15.0, 900000.0, "sizing", "提升"),
)

# 生成器实际写出来的表述变体(模式 B 按杠杆逐个指定)
MODE_B_VARIANTS = ("full", "full", "full", "slogan", "full",
                   "no_audience", "slogan", "full", "no_window", "full")

# 与本库既有结论对齐的查重表: (来源卡, 该卡已记录的结论表述)
EXISTING_CONCLUSIONS = (
    ("Skill-Agentic-AB-Testing", "0-6月 主图换成哺乳场景 CTR 提升 实验"),
    ("Skill-Agentic-AB-Testing", "1-3岁 标题前置年龄段关键词 CTR 提升 实验"),
    ("Skill-Psychological-Pricing-AB-Test", "尾数定价 99 客单价 CVR 提升 实验"),
    ("Skill-Multi-Cell-Factorial-Experiment", "详情页 主图 文案 多因子 联合实验 单元格"),
    ("Skill-CUPED-Variance-Reduction", "实验前 30 天指标做协变量 方差缩减 CUPED"),
    ("Skill-Empirical-Bayes-Multiple-Testing", "多指标同时检验 经验贝叶斯 多重检验 校正"),
    ("Skill-KB-RBAC-Access-Control", "知识库检索 权限 前置过滤 RBAC"),
    ("Skill-Tag-Fairness-Bias-Audit", "画像标签 公平性 偏差 审计 阈值"),
)


# ── 生成层(确定性模板, 代替 LLM)────────────────────────────────
def lever_window(lever):
    return int(round(min(max(lever.labour_days * 2.0, 14.0), 90.0)))


def build_text(lever, audience, variant):
    """把一条杠杆按给定人群与表述变体写成一句候选假设. 

    variant 控制这句话里**实际写出来**的要素, 用来模拟生成器输出质量不齐: 
    同一个想法, 有时写成可验证的假设, 有时只写成一个方向性口号. 
    """
    spec = VARIANT_SPEC[variant]
    parts = []
    if spec["audience"]:
        parts.append(audience)
    parts.append(lever.name)
    parts.append(lever.metric if spec["metric"] else "整体表现")
    parts.append(lever.direction_word)
    if spec["window"]:
        parts.append("%d 天内判定" % lever_window(lever))
    return " ".join(parts)


def _mk(lever, audience, variant, mode):
    return {"hid": "%s-%s-%s-%s" % (mode, lever.lid, variant, audience),
            "text": build_text(lever, audience, variant),
            "lever": lever, "variant": variant, "mode": mode}


MODE_A_SLOTS = (("0-6月", "full"), ("1-3岁", "full"), ("0-6月", "slogan"), ("1-3岁", "no_window"))
MODE_B_AUDIENCES = ("孕期", "7-12月", "3岁以上", "0-6月")


def generate(mode):
    out = []
    if mode == "A":
        for lever in HISTORY_LEVERS:
            for audience, variant in MODE_A_SLOTS:
                out.append(_mk(lever, audience, variant, mode))
    else:
        for i, lever in enumerate(BLIND_LEVERS):
            for audience in MODE_B_AUDIENCES:
                out.append(_mk(lever, audience, MODE_B_VARIANTS[i], mode))
    return out


# ── 筛选层: 可测性四要素 ───────────────────────────────────────
def parse_elements(text):
    return {"metric": sorted(m for m in METRIC_SPEC if m in text),
            "audience": sorted(a for a in AUDIENCES if a in text),
            "direction": sorted(d for d in DIRECTION_TOKENS if d in text),
            "horizon": sorted(int(x) for x in WINDOW_RE.findall(text))}


def check_measurable(text):
    found = parse_elements(text)
    missing = [k for k in ELEMENTS if not found[k]]
    horizon = found["horizon"][0] if found["horizon"] else None
    verdict = "MEASURABLE" if not missing else "NOT_MEASURABLE"
    if horizon is not None and horizon > MAX_JUDGABLE_DAYS:
        verdict = "HORIZON_UNJUDGABLE"
    return {"verdict": verdict, "missing": missing, "found": found, "horizon_days": horizon}


# ── 查重层: 字符串规范化 + 字符 2gram 重合(不用内建 hash)────────
_NORM_RE = re.compile(r"[^0-9a-zA-Z\u4e00-\u9fff]+")


def normalize(text):
    return _NORM_RE.sub("", text).lower()


def shingles(text, k=2):
    s = normalize(text)
    if not s:
        return set()
    if len(s) <= k:
        return {s}
    return {s[i:i + k] for i in range(len(s) - k + 1)}


DEDUP_THRESHOLD = 0.50


def dedup_ref(text, k=2):
    """返回 (最高覆盖率, 命中的既有结论). 覆盖率按候选假设自己的 2gram 算, 
    即'这条候选有多少内容已经被库里那条结论说过'. """
    a = shingles(text, k)
    if not a:
        return 0.0, ""
    best_r, best_src = 0.0, ""
    for skill, concl in sorted(EXISTING_CONCLUSIONS):
        b = shingles(concl, k)
        if not b:
            continue
        r = len(a & b) / len(a)
        tie = "%s|%s" % (skill, concl)
        if r > best_r or (r == best_r and tie < best_src):
            best_r, best_src = r, tie
    return best_r, best_src


def check_duplicate(text):
    ratio, ref = dedup_ref(text)
    return {"verdict": "DUPLICATE_HYPOTHESIS" if ratio >= DEDUP_THRESHOLD else "NOVEL",
            "ratio": ratio, "ref": ref}


# ── 排序层: ICE 与 EVSI 近似 ───────────────────────────────────
def achievable_power(metric, audience, days):
    """在'这条假设自己写的期限'内, 这个人群这个指标能不能测出登记的 MDE. """
    spec = METRIC_SPEC[metric]
    base = spec["base"]
    mde = base * spec["mde_rel"]
    units = DAILY_SESSIONS * AUDIENCE_SHARE[audience] * max(days, 1) * spec["unit_factor"]
    n_per_arm = units / 2.0
    if n_per_arm < 2:
        return 0.0, n_per_arm
    za = ND.inv_cdf(1 - ALPHA / 2)
    if spec["kind"] == "rate":
        se = math.sqrt(2 * base * (1 - base) / n_per_arm)
    else:
        se = math.sqrt(2.0) * (base * spec["cv"]) / math.sqrt(n_per_arm)
    return min(max(ND.cdf(mde / se - za), 0.0), 1.0), n_per_arm


def decision_flip(prior):
    """不测就直接决策时'站错边'的暴露度: 先验越接近 0.5 越大, 越确定越小. """
    return 1.0 - abs(2.0 * prior - 1.0)


def evsi(lever, audience, days):
    power, n_per_arm = achievable_power(lever.metric, audience, days)
    gain = lever.stake_cny * decision_flip(lever.confidence) * power
    cost = lever.labour_days * COST_PER_LABOUR_DAY
    return {"evsi": gain - cost, "power": power, "n_per_arm": n_per_arm, "gain": gain, "cost": cost,
            "flag": "UNDERPOWERED" if power < 0.20 else "POWER_OK"}


def ice_score(lever, ease_weight=1.0):
    """ICE = Impact x Confidence x Ease^w. w=1 是常规 ICE, w=0 把 Ease 整个摘掉. """
    return lever.impact * lever.confidence * (lever.ease ** ease_weight)


# ── 覆盖盘点 ───────────────────────────────────────────────────
def coverage_grid(counts):
    return {layer: counts.get(layer, 0) for layer in LAYERS}


def print_grid(title, grid):
    print(title)
    print("            " + "".join("%8s" % f for f in FUNNEL))
    for a in AUDIENCES:
        print("%10s" % a + "".join("%8d" % grid[(a, f)] for f in FUNNEL))


def layers_of(pool, from_shortlist=False):
    counts = {}
    for c in pool:
        if from_shortlist:
            audiences, funnel = [c["audience"]], c["funnel"]
        else:
            audiences, funnel = c["q"]["found"]["audience"], c["lever"].funnel
        for a in audiences:
            counts[(a, funnel)] = counts.get((a, funnel), 0) + 1
    return counts


def gap_line(label, grid):
    covered = sorted([layer for layer in LAYERS if grid[layer] > 0], key=lambda t: (t[0], t[1]))
    missed = sorted([layer for layer in LAYERS if grid[layer] == 0], key=lambda t: (t[0], t[1]))
    tag = "COVERAGE_GAP" if missed else "GAP_CLOSED_BY_SECOND_SOURCE"
    print("   %-24s 覆盖 %2d / 20 层, 漏 %2d 层 -> %s" % (label, len(covered), len(missed), tag))
    if missed:
        print("      漏掉的层: %s" % "; ".join("%s/%s" % t for t in missed))
    return covered, missed


# ── 计划的累计信息增益(顺序敏感)───────────────────────────────
DISCOUNT = 0.12          # 年化折现: 同一个答案晚上线就不值那么多
REDUNDANCY = 0.55        # 同族第二个实验只值四成半: 上一次已顺带消解了同族的一部分不确定性


def plan_gain(order):
    seen, cum_days, total = set(), 0.0, 0.0
    for item in order:
        g = max(item["evsi"], 0.0)
        if item["cluster"] in seen:
            g *= (1.0 - REDUNDANCY)
        g *= (1.0 + DISCOUNT) ** (-cum_days / 365.0)
        total += g
        seen.add(item["cluster"])
        cum_days += item["labour_days"]
    return total


def median(xs):
    s = sorted(xs)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2.0


# ── 演示与断言 ─────────────────────────────────────────────────
def run_demo():
    pool_a = generate("A")
    pool_b = generate("B")
    assert len(pool_a) == 40 and len(pool_b) == 40, (len(pool_a), len(pool_b))
    # 生成器必须确定: 同一份输入再生成一次, 逐条一致
    assert [c["hid"] for c in generate("A")] == [c["hid"] for c in pool_a]
    assert [c["text"] for c in generate("B")] == [c["text"] for c in pool_b]
    assert len(set(c["hid"] for c in pool_a + pool_b)) == 80, "候选编号必须唯一"

    for c in pool_a + pool_b:
        c["q"] = check_measurable(c["text"])
        c["d"] = check_duplicate(c["text"])

    passed_a = [c for c in pool_a if c["q"]["verdict"] == "MEASURABLE"]
    passed_b = [c for c in pool_b if c["q"]["verdict"] == "MEASURABLE"]
    rejected_a = [c for c in pool_a if c["q"]["verdict"] != "MEASURABLE"]

    # ───────── 检查 1: 生成量 != 可测量 ─────────
    print("=" * 88)
    print("检查 1  可测性四要素筛选(明确指标 / 人群 / 方向 / 可判定期限)")
    print("=" * 88)
    print("模式 A 喂历史上下文  候选 %d 条 -> MEASURABLE %d 条 / NOT_MEASURABLE %d 条  通过率 %.1f%%"
          % (len(pool_a), len(passed_a), len(rejected_a), 100.0 * len(passed_a) / len(pool_a)))
    counter = {}
    for c in rejected_a:
        for m in c["q"]["missing"]:
            counter[m] = counter.get(m, 0) + 1
    for m in sorted(counter, key=lambda x: (-counter[x], x)):
        print("   缺 %s : %d 条" % (ELEMENT_CN[m], counter[m]))
    print("模式 B 不喂历史      候选 %d 条 -> MEASURABLE %d 条  通过率 %.1f%%"
          % (len(pool_b), len(passed_b), 100.0 * len(passed_b) / len(pool_b)))
    print("   打回样本(按 id 取前 4 条, 列出缺哪一要素):")
    for c in sorted(rejected_a, key=lambda x: x["hid"])[:4]:
        print("     %-28s %s  缺=[%s]" % (c["hid"], c["text"], ",".join(c["q"]["missing"])))

    slogans = [c for c in pool_a if c["variant"] == "slogan"]
    s0 = sorted(slogans, key=lambda x: x["hid"])[0]
    assert s0["q"]["verdict"] == "NOT_MEASURABLE", s0
    assert "metric" in s0["q"]["missing"], s0
    assert s0["q"]["found"]["direction"], "夹具必须给出只有方向没有指标的口号句"
    print("   口号句 %s -> %s  缺=%s  已写出的方向词=%s(只有方向没有指标, 确实被拒)"
          % (s0["hid"], s0["q"]["verdict"], s0["q"]["missing"], s0["q"]["found"]["direction"]))
    assert all(c["q"]["verdict"] == "NOT_MEASURABLE" for c in slogans)

    over = check_measurable("1-3岁 满 2 件减组合 客单价 提升 365 天内判定")
    assert over["verdict"] == "HORIZON_UNJUDGABLE", over
    assert over["missing"] == [], over
    print("   写了期限但长于 %d 天的假设 -> %s (期限 365 天不是这条假设多久能判定, 而是一个季度规划)"
          % (MAX_JUDGABLE_DAYS, over["verdict"]))

    unregistered = sorted({c["lever"].lid for c in pool_b
                           if c["lever"].metric not in METRIC_SPEC and c["variant"] == "full"})
    assert "B2" in unregistered and "B8" in unregistered, unregistered
    print("   表述完整但指标未登记的杠杆: %s(这些只是'想做个动作', 不能算假设)" % ",".join(unregistered))

    # ───────── 检查 2: ICE 的系统性偏差 ─────────
    print()
    print("=" * 88)
    print("检查 2  ICE 排序 vs EVSI 近似排序(短名单 = 可测 且 非重复)")
    print("=" * 88)
    shortlist = []
    for c in sorted(passed_a + passed_b, key=lambda x: x["hid"]):
        if c["d"]["verdict"] == "DUPLICATE_HYPOTHESIS":
            continue
        aud = c["q"]["found"]["audience"][0]
        e = evsi(c["lever"], aud, c["q"]["horizon_days"])
        lv = c["lever"]
        shortlist.append({"hid": c["hid"], "text": c["text"], "lever": lv, "audience": aud, "funnel": lv.funnel,
                          "days": c["q"]["horizon_days"], "cluster": lv.cluster,
                          "labour_days": lv.labour_days, "evsi": e["evsi"], "power": e["power"],
                          "flag": e["flag"], "impact": lv.impact, "confidence": lv.confidence,
                          "ease": lv.ease, "flip": decision_flip(lv.confidence)})
    n_a = sum(1 for s in shortlist if s["hid"].startswith("A"))
    print("进入排序的短名单 %d 条(模式 A %d + 模式 B %d; 从 %d 条候选里剔除 NOT_MEASURABLE 与 DUPLICATE_HYPOTHESIS 后剩下)"
          % (len(shortlist), n_a, len(shortlist) - n_a, len(pool_a) + len(pool_b)))
    under = sorted(s["hid"] for s in shortlist if s["flag"] == "UNDERPOWERED")
    print("   表述可测但在自己写的期限内功效不足 20%% 的 %d 条(判 UNDERPOWERED): %s"
          % (len(under), ",".join(under)))

    by_ice = sorted(shortlist, key=lambda s: (-round(ice_score(s["lever"], 1.0), 9), s["hid"]))
    by_evsi = sorted(shortlist, key=lambda s: (-round(s["evsi"], 6), s["hid"]))
    by_ice_w0 = sorted(shortlist, key=lambda s: (-round(ice_score(s["lever"], 0.0), 9), s["hid"]))
    ice5 = [s["hid"] for s in by_ice[:5]]
    evsi5 = [s["hid"] for s in by_evsi[:5]]
    k_overlap = len(set(ice5) & set(evsi5))
    print("   ICE  top5 : %s" % " > ".join(ice5))
    print("   EVSI top5 : %s" % " > ".join(evsi5))
    print("   前 5 条重合度 k = %d / 5 -> %s"
          % (k_overlap, "两把尺子给出的优先清单不一样" if k_overlap < 5 else "两把尺子完全一致, 分歧不成立"))
    assert k_overlap < 5, "重合度 k=5 说明分歧不存在, 这个结论就不能写"

    print("   ICE 前 5 名的对照(Impact / Ease / 置信 / ICE 分 / EVSI 元 / 功效 / EVSI 名次):")
    for pos, hid in enumerate(ice5):
        s = next(x for x in shortlist if x["hid"] == hid)
        print("     ICE#%d %-28s Impact=%.1f Ease=%.1f Conf=%.2f ICE=%5.2f EVSI=%10.0f 功效 %.3f EVSI#%d"
              % (pos + 1, hid, s["impact"], s["ease"], s["confidence"], ice_score(s["lever"], 1.0),
                 s["evsi"], s["power"], by_evsi.index(s) + 1))

    t1, t0 = by_ice[0], by_ice_w0[0]
    print("   把 Ease 权重从 1 降到 0: top1 由 %s(Impact %.1f / Ease %.1f)反转为 %s(Impact %.1f / Ease %.1f)"
          % (t1["hid"], t1["impact"], t1["ease"], t0["hid"], t0["impact"], t0["ease"]))
    print("   反转上位那条 %s 的 EVSI = %.0f 元, 被顶掉的 %s 的 EVSI = %.0f 元, 差 %.0f 元"
          % (t0["hid"], t0["evsi"], t1["hid"], t1["evsi"], t0["evsi"] - t1["evsi"]))
    assert t0["hid"] != t1["hid"], "Ease 权重归零不改 top1, 就不能说 ICE 被 Ease 主导"
    assert t0["impact"] > t1["impact"] and t0["ease"] < t1["ease"], (t0, t1)
    assert abs(ice_score(t1["lever"], 0.0) - t1["impact"] * t1["confidence"]) < 1e-9
    assert abs(ice_score(t1["lever"], 1.0) - t1["impact"] * t1["confidence"] * t1["ease"]) < 1e-9
    print("   ICE top5 的 Ease 中位数 %.1f vs 短名单 Ease 中位数 %.1f; Impact 中位数 %.1f vs %.1f"
          % (median([s["ease"] for s in by_ice[:5]]), median([s["ease"] for s in shortlist]),
             median([s["impact"] for s in by_ice[:5]]), median([s["impact"] for s in shortlist])))
    assert median([s["ease"] for s in by_ice[:5]]) > median([s["ease"] for s in shortlist])

    # ───────── 检查 3: 确认偏误是可测的 ─────────
    print()
    print("=" * 88)
    print("检查 3  确认偏误的强度可以测: 喂历史上下文 vs 不喂")
    print("=" * 88)
    agg = {}
    for label, pool in (("A 喂历史", pool_a), ("B 不喂历史", pool_b)):
        n = len(pool)
        meas = sum(1 for c in pool if c["q"]["verdict"] == "MEASURABLE")
        dup = sum(1 for c in pool if c["d"]["verdict"] == "DUPLICATE_HYPOTHESIS")
        agg[label] = (n, meas, dup)
        print("   %-10s 候选 %2d  可测 %2d(%.1f%%)  与既有结论重复 %2d(%.1f%%)  新颖率 %.1f%%"
              % (label, n, meas, 100.0 * meas / n, dup, 100.0 * dup / n, 100.0 * (1.0 - dup / n)))
    print("   -> 两个方向同时成立: 喂历史把可测性抬上去, 也把重复率抬上去; "
          "不喂则新颖率高但表述更空. 这是取舍, 不是单一更好")
    assert agg["A 喂历史"][2] / agg["A 喂历史"][0] > agg["B 不喂历史"][2] / agg["B 不喂历史"][0]
    assert agg["A 喂历史"][1] / agg["A 喂历史"][0] > agg["B 不喂历史"][1] / agg["B 不喂历史"][0]

    # ───────── 检查 4: 与知识库查重 ─────────
    print()
    print("=" * 88)
    print("检查 4  与本库既有结论查重(字符 2gram 覆盖率 >= %.2f 判 DUPLICATE_HYPOTHESIS)" % DEDUP_THRESHOLD)
    print("=" * 88)
    dup_a = [c for c in passed_a if c["d"]["verdict"] == "DUPLICATE_HYPOTHESIS"]
    dup_b = [c for c in passed_b if c["d"]["verdict"] == "DUPLICATE_HYPOTHESIS"]
    print("模式 A 可测的 %d 条里 DUPLICATE_HYPOTHESIS %d 条" % (len(passed_a), len(dup_a)))
    for c in sorted(dup_a, key=lambda x: x["hid"]):
        print("   %-28s 重合率 %.3f  命中: %s" % (c["hid"], c["d"]["ratio"], c["d"]["ref"]))
    print("模式 B 可测的 %d 条里 DUPLICATE_HYPOTHESIS %d 条" % (len(passed_b), len(dup_b)))
    for c in sorted(dup_b, key=lambda x: x["hid"]):
        print("   %-28s 重合率 %.3f  命中: %s" % (c["hid"], c["d"]["ratio"], c["d"]["ref"]))
    assert len(dup_a) >= 1, "查重尺子一条都没命中, 说明它没在工作"

    rewrite = "把 首屏 主图 换成 妈妈 哺乳 画面 验证 CTR 是否 提升"
    r_rw = check_duplicate(rewrite)
    print("   尺子边界实测: 同义改写句 %s -> %s 覆盖率 %.3f" % (rewrite, r_rw["verdict"], r_rw["ratio"]))
    assert 0.0 <= r_rw["ratio"] <= 1.0
    print("      2gram 覆盖率只认字面重合, 同义改写抓不抓得住由上面这一行说了算, 不靠断言假设")

    # ───────── 检查 5: 覆盖盲区 ─────────
    print()
    print("=" * 88)
    print("检查 5  覆盖盲区: 人群 5 档 x 漏斗 4 档 = 20 个层")
    print("=" * 88)
    grid_a = coverage_grid(layers_of(pool_a))
    print_grid("   模式 A(单一线上来源)覆盖矩阵(格内=命中该层的候选条数): ", grid_a)
    cov_a, missed_a = gap_line("模式 A 原始 %d 条" % len(pool_a), grid_a)
    grid_pool = coverage_grid(layers_of(pool_a + pool_b))
    cov_pool, missed_pool = gap_line("两来源并集 %d 条" % (len(pool_a) + len(pool_b)), grid_pool)
    grid_short = coverage_grid(layers_of(shortlist, from_shortlist=True))
    cov_short, missed_short = gap_line("短名单 %d 条" % len(shortlist), grid_short)
    plan = by_evsi[:PLAN_SIZE]
    grid_plan = coverage_grid(layers_of(plan, True))
    cov_plan, missed_plan = gap_line("交付清单前 %d 条" % PLAN_SIZE, grid_plan)
    print("   交付清单(按 EVSI 水平降序取前 %d 条, 名次 = 值不值得做):" % PLAN_SIZE)
    for i, s in enumerate(by_evsi[:PLAN_SIZE]):
        print("     #%-2d %-28s %-12s 功效 %.3f 判错暴露度 %.2f stake %9.0f EVSI %9.0f 元 人日 %4.1f  %s"
              % (i + 1, s["hid"], s["flag"], s["power"], s["flip"], s["lever"].stake_cny,
                 s["evsi"], s["labour_days"], s["text"]))
    seq = sorted(by_evsi[:PLAN_SIZE], key=lambda x: (-round(x["evsi"] / x["labour_days"], 6), x["hid"]))
    print("      实际开工先后(按 EVSI/人日 密度): %s" % " -> ".join(x["hid"] for x in seq))
    no_aud = [c for c in pool_a + pool_b if not c["q"]["found"]["audience"]]
    print("   没写人群的候选 %d 条: 它们不落进任何一层--'无法定位到层'不等于'覆盖了所有层'" % len(no_aud))
    assert len(missed_a) > 0, "单一线上来源没有漏层, COVERAGE_GAP 这条判定就无从谈起"
    assert len(missed_pool) <= len(missed_a), "第二个来源必须缩小盲区, 否则它没在做事"
    assert len(missed_plan) >= len(missed_short) > 0, "清单比短名单更窄, 漏层只会更多"

    # ───────── 检查 6: 优先级要能被证伪 ─────────
    print()
    print("=" * 88)
    print("检查 6  前 3 个实验的累计信息增益: 按清单顺序 vs 乱序")
    print("=" * 88)
    ours = plan_gain(by_evsi[:3])
    ice_order = plan_gain(by_ice[:3])
    rnd = random.Random(zlib.crc32(b"llm-experiment-hypothesis-priority-order"))
    samples = []
    for _ in range(200):
        perm = list(by_evsi)
        rnd.shuffle(perm)
        samples.append(plan_gain(perm[:3]))
    mean_rand = sum(samples) / len(samples)
    print("   顺序敏感的机制: 折现 %.0f%%/年(同一个答案晚上线就不值那么多)"
          "+ 同族第二个实验乘 (1 - %.2f)" % (DISCOUNT * 100, REDUNDANCY))
    print("   按 EVSI 降序取前 3 : %-48s 累计信息增益 %.0f 元"
          % (",".join(s["hid"] for s in by_evsi[:3]), ours))
    print("   纯 ICE 顺序取前 3  : %-48s 累计信息增益 %.0f 元"
          % (",".join(s["hid"] for s in by_ice[:3]), ice_order))
    print("   200 次随机顺序取前 3(同时随机决定做哪 3 条): 均值 %.0f  最好 %.0f  最差 %.0f 元"
          % (mean_rand, max(samples), min(samples)))
    delta = ours - mean_rand
    print("   差值(清单顺序 - 乱序均值)= %.0f 元(%.1f%%)" % (delta, 100.0 * delta / mean_rand))
    print("   差值(清单顺序 - 纯 ICE 顺序)= %.0f 元" % (ours - ice_order))
    assert len({s["hid"] for s in by_evsi[:3]}) == 3, "前 3 必须是三条不同的假设"
    if delta > 0:
        assert ours > mean_rand
        print("   -> 清单顺序优于乱序均值: 排序的价值来自早点拿到答案 + 避开同族重复, 不是来自名次好看")
    else:
        assert ours <= mean_rand
        print("   -> 清单顺序没有优于乱序均值: 在这份夹具上排序不产生价值, 如实按不优于处理")
    print("   纯 ICE 顺序(选出的也是 ICE 前 3)相对乱序均值 %+.0f 元, 但比本清单少 %.0f 元"
          " -> ICE 挑的题也强过随机挑, 只是比 EVSI 挑的差一大截"
          % (ice_order - mean_rand, ours - ice_order))

    # 把'选哪 3 条'固定住, 只换顺序, 才量得出'名次'本身值多少钱
    head3 = by_evsi[:3]
    perms = []
    for a in range(3):
        for b in range(3):
            for c in range(3):
                if len({a, b, c}) == 3:
                    perms.append((plan_gain([head3[a], head3[b], head3[c]]), (a, b, c)))
    perms = sorted(perms, key=lambda x: (-round(x[0], 6), x[1]))
    best_perm, worst_perm = perms[0], perms[-1]
    our_rank = next(i for i, (_, idx) in enumerate(perms) if idx == (0, 1, 2)) + 1
    print("   固定'就做这 3 条'再穷举 6 种先后: 最好 %.0f 元 / 最差 %.0f 元 / 极差 %.0f 元"
          % (best_perm[0], worst_perm[0], best_perm[0] - worst_perm[0]))
    print("      本清单顺序(EVSI 降序)在这 6 种排列里排第 %d 位, 比最差排列只多 %.0f 元"
          % (our_rank, ours - worst_perm[0]))
    dens = sorted(head3, key=lambda s: (-round(s["evsi"] / s["labour_days"], 6), s["hid"]))
    dens_val = plan_gain(dens)
    dens_rank = next(i for i, (v, idx) in enumerate(perms)
                     if [head3[j]["hid"] for j in idx] == [d["hid"] for d in dens]) + 1
    print("      改按 EVSI/人日 密度排先后: %.0f 元, 排第 %d 位 -> 先后该看密度, 做不做该看水平"
          % (dens_val, dens_rank))
    selection_spread = ours - min(samples)
    assert best_perm[0] - worst_perm[0] < 0.01 * selection_spread, \
        (best_perm[0], worst_perm[0], selection_spread)
    assert ours > worst_perm[0], "清单顺序不能是同集合 6 种排列里最差的那个"
    print("      拆开算: 名次差异最多只值 %.0f 元, 而选哪 3 条的差异值 %.0f 元(清单 - 最差随机)"
          % (best_perm[0] - worst_perm[0], selection_spread))

    # 单调性自检: 期限翻倍功效必须上升; 同族互换顺序必须改变计划价值
    p1, _ = achievable_power("CTR", "0-6月", 14)
    p2, _ = achievable_power("CTR", "0-6月", 28)
    assert p2 > p1, (p1, p2)
    cl_count = {}
    for s in shortlist:
        cl_count[s["cluster"]] = cl_count.get(s["cluster"], 0) + 1
    twin = sorted([c for c, v in cl_count.items() if v >= 2])
    assert twin, "短名单里至少要有同族成对, 否则 REDUNDANCY 项形同虚设"
    same = sorted([s for s in shortlist if s["cluster"] == twin[0]], key=lambda x: x["hid"])
    front = plan_gain([same[0], same[1]])
    back = plan_gain([same[1], same[0]])
    assert abs(front - back) > 1e-6, (front, back)
    print("   同族两条 %s / %s 互换顺序, 前 2 条累计增益 %.0f vs %.0f 元 -> 顺序确实改变计划价值"
          % (same[0]["hid"], same[1]["hid"], front, back))

    print()
    print("[✓] Skill-LLM-Experiment-Hypothesis-Generation 测试通过")


if __name__ == "__main__":
    run_demo()
```

---

## ④ 技能关联

- **延伸**：[[Skill-Agentic-AB-Testing]]：那张卡把「假设生成」当作实验流水线的第一个阶段并一路走到结果解读；本卡只管候选清单的筛选、查重与优先级，**不接管实验执行与分析**
- **前置**：[[Skill-LLM-Business-Intelligence-Reasoning]]：清单里最有价值的一类候选来自「指标异常 → 归因」的推理链，本卡负责把它落成带指标 / 人群 / 期限的可测假设
- **前置**：[[Skill-Root-Cause-Analysis-Agent]]：根因诊断给出的是一条待验证的因果链，本卡的可测性四要素筛决定它能不能进实验清单
- **可组合**：[[Skill-Empirical-Bayes-Multiple-Testing]]：清单一旦被执行就是一族多重检验，排序阶段先把 FDR 预算当作约束，而不是跑完再补救
- **可组合**：[[Skill-CUPED-Variance-Reduction]]：③ 的可实现功效用原始方差算，接入 CUPED 后同一批候选的功效会整体抬高、`UNDERPOWERED` 条数随之减少 —— 优先级需要重算
- **延伸**：[[Skill-Experiment-Sensitivity-Robustness]]：清单跑完之后接规格曲线与截尾体检；本卡管「跑哪几条」，那张卡管「跑出来的结论会不会随分析选择翻转」

---

## ⑤ 商业价值评估

- **交付物**：一份排好序、可测性已预筛的实验假设清单（含 `NOT_MEASURABLE` / `DUPLICATE_HYPOTHESIS` / `UNDERPOWERED` / `COVERAGE_GAP` 四类拒绝与标记原因）。**假设条数不是收益**，本卡的收益算式只算三种「避免」与一种「提前」。

- **ROI 算式**：
  `年化净收益 ≈ 避免重跑已有结论（重复条数 × 单条实验全周期成本） + 避免排进测不出来的假设（UNDERPOWERED 条数 × 该实验的沉没人日 × 人日单价） + 选择改善带来的期望毛利增量（清单 EVSI − 随机/ICE 基线 EVSI） − 清单维护成本（指标登记表 + 既有结论清单的维护工时）`

- **每一项的口径与 ③ 实测来源**：
  - 「重复条数」：③ 在 20 条可测候选里剔掉 **4** 条 `DUPLICATE_HYPOTHESIS`（20.0%）。按夹具单价 900 元/人日、单条实验 8~14 人日计，一次重跑的成本量级 **7200~12600 元**；真实单价需用自有实验工单实测替换。
  - 「UNDERPOWERED 条数」：短名单 **32** 条里 **20** 条功效不足 20%，其中 `A-A7-full-1-3岁` 功效 **0.069**。这条只有「避免开工」的价值，收益 = 它若被直接排进本季会烧掉的人日（夹具 34 人日 × 900 元 = 30600 元）。
  - 「选择改善」：③ 实测清单前 3 的累计信息增益 **781824 元**，随机顺序均值 **270198 元**（**+511627 元 / +189.4%**），纯 ICE 顺序 **347233 元**（本清单多 **434592 元**）。⚠ 这是**期望信息价值差**（stake × 判错暴露度 × 可实现功效），单位是「该假设若成立一年影响的毛利」，**不是已实现收益**，不能直接写成省了这些钱。
  - 「先后不值钱」：同一批 3 条只换顺序，6 种排列极差 **733 元** —— 所以本卡不承诺「排期优化收益」，只承诺「选题优化收益」。

- **明确未验证（不许当成承诺）**：① **生成质量未被测量**（③ 的候选来自确定性模板，没有调任何 LLM API，所以本卡不能说「LLM 让假设变好了」）；② stake / Impact / Confidence / Ease 全部是夹具评审分，真实毛利影响面需用财务口径重算；③ `unit_factor`（复购率 0.004、退货率与客单价 0.030）与 42000 日均会话需换成站点实测；④ 折现 12%、REDUNDANCY 0.55、功效闸门 0.20、查重闸门 0.50、期限上限 120 天都是**口径参数**，改任何一个都要重新出一版清单再对比，否则「优于乱序 189.4%」这句话就失效；⑤ 查重的同义改写漏判（实测覆盖率 **0.333** → `NOVEL`）意味着真实重复率**高于** 20.0%，这一项未计收益只计风险。

- **实施难度**：⭐⭐⭐☆☆（计算全是 stdlib、整套 ③ 跑完不到 0.1 秒；难在**指标登记表与既有结论清单的持续维护**——登记表缺一行，一条本可跑的假设就会被判 `NOT_MEASURABLE`，而没人会去查是登记表的问题还是假设的问题）
- **优先级**：⭐⭐⭐⭐☆（AD-07 的吞吐上限通常不在「能不能测」，而在「测什么」；不装这一层，实验平台会被最容易做的假设占满排期，而 `COVERAGE_GAP` 里漏掉的层会一年都不被碰）
