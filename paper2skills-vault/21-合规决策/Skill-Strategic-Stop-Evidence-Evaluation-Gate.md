---
title: Strategic Stop Evidence Evaluation Gate — 战略停止证据评估门
doc_type: knowledge
module: 21-合规决策
topic: strategic-stop-evidence-evaluation-gate
status: stable
created: 2026-12-17
updated: 2026-12-17
owner: self
source: arxiv:2612.06327
expert_seats:
  - MGT-001
roadmap_phase: phase4
evidence_status: method_only_pending_fixture
---

# Skill Card: Strategic Stop Evidence Evaluation Gate — 战略停止证据评估门

> **论文**：How Large Language Models Can Autonomously Perform Decision Analysis: Where the Boundary Lies, on a Classical Influence Diagram（**arXiv:2612.06327v1**, cs.AI, 2026-10-22；Ireddi / Devavarapu / Shachter，Amazon India + Barclays India + Stanford MS&E；20 页 8 图，7 模型 224 有效运行，29 题 ground-truth 套件）| **桥梁**：21-合规决策 ↔ 06-增长模型 ↔ 23-运营财务 | **席位**：`MGT-001`（D-60 SKILL-MGT-001-03 补证件，方法半件）
> **反直觉来源**：停不停得下来，不取决于算术对不对，取决于规格能不能被外部反证：写程序作答 92/112 全对（直接作答 44/112，§5.5），但一轮修复把 GPT-4o 均值从 10.2 抬到 23.0/29，却 0/35 份生成转为完美（§5.6 表 5 / §6.2）——跑通且数字好看的程序，仍可以把已付成本算进停止比较。
> **业务桥**：母婴出海的止损会议天天在拿"模具已付、检测在途、Q3 目标已对外承诺"当继续投入的理由；本卡把"再买一期证据"变成可复算门，并把已付/在途义务从停止准则里切出去。

## ① 算法原理

### 核心思想

再买一期证据值多少只能算：Oil Wildcatter 测试值 $7,200（EVSI）对 $7,000 成本，barely optimal 只差 $200，直觉判不出（§3.1）。停止侧对偶：已知 B 后 A 的千里眼价值恰好 $0，B 未知时 $22,000（§3.2）——EVSI=0 即硬停，不看成本。判据是下一期证据的期望价值严格大于其成本加**继续才发生**的义务。

### 数学直觉

停止准则只读前瞻现金流：影响图 Test? → Net Profit 弧即"无论后续怎么决定都已付出"（§3.1）。越线可测：主张已付测试费应计入继续/停止比较，DeepSeek 21/32、GPT-4o 14/32（§6.2）；8 份错值程序 4 份恰为正解减第二次 $7,000（双扣签名，§5.5）。程序化只解决算得对，不解决口径对：写程序作答 92/112 对、直接作答 44/112（§5.5），而一轮修复把 GPT-4o 均值从 10.2 抬到 23.0/29 却 0/35 份生成转为完美（§5.6 表 5）——所以判据要写成能被外部反证的门，不靠模型自评。

### 关键假设与迁移

签署件须独立于提案方：EVSI 不得为负；两独立路线之差恰等于一次测试成本即判双扣；已付额加倍后判定与净值逐分不变（§6.3）。口径必须版本化——单一 schema 缺陷修好后才有未测试值 $55,000、筛诊 0/8→6/6（§5.1），否则偏差归错对象。五元证据链缺一律 hold 不签：目标基线版本、两期实绩偏差归因、各方案资源与在途义务、停止准则与有权签署、对外承诺清单。

### 证据边界

本卡只交付**方法半件**（门与检查的可计算形态）。D-60 §3 原始治理证据与 Sage fixture 前置**未解除**：本卡不表示 `MGT-001` 席位已胜任，也不闭合 SKILL-MGT-001-03 的 P0 缺口，不得以卡片数量占位。

## ② 母婴出海应用案例

### 场景1：喂养电器新品线续投复核

- **业务问题**：调奶器线连续两季未达目标，续投理由里混着已付模具款与在途推广框架承诺，委员会每次都被"钱已经花了"推着走。
- **预期产出**：分栏台账（paid / committed / contingent）+ 前瞻 EVSI 门输出 continue / stop / hard_stop / hold 四态，缺件一律 hold，附差值等于一次检测费的路线对。
- **三轨验证**：成本是已付模具与在途框架款不进比较、只进现金影响表；合规上停止准则带有权签署位；风险是两期实绩口径版本不一致会让偏差归因归错对象。

### 场景2：儿童安全认证整改复测门

- **业务问题**：CPC / EN 14350 首轮不合格，实验室主张"再测一轮就能过"，上一轮样品费与已签的检测年框摆在同一张桌上。
- **预期产出**：下一轮复测的期望价值对比其报价加继续才发生的加急费；轮次若不改判定（EVSI=0）直接 hard_stop，不进成本谈判。
- **三轨验证**：成本是年框沉没部分剔除；合规上是复测结论与对外下架承诺清单同屏；风险是把 PPV 当灵敏度填会违反给定边际（§5.7 实测 GPT-4o 0/8，§6.3 把边际一致性列为独立检查项）。

## ③ 代码模板

```python
# 数值口径：arXiv:2612.06327 附录 B Oil Wildcatter ground truth（先验/似然/收益）
# 概率用整数位（先验十分位 × 似然十分位 = 联合百分位），全程整除，避免浮点漂移
PRIOR = {"Dry": 5, "Wet": 3, "Soaking": 2}                 # 0.5 / 0.3 / 0.2
LIK = {"Dry": {"No": 6, "Open": 3, "Closed": 1},           # P(报告|状态) 十分位
       "Wet": {"No": 3, "Open": 4, "Closed": 3},
       "Soaking": {"No": 1, "Open": 3, "Closed": 6}}
REV = {"Dry": 0, "Wet": 150_000, "Soaking": 400_000}
DRILL, TEST = 70_000, 7_000
FLAT = {s: {"No": 4, "Open": 3, "Closed": 3} for s in PRIOR}   # 无信息证据：后验=先验
CHAIN = ("baseline_version", "deviation_attribution", "option_ledger",
         "stop_criterion_signatory", "external_commitments")


def forward_now():
    """不买证据一侧的前瞻值（不含任何已付义务）。"""
    return max(0, sum(PRIOR[s] * REV[s] for s in PRIOR) - DRILL * 10) // 10


def forward_with(lik):
    gross = 0
    for r in ("No", "Open", "Closed"):
        j = {s: PRIOR[s] * lik[s][r] for s in PRIOR}
        gross += max(0, sum(j[s] * REV[s] for s in j) - DRILL * sum(j.values()))
    return gross // 100


def split_ledger(ledger):
    """台账分栏（§3.1 沉没弧）：paid/committed 不进决策比较，只有 contingent 加到继续一侧成本。"""
    contingent = sum(e["amt"] for e in ledger if e["state"] == "contingent")
    outside = sum(e["amt"] for e in ledger if e["state"] in ("paid", "committed"))
    return contingent, outside


def stop_gate(chain, ledger, test_cost=TEST, lik=LIK, route_b=None):
    missing = [k for k in CHAIN if not chain.get(k)]
    if missing:
        return "hold", {"missing": missing}                     # 五元证据链缺件即不签（fail-closed）
    evsi = forward_with(lik) - forward_now()
    contingent, outside = split_ledger(ledger)
    net = evsi - test_cost - contingent
    flags = []                                                  # §6.3 不变量 EVSI≥0 由 forward_with 的 max(0,·) 构造保证，故无负值分支
    if route_b is not None and abs((evsi - test_cost) - route_b) == test_cost:
        flags.append("double_deduction")                        # §5.5 双扣签名：差值恰为一次测试成本
    verdict = "hard_stop" if evsi == 0 else ("continue" if net > 0 else "stop")
    return verdict, {"evsi": evsi, "net": net, "excluded_from_decision": outside, "flags": flags}


FULL = dict.fromkeys(CHAIN, "v3")
LEDGER = [{"amt": 7_000, "state": "paid"}, {"amt": 12_000, "state": "committed"},
          {"amt": 500, "state": "contingent"}]
assert forward_now() == 55_000 and forward_with(LIK) == 62_200          # 55,000 = §5.1 表2 原文锚；62,200 = 55,000 + 7,200 系本卡推导，论文正文无此数
assert forward_with(LIK) - forward_now() == 7_200                       # §3.1 EVSI
assert forward_with(LIK) - forward_now() - TEST == 200                  # barely optimal：余量仅 200
a = stop_gate(FULL, LEDGER)                                             # 7200-7000-500 = -300
assert a[0] == "stop" and a[1]["excluded_from_decision"] == 19_000
assert stop_gate(FULL, LEDGER, test_cost=6_000)[0] == "continue"         # 分支方向实测：成本降 1000 翻正
assert stop_gate(FULL, LEDGER, lik=FLAT)[0] == "hard_stop"               # §3.2 对偶：EVSI=0 即硬停
assert stop_gate({**FULL, "external_commitments": ""}, LEDGER)[0] == "hold"
b = stop_gate(FULL, LEDGER + [{"amt": 7_000, "state": "paid"}])          # §6.3 沉没不变量
assert a[0] == b[0] and a[1]["net"] == b[1]["net"]
assert stop_gate(FULL, LEDGER, route_b=200 - TEST)[1]["flags"] == ["double_deduction"]
print(f"forward_now={forward_now()} forward_with={forward_with(LIK)} evsi=7200 margin=200")
print(f"branch: {a[0]} | cost-1000→{stop_gate(FULL, LEDGER, test_cost=6_000)[0]}"
      f" | 无信息证据→{stop_gate(FULL, LEDGER, lik=FLAT)[0]} | 缺件→hold")
print("[✓] 战略停止证据评估门测试通过")
```

复现记录：从卡内 ③ 代码块原文抽出 65 行存 `tmp/scratch/r34-from-card.py`，`python3 -I -W error` 三跑 stdout 逐字节一致（md5 `973c4f073200605989fc981409b52fa9`），退出码 0、stderr 0 字节，仅标准库。哈希口径更正：原记的 `PYTHONHASHSEED=1/7/42` 与复验用的 `-X hash_seed=1/7/42` 都钉不住盐——`-I` 隐含 `-E` 会屏蔽该环境变量，本机 CPython 3.12.13 也不识别 `-X hash_seed=`（`-X hashseed=` 同样不识别），未知 `-X` 键只静默落进 `sys._xoptions`，`hash("abc")` 仍逐进程变化，所以这三跑实际是随机盐下的独立进程。真定盐写法是去掉 `-I` 改用 `-S`（跳 site、保留环境变量）：`PYTHONHASHSEED=1/7/42 python3 -S -W error` 各跑一次，stdout 同为该 md5、与随机盐三跑逐字节一致，故结论是输出与哈希盐无关，不是三颗种子一致（③ 不调内建 `hash()`、不遍历 `set`，输出序来自字面量 dict 的插入序）。EVSI $7,200 与未测试前瞻值 $55,000 由附录 B 参数整数重算命中原文，62,200 是这两者的和（本卡推导，论文未直接给出该数）；`continue / stop / hard_stop / hold` 四态与"成本降 $1,000 即翻正""已付额加倍判定不变"均为实测断言，不是文档性描述。

## ④ 技能关联

- **前置/可组合**：[[Skill-Strategic-Stop-And-Reallocation-Gate]]：给出加码/暂停/退出的组合再配置框架，本卡补它缺的那件——停止准则能否被独立反证。
- **前置/可组合**：[[Skill-Strategic-Stop-Kill-Decision-Criteria]]：单点 kill 阈值判定，无台账分栏与签署件。
- **可组合**：[[Skill-TwoLedger-Agentic-Cost-Reconciliation]]：paid / committed / contingent 三栏台账的实现侧来源。
- **延伸**：[[Skill-Stage-Gate-RD-Evidence-Verification]]：研发阶段门的证据核验与本卡的反证检查同构。
- **对照**：[[Skill-Executive-Self-Dealing-Recusal-Screening]]：有权签署一侧的回避校验，缺一侧则门可被提出方案者自证。

## ⑤ 商业价值评估

- **ROI 预估（业务假设，非生产事实）**：母婴 SKU 一条喂养电器线的模具尾款加在途推广框架常在 ¥40–90 万量级，一次"已付所以继续"的误续投即可吞掉全年止损评审成本；本卡的收益不是省下一笔钱，而是让续投/停止在委员会上有一个不依赖提案方自述的复算件。按每季度复核 3 条线、每线节省 2 周决策拖延估算，价值主要是避免资金继续压在低 EVSI 证据上（假设值，未经生产数据校准）。
- **实施难度**：⭐⭐⭐⭐☆；算法本身 10 行门逻辑，成本全在台账三栏结构化、目标基线版本化、签署权分配与对外承诺清单接入——论文自陈 textbook 之外没有 ground-truth 套件可抓这类错（§6.2），业务侧要自建夹具。
- **优先级**：⭐⭐⭐⭐⭐；涉及资金再分配、质量放行与对外承诺的场景优先。
- **证据边界**：以上为方法半件的价值评估。D-60 §3 原始证据与 Sage fixture 前置未解除，本卡不构成 `MGT-001` 席位胜任证据，也不闭合 SKILL-MGT-001-03 的 P0 缺口；晋升条件是可复核的真实止损件（目标基线版本 + 两期实绩偏差归因 + 签署记录 + 承诺清单）入库并通过本地复现门禁。
