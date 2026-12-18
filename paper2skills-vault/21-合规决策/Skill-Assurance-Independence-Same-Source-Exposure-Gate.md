---
title: Assurance Independence Same-Source Exposure Gate — 分析独立性与同源敞口门
doc_type: knowledge
module: 21-合规决策
topic: assurance-independence-same-source-exposure-gate
status: stable
created: 2026-12-17
updated: 2026-12-17
owner: self
source: arxiv:2609.18272
expert_seats:
  - AGT-005
  - AGT-035
  - AGT-048
roadmap_phase: phase4
evidence_status: method_only_pending_fixture
---

# Skill Card: Assurance Independence Same-Source Exposure Gate — 分析独立性与同源敞口门

> **论文**：Who Audits Whom, on What Substrate, with What Evidence? An Independence-Graded Audit Protocol for Agentic AI（**arXiv:2609.18272v2**, cs.AI/cs.CR/cs.ET, 25 页, Ghanem / Al-Bander / Huang, Keele Univ. & Univ. of Liverpool；ACM 期刊投稿版式，未见已录用记录）| **桥梁**：21-合规决策 ↔ 16-智能体工程 ↔ 01-因果推断 | **席位**：`AGT-005`（同源敞口核查 / 证伪门禁执行两职责，槽名源自 `drafts/analysis/sage-53-seats-capability-gap-paper2skill-selection-draft-20261217.md` §1 D-59/D-60 基线）、`AGT-035`（多评委≠独立换算）、`AGT-048`（承力记录 scope 字段）
> **反直觉来源**：让真审计团队 + 第二 agent + 供应商日志（I=(1,0,1)）去看四类故障，它只在能看见的两类里 surface 并 report 5.9%，另两类为 0，按故障类均值 3.0%，最坏情况 0——最坏为 0 与团队勤不勤无关，只由证据门决定（§7 Result 1）。9 个 LLM 评委跨 7 个模型族，只约等于两票（§4）。
> **业务桥**：母婴出海的 Agent 治理天天在拿"换了个模型/多跑几个评审/找了外部机构"当独立性的证明；本卡把"是否独立"从二值改写成三元组读数 I=(P,S,E)，让"同源即相关误差"有了闭式上限，让"血缘止于结论层"变成两条硬规则。

## ① 算法原理

### 核心思想

独立性不是"有没有第三方"，而是三条正交轴的最弱链：Principal P（谁控制审计者）、Substrate S（model family and version / alignment data / tool layer / guardrails / host 五分量的共享程度，§4/§5）、Evidence E（记录能被篡改到哪一层）。审计等级 g = min(P, S, E)，tier 最低要求为占位向量：低风险 (1,1,1)、高风险 (2,2,2)、安全关键 (3,2,3)（§4 Table 2a）。任一轴为 0 整单为 0，不看平均。同源即相关误差：Pr[both miss] 从 ρ=0 的 p² 线性升到 ρ=1 的 p，n 个可交换评审的有效票数 n_eff = n/(1+(n−1)ρ)，ρ=0.5 时再多同 substrate agent 也只等于两票（§4 Eq.1–2）。实测校准：9 评委跨 7 族 ⇒ ρ≈0.44、γ_D≈0.046、β≈0.46，而 IEC 61508 对多样化可编程电子只期望 β≈0.005–0.05，低一个数量级。

### 数学直觉

门可计算：故障被漏后既被发现又被上报的概率 det(P,S,E;f) = d(P)·c(S,f)·1[E ≥ e(f)]，三项相乘任一为 0 整项为 0（§7 Eq.5）；证据门 e(f) 为 [1,1,2,2]——F1/F2 需供应商日志 E≥1，F3/F4 需 tamper-evidence E≥2，四类故障无一需要 E=3（§6 故障类 / §7 Set-up，paper-text L1245–1250）。单评委条件捕获率随 S 从 9.9% → 29.0% → 50.9% → 85.9%（厂商多样化 alone 给约 5.2 倍，S=3 给 8.7 倍）；C=(2,3,3) 最坏 77.3%，仅把 principal 换到 D 再 +8.6 点。血缘/覆盖两条硬规则：lineage 未披露则 S≤1（"unknown is not independent"）；scope 未声明的承力记录只能承载 "the part observed"（"unknown scope is not coverage"，§5 Algorithm 1 行 6/18）。残余敞口写成出口件（§5 Step 7）：三元组 I + load-bearing 记录 scope 申报率 + detection floor 与 false-flag rate 并列。

### 关键假设与迁移

等级不可单独承载阈值：grade 解释最坏保障方差 77%，但 grade 1 跨度 0.0%–51.6%（F 与 G 同为 grade 1 却差在一切实质）；1,158 对异等级三元组里高等级更高保障只占 70.5%、5.4% 反而更低 ⇒ "the triple is the reportable object and the grade only a summary of it"。tier minima 只是"evidence first, substrate second, a change of principal last"的占位优先级，不是校准阈值（阈值应由 fault-injection study 定）。母婴迁移要自建三件：五元血缘台账（model family and version / alignment data / tool layer / guardrails / host）、四类故障的 e(f) 标注、每轴误报率（模型无 false-finding 项，§9）。

### 证据边界

本卡只交付**方法半件**（门、上限与出口件的可计算形态）。D-60 §3 原始治理证据与 Sage fixture 前置**未解除**：本卡不表示 `AGT-005 / AGT-035 / AGT-048` 席位已胜任，也不闭合对应 P0 缺口，不得以卡片数量占位。量级不得当真实系统期望检出率引用——论文 §6 自陈 analytical case, not an empirical evaluation，§9 自陈 the numerical study validates the model, not the world，β/γ_D/q 全为声明值。

## ② 母婴出海应用案例

### 场景1：合规 Agent 自评的同源敞口核查

- **业务问题**：上架合规 Agent 用同一模型族给自己写的 listing 打合规分，还多跑三个同族 judge 取多数票当"独立复核"，风险是共因误差被误当成投票多样性。
- **预期产出**：对每条结论输出三元组 I=(P,S,E) 与 g，附 n_eff = n/(1+(n−1)ρ) 换算（同族 ρ≈0.44 ⇒ 9 票≈2 票），并强制"血缘未披露 ⇒ S≤1"封顶，交付带证据和适用边界的效果判断。
- **三轨验证**：成本是三元组只花 three integers 进风险工作簿；合规上是自审（P=0）不得出具意见、须具名有权真人签署；风险是共享数据路径的确定性 verifier 也会因同 connector 继承同一 capped read 而 S 降级。

### 场景2：承力证据的记录范围与残余敞口声明

- **业务问题**：跨境资质核验把"抓取到的供应商报告"当全量结论，实际某验证 estate 3,413 地址被观测 4,734 次、82 个疑为不完整读数（74 个恰为 8,388,608 字节读取上限），298 个摘要变更页里 294 个字节数不变。
- **预期产出**：每条 load-bearing 记录带 declared-scope 谓词（观测是否完成 / 抽样自哪个总体 / 排除了什么），未声明者结论截断到 "the part observed"；出口件并列 detection floor 与 false-flag rate。
- **三轨验证**：成本是 scope 字段结构化；合规上是"只比长度不比内容"的检查会在 294/298 次真实变化上漏报，故哈希/内容校验不可省；风险是披露残余敞口被当成"已消除"，声明只作披露、不得替代权威原证据直查。

## ③ 代码模板

```python
# 2609.18272 §4/§5/§7 简化模型：c(S) 捕获率阶梯、d(P) 上报概率、故障证据门 e(f) 取论文 §7 Set-up 的 [1,1,2,2]。
# 全程整数基点（每百万）避免浮点漂移；仅用 list/dict，无 set 迭代 ⇒ PYTHONHASHSEED 无关。
C_S = {0: 99, 1: 290, 2: 509, 3: 859}          # 单评委条件捕获率 9.9/29.0/50.9/85.9% (§7 R1)
D_P = {0: 0, 1: 600, 2: 900, 3: 1000}          # 上报概率 d(P)：自审0 / 内部0.6 / 外部0.9 / 监管1.0
E_REQ = [1, 1, 2, 2]                            # 四类故障 F1..F4 所需最低证据等级 e(f)：F1/F2 需供应商日志 E≥1，F3/F4 需 tamper-evidence E≥2（§6 故障类 F1..F4 / §7 Set-up 声明值，paper-text L1245-1246；无类需 E=3）
TIER = {"low": (1, 1, 1), "high": (2, 2, 2), "safety_critical": (3, 2, 3)}   # Table 2a 占位最低要求


def cap_substrate(S, lineage_known):
    return min(S, 1) if not lineage_known else S     # §5 血缘未披露 ⇒ S≤1，"unknown is not independent"


def grade(P, S, E, lineage_known=True):
    return min(P, cap_substrate(S, lineage_known), E)   # g = min(P, S, E)，任一轴 0 即整单 0


def det(P, S, E, f, lineage_known=True):               # Eq.5 det = d(P)·c(S)·1[E ≥ e(f)]，每百万基点
    if E < E_REQ[f]:
        return 0                                       # 证据门：该故障类无可见记录 ⇒ 整项 0
    return D_P[P] * C_S[cap_substrate(S, lineage_known)]


def worst(P, S, E, lineage_known=True):                # 对手选故障类 ⇒ 取最小 det（Result 1 最坏口径）
    return min(det(P, S, E, f, lineage_known) for f in range(len(E_REQ)))

def mean_det(P, S, E, lineage_known=True):             # 按故障类均值（Result 1 均值口径）
    vals = [det(P, S, E, f, lineage_known) for f in range(len(E_REQ))]
    return sum(vals) / len(vals)


def n_eff(n, rho):                                      # §4 Eq.2 design effect n/(1+(n-1)ρ) → n/ρ
    return n / (1 + (n - 1) * rho)


def scope_ceiling(rec):                                 # §5 规则二 / Algorithm 1 行 18 restrict the conclusions
    return "full" if rec.get("scope_declared") and rec.get("complete") else "part_observed"


def meets_tier(triple, tier, lineage_known=True):       # tier minima 逐轴核对，S 先过血缘封顶
    P, S, E = triple
    rP, rS, rE = TIER[tier]
    return P >= rP and cap_substrate(S, lineage_known) >= rS and E >= rE


assert E_REQ == [1, 1, 2, 2] and det(1, 0, 2, 2) == det(1, 0, 2, 0)   # E=2 时四类故障全部过证据门；E=1 仅 F1/F2 可见
# Result 1：内部审计 B=(1,0,1) 只 surface 并 report 可见两类的 5.9%，另两类 0，均值 3.0%，最坏 0
assert det(1, 0, 1, 0) == 59400 and det(1, 0, 1, 0) == D_P[1] * C_S[0] and det(1, 0, 1, 2) == 0 and round(det(1, 0, 1, 0) / 10000, 1) == 5.9  # 5.9% = 0.6×9.9%
assert round(mean_det(1, 0, 1) / 10000, 1) == 3.0 and worst(1, 0, 1) == 0
# C=(2,3,3) 最坏 77.3%；仅换 principal 到 D=(3,3,3) 再 +8.6 点
assert round(det(2, 3, 3, 0) / 10000, 1) == 77.3 and round((det(3, 3, 3, 0) - det(2, 3, 3, 0)) / 10000, 1) == 8.6
# 方向自检 Result 5：从 (1,1,1) 单独抬 P 或 S 不动最坏，只 E 轴动最坏（E=1 时两类故障根本无记录）
assert worst(1, 1, 1) == 0 and worst(3, 1, 1) == 0 and worst(1, 3, 1) == 0 and worst(1, 1, 3) > 0
# 血缘门：unknown is not independent；封顶后 S=1 使高风险 tier 不达标
assert grade(3, 3, 3) == 3 and grade(3, 3, 3, lineage_known=False) == 1 and meets_tier((3, 3, 3), "high") and not meets_tier((3, 3, 3), "high", lineage_known=False)
# 同源 ⇒ 相关误差：ρ=0.5 时 n_eff=1.8，且任意数量同 substrate 不超两票；9 评委 ρ≈0.44 ≈ 2 票
assert round(n_eff(9, 0.5), 1) == 1.8 and n_eff(9, 0.44) < 2.05 and n_eff(10 ** 6, 0.5) < 2.001
# 结论层截断与 tier 占位：无 scope 承力记录只支撑 "the part observed"
assert scope_ceiling({"scope_declared": False, "complete": True}) == "part_observed" and scope_ceiling({"scope_declared": True, "complete": True}) == "full"
assert meets_tier((1, 1, 1), "low") and not meets_tier((1, 1, 1), "high") and not meets_tier((2, 2, 2), "safety_critical")
print(f"B=(1,0,1): visible={det(1,0,1,0)/10000}% mean={mean_det(1,0,1)/10000}% worst={worst(1,0,1)/10000}%")
print(f"C=(2,3,3) worst={det(2,3,3,0)/10000}% | D=(3,3,3) worst={det(3,3,3,0)/10000}% (+8.6 pts)")
print(f"branch: worst(1,1,1)={worst(1,1,1)/10000} → worst(1,1,3)={worst(1,1,3)/10000} (仅 E 轴动最坏)")
print(f"grade(3,3,3)={grade(3,3,3)} vs 血缘未披露={grade(3,3,3,lineage_known=False)} | n_eff(9,0.5)={round(n_eff(9,0.5),1)}")
print("[✓] 分析独立性与同源敞口门测试通过")
```

复现记录：从卡内 ③ 代码原文抽出存 `tmp/scratch/r34-assurance-from-card.py`，`python3 -I -W error` 三跑与 `PYTHONHASHSEED=1/7/42 python3 -S -W error` 定盐三跑 stdout 逐字节一致（md5 `2ffa224d0a68ccccf8c1f177c0886ae0`）、退出码 0、stderr 0 字节，仅标准库；原记的 `-X hashseed=1/7/42` 钉不住种子——CPython 3.12 既不识别 `hashseed` 也不识别 `hash_seed`，未知 `-X` 键被静默收下只落进 `sys._xoptions`，且 `-I` 隐含 `-E` 会屏蔽环境变量，定盐须去掉 `-I` 改用 `-S` 跑，所以原来那三跑实为三次随机盐跑。本卡结论是**输出与哈希盐无关**，不是「三颗种子一致」——③ 只用 list/dict（dict 插入序）与 range 迭代，无 `hash()`、无 set 参与输出序。5.9% / 均值 3.0% / 最坏 0、77.3%→85.9%(+8.6)、n_eff=1.8、ρ=0.5 上限 2 票均为整数实测断言，与论文声明值逐项命中；`worst(1,1,1)=0 → worst(1,1,3)=17.4` 恰为 Result 5「仅 E 轴动最坏 17.4 点」，是方向自检非文档性描述。

## ④ 技能关联

- **前置/可组合**：[[Skill-CRM-Stateful-Execution-Contract-Bench]]：CRM/Agent 执行合同审计需先对本卡的独立性三元组定级，否则"通过"可能只是同源共因。
- **前置/可组合**：[[Skill-Agent-Tool-Scope-Policy-Decision-Gate]]：工具/证据 scope 门禁的上游；本卡的 declared-scope 谓词落在承力记录一侧。
- **可组合**：[[Skill-Executive-Self-Dealing-Recusal-Screening]]：Principal 轴（P）的回避与任命校验，自审 P=0 即整单归零。
- **对照**：[[Skill-Falsification-Gate-Refutation-Ensemble]]：证伪门禁执行职责侧（槽名源自 `drafts/analysis/sage-53-seats-capability-gap-paper2skill-selection-draft-20261217.md` §1 D-59/D-60 基线）——多评委须先过本卡的 ρ/n_eff 换算才算独立反证；本卡残余敞口声明（detection floor + false-flag 并列）与 [[Skill-Conflict-Of-Interest-Sampling-Audit]] 互补。

## ⑤ 商业价值评估

- **ROI 预估（业务假设，非生产事实）**：一次被同源共因掩盖的合规漏放（同族 self-preference bias 实测 0.520；错判上架/漏检禁售）代价常远高于一套三元组台账；本卡价值不是省一笔钱，而是让"要不要信这个审计结论"变成第三方可复算的 I=(P,S,E) 读数，按 n_eff 换算评审票、按证据门判定最坏敞口（假设值，未经生产数据校准）。
- **实施难度**：⭐⭐⭐⭐☆；门逻辑本身不到 20 行，成本全在五元血缘采集器、四类故障 e(f) 标注、每轴误报率与具名签署流程——论文不提供模型指纹/水印/血缘采集实现（§9 明列缺失），业务侧要自建夹具与 fault-injection 校准阈值。
- **优先级**：⭐⭐⭐⭐⭐；涉及自动执行授权、资金/放行决定或对外合规声明的场景优先，先过三元组门再授权。
- **证据边界**：以上为方法半件的价值评估。D-60 §3 原始证据与 Sage fixture 前置未解除，本卡不构成 `AGT-005 / AGT-035 / AGT-048` 席位胜任证据，也不闭合对应 P0 缺口；晋升条件是可复核的真实审计件（三元组台账 + 承力记录 scope 申报 + 具名签署 + fault-injection 校准）入库并通过本地三 seed 复现门禁。
