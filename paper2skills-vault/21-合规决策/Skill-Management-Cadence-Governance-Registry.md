---
title: Management Cadence Governance Registry — 管理节拍治理台账
doc_type: knowledge
module: 21-合规决策
topic: management-cadence-governance-registry
status: stable
created: 2026-12-18
updated: 2026-12-18
owner: self
source: arxiv:2601.03997
expert_seats: [MGT-003]
roadmap_phase: phase4
evidence_status: method_only_pending_fixture
---

# Skill Card: Management Cadence Governance Registry — 管理节拍治理台账

> **论文**：VotIE: Information Extraction from Meeting Minutes（arXiv:2601.03997，首发 2026-01-07 / v3 2026-02-09；API 条目无 arxiv:comment 与 journal_ref，**不声称任何录用 venue**；INESC TEC + 波尔图大学 + 贝拉Interior大学，基于 CitiLink（arXiv:2601.18374）与 CitiLink-Minutes（arXiv:2602.12137））
> **arXiv**：2601.03997 | **桥梁**：21-合规决策 ↔ 16-智能体工程 ↔ 09-DataAgent-LLM | **席位**：`MGT-003`（SKILL-MGT-003-06 P0 槽，本轮只交方法半件）
> **反直觉来源**：会开完不等于决定过。同一决策记录在 exact 口径下微调编码器拿 90.4，换到训练时没见过的辖区只剩 17.5；LLM 通道 in-domain 只有 64.1（0-shot 52.3），却在同一个新辖区拿到 45.4——但它 601 例错误里 243 例（40%）是凭空多抽出来的（§5 表3、§6 表4）。
> **业务桥**：母婴出海的经营节拍（周会、月复盘、上架门禁）与市政纪要同构——决定埋在自由文本叙述里、指标口径随季度更换、责任人以角色代称出现。台账要证明的是"批准过、谁负责、几时清结"，不是"提醒过"。
> 数字归属：卡内数字除三类例外均出自该论文正文（§号/表号就地标注）——24.5 是卡内推导值（表2 的 76.8 − 52.3，论文未直接给出该差值）；`DRIFT_TOL = 30.0`、`FLOOR = 40.0` 与 ⑤ 的 ROI 是业务假设；头部 arXiv:2601.18374、arXiv:2602.12137 是选题侧外部引用（CitiLink 语料系列），不在本 PDF 正文内，正文只以 "Campos et al., 2025" 指该语料。

---

## ① 算法原理

**实证锚点**：论文在 120 份市政纪要 / 6 辖区 / 2,879 段 / 991,516 token 语料上（§4）给出四条台账门禁依据。决策包成立门＝完整投票事件必须 ≥1 Subject 跨度 + ≥1 Voting 跨度，Voter / Count 仅可选增强（§3）；同一模型 exact 与 relaxed 两口径最多差 24.5 分（Gemini 0-shot 52.3 vs 76.8），报数必须带口径（§4）；voting 层双人标注 Cohen κ = 0.91 且指南公开，是"权威口径"的锚（§4）；同一 DeBERTa-CRF in-domain exact 90.4，留一辖区 M06 只剩 17.5，同期 Gemini 45.4（§5 表3）⇒ 新单元上线不能拿全域分授权。

**核心思想**：把管理节拍从会议提醒做成可审计台账——批准过的节拍日历与议程版本 + 绑定权威口径版本的指标快照 + 满足成立门的决策包（论文四元 schema：Subject / Voter Roles / Voting Evidence / Counting Expressions，共 9,721 个标注实体）+ 具名责任人与时限 + 超期升级与清结记录。信任边界由 §9 定调：抽取系统只能作 human-in-the-loop 辅助件，"not to replace official, legally binding minutes"。

**四条可迁移机制**：
1. **字段门（§3）**：议题与决策动作缺一即"未决定"，不得进台账当作已批准；论元装配（拼成完整事件）论文自陈超出范围，本卡因此保留人工拆分位；议题还是最脆的一环——边界误差全架构共性，主因是 Subject 跨度长、句法复杂（§6）。
2. **口径版本（§4）**：同一模型两口径差最大 24.5 分，最优编码器与最佳生成式的 29.1 分差距放宽口径后只剩 16.4 分；指标快照必须带口径版本号，跨版本一律 `not_comparable`，不得连成趋势。
3. **漂移门（§5）**：留一单元落差（M06 编码器 17.5 vs LLM 45.4，Relaxed 31.3 vs 63.6）是新品牌 / 新站点 / 新 BU 的准入门，编码器与 LLM 两条通道分别过门；架构与预训练语料同样要留版本证据（CRF 层为 XLM-R 涨 8.3 分，多语 XLM-R 比葡语专用 BERTimbau 高 6.2 分）。
4. **升级队列（§6/§8）**：Gemini 601 例错误中 243 例为虚假抽取（40%），DeBERTa-CRF 偏漏（合计 147 例、MIS 78），XLM-R-CRF 合计 124 例最稳健；同段多票不逐票链接、角色指代不做共指 ⇒ 一律不得自动清结。稀有立场最易漏：Voter-Absent 仅占标注 1.01%。

**证据边界**：本卡只交付方法半件。D-60 §3 要求的原始证据与 Sage fixture 前置未解除——论文语料是葡萄牙语市政纪要，v3 代码仓库链接仍是匿名占位，卡内 `DRIFT_TOL = 30.0`、`FLOOR = 40.0` 是业务假设；复现须按其 §4 协议（分层 70/15/15、512 token 窗 + 50 overlap、lr 5×10⁻⁵、≤10 epoch patience 3）自建 fixture。本卡不表示 MGT-003 席位已胜任，也不表示该 P0 缺口已闭合，不得以卡片数量占位。

## ② 母婴出海应用案例

### 场景1：经营委员会月度复盘的决策包与口径核验

- **业务问题**：区域经理会上口头同意"下季度给某 SKU 加码备货"，纪要只写"讨论了备货方案并认可方向"，季度末证明不了这是一次批准；同期毛利口径从"含 FBA 退货净额"换成"不含"，两个口径的读数被并成一条趋势线。
- **预期产出**：按成立门判定该条目是否构成决策包，缺决策动作记 `ESCALATED` 转人工而非当作已批准；指标快照绑定口径版本，跨版本输出 `not_comparable`；台账留下议程版本号、决策人与时限。
- **三轨验证**：成本是结构化抽取一次 + 口径版本登记；合规上把"没记录"从静默通过改成显式挂起；风险是论文域为葡语市政纪要，母婴中英混排纪要需自建 fixture 才能定阈值。

### 场景2：新品上架节拍的清结闭环与超期升级

- **业务问题**：同一条纪要连记"动议 + 修正案"两次表决，台账把 CPSIA 报告补齐义务挂到前一条的负责人，真正责任人没收到；节拍超期只在日历标红，没有升级去向与清结证据。
- **预期产出**：同段多票一律进升级队列、不自动清结；超期项生成 `OVERDUE` 记录，带升级席位、时限与清结证据；新站点上线前跑留一单元漂移门，落差超容差转人工。
- **三轨验证**：成本是升级队列的人工拆分工时；合规上支撑召回与清关类义务不得静默关闭；风险是共指未解对应母婴侧"采购说那位同事"，落不到人时台账必须停在 `ESCALATED`。

## ③ 代码模板

```python
# 管理节拍台账：决策包成立门 + 口径版本 + 漂移门 + 超期升级（arXiv:2601.03997 §3/§5/§6/§8）
DRIFT_TOL = 30.0    # 业务假设：in-domain 与留一新单元的 exact 落差容差，fixture 后重定
FLOOR = 40.0        # 业务假设：新单元最低可用分（论文 M06 最好成绩仅 45.4）
MIN = {"SUBJECT": 1, "VOTING": 1}   # §3 成立门；VOTER / COUNT 是可选增强，不入成立条件
ESCALATE_TO = "MGT-003"             # 超期与挂起项的升级席位

def hit(pkg, kind): return [s for s in pkg["spans"] if s["type"] == kind and str(s.get("text", "")).strip()]
def package_valid(pkg): return all(len(hit(pkg, k)) >= n for k, n in MIN.items())  # §3 缺一即未决定
def owner_named(pkg):
    voters = hit(pkg, "VOTER")   # §8 角色指代未共解=落不到人
    return len(voters) > 0 and any(v.get("owner") for v in voters)  # all() 在空 VOTER 上真空成立，故显式判空
def single_vote(pkg): return len(hit(pkg, "VOTING")) <= 1   # §8 同段动议+修正案连读无法逐票链接
def comparable(pkg, frozen): return pkg["kpi_version"] == frozen   # §4 跨口径版本一律不可比

def drift_gate(indomain, heldout):
    # §5 表3：同一编码器 in-domain 90.4 掉到留一辖区 17.5，落差即漂移信号
    return "auto_authorize" if (indomain - heldout) <= DRIFT_TOL and heldout >= FLOOR else "manual_review"

def assess(pkg, frozen, now, drift):    # drift=(in-domain, held-out) 必填，缺了它漂移门就能被静默绕过
    if not comparable(pkg, frozen):
        return "REOPENED"      # 口径版本漂移，本周期读数作废而非沿用
    if not package_valid(pkg):
        return "ESCALATED"     # 决策包字段门未过
    if pkg["spurious"] or not single_vote(pkg) or not owner_named(pkg):
        return "ESCALATED"     # §6 虚假抽取 / §8 无法逐票落到具名责任人
    if now > pkg["due"]:
        return "OVERDUE"
    if drift_gate(*drift) == "manual_review":
        return "ESCALATED"     # §5 留一新单元落差超容差＝未获授权，不得自动清结
    return "CLOSED"

def ledger(pkgs, frozen, now, drift):
    # 每条决策留痕：状态 + 升级去向；CLOSED 不挂席位，其余一律有名有姓
    out = []
    for p in pkgs:
        st = assess(p, frozen, now, drift)
        out.append((p["id"], st, "" if st == "CLOSED" else ESCALATE_TO))
    return out

SPANS = [{"type": "SUBJECT", "text": "Q4 婴儿辅食 SKU-A 加码备货"},
         {"type": "VOTING", "text": "approved"},
         {"type": "VOTER", "text": "供应链计划负责人", "owner": "AGT-016"},
         {"type": "COUNT", "text": "by majority"}]
VOTED = {"id": "M-01", "spans": SPANS, "kpi_version": "GM-v3", "spurious": False, "due": 12}
NO_ACTION = {"id": "M-02", "spans": [SPANS[0]], "kpi_version": "GM-v3", "spurious": False, "due": 12}
STALE = {"id": "M-03", "spans": SPANS, "kpi_version": "GM-v2", "spurious": False, "due": 12}
ROLE_ONLY = {"id": "M-04", "spans": SPANS[:2] + [{"type": "VOTER", "text": "那位同事"}] + SPANS[3:], "kpi_version": "GM-v3", "spurious": False, "due": 12}
TWIN = {"id": "M-05", "spans": SPANS + [{"type": "VOTING", "text": "deliberated"}], "kpi_version": "GM-v3", "spurious": False, "due": 12}
GHOST = {"id": "M-06", "spans": SPANS, "kpi_version": "GM-v3", "spurious": True, "due": 12}
LATE = {"id": "M-07", "spans": SPANS, "kpi_version": "GM-v3", "spurious": False, "due": 11}
NO_VOTER = {"id": "M-08", "spans": SPANS[:2], "kpi_version": "GM-v3", "spurious": False, "due": 12}  # 有议题有动作，但 VOTER 空
ENC, LLM = (90.4, 17.5), (64.1, 45.4)   # §5 表3 M06 留一：编码器通道 / LLM 通道（in-domain, held-out）

assert package_valid(VOTED) and not package_valid(NO_ACTION)   # 只有议题没有决策动作＝不成立
assert assess(VOTED, "GM-v3", 12, LLM) == "CLOSED" and assess(LATE, "GM-v3", 12, LLM) == "OVERDUE"  # 同一包过时限即翻超期
assert assess(STALE, "GM-v3", 12, LLM) == "REOPENED"           # 口径版本漂移，读数作废
assert assess(NO_ACTION, "GM-v3", 12, LLM) == "ESCALATED"      # 缺决策动作不得当作已批准
assert assess(ROLE_ONLY, "GM-v3", 12, LLM) == "ESCALATED"      # 责任人未具名不得自动清结
assert package_valid(NO_VOTER) and assess(NO_VOTER, "GM-v3", 12, LLM) == "ESCALATED"  # VOTER 空＝无人可担，all() 会真空放行
assert assess(TWIN, "GM-v3", 12, LLM) == "ESCALATED"           # 同段两票未拆分不得清结
assert assess(GHOST, "GM-v3", 12, LLM) == "ESCALATED"          # 过漂移门也不放行 40% 虚假抽取
assert drift_gate(*ENC) == "manual_review" and drift_gate(*LLM) == "auto_authorize"  # 表3 M06 两通道
# 漂移门已接入判定链：同一条已批准决策只换单元分即翻结论；删掉 assess 里的 drift 判定这条即失败
assert assess(VOTED, "GM-v3", 12, LLM) == "CLOSED" and assess(VOTED, "GM-v3", 12, ENC) == "ESCALATED"

rows = ledger([VOTED, STALE, NO_ACTION, ROLE_ONLY, TWIN, GHOST, LATE], "GM-v3", 12, LLM)
states = [r[1] for r in rows]
assert states == ["CLOSED", "REOPENED", "ESCALATED", "ESCALATED", "ESCALATED", "ESCALATED", "OVERDUE"]
assert len(rows) == 7 and states.count("CLOSED") == 1          # 7 条纪要只有 1 条真清结，余 6 条挂起
assert all(r[2] == ESCALATE_TO for r in rows if r[1] != "CLOSED")  # 挂起项一律有升级去向
assert ledger([VOTED], "GM-v3", 12, ENC)[0][1] == "ESCALATED"   # 门在 ledger 里也生效，不只是 assess 单点
print(f"台账 {len(rows)} 条决策：真清结 {states.count('CLOSED')} 条，需人工 {len(rows) - states.count('CLOSED')} 条")
print("[✓] 管理节拍治理台账自检通过")
```

## ④ 技能关联

- **前置/互补**：[[Skill-Governance-Boundary-Cadence-Audit]]：既有节拍卡只做逾期扫描，本卡补上批准证据与清结记录。
- **可组合**：[[Skill-Governance-Cadence-Constraint-Boundary-Engine]]：约束边界引擎给出节拍必须校验的制度对象，本卡记录其版本与超期升级。
- **可组合**：[[Skill-Hash-Chained-Source-Document-Audit-Trail]]：议程版本与指标快照的版本化证据链来源。
- **可组合**：[[Skill-Verifier-Judgment-Transport-Provenance-Gate]]：独立复核与"抽取器不得自证"的通用门禁形态，对应本卡 `spurious` 位。
- **延伸技能**：[[Skill-Conflict-Of-Interest-Sampling-Audit]]：决策包落不到具名责任人时，回避筛查与本台账共用同一份责任主体主数据。

## ⑤ 商业价值评估

- **ROI 预估（业务假设，非生产事实）**：一次"口头批准无人担责"的加码备货，滞销后按母婴 SKU 常规毛利加仓储费估算，损失以万元计；台账的价值是把无决策动作的条目挡在批准之外、消除假通过，而非新增收益。漂移门成本为每个新单元抽数十段纪要做人工对照（业务假设口径；论文 2,879 段是辖区级规模，不可直接套用）。
- **实施难度**：⭐⭐⭐⭐☆；主要成本在议程与指标口径的版本化登记、责任人主数据，不在抽取算法本身。
- **优先级**：⭐⭐⭐⭐☆；涉及资金承诺、质量放行与合规义务的节拍优先，纯信息同步类节拍后置。
- **证据边界（同 ①）**：本卡只交付方法半件，D-60 §3 原始证据与 Sage fixture 前置未解除，卡内阈值与 ROI 全为业务假设；本卡不表示 MGT-003 席位已胜任或该 P0 缺口已闭合，不得以卡片数量占位。
